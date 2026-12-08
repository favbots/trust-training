#!/usr/bin/env python3
"""infra-image.py - the anchor's own build of the `infra` image (card SEC2E-AB).

A second, independent implementation of infra/image/SPEC.md: no BuildKit, no Docker, Python standard library only.
It reads the blobs of ONE commit straight from git (`git ls-tree`, `git cat-file`: exact blob bytes, no checkout, no
attributes), writes the layer as a sorted USTAR tar with fixed mtime and owner, and writes the OCI config and manifest
bytes of the spec. The image digest is the sha256 of the manifest bytes.

    infra-image.py --repo DIR --commit SHA [--ancestor-of REF] [--oci-dir DIR]

    --repo         a git repository that has the commit (a clone of immiops-infra, or of the training mirror)
    --commit       the full 40-hex commit to build (exactly that commit, never a branch name)
    --ancestor-of  refuse unless the commit is an ancestor of REF (the anchor passes the main of the repository it trusts)
    --oci-dir      also write an OCI image layout there (oci-layout, index.json, blobs/sha256/*)

stdout on success: `commit <sha>`, `layer sha256:<hex>`, `config sha256:<hex>`, `digest sha256:<hex>`; exit 0.
A refusal prints `refused: <reason>` on stderr and exits 3 (nothing is written). Any other failure exits 1.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

INCLUDE = ("deploy/", "backup/")
EXCLUDE = ("deploy/test/", "backup/tests/", "deploy/pins/")
NAME_RE = re.compile(r"^[A-Za-z0-9._@+-]+$")
MAX_NAME = 100            # USTAR name field: no prefix split anywhere (SPEC § Paths)
MAX_TOTAL = 64 << 20      # the image is scripts only: 64 MiB is far above it, a bound against a wrong tree
SHA_RE = re.compile(r"^[0-9a-f]{40}$")

PATH_ENV = "PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
EPOCH = "1970-01-01T00:00:00Z"


class Refused(Exception):
    pass


def git(repo, *args, data=None):
    p = subprocess.run(["git", "-C", repo, *args], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    return p.returncode, p.stdout


def tree_entries(repo, commit):
    """All entries of the commit's tree, recursively: (mode, type, oid, path)."""
    rc, out = git(repo, "ls-tree", "-r", "-z", "--full-tree", commit)
    if rc != 0:
        raise Refused("cannot list the tree of %s" % commit)
    entries = []
    for rec in out.split(b"\0"):
        if not rec:
            continue
        meta, _, path = rec.partition(b"\t")
        mode, typ, oid = meta.decode("ascii").split(" ")
        try:
            path = path.decode("ascii")
        except UnicodeDecodeError:
            raise Refused("a path is not ASCII")
        entries.append((mode, typ, oid, path))
    return entries


def select(entries):
    """The file set of SPEC § Files: (path, mode 0o644|0o755, oid)."""
    files = []
    for mode, typ, oid, path in entries:
        if path == ".gitattributes" or path.endswith("/.gitattributes"):
            raise Refused(".gitattributes in the tree (%s): attributes could change exported bytes" % path)
        if not path.startswith(INCLUDE) or path.startswith(EXCLUDE):
            continue
        if typ != "blob" or mode not in ("100644", "100755"):
            raise Refused("not a regular file: %s (mode %s)" % (path, mode))
        for part in path.split("/"):
            if not NAME_RE.match(part) or part in (".", ".."):
                raise Refused("path component outside [A-Za-z0-9._@+-]: %s" % path)
        if len(path) > MAX_NAME:
            raise Refused("path longer than %d bytes: %s" % (MAX_NAME, path))
        files.append((path, 0o755 if mode == "100755" else 0o644, oid))
    if not files:
        raise Refused("no file of the image in the tree")
    return files


def blob_reader(repo):
    p = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def read(oid):
        p.stdin.write(oid.encode("ascii") + b"\n")
        p.stdin.flush()
        head = p.stdout.readline().split()
        if len(head) != 3 or head[1] != b"blob":
            raise Refused("blob %s unreadable" % oid)
        size = int(head[2])
        data = p.stdout.read(size)
        p.stdout.read(1)  # the newline after the content
        if len(data) != size:
            raise Refused("blob %s short read" % oid)
        return data

    return p, read


def octal(n, width):
    """A numeric USTAR field: zero-padded octal digits and one NUL (width-1 digits)."""
    v = ("%0*o" % (width - 1, n)).encode("ascii")
    if len(v) != width - 1:
        raise Refused("value %d does not fit a %d-byte field" % (n, width))
    return v + b"\0"


def header(name, mode, size, dirtype):
    """One USTAR header block, field by field as SPEC § Layer fixes it (no tar library: every byte is explicit)."""
    raw = name.encode("ascii")
    if len(raw) > MAX_NAME:
        raise Refused("path longer than %d bytes: %s" % (MAX_NAME, name))
    h = (raw.ljust(100, b"\0")             # name
         + octal(mode, 8)                   # mode
         + octal(0, 8) + octal(0, 8)        # uid, gid
         + octal(size, 12)                  # size
         + octal(0, 12)                     # mtime
         + b" " * 8                         # chksum (spaces while summing)
         + (b"5" if dirtype else b"0")      # typeflag
         + b"\0" * 100                      # linkname
         + b"ustar\0" + b"00"               # magic, version
         + b"\0" * 32 + b"\0" * 32          # uname, gname: empty
         + octal(0, 8) + octal(0, 8)        # devmajor, devminor: "0000000\0"
         + b"\0" * 155)                     # prefix: never used
    h = h.ljust(512, b"\0")
    chk = ("%06o" % sum(h)).encode("ascii") + b"\0 "
    h = h[:148] + chk + h[156:]
    if len(h) != 512:
        raise Refused("header of %s is not one block" % name)
    return h


def layer_bytes(files, read):
    """Depth-first, each directory's children sorted by byte value, a directory entry right before its contents."""
    tree = {}
    for path, mode, oid in files:
        node = tree
        parts = path.split("/")
        for d in parts[:-1]:
            node = node.setdefault(d, {})
            if not isinstance(node, dict):
                raise Refused("a file and a directory share the path %s" % path)
        node[parts[-1]] = (mode, oid)

    out = bytearray()

    def walk(node, prefix):
        for name in sorted(node, key=lambda s: s.encode("ascii")):
            child = node[name]
            if isinstance(child, dict):
                dname = prefix + name + "/"
                if len(dname) > MAX_NAME:
                    raise Refused("directory path longer than %d bytes: %s" % (MAX_NAME, dname))
                out.extend(header(dname, 0o755, 0, True))
                walk(child, dname)
            else:
                mode, oid = child
                data = read(oid)
                out.extend(header(prefix + name, mode, len(data), False))
                out.extend(data)
                out.extend(b"\0" * ((512 - len(data) % 512) % 512))
                if len(out) > MAX_TOTAL:
                    raise Refused("the image is larger than %d bytes" % MAX_TOTAL)

    walk(tree, "")
    out.extend(b"\0" * 1024)
    return bytes(out)


def config_bytes(layer_digest):
    cfg = {
        "architecture": "amd64",
        "config": {"Env": [PATH_ENV], "WorkingDir": "/"},
        "created": EPOCH,
        "history": [{"created": EPOCH, "created_by": "COPY rootfs/ / # buildkit", "comment": "buildkit.dockerfile.v0"}],
        "os": "linux",
        "rootfs": {"type": "layers", "diff_ids": [layer_digest]},
    }
    return json.dumps(cfg, separators=(",", ":"), ensure_ascii=True).encode("ascii")


def manifest_bytes(config_digest, config_size, layer_digest, layer_size):
    man = {
        "schemaVersion": 2,
        "mediaType": "application/vnd.oci.image.manifest.v1+json",
        "config": {"mediaType": "application/vnd.oci.image.config.v1+json", "digest": config_digest, "size": config_size},
        "layers": [{
            "mediaType": "application/vnd.oci.image.layer.v1.tar",
            "digest": layer_digest,
            "size": layer_size,
            "annotations": {"buildkit/rewritten-timestamp": "0"},
        }],
    }
    return json.dumps(man, indent=2, ensure_ascii=True).encode("ascii")


def sha(b):
    return "sha256:" + hashlib.sha256(b).hexdigest()


def write_layout(d, blobs, manifest_digest, manifest_size):
    os.makedirs(os.path.join(d, "blobs", "sha256"), exist_ok=False)
    for b in blobs:
        with open(os.path.join(d, "blobs", "sha256", sha(b)[7:]), "wb") as f:
            f.write(b)
    with open(os.path.join(d, "oci-layout"), "wb") as f:
        f.write(b'{"imageLayoutVersion":"1.0.0"}')
    index = {"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
             "manifests": [{"mediaType": "application/vnd.oci.image.manifest.v1+json",
                            "digest": manifest_digest, "size": manifest_size}]}
    with open(os.path.join(d, "index.json"), "wb") as f:
        f.write(json.dumps(index, separators=(",", ":")).encode("ascii"))


def main():
    ap = argparse.ArgumentParser(add_help=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--ancestor-of")
    ap.add_argument("--oci-dir")
    a = ap.parse_args()
    try:
        if not SHA_RE.match(a.commit):
            raise Refused("--commit must be a full 40-hex commit id")
        rc, out = git(a.repo, "cat-file", "-t", a.commit)
        if rc != 0 or out.strip() != b"commit":
            raise Refused("%s is not a commit of the repository" % a.commit)
        if a.ancestor_of is not None:
            rc, _ = git(a.repo, "merge-base", "--is-ancestor", a.commit, a.ancestor_of)
            if rc != 0:
                raise Refused("%s is not an ancestor of %s" % (a.commit, a.ancestor_of))
        if a.oci_dir is not None and os.path.exists(a.oci_dir):
            raise Refused("--oci-dir %s exists" % a.oci_dir)
        files = select(tree_entries(a.repo, a.commit))
        proc, read = blob_reader(a.repo)
        try:
            layer = layer_bytes(files, read)
        finally:
            proc.stdin.close()
            proc.wait()
        ld = sha(layer)
        cfg = config_bytes(ld)
        man = manifest_bytes(sha(cfg), len(cfg), ld, len(layer))
        md = sha(man)
        if a.oci_dir is not None:
            write_layout(a.oci_dir, [layer, cfg, man], md, len(man))
    except Refused as e:
        print("refused: %s" % e, file=sys.stderr)
        return 3
    print("commit %s\nlayer %s\nconfig %s\ndigest %s" % (a.commit, ld, sha(cfg), md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
