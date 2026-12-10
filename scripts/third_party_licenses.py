"""Write THIRD_PARTY_LICENSES.txt: the licences of everything micro-glancer's wheels contain.

    python scripts/third_party_licenses.py        (from the repository's root)

The wheels link every crate of the normal dependency graph and the C / C++ libraries
that ``*-sys`` crates compile from source (``C_LIBRARIES``): c-blosc, LZ4, Snappy, zlib
and zstd through zarrs (dyna-zarr's arrays), libdeflate and OpenJPEG through
micro-reader's codecs. micro-reader-codecs' build.rs also compiles libjpeg-turbo and
jxrlib from its ``vendor/`` (``VENDORED``), and its JPEG decoder follows libjpeg-turbo
(``PORTED``); both are credited from that crate's own files. MIT, BSD and Apache licences
ask for their notices in binary distributions, so each component's licence files are
listed and their full texts written out, each distinct text once. Crates that ship no
licence file have their texts in ``licenses/``. Adapted from dyna-zarr-core's script.
Run it again whenever Cargo.lock changes; CI checks the file is current.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # the repository
ROOT = "micro-glancer"
LICENSE_NAME = re.compile(r"^(licen[cs]e|copying|notice|copyright|authors)", re.IGNORECASE)
#: crate -> (bundled library, the folder in the crate holding its licence files, or None
#: when the crate ships none and ``OWN_FILES`` has them)
C_LIBRARIES = {
    "blosc-src": ("c-blosc", None),
    "lz4-sys": ("LZ4", "liblz4/lib"),
    "snappy_src": ("Snappy (C++)", "snappy"),
    "libz-sys": ("zlib", "src/zlib"),
    "zstd-sys": ("libzstd", "zstd"),
    "libmimalloc-sys": ("mimalloc", "c_src/mimalloc/v2"),
    "libdeflate-sys": ("libdeflate", "libdeflate"),
    "openjpeg-sys": ("OpenJPEG", "vendor"),
}
#: the crate whose build.rs compiles C libraries from its own vendor/ folder
CODECS = "micro-reader-codecs"
#: C libraries micro-reader-codecs' build.rs compiles from vendor/ -> (what of it is
#: linked, its licence files in that crate, the statement its licence asks for, or "")
VENDORED = {
    "libjpeg-turbo": ("the JPEG decoder with its SIMD extensions (vendor/libjpeg-turbo)",
                      ["vendor/libjpeg-turbo/LICENSE.md", "vendor/libjpeg-turbo/README.ijg"],
                      "This software is based in part on the work of the Independent JPEG Group."),
    "jxrlib (Microsoft JPEG XR)": ("the JPEG XR codec (vendor/jxrlib)", ["vendor/jxrlib/LICENSE"], ""),
}
#: code ported into micro-reader-codecs -> (where, its licence files in that crate, the
#: statement its licence asks for)
PORTED = {"libjpeg / libjpeg-turbo": (
    "micro-reader-codecs' src/jpeg.rs: inverse DCT, chroma upsampling, YCbCr -> RGB",
    ["licenses/libjpeg-turbo/LICENSE.md", "licenses/libjpeg-turbo/README.ijg"],
    "This software is based in part on the work of the Independent JPEG Group.")}
#: crates that ship no licence file, offered under several licences -> the one used and
#: its standard text in licenses/ (crc-catalog, under lzma-rs through micro-reader: MIT
#: OR Apache-2.0, used under Apache-2.0 as micro-reader does)
CHOSEN = {"crc-catalog": ("Apache-2.0", "licenses/Apache-2.0/LICENSE")}
#: crates that ship no licence file -> licence files of this repository standing for theirs
OWN_FILES = {"blosc-src": ["licenses/c-blosc/LICENSE.txt"],
             # rc-zip (the zip reader under zarrs_zip) ships none; its repository's texts
             # (github.com/bearcove/rc-zip, Apache-2.0 OR MIT)
             "rc-zip": ["licenses/rc-zip/LICENSE-APACHE", "licenses/rc-zip/LICENSE-MIT"],
             # profiling (wgpu; MIT OR Apache-2.0): github.com/aclysma/profiling
             "profiling": ["licenses/profiling/LICENSE-APACHE", "licenses/profiling/LICENSE-MIT"],
             # spirv (wgpu's shader translation; Apache-2.0): github.com/gfx-rs/rspirv
             "spirv": ["licenses/spirv/LICENSE"]}
# the objc2 family (wgpu's Metal backend, macOS wheels): github.com/madsmtm/objc2, whose
# LICENSE.md says which crates are MIT and which Zlib OR Apache-2.0 OR MIT
_OBJC2 = "licenses/objc2/"
for _crate in ("objc2", "block2", "objc2-foundation", "objc2-encode"):
    OWN_FILES[_crate] = [_OBJC2 + "LICENSE.md", _OBJC2 + "LICENSE-MIT.txt"]
for _crate in ("objc2-core-foundation", "objc2-core-graphics", "objc2-metal",
               "objc2-quartz-core"):
    OWN_FILES[_crate] = [_OBJC2 + "LICENSE.md", _OBJC2 + "LICENSE-ZLIB.txt",
                         _OBJC2 + "LICENSE-APACHE.txt", _OBJC2 + "LICENSE-MIT.txt"]
#: crates that ship no licence file -> the crate of the same authors and licence (same
#: repository) whose files stand for theirs
SAME_AS = {"zarrs_plugin": "zarrs", "alloc-stdlib": "alloc-no-stdlib"}
#: our own crates, all MIT: this repository's, microgate's, ome_zarr_pyramid's,
#: dyna-zarr's and micro-reader's
OWN_CRATES = {"micro-glancer-core", "microgate", "ome-zarr-pyramid", "dyna-zarr-transforms",
              "dyna-zarr-arrays", "dyna-zarr-filters", "micro-reader", "micro-reader-formats"}
#: the targets the wheels are built for (.github/workflows/build-wheels.yml)
TARGETS = ["x86_64-unknown-linux-gnu", "aarch64-unknown-linux-gnu", "x86_64-apple-darwin",
           "aarch64-apple-darwin", "x86_64-pc-windows-msvc"]
RULE = "\n" + "=" * 78 + "\n\n"


def cargo(*args) -> str:
    return subprocess.run(["cargo", *args], cwd=HERE, check=True, capture_output=True,
                          text=True, encoding="utf-8").stdout


def license_files(directory: str, depth: int = 1) -> list:
    found = []
    for root, dirs, files in os.walk(directory):
        if root[len(directory):].count(os.sep) >= depth:
            dirs[:] = []
        for name in sorted(files):
            if LICENSE_NAME.match(name) and not name.endswith((".rs", ".py", ".toml")):
                found.append(os.path.join(root, name))
    return sorted(found)


class Texts:
    """Each distinct licence text once, numbered in order of first use."""

    def __init__(self):
        self.numbers: dict = {}

    def cite(self, files, directory) -> str:
        lines = []
        for f in files:
            with open(f, encoding="utf-8", errors="replace") as fh:
                text = fh.read().strip()
            number = self.numbers.setdefault(text, len(self.numbers) + 1)
            relative = os.path.relpath(f, directory).replace(os.sep, "/")
            lines.append(f"  {relative}: licence text [{number}]")
        return "\n".join(lines) + ("\n" if lines else "")


def main() -> int:
    out_path = os.path.join(HERE, "THIRD_PARTY_LICENSES.txt")
    meta = json.loads(cargo("metadata", "--format-version", "1"))
    linked = set()                    # (name, version): a crate may be linked twice
    # the crates of every wheel's target (windows-sys, libc, Metal and Vulkan bindings,
    # ...), so the file covers every wheel and is the same wherever it is generated
    targets = [arg for t in TARGETS for arg in ("--target", t)]
    for line in cargo("tree", "-e", "normal", *targets, "--prefix", "none",
                      "--format", "{p}", "-p", ROOT).splitlines():
        parts = line.replace(" (*)", "").split()
        if len(parts) >= 2 and parts[0] != ROOT and parts[0] not in OWN_CRATES:
            linked.add((parts[0], parts[1].lstrip("v")))
    packages = {(p["name"], p["version"]): p for p in meta["packages"]}
    versions = dict(sorted(linked))
    texts, sections, missing, libraries = Texts(), [], [], []
    for name, version in sorted(linked):
        pkg = packages[(name, version)]
        directory = os.path.dirname(pkg["manifest_path"])
        files = license_files(directory)
        head = (f"{name} {version}\n  licence: {pkg.get('license') or '(see files)'}\n"
                f"  source: {pkg.get('repository') or 'crates.io'}\n")
        if not files and name in SAME_AS:
            sibling = packages[(SAME_AS[name], versions[SAME_AS[name]])]
            directory = os.path.dirname(sibling["manifest_path"])
            files = license_files(directory)
            head += f"  (ships no licence file; same authors and licence as {SAME_AS[name]})\n"
        if not files and name in CHOSEN:
            used, text = CHOSEN[name]
            files, directory = [os.path.join(HERE, text)], HERE
            head += f"  (ships no licence file; used under {used}, the standard text)\n"
        if not files and name in OWN_FILES:
            files, directory = [os.path.join(HERE, f) for f in OWN_FILES[name]], HERE
            head += "  (ships no licence file; the texts from its source, kept in this repository)\n"
        if not files:
            missing.append(name)
        sections.append(head + texts.cite(files, directory))
        if name in C_LIBRARIES:
            library, sub = C_LIBRARIES[name]
            if sub is None:
                c_files, c_dir = [os.path.join(HERE, f) for f in OWN_FILES[name]], HERE
            else:
                c_dir = directory
                c_files = license_files(os.path.join(directory, sub), depth=1)
            if not c_files:
                print(f"no licence file found for the bundled {library}", file=sys.stderr)
                return 1
            libraries.append(library)
            sections.append(f"{library} (compiled into the wheel by {name})\n"
                            + texts.cite(c_files, c_dir))
    codecs = [p for p in meta["packages"] if p["name"] == CODECS]
    if codecs:
        crate = os.path.dirname(codecs[0]["manifest_path"])
        for library, (what, files, statement) in VENDORED.items():
            libraries.append(library.split(" (")[0])
            sections.append(f"{library} (C library compiled into the wheel by {CODECS}' "
                            f"build.rs: {what})\n" + (f"  {statement}\n" if statement else "")
                            + texts.cite([os.path.join(crate, f) for f in files], crate))
        for library, (where, files, statement) in PORTED.items():
            sections.append(f"{library} (algorithms ported into {where})\n  {statement}\n"
                            + texts.cite([os.path.join(crate, f) for f in files], crate))
    body = "".join(f"{RULE}[{number}]\n\n{text}\n" for text, number in texts.numbers.items())
    out = (f"Third-party software in {ROOT} binary distributions\n"
           f"({len(linked)} Rust crates and the C / C++ libraries {', '.join(libraries)}).\n"
           "Generated by scripts/third_party_licenses.py from Cargo.lock.  Each component\n"
           "lists its licence files; their full texts follow, each distinct text once.\n"
           + RULE + "\n".join(sections) + RULE + "LICENCE TEXTS\n" + body)
    with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(out)
    print(f"{out_path}: {len(linked)} crates, {len(texts.numbers)} distinct licence texts, "
          f"{len(out) // 1024} KB" + (f"; no licence file in: {', '.join(missing)}" if missing else ""))
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
