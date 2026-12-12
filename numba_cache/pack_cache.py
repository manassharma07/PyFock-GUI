"""Pack the Numba cache written by warmup_app.py into numba_cache/ for the hosted app.

Usage: python pack_cache.py RAW_NUMBA_CACHE_DIR
Run with the same interpreter that produced the cache. Numba names each cache folder
"<dir name>_<sha1 of the source dir path>"; this maps PyFock's folders back to paths
relative to site-packages (e.g. pyfock/Integrals) so numba_kernel_cache.py can rebuild
the folder names for wherever PyFock is installed on the server.
"""
import datetime
import hashlib
import io
import json
import os
import platform
import sys
import tarfile
from importlib import metadata, util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART_SIZE = 45 * 1024 * 1024  # stay under GitHub's 50 MB large-file warning


def numba_subpath(source_dir):
    return "_".join([os.path.basename(source_dir), hashlib.sha1(source_dir.encode()).hexdigest()])


def main(raw_dir):
    raw_dir = Path(raw_dir)
    package_dir = os.path.abspath(util.find_spec("pyfock").submodule_search_locations[0])
    site_dir = os.path.dirname(package_dir)
    folders = {}
    for dirpath, _, _ in os.walk(package_dir):
        folders[numba_subpath(dirpath)] = os.path.relpath(dirpath, site_dir)

    entries, skipped = [], []
    for sub in sorted(p for p in raw_dir.iterdir() if p.is_dir()):
        if sub.name not in folders:
            skipped.append(sub.name)
            continue
        for path in sorted(sub.iterdir()):
            if path.suffix in (".nbi", ".nbc"):
                entries.append((path, f"{folders[sub.name]}/{path.name}"))
    if not entries:
        sys.exit("No PyFock kernels found in " + str(raw_dir))

    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz", preset=9) as tar:
        for path, arcname in entries:
            info = tar.gettarinfo(str(path), arcname)
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            info.mtime = 0
            with open(path, "rb") as handle:
                tar.addfile(info, handle)
    archive = buffer.getvalue()

    for old in HERE.glob("pyfock_kernels.tar.xz.part*"):
        old.unlink()
    parts = []
    for index, start in enumerate(range(0, len(archive), PART_SIZE)):
        name = f"pyfock_kernels.tar.xz.part{index:02d}"
        (HERE / name).write_bytes(archive[start:start + PART_SIZE])
        parts.append(name)

    manifest = {
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": f"{sys.version_info[0]}.{sys.version_info[1]}",
        "numba": metadata.version("numba"),
        "pyfock": metadata.version("pyfock"),
        "cpu_name": os.environ.get("NUMBA_CPU_NAME", ""),
        "files": len(entries),
        "kernels": sum(1 for _, name in entries if name.endswith(".nbc")),
        "unpacked_bytes": sum(path.stat().st_size for path, _ in entries),
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "parts": parts,
        "built": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    if manifest["cpu_name"] != "generic":
        sys.exit("Build with NUMBA_CPU_NAME=generic, or the cache will not load on other CPUs.")
    (HERE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))
    print(f"archive: {len(archive) / 2**20:.1f} MB in {len(parts)} part(s)")
    if skipped:
        print("ignored non-PyFock cache folders:", ", ".join(skipped))


if __name__ == "__main__":
    main(sys.argv[1])
