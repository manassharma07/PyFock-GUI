"""Use the prebuilt PyFock Numba kernels in numba_cache/ so the hosted app skips JIT compilation.

Import this before anything imports numba or pyfock (first line of Home.py and every page).
It only acts when the running Python, PyFock, Numba and platform match what numba_cache/ was built
for (see numba_cache/manifest.json); otherwise PyFock compiles on first use as before.
Numba checks a cached kernel only against its own source file, not against the files it calls,
so kernels built for another PyFock version could silently give wrong results: the cache is used
only with the PyFock version it was built for.
Rebuild with numba_cache/build_cache.sh.
"""
import hashlib
import io
import json
import os
import platform
import sys
import tarfile
import tempfile
from importlib import metadata, util
from pathlib import Path

CACHE_SOURCE = Path(__file__).resolve().parent / "numba_cache"
ACTIVE = False
STATUS = "not checked"


class _ChainedParts(io.RawIOBase):
    """Read the archive parts back to back as one stream."""

    def __init__(self, paths):
        self._paths = list(paths)
        self._handle = None

    def readable(self):
        return True

    def readinto(self, buffer):
        while True:
            if self._handle is None:
                if not self._paths:
                    return 0
                self._handle = open(self._paths.pop(0), "rb")
            count = self._handle.readinto(buffer)
            if count:
                return count
            self._handle.close()
            self._handle = None


def _numba_subpath(source_dir):
    # Same folder naming as numba.core.caching._CacheLocator.get_suitable_cache_subpath.
    return "_".join([os.path.basename(source_dir), hashlib.sha1(source_dir.encode()).hexdigest()])


def _writable_root():
    for root in (Path.home() / ".cache", Path(tempfile.gettempdir())):
        try:
            root.mkdir(parents=True, exist_ok=True)
            probe = root / f".pyfock_gui_probe_{os.getpid()}"
            probe.write_bytes(b"")
            probe.unlink()
            return root
        except OSError:
            continue
    raise OSError("no writable folder for the Numba cache")


def _extract(manifest, site_dir, target):
    parts = [CACHE_SOURCE / name for name in manifest["parts"]]
    written = 0
    with tarfile.open(fileobj=io.BufferedReader(_ChainedParts(parts)), mode="r|xz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            rel_dir, name = os.path.split(member.name)
            if not rel_dir.startswith("pyfock") or ".." in rel_dir.split("/") or not name.endswith((".nbi", ".nbc")):
                continue
            source_dir = os.path.join(site_dir, *rel_dir.split("/"))
            folder = target / _numba_subpath(source_dir)
            folder.mkdir(parents=True, exist_ok=True)
            temporary = folder / (name + ".tmp")
            temporary.write_bytes(tar.extractfile(member).read())
            os.replace(temporary, folder / name)
            written += 1
    return written


def _install():
    manifest_path = CACHE_SOURCE / "manifest.json"
    if not manifest_path.exists():
        return "not used: no prebuilt cache in numba_cache/"
    manifest = json.loads(manifest_path.read_text())
    if "numba" in sys.modules:
        return "not used: numba was imported before numba_kernel_cache"
    if os.environ.get("NUMBA_CACHE_DIR"):
        return "not used: NUMBA_CACHE_DIR is already set"
    here = f"{platform.system()}-{platform.machine()}"
    if here != manifest["platform"]:
        return f"not used: built for {manifest['platform']}, running on {here}"
    python = f"{sys.version_info[0]}.{sys.version_info[1]}"
    if python != manifest["python"]:
        return f"not used: built for Python {manifest['python']}, running {python}"
    numba_version = metadata.version("numba")
    if numba_version != manifest["numba"]:
        return f"not used: built for Numba {manifest['numba']}, installed {numba_version}"
    pyfock_version = metadata.version("pyfock")
    if pyfock_version != manifest["pyfock"]:
        return f"not used: built for PyFock {manifest['pyfock']}, installed {pyfock_version}"
    spec = util.find_spec("pyfock")
    if spec is None or not spec.submodule_search_locations:
        return "not used: pyfock is not installed"
    site_dir = os.path.dirname(os.path.abspath(list(spec.submodule_search_locations)[0]))

    target = _writable_root() / "pyfock-gui-numba" / manifest["archive_sha256"][:16]
    done = target / ".complete"
    if not done.exists():
        count = _extract(manifest, site_dir, target)
        done.write_text(str(count))
    os.environ["NUMBA_CACHE_DIR"] = str(target)
    os.environ["NUMBA_CPU_NAME"] = manifest["cpu_name"]
    return f"active: {manifest['kernels']} precompiled PyFock kernels"


try:
    STATUS = _install()
    ACTIVE = STATUS.startswith("active")
except Exception as exc:  # never break the app over the cache
    STATUS = f"not used: {type(exc).__name__}: {exc}"
print(f"[PyFock GUI] Numba kernel cache {STATUS}", flush=True)
