#!/usr/bin/env python3
"""Verify an isolated venv install of hallucination-lab against its built wheel."""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
from pathlib import Path
import platform
import re
import stat
import sys
import sysconfig
import zipfile

DIST, PKG, VERSION = "hallucination-lab", "hallucination_lab", "0.2.0.dev0"
EXPECTED_PY_MAJOR_MINOR = (3, 12)
WHEEL_NAME = f"{PKG}-{VERSION}-py3-none-any.whl"
DIST_INFO = f"{PKG}-{VERSION}.dist-info"
REQUIRED_DIST_INFO = (
    f"{DIST_INFO}/METADATA",
    f"{DIST_INFO}/WHEEL",
    f"{DIST_INFO}/entry_points.txt",
    f"{DIST_INFO}/licenses/LICENSE",
    f"{DIST_INFO}/licenses/NOTICE",
)
EXPECTED_SCRIPT_NAME = "hallucination-lab"
EXPECTED_SCRIPT_VALUE = "hallucination_lab.cli:cli_entrypoint"
FORBIDDEN_EAGER_IMPORTS = ("jax", "jaxlib", "numpy", "alphafold3")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"ERROR: {msg}")


def _norm_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _collect_installed_pkg_files(pkg_dir: Path, site_packages: Path) -> set[str]:
    found: set[str] = set()
    for p in sorted(pkg_dir.rglob("*")):
        check(not p.is_symlink(), f"symlink found in installed package: {p}")
        if "__pycache__" in p.parts:
            continue
        if p.is_dir():
            continue
        check(p.is_file(), f"non-regular entry in installed package: {p}")
        if p.suffix in (".pyc", ".pyo"):
            continue
        found.add(p.relative_to(site_packages).as_posix())
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify hallucination-lab wheel install.")
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--expected-python",
        default=None,
        help="Optional exact Python patch version to enforce (default: any Python 3.12.x).",
    )
    args = parser.parse_args()
    try:
        py_ver = platform.python_version()
        if args.expected_python is not None:
            check(py_ver == args.expected_python, f"expected Python {args.expected_python}, got {py_ver}")
        else:
            check(
                sys.version_info[:2] == EXPECTED_PY_MAJOR_MINOR,
                f"expected Python {EXPECTED_PY_MAJOR_MINOR[0]}.{EXPECTED_PY_MAJOR_MINOR[1]}.x, got {py_ver}",
            )
        check(sys.prefix != sys.base_prefix, "must run inside a virtual environment")
        purelib = sysconfig.get_path("purelib")
        check(isinstance(purelib, str) and bool(purelib), "could not resolve site-packages")
        site_packages = Path(purelib).resolve()
        check(
            site_packages.is_dir() and site_packages.is_relative_to(Path(sys.prefix).resolve()),
            f"site-packages outside venv: {site_packages}",
        )

        # Check the wheel artifact before importing anything from the package.
        expected_sha = args.sha256.strip().lower()
        check(bool(re.fullmatch(r"[0-9a-f]{64}", expected_sha)), "invalid --sha256")
        wheel_path = Path(args.wheel)
        check(wheel_path.is_file() and wheel_path.name == WHEEL_NAME, f"invalid wheel: {wheel_path}")
        with wheel_path.open("rb") as f:
            actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
        check(actual_sha == expected_sha, f"sha256 mismatch: {actual_sha}")

        with zipfile.ZipFile(wheel_path, "r") as zf:
            check(zf.testzip() is None, "corrupt wheel archive")
            infos = zf.infolist()
            names = [i.filename for i in infos]
            check(len(names) == len(set(names)), "duplicate entries in wheel")
            for info in infos:
                mode = info.external_attr >> 16
                check(
                    not stat.S_ISLNK(mode) and (info.file_size == 0 if info.is_dir() else not stat.S_ISDIR(mode)),
                    f"bad wheel entry: {info.filename}",
                )
            file_names = [i.filename for i in infos if not i.is_dir()]
            for rel in (*REQUIRED_DIST_INFO, f"{DIST_INFO}/RECORD"):
                check(rel in file_names, f"missing required wheel entry: {rel}")

            wheel_pkg_files = sorted(n for n in file_names if n.startswith(f"{PKG}/"))
            check(f"{PKG}/__init__.py" in wheel_pkg_files, f"wheel missing {PKG}/__init__.py")
            wheel_py_files = [n for n in wheel_pkg_files if n.endswith(".py")]
            check(bool(wheel_py_files), "wheel contains no Python modules")
            unexpected_top = sorted(
                n for n in file_names if not n.startswith(f"{PKG}/") and not n.startswith(f"{DIST_INFO}/")
            )
            check(not unexpected_top, f"unexpected wheel entries: {unexpected_top}")
            wheel_bytes = {rel: zf.read(rel) for rel in (*wheel_pkg_files, *REQUIRED_DIST_INFO)}

        # Installers may rewrite RECORD and add installer dist-info files; compare all package files + core metadata.
        pkg_dir, dist_dir = site_packages / PKG, site_packages / DIST_INFO
        check(pkg_dir.is_dir() and not pkg_dir.is_symlink(), "invalid package dir")
        check(dist_dir.is_dir() and not dist_dir.is_symlink(), "invalid dist-info dir")
        installed_pkg_files = _collect_installed_pkg_files(pkg_dir, site_packages)
        check(
            installed_pkg_files == set(wheel_pkg_files),
            f"installed package files mismatch: extra={sorted(installed_pkg_files - set(wheel_pkg_files))}, "
            f"missing={sorted(set(wheel_pkg_files) - installed_pkg_files)}",
        )
        for rel in (*wheel_pkg_files, *REQUIRED_DIST_INFO):
            inst = site_packages / rel
            check(inst.is_file() and not inst.is_symlink(), f"invalid installed file: {rel}")
            check(inst.read_bytes() == wheel_bytes[rel], f"content mismatch: {rel}")

        # Allow other dependencies in the venv, but require a unique matching distribution for hallucination-lab.
        target_norm = _norm_dist_name(DIST)
        matching_dists = [
            d for d in importlib.metadata.distributions()
            if isinstance(d.metadata.get("Name"), str) and _norm_dist_name(d.metadata["Name"]) == target_norm
        ]
        check(
            len(matching_dists) == 1 and matching_dists[0].version == VERSION,
            f"expected unique {DIST}=={VERSION} distribution, found {[(d.metadata.get('Name'), d.version) for d in matching_dists]}",
        )
        dist = matching_dists[0]
        check(importlib.metadata.version(DIST) == VERSION, "metadata version mismatch")
        check(Path(dist.locate_file("")).resolve() == site_packages, "dist outside site-packages")
        console_eps = [
            ep for ep in dist.entry_points
            if ep.group == "console_scripts" and ep.name == EXPECTED_SCRIPT_NAME
        ]
        check(
            len(console_eps) == 1 and console_eps[0].value == EXPECTED_SCRIPT_VALUE,
            f"bad console_scripts entry point: {[(ep.name, ep.value) for ep in console_eps]}",
        )

        check(PKG not in sys.modules, f"{PKG} already imported")
        mod = importlib.import_module(PKG)
        eager = [m for m in FORBIDDEN_EAGER_IMPORTS if m in sys.modules]
        check(not eager, f"importing {PKG} eagerly imported scientific/accelerator modules: {eager}")
        ver = getattr(mod, "__version__", None)
        check(isinstance(ver, str) and ver == VERSION, f"imported __version__ mismatch: {ver!r}")
        init_resolved = (pkg_dir / "__init__.py").resolve()
        mod_file, spec = getattr(mod, "__file__", None), getattr(mod, "__spec__", None)
        check(
            isinstance(mod_file, str) and Path(mod_file).resolve() == init_resolved,
            f"bad __file__: {mod_file}",
        )
        check(
            spec is not None and isinstance(spec.origin, str) and Path(spec.origin).resolve() == init_resolved,
            "bad __spec__.origin",
        )
        print(json.dumps({
            "status": "ok",
            "distribution": DIST,
            "version": VERSION,
            "python": py_ver,
            "wheel": wheel_path.name,
            "sha256": actual_sha,
            "verified_py_files": len(wheel_py_files),
            "verified_package_files": len(wheel_pkg_files),
            "console_script": f"{EXPECTED_SCRIPT_NAME}={EXPECTED_SCRIPT_VALUE}",
            "lazy_import_clean": True,
            "site_packages": str(site_packages),
            "imported": str(init_resolved),
        }))
    except (OSError, zipfile.BadZipFile, ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise SystemExit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
