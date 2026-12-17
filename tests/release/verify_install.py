#!/usr/bin/env python3
"""Verify an isolated venv install of hallucination-lab against its built wheel and pyproject.toml."""

from __future__ import annotations

import argparse
from email.parser import BytesParser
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
import tomllib
import zipfile

EXPECTED_PY_MAJOR_MINOR = (3, 12)
FORBIDDEN_EAGER_IMPORTS = ("jax", "jaxlib", "numpy", "alphafold3")


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise SystemExit(f"ERROR: {msg}")


def _norm_dist_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _norm_pkg_name(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def read_pyproject_metadata(pyproject_path: Path) -> dict[str, object]:
    """Read expected distribution name, version, module name, and console scripts from pyproject.toml."""
    check(pyproject_path.is_file(), f"pyproject.toml not found: {pyproject_path}")
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    project = data.get("project")
    check(isinstance(project, dict), "pyproject.toml missing [project] table")
    dist_name = project.get("name")
    version = project.get("version")
    check(isinstance(dist_name, str) and bool(dist_name.strip()), "pyproject.toml missing project.name")
    check(isinstance(version, str) and bool(version.strip()), "pyproject.toml missing project.version")
    scripts = project.get("scripts")
    check(isinstance(scripts, dict) and bool(scripts), "pyproject.toml missing [project.scripts]")
    for k, v in scripts.items():
        check(isinstance(k, str) and bool(k) and isinstance(v, str) and ":" in v, f"invalid script entry: {k!r}={v!r}")
    uv_backend = data.get("tool", {}).get("uv", {}).get("build-backend", {})
    pkg_name = uv_backend.get("module-name") if isinstance(uv_backend, dict) else None
    if not isinstance(pkg_name, str) or not pkg_name.strip():
        pkg_name = _norm_pkg_name(dist_name)
    return {
        "distribution": dist_name.strip(),
        "package": pkg_name.strip(),
        "version": version.strip(),
        "scripts": dict(scripts),
    }


def read_wheel_metadata(zf: zipfile.ZipFile) -> tuple[str, str, str]:
    """Extract (dist_info_dir, name, version) from a wheel archive's unique *.dist-info/METADATA."""
    meta_entries = [
        name for name in zf.namelist()
        if re.fullmatch(r"[^/]+\.dist-info/METADATA", name)
    ]
    check(len(meta_entries) == 1, f"expected unique *.dist-info/METADATA in wheel, found {meta_entries}")
    meta_rel = meta_entries[0]
    dist_info = meta_rel.split("/", 1)[0]
    parsed = BytesParser().parsebytes(zf.read(meta_rel))
    name = parsed.get("Name")
    version = parsed.get("Version")
    check(isinstance(name, str) and bool(name.strip()), "wheel METADATA missing Name")
    check(isinstance(version, str) and bool(version.strip()), "wheel METADATA missing Version")
    return dist_info, name.strip(), version.strip()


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


def main(argv: list[str] | None = None) -> None:
    default_pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    parser = argparse.ArgumentParser(description="Verify hallucination-lab wheel install.")
    parser.add_argument("--wheel", required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument(
        "--pyproject",
        default=str(default_pyproject),
        help="Path to pyproject.toml to cross-check distribution name and version.",
    )
    parser.add_argument(
        "--expected-python",
        default=None,
        help="Optional exact Python patch version to enforce (default: any Python 3.12.x).",
    )
    args = parser.parse_args(argv)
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

        expected = read_pyproject_metadata(Path(args.pyproject))
        expected_dist = str(expected["distribution"])
        expected_pkg = str(expected["package"])
        pyproject_version = str(expected["version"])
        expected_scripts: dict[str, str] = dict(expected["scripts"])  # type: ignore[arg-type]

        # Verify wheel archive integrity and metadata before importing the package.
        expected_sha = args.sha256.strip().lower()
        check(bool(re.fullmatch(r"[0-9a-f]{64}", expected_sha)), "invalid --sha256")
        wheel_path = Path(args.wheel)
        check(wheel_path.is_file(), f"wheel file not found: {wheel_path}")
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

            dist_info, wheel_dist, wheel_version = read_wheel_metadata(zf)
            check(
                _norm_dist_name(wheel_dist) == _norm_dist_name(expected_dist),
                f"wheel Name {wheel_dist!r} does not match pyproject.toml {expected_dist!r}",
            )
            check(
                wheel_version == pyproject_version,
                f"wheel Version {wheel_version!r} does not match pyproject.toml {pyproject_version!r}",
            )
            expected_dist_info = f"{_norm_pkg_name(wheel_dist)}-{wheel_version}.dist-info"
            check(
                dist_info == expected_dist_info,
                f"unexpected dist-info directory: {dist_info!r} (expected {expected_dist_info!r})",
            )
            expected_wheel_name = f"{_norm_pkg_name(wheel_dist)}-{wheel_version}-py3-none-any.whl"
            check(
                wheel_path.name == expected_wheel_name,
                f"unexpected wheel filename: {wheel_path.name!r} (expected {expected_wheel_name!r})",
            )

            required_dist_info = (
                f"{dist_info}/METADATA",
                f"{dist_info}/WHEEL",
                f"{dist_info}/entry_points.txt",
                f"{dist_info}/licenses/LICENSE",
                f"{dist_info}/licenses/NOTICE",
            )
            file_names = [i.filename for i in infos if not i.is_dir()]
            for rel in (*required_dist_info, f"{dist_info}/RECORD"):
                check(rel in file_names, f"missing required wheel entry: {rel}")

            wheel_pkg_files = sorted(n for n in file_names if n.startswith(f"{expected_pkg}/"))
            check(f"{expected_pkg}/__init__.py" in wheel_pkg_files, f"wheel missing {expected_pkg}/__init__.py")
            wheel_py_files = [n for n in wheel_pkg_files if n.endswith(".py")]
            check(bool(wheel_py_files), "wheel contains no Python modules")
            unexpected_top = sorted(
                n for n in file_names if not n.startswith(f"{expected_pkg}/") and not n.startswith(f"{dist_info}/")
            )
            check(not unexpected_top, f"unexpected wheel entries: {unexpected_top}")
            wheel_bytes = {rel: zf.read(rel) for rel in (*wheel_pkg_files, *required_dist_info)}

        # Compare installed package files and core dist-info metadata byte-for-byte against the wheel.
        pkg_dir, dist_dir = site_packages / expected_pkg, site_packages / dist_info
        check(pkg_dir.is_dir() and not pkg_dir.is_symlink(), "invalid package dir")
        check(dist_dir.is_dir() and not dist_dir.is_symlink(), "invalid dist-info dir")
        installed_pkg_files = _collect_installed_pkg_files(pkg_dir, site_packages)
        check(
            installed_pkg_files == set(wheel_pkg_files),
            f"installed package files mismatch: extra={sorted(installed_pkg_files - set(wheel_pkg_files))}, "
            f"missing={sorted(set(wheel_pkg_files) - installed_pkg_files)}",
        )
        for rel in (*wheel_pkg_files, *required_dist_info):
            inst = site_packages / rel
            check(inst.is_file() and not inst.is_symlink(), f"invalid installed file: {rel}")
            check(inst.read_bytes() == wheel_bytes[rel], f"content mismatch: {rel}")

        # Require a unique installed distribution matching the wheel metadata.
        target_norm = _norm_dist_name(expected_dist)
        matching_dists = [
            d for d in importlib.metadata.distributions()
            if isinstance(d.metadata.get("Name"), str) and _norm_dist_name(d.metadata["Name"]) == target_norm
        ]
        check(
            len(matching_dists) == 1 and matching_dists[0].version == wheel_version,
            f"expected unique {expected_dist}=={wheel_version} distribution, found {[(d.metadata.get('Name'), d.version) for d in matching_dists]}",
        )
        dist = matching_dists[0]
        check(importlib.metadata.version(expected_dist) == wheel_version, "metadata version mismatch")
        check(Path(dist.locate_file("")).resolve() == site_packages, "dist outside site-packages")
        for script_name, script_value in expected_scripts.items():
            console_eps = [
                ep for ep in dist.entry_points
                if ep.group == "console_scripts" and ep.name == script_name
            ]
            check(
                len(console_eps) == 1 and console_eps[0].value == script_value,
                f"bad console_scripts entry point for {script_name}: {[(ep.name, ep.value) for ep in console_eps]}",
            )

        check(expected_pkg not in sys.modules, f"{expected_pkg} already imported")
        mod = importlib.import_module(expected_pkg)
        eager = [m for m in FORBIDDEN_EAGER_IMPORTS if m in sys.modules]
        check(not eager, f"importing {expected_pkg} eagerly imported scientific/accelerator modules: {eager}")
        ver = getattr(mod, "__version__", None)
        check(isinstance(ver, str) and ver == wheel_version, f"imported __version__ mismatch: {ver!r} != {wheel_version!r}")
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
            "distribution": expected_dist,
            "version": wheel_version,
            "pyproject_version": pyproject_version,
            "python": py_ver,
            "wheel": wheel_path.name,
            "sha256": actual_sha,
            "verified_py_files": len(wheel_py_files),
            "verified_package_files": len(wheel_pkg_files),
            "console_scripts": expected_scripts,
            "lazy_import_clean": True,
            "site_packages": str(site_packages),
            "imported": str(init_resolved),
        }))
    except (OSError, zipfile.BadZipFile, tomllib.TOMLDecodeError, ImportError, importlib.metadata.PackageNotFoundError) as exc:
        raise SystemExit(f"ERROR: {exc}")


if __name__ == "__main__":
    main()
