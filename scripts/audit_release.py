"""Check public release archives against the explicit source file list."""
import argparse
import base64
import csv
from email.parser import BytesParser
import hashlib
import io
from pathlib import Path, PurePosixPath
import json
import re
import stat
import sys
import tarfile
import zipfile


def audit(root):
    declared = set(json.loads((root / "release-files.json").read_text())["files"])
    excluded = {".git", "build", "dist", ".venv", ".pytest_cache", ".ruff_cache", "__pycache__", "runs"}
    observed = set()
    issues = []
    patterns = [r"/Users/[^/]+/", r"/home/[^/]+/", r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
                r"gh[pousr]_[A-Za-z0-9]{30,}", r"sk-[A-Za-z0-9]{32,}"]
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if any(x in excluded or x.endswith(".egg-info") for x in relative.parts):
            continue
        if path.is_symlink():
            issues.append(f"Symlink: {relative}")
            continue
        if not path.is_file() or str(relative) == "PKG-INFO":
            continue
        observed.add(relative.as_posix())
        if path.suffix in {".npz", ".npy", ".pkl", ".bin", ".cif", ".pdb", ".pem", ".key"}:
            issues.append(f"Unexpected asset: {relative}")
        try:
            text = path.read_text()
        except UnicodeError:
            issues.append(f"Non-text source file: {relative}")
            continue
        if relative.as_posix() != "scripts/audit_release.py":
            if any(re.search(pattern, text) for pattern in patterns):
                issues.append(f"Private-path/credential pattern: {relative}")
    issues.extend(f"Undeclared public file: {x}" for x in sorted(observed - declared))
    issues.extend(f"Missing public file: {x}" for x in sorted(declared - observed))
    return issues


def audit_sdist(path, root):
    """Check archive members and source bytes without extracting the archive."""
    declared = set(json.loads((root / "release-files.json").read_text())["files"])
    generated = {"PKG-INFO", "setup.cfg"} | {
        "src/hallucination_lab.egg-info/" + name for name in
        ("PKG-INFO", "SOURCES.txt", "dependency_links.txt", "entry_points.txt",
         "requires.txt", "top_level.txt")}
    issues, observed = [], set()
    with tarfile.open(path) as archive:
        roots = set()
        for member in archive.getmembers():
            parts = PurePosixPath(member.name).parts
            if not parts or member.name.startswith("/") or ".." in parts:
                issues.append(f"Unsafe archive path: {member.name}")
                continue
            roots.add(parts[0])
            if member.isdir():
                continue
            if not member.isfile() or len(parts) < 2:
                issues.append(f"Non-regular archive member: {member.name}")
                continue
            relative = "/".join(parts[1:])
            if relative in observed:
                issues.append(f"Duplicate archive member: {relative}")
            observed.add(relative)
            if relative not in declared | generated:
                issues.append(f"Undeclared archive member: {relative}")
            elif relative in declared:
                if archive.extractfile(member).read() != (root / relative).read_bytes():
                    issues.append(f"Archive source differs: {relative}")
        if len(roots) != 1:
            issues.append("Archive must have one top-level directory")
    issues.extend(f"Missing archive source: {name}" for name in sorted(declared - observed))
    return issues


def _audit_wheel_record(content, expected):
    """Verify that every member is listed once with its actual digest and size."""
    issues, seen = [], set()
    try:
        reader = csv.reader(io.StringIO(content.decode("utf-8"), newline=""), strict=True)
        for row in reader:
            if len(row) != 3:
                issues.append("Malformed wheel RECORD row")
                continue
            name, digest, size = row
            if name in seen:
                issues.append(f"Duplicate wheel RECORD row: {name}")
            seen.add(name)
            if name not in expected or expected[name] != (digest, size):
                issues.append(f"Wheel RECORD differs: {name}")
    except (UnicodeError, csv.Error) as error:
        issues.append(f"Invalid wheel RECORD: {error}")
    issues.extend(f"Missing wheel RECORD row: {name}" for name in sorted(expected.keys() - seen))
    return issues


def audit_wheel(path, root):
    """Verify installed package source and license bytes, metadata members and RECORD."""
    parts = path.stem.split("-")
    if path.suffix != ".whl" or len(parts) not in (5, 6) or parts[0] != "hallucination_lab":
        return [f"Unexpected wheel filename: {path.name}"]
    dist_info = f"{parts[0]}-{parts[1]}.dist-info"
    declared = json.loads((root / "release-files.json").read_text())["files"]
    sources = {name.removeprefix("src/"): root / name for name in declared
               if name.startswith("src/hallucination_lab/")}
    sources.update({f"{dist_info}/licenses/{name}": root / name for name in ("LICENSE", "NOTICE")})
    generated = {f"{dist_info}/{name}" for name in
                 ("METADATA", "WHEEL", "RECORD", "entry_points.txt", "top_level.txt")}
    allowed = sources.keys() | generated
    record_name = f"{dist_info}/RECORD"
    issues, observed, record_entries = [], set(), {}
    record = None
    try:
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                name = member.orig_filename
                if (name != member.filename or "\\" in name or re.match(r"^[A-Za-z]:", name)
                        or any(part in {"", ".", ".."} for part in name.split("/"))):
                    issues.append(f"Unsafe wheel path: {name}")
                    continue
                if name in observed:
                    issues.append(f"Duplicate wheel member: {name}")
                    continue
                observed.add(name)
                kind = stat.S_IFMT(member.external_attr >> 16)
                if kind not in (0, stat.S_IFREG) or member.external_attr & 0x10:
                    issues.append(f"Non-regular wheel member: {name}")
                    continue
                if name not in allowed:
                    issues.append(f"Undeclared wheel member: {name}")
                    continue
                data = archive.read(member)
                if name in sources and data != sources[name].read_bytes():
                    issues.append(f"Wheel source differs: {name}")
                if name == f"{dist_info}/METADATA":
                    metadata = BytesParser().parsebytes(data, headersonly=True)
                    if (metadata.get_all("Name") != ["hallucination-lab"]
                            or metadata.get_all("Version") != [parts[1]]):
                        issues.append("Wheel METADATA name/version differs from filename")
                if name == record_name:
                    record, record_entries[name] = data, ("", "")
                else:
                    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest())
                    record_entries[name] = ("sha256=" + digest.rstrip(b"=").decode(), str(len(data)))
    except (OSError, RuntimeError, zipfile.BadZipFile) as error:
        issues.append(f"Unreadable wheel: {error}")
    issues.extend(f"Missing wheel member: {name}" for name in sorted(allowed - observed))
    if record is not None:
        issues.extend(_audit_wheel_record(record, record_entries))
    return issues


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist", type=Path, nargs="*", default=[],
                        help="Also check source archives against the declared source and build metadata")
    parser.add_argument("--wheel", type=Path, nargs="+", default=[],
                        help="Also check wheels against the declared package source and wheel metadata")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    problems = audit(root)
    for path in args.sdist:
        problems.extend(audit_sdist(path, root))
    for path in args.wheel:
        problems.extend(audit_wheel(path, root))
    print(json.dumps({"passed": not problems, "issues": problems,
                      "scope": "File allowlist and limited pattern checks; not a complete security audit"}, indent=2))
    sys.exit(bool(problems))
