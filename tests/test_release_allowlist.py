"""Release archives must match the public file allowlist and source bytes."""
import base64
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import stat
import tarfile
import zipfile

import pytest


@pytest.fixture
def auditor():
    path = Path(__file__).resolve().parents[1] / "scripts/audit_release.py"
    spec = importlib.util.spec_from_file_location("release_audit", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_unlisted_file_is_rejected_and_missing_file_is_reported(tmp_path, auditor):
    (tmp_path / "release-files.json").write_text(json.dumps({
        "files": ["release-files.json", "expected.txt"]}))
    (tmp_path / "expected.txt").write_text("public")
    assert auditor.audit(tmp_path) == []
    (tmp_path / "unlisted.txt").write_text("unlisted")
    issues = auditor.audit(tmp_path)
    assert "Undeclared public file: unlisted.txt" in issues
    (tmp_path / "expected.txt").unlink()
    assert "Missing public file: expected.txt" in auditor.audit(tmp_path)


def test_source_archive_rejects_extra_and_modified_source(tmp_path, auditor):
    root = tmp_path / "source"
    root.mkdir()
    (root / "release-files.json").write_text(json.dumps({"files": ["public.txt"]}))
    (root / "public.txt").write_text("public")

    def bundle(name, files):
        archive = tmp_path / name
        with tarfile.open(archive, "w:gz") as tar:
            for relative, content in files.items():
                data = content.encode()
                member = tarfile.TarInfo("package/" + relative)
                member.size = len(data)
                tar.addfile(member, io.BytesIO(data))
        return archive

    valid = bundle("good.tar.gz", {"public.txt": "public", "PKG-INFO": "Name: package"})
    assert auditor.audit_sdist(valid, root) == []
    invalid = bundle("bad.tar.gz", {"public.txt": "changed",
                                    "src/hallucination_lab.egg-info/private.txt": "private"})
    issues = auditor.audit_sdist(invalid, root)
    assert "Archive source differs: public.txt" in issues
    assert "Undeclared archive member: src/hallucination_lab.egg-info/private.txt" in issues


INFO = "hallucination_lab-1.2.3.dist-info/"
PACKAGE_FILE = "hallucination_lab/__init__.py"


@pytest.fixture
def wheel_bundle(tmp_path):
    root = tmp_path / "source"
    files = {"src/" + PACKAGE_FILE: b"public = True\n", "LICENSE": b"license", "NOTICE": b"notice"}
    for name, data in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    (root / "release-files.json").write_text(json.dumps({"files": list(files)}))
    original = {
        PACKAGE_FILE: files["src/" + PACKAGE_FILE],
        INFO + "licenses/LICENSE": files["LICENSE"], INFO + "licenses/NOTICE": files["NOTICE"],
        INFO + "METADATA": b"Metadata-Version: 2.4\nName: hallucination-lab\nVersion: 1.2.3\n",
        INFO + "WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        INFO + "entry_points.txt": b"[console_scripts]\nhallulab = hallucination_lab.cli:main\n",
        INFO + "top_level.txt": b"hallucination_lab\n",
    }

    def build(edit_files=None, edit_record=None):
        entries = [(zipfile.ZipInfo(name), data) for name, data in original.items()]
        if edit_files:
            edit_files(entries)
        record = []
        for member, data in entries:
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
            record.append([member.filename, "sha256=" + digest, str(len(data))])
        record.append([INFO + "RECORD", "", ""])
        if edit_record:
            edit_record(record)
        csv_file = io.StringIO(newline="")
        csv.writer(csv_file).writerows(record)
        path = tmp_path / "hallucination_lab-1.2.3-py3-none-any.whl"
        with zipfile.ZipFile(path, "w") as archive:
            for member, data in entries:
                archive.writestr(member, data)
            archive.writestr(INFO + "RECORD", csv_file.getvalue())
        return path

    return root, build


def test_wheel_matches_sources_and_record(wheel_bundle, auditor):
    root, build = wheel_bundle
    assert auditor.audit_wheel(build(), root) == []


def test_wheel_rejects_unexpected_paths_even_with_matching_record(wheel_bundle, auditor):
    root, build = wheel_bundle
    def edit(entries):
        for name in ("other/file.txt", "../outside.py", INFO + "extra.txt", "hallucination_lab/extra.py"):
            entries.append((zipfile.ZipInfo(name), b"unlisted"))
    issues = auditor.audit_wheel(build(edit_files=edit), root)
    assert "Unsafe wheel path: ../outside.py" in issues
    for name in ("other/file.txt", INFO + "extra.txt", "hallucination_lab/extra.py"):
        assert f"Undeclared wheel member: {name}" in issues


def test_wheel_rejects_changed_missing_and_nonregular_sources(wheel_bundle, auditor):
    root, build = wheel_bundle
    def edit(entries):
        entries.pop(0)
        for i, (member, data) in enumerate(entries):
            if member.filename == INFO + "licenses/LICENSE":
                entries[i] = (member, b"replacement license")
            if member.filename == INFO + "licenses/NOTICE":
                member.external_attr = (stat.S_IFLNK | 0o777) << 16
            if member.filename == INFO + "METADATA":
                entries[i] = (member, data.replace(b"1.2.3", b"2.0.0"))
    issues = auditor.audit_wheel(build(edit_files=edit), root)
    assert "Wheel source differs: " + INFO + "licenses/LICENSE" in issues
    assert "Non-regular wheel member: " + INFO + "licenses/NOTICE" in issues
    assert "Missing wheel member: " + PACKAGE_FILE in issues
    assert "Wheel METADATA name/version differs from filename" in issues


def test_rehashed_package_substitution_and_duplicate_are_rejected(wheel_bundle, auditor):
    root, build = wheel_bundle
    def edit(entries):
        entries[0] = (entries[0][0], b"public = False\n")
        entries.append((zipfile.ZipInfo(PACKAGE_FILE), b"public = True\n"))
    with pytest.warns(UserWarning, match="Duplicate name"):
        path = build(edit_files=edit)
    issues = auditor.audit_wheel(path, root)
    assert "Wheel source differs: " + PACKAGE_FILE in issues
    assert "Duplicate wheel member: " + PACKAGE_FILE in issues


def test_wheel_record_must_list_every_member_once_with_its_hash_and_size(wheel_bundle, auditor):
    root, build = wheel_bundle
    def edit(rows):
        rows[0][1] = "sha256=invalid"
        rows[1][2] = "9999"
        rows.pop(2)
        rows.append(rows[0])
        rows.append(["invented", "", ""])
        rows.append(["incomplete"])
    issues = auditor.audit_wheel(build(edit_record=edit), root)
    assert "Malformed wheel RECORD row" in issues
    assert "Duplicate wheel RECORD row: " + PACKAGE_FILE in issues
    assert "Wheel RECORD differs: " + PACKAGE_FILE in issues
    assert "Wheel RECORD differs: " + INFO + "licenses/LICENSE" in issues
    assert "Wheel RECORD differs: invented" in issues
    assert "Missing wheel RECORD row: " + INFO + "licenses/NOTICE" in issues
