"""Store the history of one run and read only its confirmed revisions.

Responsibilities are separated cleanly across internal layers:
- ``_storage_io``: atomic file writes, directory fsync, strict JSON, destination checks.
- ``_storage_codecs``: pickle-free NPZ/bfloat16, optimizer/schedule codecs, record dicts.
- ``_storage_verify``: read-only manifest, snapshot, history, and blob verification.

This module owns the durable owner store (``JobStore``), crash/interruption protection
(``publish_revision``, ``sync_committed_state_from_disk``,
``reconcile_staged_artifacts_to_committed``), read-only run/snapshot loaders, and
linearized control-request submission.
"""

from __future__ import annotations

import contextlib
import dataclasses
from enum import Enum
import fcntl
import hashlib
import json
import os
from pathlib import Path
import socket
from types import MappingProxyType
from typing import Any, Callable, Iterator, Literal, Mapping, Sequence
import uuid

from hallucination_lab import _storage_codecs as _codecs
from hallucination_lab import _storage_io as _io
from hallucination_lab._storage_codecs import (
    _decode_optimizer_state_host,
    _encode_optimizer_state_host,
    _prepare_arrays_for_npz,
    candidate_eval_from_dict,
    candidate_eval_to_dict,
    candidate_from_dict as candidate_from_dict,
    candidate_to_dict as candidate_to_dict,
    control_request_from_dict as control_request_from_dict,
    decode_schedule_extra_arrays,
    encode_schedule_extra_arrays,
    eval_protocol_from_dict as eval_protocol_from_dict,
    eval_protocol_to_dict as eval_protocol_to_dict,
    hard_decision_from_dict as hard_decision_from_dict,
    hard_decision_to_dict,
    load_arrays_npz_strict,
    result_from_dict as result_from_dict,
    result_to_dict as result_to_dict,
)
from hallucination_lab._storage_io import (
    contract_error as _contract_error,
    create_exclusive_directory,
    dest_error as _dest_error,
    integrity_error as _integrity_error,
    is_nonbool_int,
    is_valid_sha256_hex as _is_valid_sha256_hex,
    new_id,
    read_error as _read_error,
    read_json_strict,
    require_readable_dir,
    resolve_contained_path,
    sha256_file,
    thaw_json_value as _thaw_json_value,
    utc_now_iso,
    validate_new_destination_readonly,
    write_all_fd,
)
from hallucination_lab._storage_verify import (
    CommittedRevisionState,
    _RESOLVED_CONTROL_STATUSES,
    _merge_committed_and_live_control_requests,
    _read_control_requests_file_strict,
    _validate_control_request_entry,
    load_and_verify_opt_steps_prefix,
    load_verified_problem_blobs as load_verified_problem_blobs,
    load_verified_static_config_docs,
    manifest_requires_static_config_index,
    read_verified_committed_manifest,
    read_verified_problem_blob_bytes,
    verify_all_confirmed_snapshots as verify_all_confirmed_snapshots,
    verify_confirmed_snapshot_detailed,
    verify_confirmed_snapshot_files,
    verify_manifest_artifacts,
)
from hallucination_lab.contracts import (
    CandidateEval,
    ControlRequestRecord,
    Diagnostic,
    ErrorCode,
    EvalProtocol,
    HallucinationLabError,
    HardDecision,
    PROBLEM_BLOB_DIR_RELPATH,
    REQUIRED_STATIC_CONFIG_RELPATHS,
    RequestStatus,
    RunStatus,
    SCHEMA_VERSION,
    TERMINAL_RUN_STATUSES,
    canonical_typed_json_equal,
    compute_distogram_key_digest,
    diagnostic_to_dict,
    distogram_meta_relpath,
    expected_distogram_relpaths,
    loads_json_strict,
    parse_problem_blob_relpath,
    problem_blob_relpath,
    resolve_distogram_ref_paths,
    sha256_canonical_json,
    validate_committed_manifest_semantics,
    validate_confirmed_snapshot_index,
    validate_distogram_ref_binding,
    validate_done_checkpoint_snapshot_binding,
    validate_opt_step_record,
    validate_path_value,
    validate_persisted_rng_state_strict,
    validate_persisted_schedule_state_strict,
)

# Shared directory-fsync hook (single implementation lives in _storage_io.fsync_dir).
# Routed dynamically by storage atomic writers so fault-injection tests can patch storage._fsync_dir.
_fsync_dir = _io.fsync_dir


def atomic_write_bytes(
    target: Path,
    data: bytes,
    *,
    tmp_dir: Path | None = None,
    field: str = "destination",
    allow_overwrite: bool = True,
    on_replaced: Callable[[str], None] | None = None,
) -> str:
    """Write ``data`` atomically via write -> fsync -> os.replace/os.link -> dir fsync."""
    return _io.atomic_write_bytes(
        target,
        data,
        tmp_dir=tmp_dir,
        field=field,
        allow_overwrite=allow_overwrite,
        on_replaced=on_replaced,
        fsync_dir_fn=_fsync_dir,
    )


def atomic_write_json(
    target: Path,
    payload: Any,
    *,
    tmp_dir: Path | None = None,
    field: str = "destination",
    allow_overwrite: bool = True,
    on_replaced: Callable[[str], None] | None = None,
) -> str:
    """Serialize canonical JSON (``allow_nan=False``) and write atomically. Returns file SHA-256."""
    return _io.atomic_write_json(
        target,
        payload,
        tmp_dir=tmp_dir,
        field=field,
        allow_overwrite=allow_overwrite,
        on_replaced=on_replaced,
        fsync_dir_fn=_fsync_dir,
    )


def save_arrays_npz_atomic(
    target: Path,
    arrays: Mapping[str, Any],
    *,
    tmp_dir: Path | None = None,
    field: str = "artifact",
) -> tuple[str, dict[str, dict[str, Any]]]:
    """Save numeric arrays to ``.npz`` atomically using lazy NumPy (without pickle)."""
    return _codecs.save_arrays_npz_atomic(
        target,
        arrays,
        tmp_dir=tmp_dir,
        field=field,
        fsync_dir_fn=_fsync_dir,
    )


def precheck_new_destination_readonly(
    output_dir: Path,
    *,
    field: str = "output_dir",
    forbidden_source_dirs: Sequence[str | os.PathLike[str]] = (),
) -> None:
    """Strictly read-only check that ``output_dir`` is isolated from sources, does not exist, and is writable."""
    validate_new_destination_readonly(
        output_dir,
        field=field,
        forbidden_source_dirs=forbidden_source_dirs,
        phase="storage.destination",
    )


# ---------------------------------------------------------------------------
# Owner Lock & Read-Only Liveness Probe
# ---------------------------------------------------------------------------

def probe_owner_liveness(
    run_dir: Path,
    run_status: RunStatus,
) -> tuple[Literal["alive", "ended", "lost", "unconfirmed"], bool | None]:
    """Strictly read-only liveness check via non-blocking ``LOCK_SH`` on ``.owner.lock``."""
    if run_status in TERMINAL_RUN_STATUSES:
        return "ended", False
    lock_path = run_dir / ".owner.lock"
    if not lock_path.exists():
        return "lost", False
    try:
        fd = os.open(str(lock_path), os.O_RDONLY)
    except OSError:
        return "unconfirmed", None
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return "alive", True
        else:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            try:
                raw = lock_path.read_text(encoding="utf-8")
                meta = (
                    loads_json_strict(raw, field=".owner.lock", phase="storage.integrity")
                    if raw.strip()
                    else {}
                )
                if not isinstance(meta, Mapping):
                    return "unconfirmed", None
                owner_host = meta.get("hostname")
                if owner_host is None:
                    return "lost", False
                if not isinstance(owner_host, str) or isinstance(owner_host, Enum):
                    return "unconfirmed", None
                if owner_host == socket.gethostname():
                    return "lost", False
                return "unconfirmed", None
            except (HallucinationLabError, UnicodeDecodeError, OSError):
                return "unconfirmed", None
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# Owner JobStore (Atomic Writes, Snapshot Staging & Interruption Protection)
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class StagedArtifactsReconciliation:
    """Summary of aligning in-memory ``JobStore`` staged indices to the last verified committed revision."""

    committed_revision: int | None
    committed_run_status: RunStatus | None
    latest_commit_seq: int | None
    num_commits: int
    num_opt_steps: int
    discarded_commit_seqs: tuple[int, ...]
    discarded_opt_steps: tuple[int, ...]
    discarded_snapshot_ids: tuple[str, ...]
    discarded_distogram_relpaths: tuple[str, ...]


class JobStore:
    """Owner-side durable storage manager for a single run directory."""

    def __init__(
        self,
        run_dir: Path,
        run_id: str,
        *,
        owner_lock_fd: int,
    ) -> None:
        self.run_dir = run_dir.resolve()
        self.run_id = run_id
        self._owner_lock_fd: int | None = owner_lock_fd
        self._revision: int = 0
        self._last_manifest_sha256: str | None = None
        self._committed_manifest_relpath: str | None = None
        self._committed_run_status: RunStatus | None = None
        self._terminal_committed: bool = False
        self._commit_files: dict[int, dict[str, Any]] = {}
        self._opt_step_files: dict[int, dict[str, Any]] = {}
        self._distogram_files: dict[str, str] = {}
        self._distogram_content_digests: dict[str, str] = {}
        self._distogram_key_digests: dict[str, str] = {}
        self._static_files: dict[str, str] = {}
        self._snapshots: list[dict[str, Any]] = []
        self._events: list[dict[str, Any]] = []
        self._committed_control_requests: list[dict[str, Any]] = []

    @classmethod
    def create_exclusive(
        cls,
        output_dir: Path,
        run_id: str,
        *,
        forbidden_source_dirs: Sequence[str | os.PathLike[str]] = (),
    ) -> JobStore:
        """Atomically claim a brand-new job directory via ``os.mkdir`` + exclusive ``flock``."""
        target = create_exclusive_directory(
            output_dir,
            field="output_dir",
            forbidden_source_dirs=forbidden_source_dirs,
            phase="storage.destination",
        )
        lock_fd: int | None = None
        try:
            for sub in (
                "config",
                "revisions",
                "commits",
                "opt_steps",
                "artifacts/distograms",
                "artifacts/problem_blobs",
                "snapshots",
                "control",
                ".tmp",
            ):
                (target / sub).mkdir(parents=True, exist_ok=True)

            lock_path = target / ".owner.lock"
            lock_fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o644)
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            owner_meta = json.dumps(
                {
                    "version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "pid": os.getpid(),
                    "hostname": socket.gethostname(),
                    "started_at_utc": utc_now_iso(),
                    "owner_token": uuid.uuid4().hex,
                },
                sort_keys=True,
                indent=2,
            ).encode("utf-8")
            write_all_fd(lock_fd, owner_meta, field=".owner.lock")
            os.fsync(lock_fd)

            atomic_write_json(
                target / "control" / "requests.json",
                {"version": SCHEMA_VERSION, "run_id": run_id, "requests": []},
                tmp_dir=target / ".tmp",
                field="control.requests",
            )
            _fsync_dir(target)
        except Exception as exc:
            if lock_fd is not None:
                with contextlib.suppress(OSError):
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                with contextlib.suppress(OSError):
                    os.close(lock_fd)
            if isinstance(exc, HallucinationLabError):
                raise
            raise _dest_error(
                "output_dir",
                f"Failed to initialize job directory ({type(exc).__name__}).",
            ) from exc

        return cls(target, run_id, owner_lock_fd=lock_fd)

    def _ensure_owner(self) -> None:
        if self._owner_lock_fd is None:
            raise _contract_error("owner", "JobStore no longer holds the owner lock.")

    @property
    def tmp_dir(self) -> Path:
        return self.run_dir / ".tmp"

    @property
    def revision(self) -> int:
        return self._revision

    @property
    def last_manifest_sha256(self) -> str | None:
        return self._last_manifest_sha256

    @property
    def terminal_committed(self) -> bool:
        return self._terminal_committed

    @property
    def committed_state(self) -> CommittedRevisionState | None:
        if self._revision <= 0 or self._last_manifest_sha256 is None or self._committed_run_status is None:
            return None
        rel = self._committed_manifest_relpath or f"revisions/manifest_r{self._revision:06d}.json"
        return CommittedRevisionState(
            run_id=self.run_id,
            revision=self._revision,
            manifest_relpath=rel,
            manifest_sha256=self._last_manifest_sha256,
            run_status=self._committed_run_status,
            is_terminal=self._committed_run_status in TERMINAL_RUN_STATUSES,
        )

    @property
    def snapshots(self) -> tuple[dict[str, Any], ...]:
        return tuple(self._snapshots)

    def close(self) -> None:
        if self._owner_lock_fd is not None:
            fd = self._owner_lock_fd
            self._owner_lock_fd = None
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(fd)

    @contextlib.contextmanager
    def control_lock(self) -> Iterator[None]:
        self._ensure_owner()
        lock_path = self.run_dir / "control" / ".control.lock"
        try:
            fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
        except OSError as exc:
            raise _dest_error("control", f"Cannot open control lock ({type(exc).__name__}).") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            with contextlib.suppress(OSError):
                fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    # --- Staged immutable artifact writers (unconfirmed until publish_revision) ---

    def write_static_json(self, relpath: str, payload: Any) -> str:
        self._ensure_owner()
        sha = atomic_write_json(self.run_dir / relpath, payload, tmp_dir=self.tmp_dir, field=relpath)
        self._static_files[relpath] = sha
        return sha

    def write_problem_blob(self, raw_bytes: bytes) -> tuple[str, str]:
        """Store an immutable content-addressed input blob inside job dir."""
        self._ensure_owner()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        relpath = problem_blob_relpath(sha)
        target = self.run_dir / relpath
        if not target.exists():
            atomic_write_bytes(target, raw_bytes, tmp_dir=self.tmp_dir, field=relpath)
        self._static_files[relpath] = sha
        return relpath, sha

    def copy_verified_problem_blob_from_parent(
        self,
        parent_run_dir: Path,
        relpath: str,
        expected_sha256: str,
    ) -> tuple[str, str]:
        """Copy an already-verified immutable problem blob from a parent run (parent stays read-only)."""
        self._ensure_owner()
        _sha, raw = read_verified_problem_blob_bytes(
            Path(parent_run_dir).resolve(),
            relpath,
            expected_sha256,
            phase="storage.resume",
        )
        return self.write_problem_blob(raw)

    @staticmethod
    def _build_distogram_ref_info(
        *,
        state_id: str,
        relpath: str,
        file_sha: str,
        content_digest: str,
        arr_meta: dict[str, dict[str, Any]],
        distogram: Any,
    ) -> dict[str, Any]:
        return {
            "version": SCHEMA_VERSION,
            "state_id": state_id,
            "relpath": relpath,
            "sha256": file_sha,
            "content_digest": content_digest,
            "arrays": arr_meta,
            "topology_digest": distogram.topology_digest,
            "atom_map_digest": distogram.atom_map_digest,
            "identity_digest": distogram.identity_digest,
            "bin_endpoint_convention": distogram.bin_endpoint_convention,
        }

    def save_distogram_artifact(
        self,
        state_id: str,
        distogram: Any,
        *,
        seq_digest: str,
        eval_protocol_digest: str,
    ) -> dict[str, Any]:
        """Persist a per-state ``DistogramOutput`` content-addressed as ``.npz`` (``allow_pickle=False``)."""
        import io  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        self._ensure_owner()
        arrays_payload = {
            "logits": distogram.logits,
            "probs": distogram.probs,
            "bin_edges": distogram.bin_edges,
            "contact_probs": distogram.contact_probs,
            "pair_valid_mask": distogram.pair_valid_mask,
        }
        encoded_dict, arr_meta, content_digest = _prepare_arrays_for_npz(
            arrays_payload,
            field=f"artifacts.distograms.{state_id}",
        )
        key_dig = compute_distogram_key_digest(
            state_id=state_id,
            seq_digest=seq_digest,
            eval_protocol_digest=eval_protocol_digest,
            topology_digest=distogram.topology_digest,
            atom_map_digest=distogram.atom_map_digest,
            identity_digest=distogram.identity_digest,
            bin_endpoint_convention=distogram.bin_endpoint_convention,
            content_digest=content_digest,
        )
        short_rel, full_rel = expected_distogram_relpaths(state_id, key_dig)
        relpath = short_rel
        if (
            (relpath in self._distogram_key_digests and self._distogram_key_digests[relpath] != key_dig)
            or (
                relpath in self._distogram_content_digests
                and self._distogram_content_digests[relpath] != content_digest
            )
        ):
            relpath = full_rel
        meta_relpath = distogram_meta_relpath(
            relpath,
            field=f"artifacts.distograms.{state_id}",
            phase="storage.write",
        )
        target = self.run_dir / relpath
        meta_target = self.run_dir / meta_relpath

        if (
            target.exists()
            and meta_target.exists()
            and relpath in self._distogram_files
            and meta_relpath in self._distogram_files
            and self._distogram_content_digests.get(relpath) == content_digest
            and (relpath not in self._distogram_key_digests or self._distogram_key_digests[relpath] == key_dig)
        ):
            meta_obj, meta_act_sha = read_json_strict(meta_target, field=meta_relpath)
            expected_existing_ref = self._build_distogram_ref_info(
                state_id=state_id,
                relpath=relpath,
                file_sha=self._distogram_files[relpath],
                content_digest=content_digest,
                arr_meta=arr_meta,
                distogram=distogram,
            )
            if (
                isinstance(meta_obj, Mapping)
                and meta_act_sha == self._distogram_files[meta_relpath]
                and canonical_typed_json_equal(expected_existing_ref, meta_obj)
            ):
                self._distogram_key_digests[relpath] = key_dig
                return dict(meta_obj)

        buf = io.BytesIO()
        np.savez(buf, **encoded_dict)
        file_sha = atomic_write_bytes(target, buf.getvalue(), tmp_dir=self.tmp_dir, field=relpath)
        ref_info = self._build_distogram_ref_info(
            state_id=state_id,
            relpath=relpath,
            file_sha=file_sha,
            content_digest=content_digest,
            arr_meta=arr_meta,
            distogram=distogram,
        )
        meta_sha = atomic_write_json(meta_target, ref_info, tmp_dir=self.tmp_dir, field=meta_relpath)
        self._distogram_files[relpath] = file_sha
        self._distogram_files[meta_relpath] = meta_sha
        self._distogram_content_digests[relpath] = content_digest
        self._distogram_key_digests[relpath] = key_dig
        return ref_info

    def copy_verified_distogram_from_parent(
        self,
        parent_run_dir: Path,
        ref_info: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Copy an already-verified immutable distogram ``.npz`` and ``.meta.json`` from a parent run."""
        self._ensure_owner()
        relpath, expected_sha, meta_rel, _ = resolve_distogram_ref_paths(
            ref_info,
            indexed_hashes=None,
            field="distogram_refs",
            phase="storage.resume",
        )
        parent_resolved = parent_run_dir.resolve()
        _, src = resolve_contained_path(
            parent_resolved,
            relpath,
            field=relpath,
            phase="storage.resume",
            escape_message="Parent distogram path escapes parent job directory.",
        )
        try:
            raw = src.read_bytes()
        except OSError as exc:
            raise _integrity_error(
                relpath,
                f"Cannot read parent distogram {src.name} ({type(exc).__name__}).",
                phase="storage.resume",
            ) from exc
        if hashlib.sha256(raw).hexdigest() != expected_sha:
            raise _integrity_error(relpath, f"Parent distogram SHA-256 mismatch for {src.name}.", phase="storage.resume")

        _, meta_src = resolve_contained_path(
            parent_resolved,
            meta_rel,
            field=meta_rel,
            phase="storage.resume",
            escape_message="Parent distogram sidecar path escapes parent job directory.",
        )
        parent_meta_doc, parent_meta_sha = read_json_strict(meta_src, field=meta_rel, phase="storage.resume")
        if not isinstance(parent_meta_doc, Mapping) or not canonical_typed_json_equal(ref_info, parent_meta_doc):
            raise _integrity_error(
                meta_rel,
                f"Parent distogram sidecar {meta_rel} disagrees with verified commit reference.",
                phase="storage.resume",
            )
        try:
            parent_meta_raw = meta_src.read_bytes()
        except OSError as exc:
            raise _integrity_error(
                meta_rel,
                f"Cannot read parent distogram sidecar {meta_src.name} ({type(exc).__name__}).",
                phase="storage.resume",
            ) from exc
        if hashlib.sha256(parent_meta_raw).hexdigest() != parent_meta_sha:
            raise _integrity_error(
                meta_rel,
                f"Parent distogram sidecar {meta_src.name} changed during read.",
                phase="storage.resume",
            )

        _, dst = resolve_contained_path(
            self.run_dir,
            relpath,
            field=relpath,
            phase="storage.resume",
            escape_message="Distogram destination path escapes job directory.",
        )
        if not dst.exists():
            atomic_write_bytes(dst, raw, tmp_dir=self.tmp_dir, field=relpath)
        else:
            existing_sha = sha256_file(dst, field=relpath, phase="storage.resume")
            if existing_sha != expected_sha:
                raise _integrity_error(
                    relpath,
                    "Existing distogram NPZ disagrees with parent SHA-256.",
                    phase="storage.resume",
                )
        self._distogram_files[relpath] = expected_sha
        if "content_digest" in ref_info and isinstance(ref_info["content_digest"], str):
            self._distogram_content_digests[relpath] = ref_info["content_digest"]

        _, meta_dst = resolve_contained_path(
            self.run_dir,
            meta_rel,
            field=meta_rel,
            phase="storage.resume",
            escape_message="Distogram sidecar destination path escapes job directory.",
        )
        if not meta_dst.exists():
            copied_meta_sha = atomic_write_bytes(meta_dst, parent_meta_raw, tmp_dir=self.tmp_dir, field=meta_rel)
            self._distogram_files[meta_rel] = copied_meta_sha
        else:
            existing_meta_doc, existing_meta_sha = read_json_strict(meta_dst, field=meta_rel, phase="storage.resume")
            if not isinstance(existing_meta_doc, Mapping) or not canonical_typed_json_equal(ref_info, existing_meta_doc):
                raise _integrity_error(
                    meta_rel,
                    "Existing distogram sidecar disagrees with parent reference.",
                    phase="storage.resume",
                )
            self._distogram_files[meta_rel] = existing_meta_sha
        return _thaw_json_value(ref_info, field=meta_rel)

    def write_commit(
        self,
        candidate_eval: CandidateEval,
        *,
        distogram_file_refs: Mapping[str, Mapping[str, Any]],
    ) -> dict[str, Any]:
        self._ensure_owner()
        relpath = f"commits/commit_{candidate_eval.commit_seq:06d}.json"
        if not isinstance(distogram_file_refs, Mapping):
            raise _integrity_error(
                f"{relpath}.distogram_refs",
                "distogram_file_refs must be a mapping.",
                phase="storage.write",
            )
        if distogram_file_refs:
            expected_sids = sorted(candidate_eval.topology_digests.keys())
            actual_sids = sorted(str(k) for k in distogram_file_refs.keys())
            if actual_sids != expected_sids:
                raise _integrity_error(
                    f"{relpath}.distogram_refs",
                    f"Commit {candidate_eval.commit_seq} distogram_file_refs states {actual_sids} != candidate states {expected_sids}.",
                    phase="storage.write",
                )
            for sid, d_ref in sorted(distogram_file_refs.items()):
                ref_field = f"{relpath}.distogram_refs.{sid}"
                npz_rel, _npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
                    d_ref,
                    indexed_hashes=self._distogram_files,
                    field=ref_field,
                    phase="storage.write",
                )
                _, npz_path = resolve_contained_path(
                    self.run_dir,
                    npz_rel,
                    field=npz_rel,
                    phase="storage.write",
                    escape_message=f"Staged distogram NPZ {npz_rel} escapes job directory.",
                )
                if not npz_path.is_file():
                    raise _integrity_error(
                        npz_rel,
                        f"Staged distogram NPZ {npz_rel} is missing on disk.",
                        phase="storage.write",
                    )
                _, meta_path = resolve_contained_path(
                    self.run_dir,
                    meta_rel,
                    field=meta_rel,
                    phase="storage.write",
                    escape_message=f"Staged distogram sidecar {meta_rel} escapes job directory.",
                )
                meta_doc, meta_act_sha = read_json_strict(meta_path, field=meta_rel, phase="storage.write")
                if meta_act_sha != meta_sha or not isinstance(meta_doc, Mapping):
                    raise _integrity_error(
                        meta_rel,
                        f"Staged distogram sidecar {meta_rel} disagrees with indexed SHA-256.",
                        phase="storage.write",
                    )
                validate_distogram_ref_binding(
                    d_ref,
                    state_id=sid,
                    seq_digest=candidate_eval.candidate.seq_digest,
                    eval_protocol_digest=candidate_eval.eval_protocol_digest,
                    expected_topology_digest=candidate_eval.topology_digests[sid],
                    expected_atom_map_digest=candidate_eval.atom_map_digests[sid],
                    expected_identity_digest=candidate_eval.identity_digests[sid],
                    indexed_hashes=self._distogram_files,
                    meta_doc=meta_doc,
                    require_meta_doc=True,
                    field=ref_field,
                    phase="storage.write",
                )
        payload = candidate_eval_to_dict(candidate_eval, distogram_file_refs=distogram_file_refs)
        sha = atomic_write_json(self.run_dir / relpath, payload, tmp_dir=self.tmp_dir, field=relpath)
        entry = {
            "commit_seq": candidate_eval.commit_seq,
            "source_step": candidate_eval.source_step,
            "seq_digest": candidate_eval.candidate.seq_digest,
            "eval_score": float(candidate_eval.eval_score),
            "relpath": relpath,
            "sha256": sha,
            "distogram_refs": {
                s: _thaw_json_value(v, field=f"distogram_refs.{s}")
                for s, v in sorted(distogram_file_refs.items())
            },
        }
        self._commit_files[candidate_eval.commit_seq] = entry
        return entry

    def write_opt_step(self, source_step: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._ensure_owner()
        if not is_nonbool_int(source_step) or source_step < 0:
            raise _integrity_error("opt_steps", f"Invalid source_step ({source_step!r}).", phase="storage.write")
        relpath = f"opt_steps/step_{source_step:06d}.json"
        validated = validate_opt_step_record(
            payload,
            expected_source_step=source_step,
            field=relpath,
            phase="storage.write",
        )
        sha = atomic_write_json(
            self.run_dir / relpath,
            _thaw_json_value(validated, field=relpath),
            tmp_dir=self.tmp_dir,
            field=relpath,
        )
        entry = {
            "source_step": source_step,
            "commit_seq": validated["commit_seq"],
            "relpath": relpath,
            "sha256": sha,
        }
        self._opt_step_files[source_step] = entry
        return entry

    def write_snapshot(
        self,
        *,
        commit_seq: int,
        step_index: int,
        design_vars: Mapping[str, Any],
        optimizer_state_host: Mapping[str, Any],
        schedule_state_host: Mapping[str, Any],
        schedule_extra_arrays: Mapping[str, Any] | None,
        rng_state: Mapping[str, Any],
        hard_decision: HardDecision,
        parent_history_dicts: Sequence[Mapping[str, Any]],
        final_eval_dict: Mapping[str, Any],
        best_eval_dict: Mapping[str, Any],
        compatibility: Mapping[str, Any],
        eval_protocol_digest: str,
        alphabet_digest: str,
        precision_policy_digest: str,
    ) -> dict[str, Any]:
        """Write a complete, self-verifiable immutable Snapshot directory and return its summary entry."""
        self._ensure_owner()
        snap_id = f"snap_{commit_seq:06d}"

        existing = next((s for s in self._snapshots if int(s["commit_seq"]) == int(commit_seq)), None)
        if existing is not None:
            if (
                int(existing["step_index"]) != int(step_index)
                or existing["eval_protocol_digest"] != eval_protocol_digest
                or existing["alphabet_digest"] != alphabet_digest
                or existing["precision_policy_digest"] != precision_policy_digest
            ):
                raise _integrity_error(
                    "snapshot",
                    f"Conflicting snapshot state supplied for already-confirmed commit_seq={commit_seq}.",
                    phase="storage.snapshot",
                )
            existing_manifest_path = self.run_dir / str(existing["manifest_relpath"])
            actual_sha = sha256_file(
                existing_manifest_path,
                field=str(existing["manifest_relpath"]),
                phase="storage.snapshot",
            )
            if actual_sha != str(existing["manifest_sha256"]):
                raise _integrity_error(
                    str(existing["manifest_relpath"]),
                    f"Confirmed snapshot {snap_id} manifest SHA-256 changed on disk.",
                    phase="storage.snapshot",
                )
            existing_hd_path = self.run_dir / str(existing["state_ref"]) / "hard_decision.json"
            hd_doc, _ = read_json_strict(existing_hd_path, field="hard_decision", phase="storage.snapshot")
            hard_decision.verify_digest()
            if hd_doc.get("decision_digest") != hard_decision.decision_digest:
                raise _integrity_error(
                    "snapshot.hard_decision",
                    f"Conflicting HardDecision for already-confirmed commit_seq={commit_seq}.",
                    phase="storage.snapshot",
                )
            self._verify_snapshot_entry_on_disk(existing, phase="storage.snapshot")
            return dict(existing)

        snap_rel_dir = f"snapshots/{snap_id}"
        (self.run_dir / snap_rel_dir).mkdir(parents=True, exist_ok=True)
        file_hashes: dict[str, str] = {}

        # 1. Exact IEEE-754 DesignVars (.npz, allow_pickle=False)
        dv_rel = f"{snap_rel_dir}/design_vars.npz"
        dv_sha, dv_meta = save_arrays_npz_atomic(
            self.run_dir / dv_rel,
            design_vars,
            tmp_dir=self.tmp_dir,
            field=dv_rel,
        )
        file_hashes[dv_rel] = dv_sha
        dv_meta_rel = f"{snap_rel_dir}/design_vars_meta.json"
        file_hashes[dv_meta_rel] = atomic_write_json(
            self.run_dir / dv_meta_rel,
            {"version": SCHEMA_VERSION, "arrays": dv_meta},
            tmp_dir=self.tmp_dir,
            field=dv_meta_rel,
        )

        # 2. Optimizer host state
        encoded_opt_doc, opt_extracted_arrays = _encode_optimizer_state_host(
            optimizer_state_host,
            field="optimizer_state",
        )
        opt_rel = f"{snap_rel_dir}/optimizer_state.json"
        file_hashes[opt_rel] = atomic_write_json(
            self.run_dir / opt_rel,
            encoded_opt_doc,
            tmp_dir=self.tmp_dir,
            field=opt_rel,
        )
        opt_arr_rel: str | None = None
        opt_arr_meta: dict[str, Any] = {}
        if opt_extracted_arrays:
            opt_arr_rel = f"{snap_rel_dir}/optimizer_state_arrays.npz"
            oa_sha, opt_arr_meta = save_arrays_npz_atomic(
                self.run_dir / opt_arr_rel,
                opt_extracted_arrays,
                tmp_dir=self.tmp_dir,
                field=opt_arr_rel,
            )
            file_hashes[opt_arr_rel] = oa_sha

        # 3. Schedule state + optional extra arrays
        compat_total_steps = (
            compatibility.get("total_steps")
            if isinstance(compatibility, Mapping) and is_nonbool_int(compatibility.get("total_steps"))
            else None
        )
        compat_root_seed = (
            compatibility.get("root_seed")
            if isinstance(compatibility, Mapping) and is_nonbool_int(compatibility.get("root_seed"))
            else None
        )
        validated_sched_state = validate_persisted_schedule_state_strict(
            schedule_state_host,
            expected_step_index=step_index,
            expected_total_steps=compat_total_steps,
            expected_schedule_digest=hard_decision.schedule_digest,
            has_schedule_extra_arrays=bool(schedule_extra_arrays),
            field="schedule_state",
            phase="storage.snapshot",
        )
        sched_rel = f"{snap_rel_dir}/schedule_state.json"
        file_hashes[sched_rel] = atomic_write_json(
            self.run_dir / sched_rel,
            validated_sched_state,
            tmp_dir=self.tmp_dir,
            field=sched_rel,
        )
        sched_arr_rel: str | None = None
        sched_arr_meta: dict[str, Any] = {}
        sched_arr_layout: dict[str, Any] = {}
        if schedule_extra_arrays:
            sched_arr_layout, sched_flat_arrays = encode_schedule_extra_arrays(
                schedule_extra_arrays,
                field="schedule_extra_arrays",
            )
            if sched_flat_arrays:
                sched_arr_rel = f"{snap_rel_dir}/schedule_arrays.npz"
                sa_sha, sched_arr_meta = save_arrays_npz_atomic(
                    self.run_dir / sched_arr_rel,
                    sched_flat_arrays,
                    tmp_dir=self.tmp_dir,
                    field=sched_arr_rel,
                )
                file_hashes[sched_arr_rel] = sa_sha

        # 4. RNG state
        validated_rng_state = validate_persisted_rng_state_strict(
            rng_state,
            expected_root_seed=compat_root_seed,
            expected_step_index=step_index,
            expected_rep_key_digest=hard_decision.rng_key_digest,
            field="rng_state",
            phase="storage.snapshot",
        )
        rng_rel = f"{snap_rel_dir}/rng_state.json"
        file_hashes[rng_rel] = atomic_write_json(
            self.run_dir / rng_rel,
            validated_rng_state,
            tmp_dir=self.tmp_dir,
            field=rng_rel,
        )

        # 5. Retained HardDecision H_k
        hd_rel = f"{snap_rel_dir}/hard_decision.json"
        file_hashes[hd_rel] = atomic_write_json(
            self.run_dir / hd_rel,
            hard_decision_to_dict(hard_decision),
            tmp_dir=self.tmp_dir,
            field=hd_rel,
        )

        # 6. Complete self-contained parent history [0..k] + verified final/best
        hist_rel = f"{snap_rel_dir}/parent_history.json"
        file_hashes[hist_rel] = atomic_write_json(
            self.run_dir / hist_rel,
            {
                "version": SCHEMA_VERSION,
                "commit_seq": commit_seq,
                "commits": [_thaw_json_value(c, field=f"{hist_rel}.commits") for c in parent_history_dicts],
                "final_eval": _thaw_json_value(final_eval_dict, field=f"{hist_rel}.final_eval"),
                "best_eval": _thaw_json_value(best_eval_dict, field=f"{hist_rel}.best_eval"),
            },
            tmp_dir=self.tmp_dir,
            field=hist_rel,
        )

        for s_rel, s_sha in sorted(self._static_files.items()):
            file_hashes[s_rel] = s_sha
        for c_seq in range(commit_seq + 1):
            c_entry = self._commit_files.get(c_seq)
            if c_entry is None:
                raise _integrity_error(
                    "snapshot.history",
                    f"Cannot confirm snapshot at commit_seq={commit_seq}: missing commit {c_seq}.",
                )
            file_hashes[c_entry["relpath"]] = c_entry["sha256"]
            for sid, d_info in sorted(c_entry.get("distogram_refs", {}).items()):
                npz_rel, npz_sha, meta_rel, meta_sha = resolve_distogram_ref_paths(
                    d_info,
                    indexed_hashes=self._distogram_files,
                    field=f"snapshot.distogram_refs.{sid}",
                    phase="storage.snapshot",
                )
                file_hashes[npz_rel] = npz_sha
                file_hashes[meta_rel] = meta_sha
        for s_idx in range(step_index):
            o_entry = self._opt_step_files.get(s_idx)
            if o_entry is None:
                raise _integrity_error(
                    "snapshot.history",
                    f"Cannot confirm snapshot at step_index={step_index}: missing opt_step {s_idx}.",
                    phase="storage.snapshot",
                )
            file_hashes[o_entry["relpath"]] = o_entry["sha256"]

        snap_body = {
            "version": SCHEMA_VERSION,
            "snapshot_id": snap_id,
            "run_id": self.run_id,
            "commit_seq": commit_seq,
            "step_index": step_index,
            "created_at_utc": utc_now_iso(),
            "state_ref": snap_rel_dir,
            "eval_protocol_digest": eval_protocol_digest,
            "alphabet_digest": alphabet_digest,
            "precision_policy_digest": precision_policy_digest,
            "compatibility": _thaw_json_value(compatibility, field="snapshot.compatibility"),
            "optimizer_arrays_relpath": opt_arr_rel,
            "optimizer_arrays_meta": opt_arr_meta,
            "schedule_arrays_relpath": sched_arr_rel,
            "schedule_arrays_meta": sched_arr_meta,
            "schedule_arrays_layout": sched_arr_layout,
            "file_hashes": dict(sorted(file_hashes.items())),
        }
        integrity_digest = sha256_canonical_json(snap_body)
        snap_doc = dict(snap_body)
        snap_doc["integrity_digest"] = integrity_digest

        snap_json_rel = f"{snap_rel_dir}/snapshot.json"
        snap_json_sha = atomic_write_json(
            self.run_dir / snap_json_rel,
            snap_doc,
            tmp_dir=self.tmp_dir,
            field=snap_json_rel,
        )
        entry = {
            "snapshot_id": snap_id,
            "run_id": self.run_id,
            "commit_seq": commit_seq,
            "step_index": step_index,
            "state_ref": snap_rel_dir,
            "manifest_relpath": snap_json_rel,
            "manifest_sha256": snap_json_sha,
            "integrity_digest": integrity_digest,
            "eval_protocol_digest": eval_protocol_digest,
            "alphabet_digest": alphabet_digest,
            "precision_policy_digest": precision_policy_digest,
            "created_at_utc": snap_body["created_at_utc"],
        }
        try:
            self._verify_snapshot_entry_on_disk(entry, phase="storage.snapshot")
        except BaseException:
            with contextlib.suppress(OSError):
                (self.run_dir / snap_json_rel).unlink()
            raise
        self._snapshots.append(entry)
        return dict(entry)

    def _verify_snapshot_entry_on_disk(
        self,
        snap_entry: Mapping[str, Any],
        *,
        phase: str = "storage.snapshot",
    ) -> None:
        """Verify all required snapshot files on disk before confirming without reading ``current.json``."""
        rc_rel = "config/resolved_config.json"
        ps_rel = "config/problem_spec.json"
        rc_sha = self._static_files.get(rc_rel)
        ps_sha = self._static_files.get(ps_rel)
        if not _is_valid_sha256_hex(rc_sha) or not _is_valid_sha256_hex(ps_sha):
            raise _integrity_error(
                "artifacts.static_files",
                "Cannot confirm snapshot without staged static config files.",
                phase=phase,
            )
        rc_doc, rc_act = read_json_strict(self.run_dir / rc_rel, field=rc_rel, phase=phase)
        if rc_act != rc_sha or not isinstance(rc_doc, Mapping):
            raise _integrity_error(rc_rel, "Static config resolved_config.json disagrees with staged SHA-256.", phase=phase)
        ps_doc, ps_act = read_json_strict(self.run_dir / ps_rel, field=ps_rel, phase=phase)
        if ps_act != ps_sha or not isinstance(ps_doc, Mapping):
            raise _integrity_error(ps_rel, "Static config problem_spec.json disagrees with staged SHA-256.", phase=phase)

        staged_manifest_ctx: dict[str, Any] = {
            "run_id": self.run_id,
            "config_digest": rc_doc.get("config_digest"),
            "input_digest": ps_doc.get("problem_digest"),
            "eval_protocol_digest": snap_entry.get("eval_protocol_digest"),
            "artifacts": {
                "static_files": dict(sorted(self._static_files.items())),
                "commits": [self._commit_files[k] for k in sorted(self._commit_files.keys())],
                "opt_steps": [self._opt_step_files[k] for k in sorted(self._opt_step_files.keys())],
                "distograms": dict(sorted(self._distogram_files.items())),
                "snapshots": [dict(snap_entry)],
            },
        }
        verify_confirmed_snapshot_files(
            self.run_dir,
            staged_manifest_ctx,
            snap_entry,
            phase=phase,
        )

    # --- Interruption protection & authoritative on-disk revision reconciliation ---

    def _read_verified_disk_committed_manifest(
        self,
        *,
        phase: str = "storage.publish",
    ) -> tuple[CommittedRevisionState, list[dict[str, Any]], dict[str, Any]] | None:
        return read_verified_committed_manifest(
            self.run_dir,
            expected_run_id=self.run_id,
            phase=phase,
            allow_missing=True,
        )

    def _apply_verified_disk_state(
        self,
        state: CommittedRevisionState,
        disk_ctrl: Sequence[Mapping[str, Any]],
        *,
        phase: str,
    ) -> None:
        """Verify monotonic revision / digest agreement and sync in-memory owner head to disk."""
        if state.revision < self._revision:
            raise _integrity_error(
                "current.json",
                "On-disk current.json revision regressed behind committed owner revision.",
                phase=phase,
            )
        if (
            state.revision == self._revision
            and self._last_manifest_sha256 is not None
            and state.manifest_sha256 != self._last_manifest_sha256
        ):
            raise _integrity_error(
                "current.json",
                "On-disk current.json manifest SHA-256 disagrees with committed owner revision.",
                phase=phase,
            )
        if state.revision > self._revision or self._committed_run_status is None:
            self._revision = state.revision
            self._last_manifest_sha256 = state.manifest_sha256
            self._committed_manifest_relpath = state.manifest_relpath
            self._committed_run_status = state.run_status
            self._committed_control_requests = [dict(r) for r in disk_ctrl]
            if state.is_terminal:
                self._terminal_committed = True
        elif state.is_terminal:
            self._terminal_committed = True

    def sync_committed_state_from_disk(self) -> CommittedRevisionState | None:
        """Reconcile owner in-memory commit state against verified on-disk ``current.json``."""
        disk_res = self._read_verified_disk_committed_manifest(phase="storage.publish")
        if disk_res is None:
            if self._revision > 0:
                raise _integrity_error(
                    "current.json",
                    "Committed current.json pointer is missing from disk.",
                    phase="storage.publish",
                )
            return None
        state, disk_ctrl, _manifest = disk_res
        self._apply_verified_disk_state(state, disk_ctrl, phase="storage.publish")
        return state

    def inspect_authoritative_committed_state(
        self,
    ) -> tuple[CommittedRevisionState | None, Diagnostic | None]:
        """Exception-handler safe verification of authoritative on-disk committed state."""
        try:
            return self.sync_committed_state_from_disk(), None
        except HallucinationLabError as exc:
            return None, exc.diagnostic
        except OSError as exc:
            return None, Diagnostic(
                code=ErrorCode.INTEGRITY,
                phase="storage.publish",
                field="current.json",
                impact="Unable to verify committed run state on disk.",
                message=f"Failed to verify committed run state on disk ({type(exc).__name__}).",
            )

    def reconcile_staged_artifacts_to_committed(self) -> StagedArtifactsReconciliation:
        """Align in-memory staged indices to the last verified committed revision on disk.

        Called during abnormal termination so partial staged files written after the last
        confirmed ``current.json`` pointer flip are never indexed into the abnormal terminal
        manifest while preserving all prior immutable revisions and orphan disk files.
        """
        self._ensure_owner()
        disk_res = self._read_verified_disk_committed_manifest(phase="storage.reconcile")
        if disk_res is None:
            if self._revision > 0:
                raise _integrity_error(
                    "current.json",
                    "Committed current.json pointer is missing from disk.",
                    phase="storage.reconcile",
                )
            discarded_commits = tuple(sorted(self._commit_files.keys()))
            discarded_opts = tuple(sorted(self._opt_step_files.keys()))
            discarded_snaps = tuple(str(s.get("snapshot_id", "")) for s in self._snapshots)
            discarded_distos = tuple(sorted(self._distogram_files.keys()))
            self._commit_files = {}
            self._opt_step_files = {}
            self._snapshots = []
            self._distogram_files = {}
            self._distogram_content_digests = {}
            self._distogram_key_digests = {}
            return StagedArtifactsReconciliation(
                committed_revision=None,
                committed_run_status=None,
                latest_commit_seq=None,
                num_commits=0,
                num_opt_steps=0,
                discarded_commit_seqs=discarded_commits,
                discarded_opt_steps=discarded_opts,
                discarded_snapshot_ids=discarded_snaps,
                discarded_distogram_relpaths=discarded_distos,
            )

        state, disk_ctrl, manifest = disk_res
        self._apply_verified_disk_state(state, disk_ctrl, phase="storage.reconcile")

        artifacts = manifest["artifacts"]
        committed_commits: dict[int, dict[str, Any]] = {
            int(c["commit_seq"]): _thaw_json_value(c, field="reconcile.commits")
            for c in artifacts["commits"]
        }
        committed_opts: dict[int, dict[str, Any]] = {
            int(o["source_step"]): _thaw_json_value(o, field="reconcile.opt_steps")
            for o in artifacts["opt_steps"]
        }
        committed_snaps: list[dict[str, Any]] = [
            _thaw_json_value(s, field="reconcile.snapshots")
            for s in artifacts["snapshots"]
        ]
        committed_snap_ids = {str(s["snapshot_id"]) for s in committed_snaps}
        committed_distos: dict[str, str] = {str(k): str(v) for k, v in artifacts["distograms"].items()}
        committed_static: dict[str, str] = {str(k): str(v) for k, v in artifacts["static_files"].items()}
        committed_events: list[dict[str, Any]] = [
            _thaw_json_value(ev, field="reconcile.events")
            for ev in manifest.get("events", [])
            if isinstance(ev, Mapping)
        ]

        discarded_commits = tuple(sorted(k for k in self._commit_files.keys() if k not in committed_commits))
        discarded_opts = tuple(sorted(k for k in self._opt_step_files.keys() if k not in committed_opts))
        discarded_snaps = tuple(
            str(s.get("snapshot_id", ""))
            for s in self._snapshots
            if str(s.get("snapshot_id", "")) not in committed_snap_ids
        )
        discarded_distos = tuple(sorted(k for k in self._distogram_files.keys() if k not in committed_distos))

        self._commit_files = committed_commits
        self._opt_step_files = committed_opts
        self._snapshots = committed_snaps
        self._distogram_files = committed_distos
        self._distogram_content_digests = {
            k: v for k, v in self._distogram_content_digests.items() if k in committed_distos
        }
        self._distogram_key_digests = {
            k: v for k, v in self._distogram_key_digests.items() if k in committed_distos
        }
        self._static_files = committed_static
        self._events = committed_events

        latest_cseq = manifest.get("latest_commit_seq")
        return StagedArtifactsReconciliation(
            committed_revision=state.revision,
            committed_run_status=state.run_status,
            latest_commit_seq=None if latest_cseq is None else int(latest_cseq),
            num_commits=int(manifest["num_commits"]),
            num_opt_steps=int(manifest["num_opt_steps"]),
            discarded_commit_seqs=discarded_commits,
            discarded_opt_steps=discarded_opts,
            discarded_snapshot_ids=discarded_snaps,
            discarded_distogram_relpaths=discarded_distos,
        )

    def _max_existing_manifest_revision(self) -> int:
        rev_dir = self.run_dir / "revisions"
        max_rev = self._revision
        try:
            entries = list(rev_dir.iterdir())
        except OSError:
            return max_rev
        for entry in entries:
            name = entry.name
            if name.startswith("manifest_r") and name.endswith(".json"):
                num_part = name[len("manifest_r"):-len(".json")]
                if num_part.isdigit():
                    val = int(num_part)
                    if val > max_rev:
                        max_rev = val
        return max_rev

    def read_control_requests_unlocked(self) -> list[dict[str, Any]]:
        self.sync_committed_state_from_disk()
        req_path = self.run_dir / "control" / "requests.json"
        live_reqs: list[dict[str, Any]] = []
        if req_path.exists():
            live_reqs = _read_control_requests_file_strict(
                req_path,
                expected_run_id=self.run_id,
                field="control/requests.json",
                phase="storage.control",
            )
        return _merge_committed_and_live_control_requests(
            self._committed_control_requests,
            live_reqs,
            is_terminal=self._terminal_committed,
        )

    def write_control_requests_unlocked(self, requests_list: Sequence[Mapping[str, Any]]) -> str:
        self._ensure_owner()
        validated = [
            _validate_control_request_entry(
                r,
                expected_run_id=self.run_id,
                field=f"control.requests[{i}]",
                phase="storage.control",
            )
            for i, r in enumerate(requests_list)
        ]
        return atomic_write_json(
            self.run_dir / "control" / "requests.json",
            {"version": SCHEMA_VERSION, "run_id": self.run_id, "requests": validated},
            tmp_dir=self.tmp_dir,
            field="control.requests",
        )

    def append_event(self, kind: str, details: Mapping[str, Any] | None = None) -> None:
        self._events.append({
            "timestamp_utc": utc_now_iso(),
            "kind": kind,
            "details": _thaw_json_value(details or {}, field="event.details"),
        })

    def publish_revision(
        self,
        *,
        run_status: RunStatus,
        config_digest: str,
        input_digest: str,
        eval_protocol_digest: str,
        provenance: Mapping[str, Any],
        resumable: bool,
        non_resumable_reasons: Sequence[str],
        parent_ref: Mapping[str, Any] | None = None,
        latest_commit_seq: int | None = None,
        num_commits: int = 0,
        num_opt_steps: int = 0,
        final_result: dict[str, Any] | None = None,
        best_result: dict[str, Any] | None = None,
        results_status_note: str | None = None,
        stopped_early: bool | None = None,
        stop_reason: str | None = None,
        exportable: bool = False,
        elapsed_seconds: float = 0.0,
        diagnostic: Diagnostic | None = None,
        control_requests: Sequence[Mapping[str, Any]] | None = None,
        planned_total_steps: int | None = None,
    ) -> tuple[int, str]:
        """Publish an immutable RunRecord revision and atomically advance ``current.json``."""
        self._ensure_owner()
        self.sync_committed_state_from_disk()
        if self._terminal_committed:
            raise _contract_error(
                "run_status",
                "Cannot publish another revision after terminal status was committed.",
                phase="storage.publish",
            )
        next_rev = max(self._revision, self._max_existing_manifest_revision()) + 1
        manifest_rel = f"revisions/manifest_r{next_rev:06d}.json"
        raw_ctrl = (
            [
                _validate_control_request_entry(
                    r,
                    expected_run_id=self.run_id,
                    field=f"control_requests[{i}]",
                    phase="storage.publish",
                )
                for i, r in enumerate(control_requests)
            ]
            if control_requests is not None
            else self.read_control_requests_unlocked()
        )

        prev_resolved_by_id = {
            str(r["request_id"]): r
            for r in self._committed_control_requests
            if r.get("status") in _RESOLVED_CONTROL_STATUSES
        }
        valid_commit_bounds = (
            is_nonbool_int(num_commits)
            and num_commits >= 0
            and (latest_commit_seq is None or is_nonbool_int(latest_commit_seq))
        )
        confirmed_snap_commit_seq = (
            validate_confirmed_snapshot_index(
                self._snapshots,
                num_commits=num_commits,
                latest_commit_seq=latest_commit_seq,
                phase="storage.publish",
            )
            if valid_commit_bounds
            else {}
        )
        ctrl_by_id: dict[str, dict[str, Any]] = {}
        for entry in raw_ctrl:
            rec = dict(entry)
            rid = str(rec["request_id"])
            prev = prev_resolved_by_id.get(rid)
            if prev is not None and (
                rec.get("kind") != prev.get("kind")
                or rec.get("status") != prev.get("status")
                or rec.get("snapshot_id") != prev.get("snapshot_id")
                or rec.get("commit_seq") != prev.get("commit_seq")
            ):
                raise _integrity_error(
                    "control_requests",
                    f"Cannot regress or alter already-committed control request '{rid}'.",
                    phase="storage.publish",
                )
            validate_done_checkpoint_snapshot_binding(
                rec,
                confirmed_snap_commit_seq=confirmed_snap_commit_seq,
                field="control_requests",
                phase="storage.publish",
            )
            if rec.get("status") == RequestStatus.DONE.value:
                rec["manifest_revision"] = next_rev if prev is None else prev.get("manifest_revision", next_rev)
            elif prev is None and rec.get("status") in _RESOLVED_CONTROL_STATUSES:
                rec["manifest_revision"] = next_rev
            ctrl_by_id[rid] = rec
        for rid, prev in prev_resolved_by_id.items():
            if rid not in ctrl_by_id:
                ctrl_by_id[rid] = dict(prev)
        ctrl_list = sorted(
            ctrl_by_id.values(),
            key=lambda r: (str(r.get("created_at_utc", "")), str(r.get("request_id", ""))),
        )

        artifacts: dict[str, Any] = {
            "static_files": dict(sorted(self._static_files.items())),
            "commits": [self._commit_files[k] for k in sorted(self._commit_files.keys())],
            "opt_steps": [self._opt_step_files[k] for k in sorted(self._opt_step_files.keys())],
            "distograms": dict(sorted(self._distogram_files.items())),
            "snapshots": [dict(s) for s in self._snapshots],
        }
        effective_stopped_early: Any = (run_status == RunStatus.STOPPED) if stopped_early is None else stopped_early
        manifest_payload = {
            "version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "revision": next_rev,
            "previous_manifest_sha256": self._last_manifest_sha256,
            "published_at_utc": utc_now_iso(),
            "run_status": run_status.value,
            "is_terminal": run_status in TERMINAL_RUN_STATUSES,
            "stopped_early": effective_stopped_early,
            "stop_reason": stop_reason,
            "config_digest": config_digest,
            "input_digest": input_digest,
            "eval_protocol_digest": eval_protocol_digest,
            "resumable": bool(resumable),
            "non_resumable_reasons": list(non_resumable_reasons),
            "provenance": _thaw_json_value(provenance, field="provenance"),
            "parent_ref": None if parent_ref is None else _thaw_json_value(parent_ref, field="parent_ref"),
            "latest_commit_seq": latest_commit_seq,
            "num_commits": num_commits,
            "num_opt_steps": num_opt_steps,
            "final_result": None if final_result is None else _thaw_json_value(final_result, field="final_result"),
            "best_result": None if best_result is None else _thaw_json_value(best_result, field="best_result"),
            "results_status_note": results_status_note,
            "exportable": exportable,
            "elapsed_seconds": float(elapsed_seconds),
            "diagnostic": None if diagnostic is None else diagnostic_to_dict(diagnostic),
            "control_requests": ctrl_list,
            "events": list(self._events),
            "artifacts": artifacts,
        }
        if planned_total_steps is not None and (not is_nonbool_int(planned_total_steps) or planned_total_steps < 0):
            raise _integrity_error(
                "config/schedule_spec.json",
                f"Invalid planned_total_steps ({planned_total_steps!r}).",
                phase="storage.publish",
            )
        effective_planned_steps = planned_total_steps
        static_map = artifacts["static_files"]
        has_all_required_static = all(rel in static_map for rel in REQUIRED_STATIC_CONFIG_RELPATHS)
        require_static_now = manifest_requires_static_config_index(manifest_payload, run_status=run_status)
        if has_all_required_static:
            _static_docs, _pub_ep, resolved_n = load_verified_static_config_docs(
                self.run_dir,
                static_map,
                manifest=manifest_payload,
                phase="storage.publish",
            )
            if effective_planned_steps is not None and effective_planned_steps != resolved_n:
                raise _integrity_error(
                    "config/schedule_spec.json",
                    f"Supplied planned_total_steps ({effective_planned_steps}) disagrees with schedule_spec.json ({resolved_n}).",
                    phase="storage.publish",
                )
            effective_planned_steps = resolved_n
        validate_committed_manifest_semantics(
            manifest_payload,
            planned_total_steps=effective_planned_steps,
            require_static_config_index=require_static_now,
            phase="storage.publish",
        )
        if run_status == RunStatus.COMPLETED or (run_status == RunStatus.STOPPED and exportable is True):
            verify_manifest_artifacts(self.run_dir, manifest_payload, phase="storage.publish")

        manifest_sha = atomic_write_json(
            self.run_dir / manifest_rel,
            manifest_payload,
            tmp_dir=self.tmp_dir,
            field=manifest_rel,
            allow_overwrite=False,
        )
        pointer_payload = {
            "version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "revision": next_rev,
            "run_status": run_status.value,
            "manifest_relpath": manifest_rel,
            "manifest_sha256": manifest_sha,
            "updated_at_utc": manifest_payload["published_at_utc"],
        }
        commit_applied = False

        def _on_pointer_replaced(_ptr_sha: str) -> None:
            nonlocal commit_applied
            self._revision = next_rev
            self._last_manifest_sha256 = manifest_sha
            self._committed_manifest_relpath = manifest_rel
            self._committed_run_status = run_status
            self._committed_control_requests = [dict(r) for r in ctrl_list]
            if run_status in TERMINAL_RUN_STATUSES:
                self._terminal_committed = True
            commit_applied = True

        try:
            atomic_write_json(
                self.run_dir / "current.json",
                pointer_payload,
                tmp_dir=self.tmp_dir,
                field="current.json",
                on_replaced=_on_pointer_replaced,
            )
        except BaseException:
            if not commit_applied:
                try:
                    disk_state = self.sync_committed_state_from_disk()
                except (HallucinationLabError, OSError):
                    disk_state = None
                    disk_verified = False
                else:
                    disk_verified = True
                if disk_verified and (
                    disk_state is None
                    or (disk_state.revision < next_rev and disk_state.manifest_relpath != manifest_rel)
                ):
                    with contextlib.suppress(OSError):
                        (self.run_dir / manifest_rel).unlink()
            raise
        if not commit_applied:
            _on_pointer_replaced("")
        return next_rev, manifest_sha


# ---------------------------------------------------------------------------
# External Read-Only Job Inspection & Control Submission
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedRunState:
    """Verified read-only snapshot of a job's committed manifest and live status."""

    run_dir: Path
    run_id: str
    revision: int
    manifest_sha256: str
    run_status: RunStatus
    is_terminal: bool
    liveness: Literal["alive", "ended", "lost", "unconfirmed"]
    owner_alive: bool | None
    manifest: Mapping[str, Any]
    control_requests: tuple[dict[str, Any], ...]


def load_run_state(
    run_dir: str | os.PathLike[str],
    *,
    verify_artifacts: bool = False,
    field: str = "run_dir",
) -> LoadedRunState:
    """Strictly read-only inspection and integrity verification of a job directory."""
    p = require_readable_dir(run_dir, field=field, label="Job directory", phase="storage.read")
    committed = read_verified_committed_manifest(
        p,
        expected_run_id=None,
        phase="storage.integrity",
        allow_missing=False,
        check_done_revision_bound=True,
    )
    assert committed is not None
    state, validated_ctrl, manifest = committed
    liveness, owner_alive = probe_owner_liveness(p, state.run_status)

    ctrl_path = p / "control" / "requests.json"
    live_reqs: list[dict[str, Any]] = []
    if ctrl_path.exists():
        live_reqs = _read_control_requests_file_strict(
            ctrl_path,
            expected_run_id=state.run_id,
            field="control/requests.json",
            phase="storage.integrity",
        )
    ordered_ctrl = tuple(
        _merge_committed_and_live_control_requests(
            validated_ctrl,
            live_reqs,
            is_terminal=state.is_terminal,
        )
    )

    if verify_artifacts:
        verify_manifest_artifacts(p, manifest, phase="storage.integrity")

    return LoadedRunState(
        run_dir=p.resolve(),
        run_id=state.run_id,
        revision=state.revision,
        manifest_sha256=state.manifest_sha256,
        run_status=state.run_status,
        is_terminal=state.is_terminal,
        liveness=liveness,
        owner_alive=owner_alive,
        manifest=MappingProxyType(manifest),
        control_requests=ordered_ctrl,
    )


def _handle_terminal_control_request(
    state: LoadedRunState,
    kind: Literal["checkpoint", "stop"],
    run_dir: Path,
) -> dict[str, Any]:
    if kind == "stop":
        verify_manifest_artifacts(run_dir, state.manifest, phase="control.stop")
        return {
            "run_id": state.run_id,
            "run_dir": str(run_dir),
            "run_status": state.run_status,
            "already_terminal": True,
            "control_request_id": None,
            "control_kind": "stop",
            "control_status": RequestStatus.DONE,
            "deduplicated": False,
            "reason": f"Run already ended with status {state.run_status.value}.",
        }
    raise _contract_error(
        "run_status",
        f"Cannot request checkpoint on non-running job (status={state.run_status.value}).",
        phase="control.checkpoint",
    )


def submit_control_request(
    run_dir: str | os.PathLike[str],
    kind: Literal["checkpoint", "stop"],
) -> dict[str, Any]:
    """Atomically enqueue or deduplicate a ``checkpoint`` or ``stop`` control request."""
    pre_state = load_run_state(run_dir, verify_artifacts=False, field="run_dir")
    p = pre_state.run_dir

    if pre_state.is_terminal:
        return _handle_terminal_control_request(pre_state, kind, p)

    lock_path = p / "control" / ".control.lock"
    try:
        fd = os.open(str(lock_path), os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        raise _dest_error("control", f"Cannot acquire control lock ({type(exc).__name__}).") from exc

    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        state = load_run_state(p, verify_artifacts=False, field="run_dir")
        if state.is_terminal:
            return _handle_terminal_control_request(state, kind, p)

        if state.liveness != "alive":
            raise _contract_error(
                "run_status",
                f"Run owner is not active (liveness={state.liveness}); cannot accept {kind} request on lost/unconfirmed job.",
                phase=f"control.{kind}",
            )

        if kind == "checkpoint" and not bool(state.manifest.get("resumable", False)):
            reasons = state.manifest.get("non_resumable_reasons", [])
            raise _contract_error(
                "checkpoint",
                f"Cannot create restorable snapshot for non-resumable run ({len(reasons)} reason(s)).",
                phase="control.checkpoint",
            )

        verify_manifest_artifacts(p, state.manifest, phase=f"control.{kind}")

        req_path = p / "control" / "requests.json"
        reqs = [dict(r) for r in state.control_requests]

        for existing in reqs:
            if existing.get("kind") == kind and existing.get("status") == RequestStatus.ACCEPTED.value:
                return {
                    "run_id": state.run_id,
                    "run_dir": str(p),
                    "run_status": state.run_status,
                    "already_terminal": False,
                    "control_request_id": str(existing["request_id"]),
                    "control_kind": kind,
                    "control_status": RequestStatus.ACCEPTED,
                    "deduplicated": True,
                    "reason": None,
                }

        now = utc_now_iso()
        req_id = new_id("ctl")
        new_rec = ControlRequestRecord(
            request_id=req_id,
            kind=kind,
            status=RequestStatus.ACCEPTED,
            created_at_utc=now,
            updated_at_utc=now,
        )
        reqs.append(new_rec.to_mapping())
        atomic_write_json(
            req_path,
            {"version": SCHEMA_VERSION, "run_id": state.run_id, "requests": reqs},
            tmp_dir=p / ".tmp",
            field="control/requests.json",
        )
        return {
            "run_id": state.run_id,
            "run_dir": str(p),
            "run_status": state.run_status,
            "already_terminal": False,
            "control_request_id": req_id,
            "control_kind": kind,
            "control_status": RequestStatus.ACCEPTED,
            "deduplicated": False,
            "reason": None,
        }
    finally:
        with contextlib.suppress(OSError):
            fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


# ---------------------------------------------------------------------------
# Read-Only Verified Snapshot Loader (for check(resume) and resume())
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True, kw_only=True)
class LoadedSnapshotBundle:
    """Fully verified read-only snapshot bundle loaded from a parent job directory."""

    parent_run_dir: Path
    parent_state: LoadedRunState
    snapshot_id: str
    snapshot_manifest_relpath: str
    snapshot_manifest_sha256: str
    snapshot_doc: Mapping[str, Any]
    resolved_config_doc: Mapping[str, Any]
    problem_spec_doc: Mapping[str, Any]
    schedule_spec_doc: Mapping[str, Any]
    eval_protocol: EvalProtocol
    design_vars_arrays: Mapping[str, Any]
    design_vars_meta: Mapping[str, Mapping[str, Any]]
    optimizer_state_host: Mapping[str, Any]
    schedule_state_host: Mapping[str, Any]
    schedule_extra_arrays: Mapping[str, Any]
    rng_state: Mapping[str, Any]
    hard_decision: HardDecision
    parent_history: tuple[CandidateEval, ...]
    snapshot_final_eval: CandidateEval
    snapshot_best_eval: CandidateEval
    problem_blob_hashes: Mapping[str, str] = dataclasses.field(
        default_factory=lambda: MappingProxyType({})
    )


def resolve_snapshot_location(
    *,
    snapshot_ref: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    snapshot_id: str | None = None,
) -> tuple[Path, Path, str]:
    """Resolve ``(parent_run_dir, snapshot_json_path, snapshot_id)`` with strict READ classification."""
    if snapshot_ref is not None:
        ref_path = Path(snapshot_ref)
        try:
            ref_path.stat()
        except FileNotFoundError as exc:
            raise _read_error("snapshot_ref", "Snapshot reference does not exist.", reason="missing") from exc
        except PermissionError as exc:
            raise _read_error("snapshot_ref", "Permission denied accessing snapshot reference.", reason="permission") from exc
        except OSError as exc:
            raise _read_error(
                "snapshot_ref",
                f"Cannot access snapshot reference ({type(exc).__name__}).",
                reason="io_error",
            ) from exc

        if ref_path.is_dir():
            snap_dir = ref_path.resolve()
            snap_json = snap_dir / "snapshot.json"
            if not snap_json.is_file():
                raise _integrity_error("snapshot_ref", "Snapshot directory is missing confirmed snapshot.json.")
        else:
            if ref_path.name != "snapshot.json":
                raise _integrity_error(
                    "snapshot_ref",
                    "Snapshot file reference must point to the confirmed snapshot.json manifest.",
                    phase="storage.resume",
                )
            snap_json = ref_path.resolve()
            snap_dir = snap_json.parent
        if snap_dir.parent.name != "snapshots":
            raise _integrity_error("snapshot_ref", "Snapshot is not inside a valid job snapshots/ directory.")
        return snap_dir.parent.parent, snap_json, snap_dir.name

    assert run_dir is not None and snapshot_id is not None
    _snap_id_str, _snap_id_err = validate_path_value(snapshot_id)
    if (
        not isinstance(snapshot_id, str)
        or _snap_id_err is not None
        or "/" in snapshot_id
        or "\\" in snapshot_id
        or snapshot_id in (".", "..")
    ):
        raise _integrity_error("snapshot_id", "Invalid snapshot_id format.", phase="storage.resume")
    parent_p = require_readable_dir(run_dir, field="run_dir", label="Parent job directory", phase="storage.read")
    parent_resolved = parent_p.resolve()
    snap_json = (parent_resolved / "snapshots" / snapshot_id / "snapshot.json").resolve()
    if not snap_json.is_relative_to(parent_resolved / "snapshots"):
        raise _integrity_error("snapshot_id", "snapshot_id escapes snapshots/ directory.", phase="storage.resume")
    if not snap_json.is_file():
        raise _read_error("snapshot_id", "Requested snapshot not found in parent job.", reason="missing")
    return parent_resolved, snap_json, snapshot_id


def load_and_verify_snapshot(
    *,
    snapshot_ref: str | os.PathLike[str] | None = None,
    run_dir: str | os.PathLike[str] | None = None,
    snapshot_id: str | None = None,
) -> LoadedSnapshotBundle:
    """Strictly read-only full verification & loading of a confirmed parent Snapshot."""
    parent_run_dir, snap_json_path, snap_id = resolve_snapshot_location(
        snapshot_ref=snapshot_ref,
        run_dir=run_dir,
        snapshot_id=snapshot_id,
    )
    parent_resolved = parent_run_dir.resolve()

    parent_state = load_run_state(parent_run_dir, verify_artifacts=False, field="parent_run_dir")
    confirmed_snaps = parent_state.manifest.get("artifacts", {}).get("snapshots", [])
    if not isinstance(confirmed_snaps, list):
        raise _integrity_error("snapshots", "Parent manifest has malformed snapshots index.", phase="storage.resume")
    matching = [s for s in confirmed_snaps if isinstance(s, Mapping) and s.get("snapshot_id") == snap_id]
    if not matching:
        raise _integrity_error(
            "snapshot",
            f"Snapshot '{snap_id}' is NOT confirmed in parent job's committed manifest (unconfirmed snapshots cannot be resumed).",
            phase="storage.resume",
        )
    if len(matching) != 1:
        raise _integrity_error(
            "snapshot",
            f"Parent manifest contains duplicate snapshot entries for '{snap_id}'.",
            phase="storage.resume",
        )
    snap_entry = matching[0]

    # Single-pass recursive verification of snapshot manifest, file_hashes, static configs,
    # hard_decision, schedule_state, rng_state, parent_history, commits [0..k], and opt_steps [0..k-1].
    verified = verify_confirmed_snapshot_detailed(
        parent_resolved,
        parent_state.manifest,
        snap_entry,
        expected_snap_path=snap_json_path,
        phase="storage.resume",
    )
    snap_doc = verified.snap_doc
    file_hashes = snap_doc["file_hashes"]
    state_ref = str(snap_doc["state_ref"])

    # Load binary tensor archives (lazy NumPy) & optimizer/schedule host payloads.
    dv_meta_doc, _ = read_json_strict(
        parent_resolved / f"{state_ref}/design_vars_meta.json",
        field="design_vars_meta",
        phase="storage.resume",
    )
    dv_meta = dv_meta_doc.get("arrays", {})
    dv_rel = f"{state_ref}/design_vars.npz"
    dv_arrays = load_arrays_npz_strict(
        parent_resolved / dv_rel,
        expected_sha256=str(file_hashes[dv_rel]),
        expected_meta=dv_meta,
        field=dv_rel,
        phase="storage.resume",
    )

    opt_state_raw, _ = read_json_strict(
        parent_resolved / f"{state_ref}/optimizer_state.json",
        field="optimizer_state",
        phase="storage.resume",
    )
    opt_arrays: dict[str, Any] = {}
    if snap_doc.get("optimizer_arrays_relpath"):
        oa_rel = str(snap_doc["optimizer_arrays_relpath"])
        opt_arrays = load_arrays_npz_strict(
            parent_resolved / oa_rel,
            expected_sha256=str(file_hashes[oa_rel]),
            expected_meta=snap_doc.get("optimizer_arrays_meta"),
            field=oa_rel,
            phase="storage.resume",
        )
    opt_state_host = _decode_optimizer_state_host(
        opt_state_raw,
        opt_arrays,
        field="optimizer_state",
        phase="storage.resume",
    )

    sched_flat_arrays: dict[str, Any] = {}
    if snap_doc.get("schedule_arrays_relpath"):
        sa_rel = str(snap_doc["schedule_arrays_relpath"])
        sched_flat_arrays = load_arrays_npz_strict(
            parent_resolved / sa_rel,
            expected_sha256=str(file_hashes[sa_rel]),
            expected_meta=snap_doc.get("schedule_arrays_meta"),
            field=sa_rel,
            phase="storage.resume",
        )
    raw_sched_layout = snap_doc.get("schedule_arrays_layout")
    if raw_sched_layout is not None:
        if not isinstance(raw_sched_layout, Mapping):
            raise _integrity_error(
                "snapshot.schedule_arrays_layout",
                "Snapshot schedule_arrays_layout must be a JSON object.",
                phase="storage.resume",
            )
        if raw_sched_layout:
            sched_extra_arrays: Mapping[str, Any] = decode_schedule_extra_arrays(
                raw_sched_layout,
                sched_flat_arrays,
                field="schedule_extra_arrays",
                phase="storage.resume",
            )
        else:
            if sched_flat_arrays:
                raise _integrity_error(
                    "snapshot.schedule_arrays_layout",
                    "Snapshot has schedule_arrays.npz entries with empty schedule_arrays_layout.",
                    phase="storage.resume",
                )
            sched_extra_arrays = MappingProxyType({})
    else:
        sched_extra_arrays = MappingProxyType(dict(sched_flat_arrays))

    resolved_cfg_doc = verified.static_docs["config/resolved_config.json"]
    problem_spec_doc = verified.static_docs["config/problem_spec.json"]
    schedule_spec_doc = verified.static_docs["config/schedule_spec.json"]

    # Collect problem blob hashes and bind init_vars_blob_rel against parent manifest static_files.
    problem_blob_hashes: dict[str, str] = {}
    blob_prefix = f"{PROBLEM_BLOB_DIR_RELPATH}/"
    for rel, exp_sha in sorted(file_hashes.items()):
        if isinstance(rel, str) and (rel == PROBLEM_BLOB_DIR_RELPATH or rel.startswith(blob_prefix)):
            fname_sha = parse_problem_blob_relpath(rel, field=rel, phase="storage.resume")
            if str(exp_sha) != fname_sha:
                raise _integrity_error(
                    rel,
                    "Snapshot file_hashes problem blob SHA-256 disagrees with canonical filename digest.",
                    phase="storage.resume",
                )
            problem_blob_hashes[rel] = fname_sha
    if isinstance(problem_spec_doc, Mapping) and problem_spec_doc.get("init_vars_blob_rel") is not None:
        iv_blob_rel = problem_spec_doc.get("init_vars_blob_rel")
        iv_sha = parse_problem_blob_relpath(
            iv_blob_rel,
            field="config/problem_spec.json.init_vars_blob_rel",
            phase="storage.resume",
        )
        if iv_blob_rel not in file_hashes or str(file_hashes[iv_blob_rel]) != iv_sha:
            raise _integrity_error(
                "config/problem_spec.json.init_vars_blob_rel",
                "Referenced init_vars_blob_rel is missing from or mismatched in snapshot file_hashes.",
                phase="storage.resume",
            )
        parent_static = parent_state.manifest.get("artifacts", {}).get("static_files")
        if not isinstance(parent_static, Mapping) or str(parent_static.get(iv_blob_rel)) != iv_sha:
            raise _integrity_error(
                "config/problem_spec.json.init_vars_blob_rel",
                "Referenced init_vars_blob_rel is missing from or mismatched in parent manifest static_files.",
                phase="storage.resume",
            )

    # Cross-check parent manifest opt_steps index agreement with snapshot file_hashes for [0..k-1].
    load_and_verify_opt_steps_prefix(
        parent_resolved,
        parent_state.manifest,
        step_index=int(snap_doc["step_index"]),
        file_hashes=file_hashes,
        phase="storage.resume",
    )

    hist_doc = verified.parent_history_doc
    commits_raw = hist_doc["commits"]
    parent_history = tuple(
        candidate_eval_from_dict(c, field=f"parent_history.commits[{i}]")
        for i, c in enumerate(commits_raw)
    )
    snap_commit_seq = int(snap_doc["commit_seq"])
    if [ev.commit_seq for ev in parent_history] != list(range(snap_commit_seq + 1)):
        raise _integrity_error(
            "parent_history",
            f"Snapshot parent_history commits do not cover contiguous [0..{snap_commit_seq}].",
            phase="storage.resume",
        )
    snap_final = candidate_eval_from_dict(hist_doc["final_eval"], field="parent_history.final_eval")
    snap_best = candidate_eval_from_dict(hist_doc["best_eval"], field="parent_history.best_eval")
    if snap_final.commit_seq != snap_commit_seq:
        raise _integrity_error(
            "parent_history.final_eval",
            "Snapshot final_eval commit_seq disagrees with snapshot commit_seq.",
            phase="storage.resume",
        )

    return LoadedSnapshotBundle(
        parent_run_dir=parent_resolved,
        parent_state=parent_state,
        snapshot_id=snap_id,
        snapshot_manifest_relpath=verified.manifest_relpath,
        snapshot_manifest_sha256=verified.manifest_sha256,
        snapshot_doc=MappingProxyType(dict(snap_doc)),
        resolved_config_doc=MappingProxyType(dict(resolved_cfg_doc)),
        problem_spec_doc=MappingProxyType(dict(problem_spec_doc)),
        schedule_spec_doc=MappingProxyType(dict(schedule_spec_doc)),
        eval_protocol=verified.eval_protocol,
        design_vars_arrays=MappingProxyType(dict(dv_arrays)),
        design_vars_meta=MappingProxyType({k: MappingProxyType(dict(v)) for k, v in dv_meta.items()}),
        optimizer_state_host=MappingProxyType(dict(opt_state_host)),
        schedule_state_host=MappingProxyType(dict(verified.schedule_state_doc)),
        schedule_extra_arrays=sched_extra_arrays,
        rng_state=MappingProxyType(dict(verified.rng_state_doc)),
        hard_decision=verified.hard_decision,
        parent_history=parent_history,
        snapshot_final_eval=snap_final,
        snapshot_best_eval=snap_best,
        problem_blob_hashes=MappingProxyType(problem_blob_hashes),
    )
