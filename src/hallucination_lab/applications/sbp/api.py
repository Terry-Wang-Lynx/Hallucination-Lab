"""Shared Python API for the SBP Hallucination application.

Thin facade over ``hallucination_lab.api`` that supplies built-in RbsB-Cortisol
defaults and binds ``SbpDesignLoss`` via ``ExtensionBindings``, while leaving
standard Hallucination Lab v1 configs, custom losses, optimizers, schedules,
and batch manifests completely open.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import tomllib
from typing import Any, Callable, Mapping, Sequence

from hallucination_lab import api as engine_api
from hallucination_lab.config import resolve_config
from hallucination_lab.applications.sbp.defaults import (
    SBP_DEFAULT_LOSS_REF,
    SBP_LOSS_ID,
    SBP_LOSS_LOCATOR,
    _deep_merge,
    _usage_err,
    build_sbp_batch_config,
    build_sbp_config,
    normalize_overrides,
)
from hallucination_lab.contracts import (
    AF3AdapterProtocol,
    Diagnostic,
    ErrorCode,
    ExtensionBindings,
    ExtensionRef,
    HallucinationLabError,
    Receipt,
    Request,
    SCHEMA_VERSION,
)


def default_extensions() -> ExtensionBindings:
    """Return ``ExtensionBindings`` referencing the packaged ``SbpDesignLoss``."""
    return ExtensionBindings(opt_loss=ExtensionRef(SBP_LOSS_LOCATOR))


def default_named_extensions() -> dict[str, ExtensionBindings]:
    """Return named batch extension bindings for the ``'sbp'`` loss alias."""
    ref = ExtensionRef(SBP_LOSS_LOCATOR)
    return {SBP_DEFAULT_LOSS_REF: ExtensionBindings(opt_loss=ref, eval_loss=ref)}


def _try_load_config_dict(config_path: str | Path | None, config: Mapping[str, Any] | None) -> Mapping[str, Any] | None:
    if isinstance(config, Mapping):
        return config
    if config_path is None:
        return None
    p = Path(config_path).expanduser()
    try:
        raw = p.read_bytes()
        doc = json.loads(raw.decode("utf-8")) if p.suffix.lower() == ".json" else tomllib.loads(raw.decode("utf-8"))
        return doc if isinstance(doc, Mapping) else None
    except Exception:
        return None


def _detect_sbp_loss_usage(
    cfg_doc: Mapping[str, Any] | None,
    overrides: Mapping[str, Any],
) -> tuple[bool, bool]:
    """Return ``(uses_sbp_opt_loss, uses_sbp_explicit_eval_loss)``."""
    opt_id = None
    eval_id = None
    if isinstance(cfg_doc, Mapping):
        loss_tbl = cfg_doc.get("loss")
        if isinstance(loss_tbl, Mapping):
            opt_id = loss_tbl.get("id")
        eval_tbl = cfg_doc.get("eval")
        if isinstance(eval_tbl, Mapping) and isinstance(eval_tbl.get("loss"), Mapping):
            eval_id = eval_tbl["loss"].get("id")
    if isinstance(overrides.get("loss"), Mapping) and overrides["loss"].get("id") is not None:
        opt_id = overrides["loss"]["id"]
    if isinstance(overrides.get("eval"), Mapping) and isinstance(overrides["eval"].get("loss"), Mapping):
        if overrides["eval"]["loss"].get("id") is not None:
            eval_id = overrides["eval"]["loss"]["id"]
    return (opt_id == SBP_LOSS_ID, eval_id == SBP_LOSS_ID)


def _merge_single_extensions(
    extensions: ExtensionBindings | None,
    inputs: Mapping[str, Any],
    *,
    bind_opt_sbp: bool,
    bind_eval_sbp: bool,
) -> ExtensionBindings | None:
    ref = ExtensionRef(SBP_LOSS_LOCATOR)
    opt_loss = None if extensions is None else extensions.opt_loss
    eval_loss = None if extensions is None else extensions.eval_loss
    optimizer = None if extensions is None else extensions.optimizer

    if bind_opt_sbp and opt_loss is None and inputs.get("loss_impl") is None:
        opt_loss = ref
    if bind_eval_sbp and eval_loss is None and inputs.get("eval_loss_impl") is None:
        eval_loss = ref
    if opt_loss is None and eval_loss is None and optimizer is None:
        return None
    return ExtensionBindings(opt_loss=opt_loss, eval_loss=eval_loss, optimizer=optimizer)


def _cli_binding_keys(raw: Any) -> set[str]:
    if isinstance(raw, Mapping):
        return {str(k).strip() for k in raw.keys()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        keys: set[str] = set()
        for item in raw:
            if isinstance(item, str) and "=" in item:
                keys.add(item.split("=", 1)[0].strip())
        return keys
    return set()


def _merge_named_extensions(
    named_extensions: Mapping[str, ExtensionBindings] | None,
    inputs: Mapping[str, Any],
) -> dict[str, ExtensionBindings]:
    merged: dict[str, ExtensionBindings] = dict(named_extensions or {})
    has_cli_opt = SBP_DEFAULT_LOSS_REF in _cli_binding_keys(inputs.get("loss_bindings"))
    has_cli_eval = SBP_DEFAULT_LOSS_REF in _cli_binding_keys(inputs.get("eval_loss_bindings"))
    if SBP_DEFAULT_LOSS_REF not in merged and not (has_cli_opt and has_cli_eval):
        ref = ExtensionRef(SBP_LOSS_LOCATOR)
        merged[SBP_DEFAULT_LOSS_REF] = ExtensionBindings(
            opt_loss=None if has_cli_opt else ref,
            eval_loss=None if has_cli_eval else ref,
        )
    return merged


def _detect_snapshot_sbp_loss(
    *,
    run_dir: str | Path | None = None,
    snapshot_ref: str | Path | None = None,
) -> tuple[bool, bool]:
    candidates: list[Path] = []
    if run_dir is not None:
        candidates.append(Path(run_dir).expanduser().resolve() / "config" / "resolved_config.json")
    if snapshot_ref is not None:
        sp = Path(snapshot_ref).expanduser().resolve()
        for anc in (sp, *sp.parents[:3]):
            candidates.append(anc / "config" / "resolved_config.json")
    for p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        eff = doc.get("effective", doc) if isinstance(doc, Mapping) else None
        if isinstance(eff, Mapping):
            return _detect_sbp_loss_usage(eff, {})
    return (False, False)


def _derive_wt_var_seqs(cfg_doc: Mapping[str, Any]) -> dict[str, str]:
    """Derive wild-type mutable variable sequences from any standard engine v1 config.

    Merges all segments across all states/bindings by ``var_indices`` and raises
    ``ErrorCode.CONFIG`` if any variable position has conflicting residues across
    segments/states or cannot be uniquely inferred.
    """
    problem = cfg_doc.get("problem")
    if not isinstance(problem, Mapping):
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase="sbp.score",
                field="problem",
                impact="Cannot derive wild-type candidate without [problem] configuration.",
                message="Cannot derive wild-type candidate without [problem] configuration.",
            )
        )
    design_vars = problem.get("design_vars")
    if not isinstance(design_vars, Mapping) or not design_vars:
        raise HallucinationLabError(
            Diagnostic(
                code=ErrorCode.CONFIG,
                phase="sbp.score",
                field="problem.design_vars",
                impact="Cannot derive wild-type candidate without [problem.design_vars].",
                message="Cannot derive wild-type candidate without [problem.design_vars].",
            )
        )

    expected_lengths: dict[str, int] = {}
    pos_aa: dict[str, dict[int, tuple[str, str]]] = {}
    for vid, vlen in design_vars.items():
        if not isinstance(vid, str) or isinstance(vlen, bool) or not isinstance(vlen, int) or vlen < 1:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONFIG,
                    phase="sbp.score",
                    field=f"problem.design_vars.{vid}",
                    impact="Invalid design variable length while deriving wild-type candidate.",
                    message=f"Invalid design_vars entry {vid!r}={vlen!r}; expected positive integer length.",
                )
            )
        expected_lengths[vid] = vlen
        pos_aa[vid] = {}

    for st_idx, st in enumerate(problem.get("states") or ()):
        if not isinstance(st, Mapping):
            continue
        state_id = st.get("state_id", f"state[{st_idx}]")
        chain_seqs = {
            c.get("chain_id"): c.get("sequence")
            for c in (st.get("chains") or ())
            if isinstance(c, Mapping) and c.get("kind") == "protein" and isinstance(c.get("sequence"), str)
        }
        for b in st.get("design_bindings") or ():
            if not isinstance(b, Mapping):
                continue
            vid = b.get("var_id")
            cid = b.get("chain_id")
            r_idxs = b.get("residue_indices")
            v_idxs = b.get("var_indices")
            seq = chain_seqs.get(cid)
            if (
                not isinstance(vid, str)
                or vid not in pos_aa
                or seq is None
                or not isinstance(r_idxs, Sequence)
                or not isinstance(v_idxs, Sequence)
                or len(r_idxs) != len(v_idxs)
            ):
                continue
            vlen = expected_lengths[vid]
            for raw_vi, raw_ri in zip(v_idxs, r_idxs):
                vi = int(raw_vi)
                ri = int(raw_ri)
                if vi < 0 or vi >= vlen or ri < 0 or ri >= len(seq):
                    raise HallucinationLabError(
                        Diagnostic(
                            code=ErrorCode.CONFIG,
                            phase="sbp.score",
                            field=f"problem.design_vars.{vid}",
                            impact="Out-of-range design binding index while deriving wild-type candidate.",
                            message=(
                                f"Out-of-range binding index for {vid!r} in state={state_id!r}, "
                                f"chain={cid!r}: var_index={vi} (len={vlen}), residue_index={ri} (len={len(seq)})."
                            ),
                        )
                    )
                aa = seq[ri]
                src = f"state={state_id!r}, chain={cid!r}, residue_index={ri}"
                existing = pos_aa[vid].get(vi)
                if existing is not None:
                    prev_aa, prev_src = existing
                    if prev_aa != aa:
                        raise HallucinationLabError(
                            Diagnostic(
                                code=ErrorCode.CONFIG,
                                phase="sbp.score",
                                field=f"problem.design_vars.{vid}",
                                impact="Wild-type sequence cannot be uniquely inferred due to conflicting bindings.",
                                message=(
                                    f"Conflicting wild-type residues for {vid!r} at var_index={vi}: "
                                    f"{prev_aa!r} ({prev_src}) vs {aa!r} ({src})."
                                ),
                            )
                        )
                else:
                    pos_aa[vid][vi] = (aa, src)

    wt_by_var: dict[str, str] = {}
    for vid, vlen in expected_lengths.items():
        missing = [i for i in range(vlen) if i not in pos_aa[vid]]
        if missing:
            preview = missing[:10]
            suffix = "..." if len(missing) > 10 else ""
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.CONFIG,
                    phase="sbp.score",
                    field=f"problem.design_vars.{vid}",
                    impact="Wild-type sequence cannot be uniquely inferred because some variable positions are unbound.",
                    message=(
                        f"Cannot uniquely infer wild-type sequence for {vid!r} (length {vlen}): "
                        f"missing protein design_bindings for {len(missing)} var_indices ({preview}{suffix})."
                    ),
                )
            )
        wt_by_var[vid] = "".join(pos_aa[vid][i][0] for i in range(vlen))
    return wt_by_var


def _parse_seeds(seeds: Sequence[int] | str) -> list[int]:
    from hallucination_lab.runtime.batch import parse_seeds_arg  # noqa: PLC0415

    raw = (
        list(seeds)
        if isinstance(seeds, Sequence) and not isinstance(seeds, (str, bytes, bytearray))
        else seeds
    )
    return parse_seeds_arg(raw, field="seeds")


def _prepare_single_call(
    operation: str,
    *,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
) -> tuple[Request, ExtensionBindings | None, Mapping[str, Any] | None]:
    req_inputs = dict(inputs or {})
    ov = normalize_overrides(overrides)
    if weights_path is not None:
        ov.setdefault("model", {})
        if isinstance(ov["model"], Mapping):
            ov["model"] = {**dict(ov["model"]), "weights_path": str(Path(weights_path).expanduser())}

    has_conflict = config_path is not None and config is not None
    if config_path is None and config is None:
        engine_cfg = build_sbp_config(overrides=ov)
        req_cfg: dict[str, Any] = engine_cfg
        req_ov: dict[str, Any] = {}
        cfg_for_inspect: Mapping[str, Any] | None = engine_cfg
    else:
        if config_path is not None:
            req_inputs["config_path"] = str(Path(config_path).expanduser())
        req_cfg = copy.deepcopy(dict(config)) if config is not None else {}
        req_ov = ov
        # Do not invent precedence on conflicting config_path + config; let engine raise USAGE.
        cfg_for_inspect = None if has_conflict else _try_load_config_dict(config_path, config)

    use_opt, use_eval = _detect_sbp_loss_usage(cfg_for_inspect, req_ov)
    merged_ext = _merge_single_extensions(extensions, req_inputs, bind_opt_sbp=use_opt, bind_eval_sbp=use_eval)
    req = Request(operation=operation, version=SCHEMA_VERSION, inputs=req_inputs, config=req_cfg, overrides=req_ov)
    return req, merged_ext, cfg_for_inspect


def check(
    *,
    target_operation: str = "run",
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    batch_config_path: str | Path | None = None,
    batch_config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | str | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    """Validate an SBP request via ``hallucination_lab.api.check``."""
    req_inputs = dict(inputs or {})
    req_inputs["target_operation"] = target_operation

    if target_operation == "batch":
        req, merged_ext, merged_task_ext, merged_named = _prepare_batch_call(
            operation="check",
            batch_config_path=batch_config_path,
            batch_config=batch_config,
            config_path=config_path,
            config=config,
            seeds=seeds,
            overrides=overrides,
            weights_path=weights_path,
            inputs=req_inputs,
            extensions=extensions,
            task_extensions=task_extensions,
            named_extensions=named_extensions,
        )
        return engine_api.check(
            req,
            extensions=merged_ext,
            task_extensions=merged_task_ext,
            named_extensions=merged_named,
            adapter=adapter,
        )

    batch_args = [
        key
        for key, val in (
            ("batch_config_path", batch_config_path),
            ("batch_config", batch_config),
            ("seeds", seeds),
        )
        if val is not None or req_inputs.get(key) is not None
    ]
    if batch_args:
        raise _usage_err(
            batch_args[0],
            f"Batch option(s) {', '.join(batch_args)} require target_operation='batch' (use --operation batch).",
        )

    if target_operation == "resume":
        use_opt, use_eval = _detect_snapshot_sbp_loss(
            run_dir=req_inputs.get("run_dir"), snapshot_ref=req_inputs.get("snapshot_ref")
        )
        merged_ext = _merge_single_extensions(extensions, req_inputs, bind_opt_sbp=use_opt, bind_eval_sbp=use_eval)
        req = Request(operation="check", version=SCHEMA_VERSION, inputs=req_inputs)
        return engine_api.check(req, extensions=merged_ext, adapter=adapter)

    if target_operation in ("status", "checkpoint", "stop", "export"):
        req = Request(operation="check", version=SCHEMA_VERSION, inputs=req_inputs)
        return engine_api.check(req, adapter=adapter)

    req, merged_ext, _ = _prepare_single_call(
        "check",
        config_path=config_path,
        config=config,
        overrides=overrides,
        weights_path=weights_path,
        inputs=req_inputs,
        extensions=extensions,
    )
    return engine_api.check(req, extensions=merged_ext, adapter=adapter)


def score(
    *,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    candidate_path: str | Path | None = None,
    var_seqs: Mapping[str, str] | None = None,
    wt: bool = False,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
) -> Receipt:
    """Evaluate a discrete candidate (or WT when ``wt=True``) via ``hallucination_lab.api.score``."""
    req_inputs = dict(inputs or {})
    if candidate_path is not None:
        req_inputs["candidate_path"] = str(Path(candidate_path).expanduser())
    if var_seqs is not None:
        req_inputs["candidate"] = {"var_seqs": dict(var_seqs)}

    req, merged_ext, cfg_doc = _prepare_single_call(
        "score",
        config_path=config_path,
        config=config,
        overrides=overrides,
        weights_path=weights_path,
        inputs=req_inputs,
        extensions=extensions,
    )
    if wt:
        if "candidate_path" in req.inputs or "candidate" in req.inputs:
            raise HallucinationLabError(
                Diagnostic(
                    code=ErrorCode.USAGE,
                    phase="sbp.score",
                    field="wt",
                    impact="Cannot combine wt=True with explicit candidate_path or var_seqs.",
                    message="Cannot combine wt=True with explicit candidate_path or var_seqs.",
                )
            )
        # On conflicting config_path + config, preserve engine's native USAGE error directly.
        if not (config_path is not None and config is not None):
            resolved = resolve_config(
                config_path=req.inputs.get("config_path"),
                config=req.config if req.inputs.get("config_path") is None else None,
                overrides=req.overrides,
                base_dir=req.inputs.get("base_dir"),
                operation="score",
                request_version=req.version,
            )
            use_opt, use_eval = _detect_sbp_loss_usage(resolved.effective, {})
            merged_ext = _merge_single_extensions(
                extensions, req.inputs, bind_opt_sbp=use_opt, bind_eval_sbp=use_eval
            )
            new_inputs = dict(req.inputs)
            new_inputs["candidate"] = {"var_seqs": _derive_wt_var_seqs(resolved.effective)}
            req = Request(
                operation="score",
                version=SCHEMA_VERSION,
                inputs=new_inputs,
                config=req.config,
                overrides=req.overrides,
            )
    return engine_api.score(req, extensions=merged_ext, adapter=adapter)


def run(
    *,
    output_dir: str | Path,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
) -> Receipt:
    """Execute a persistent SBP optimization run via ``hallucination_lab.api.run``."""
    req_inputs = dict(inputs or {})
    req_inputs["output_dir"] = str(Path(output_dir).expanduser())
    req, merged_ext, _ = _prepare_single_call(
        "run",
        config_path=config_path,
        config=config,
        overrides=overrides,
        weights_path=weights_path,
        inputs=req_inputs,
        extensions=extensions,
    )
    return engine_api.run(req, extensions=merged_ext, adapter=adapter, on_run_started=on_run_started)


def _probe_batch_tasks_for_sbp(
    *,
    has_batch_spec: bool,
    has_any_spec: bool,
    req_inputs: Mapping[str, Any],
    req_cfg: Mapping[str, Any],
    ov: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """Read-only probe of batch tasks for per-task SBP loss auto-binding (no new queue parser)."""
    if has_batch_spec:
        try:
            from hallucination_lab.runtime.batch import normalize_batch_spec  # noqa: PLC0415

            norm_inputs = dict(req_inputs)
            if norm_inputs.get("output_dir") is None:
                norm_inputs["output_dir"] = str((Path.cwd() / "__sbp_batch_probe__").resolve())
            spec = normalize_batch_spec(
                inputs=norm_inputs,
                config=req_cfg,
                overrides=ov,
                request_version=SCHEMA_VERSION,
            )
            tasks = spec.get("tasks")
            return [t for t in tasks if isinstance(t, Mapping)] if isinstance(tasks, list) else []
        except Exception:
            return []
    if not has_any_spec and req_inputs.get("output_dir") is not None:
        mpath = Path(req_inputs["output_dir"]).expanduser().resolve() / "batch_manifest.json"
        if mpath.is_file():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
            except Exception:
                return []
            if isinstance(manifest, Mapping) and isinstance(manifest.get("tasks"), list):
                return [t for t in manifest["tasks"] if isinstance(t, Mapping)]
    return []


def _merge_batch_task_sbp_extensions(
    tasks: Sequence[Mapping[str, Any]],
    *,
    request_overrides: Mapping[str, Any],
    inputs: Mapping[str, Any],
    extensions: ExtensionBindings | None,
    task_extensions: Mapping[str, ExtensionBindings] | None,
) -> dict[str, ExtensionBindings] | None:
    """Bind SbpDesignLoss per task only when task uses SBP loss with no loss_ref and no explicit caller binding."""
    merged: dict[str, ExtensionBindings] = dict(task_extensions or {})
    if not tasks:
        return merged or None

    has_global_opt = (extensions is not None and extensions.opt_loss is not None) or (
        inputs.get("loss_impl") is not None
    )
    has_global_eval = (extensions is not None and extensions.eval_loss is not None) or (
        inputs.get("eval_loss_impl") is not None
    )
    cli_opt_keys = _cli_binding_keys(inputs.get("loss_bindings"))
    cli_eval_keys = _cli_binding_keys(inputs.get("eval_loss_bindings"))
    ref = ExtensionRef(SBP_LOSS_LOCATOR)

    for t in tasks:
        tid = t.get("task_id")
        if not isinstance(tid, str) or not tid:
            continue
        t_refs = t.get("extension_refs") if isinstance(t.get("extension_refs"), Mapping) else {}
        t_cfg = _try_load_config_dict(t.get("config_path"), t.get("config"))
        t_ov_raw = t.get("overrides") if isinstance(t.get("overrides"), Mapping) else {}
        t_ov = _deep_merge(dict(t_ov_raw), request_overrides) if request_overrides else dict(t_ov_raw)
        use_opt, use_eval = _detect_sbp_loss_usage(t_cfg, t_ov)
        if not use_opt and not use_eval:
            continue

        cur = merged.get(tid)
        need_opt = (
            use_opt
            and t_refs.get("loss_ref") is None
            and not has_global_opt
            and (cur is None or cur.opt_loss is None)
            and tid not in cli_opt_keys
        )
        need_eval = (
            use_eval
            and t_refs.get("eval_loss_ref") is None
            and not has_global_eval
            and (cur is None or cur.eval_loss is None)
            and tid not in cli_eval_keys
        )
        if need_opt or need_eval:
            merged[tid] = ExtensionBindings(
                opt_loss=ref if need_opt else (None if cur is None else cur.opt_loss),
                eval_loss=ref if need_eval else (None if cur is None else cur.eval_loss),
                optimizer=None if cur is None else cur.optimizer,
            )
    return merged or None


def _prepare_batch_call(
    *,
    operation: str,
    batch_config_path: str | Path | None = None,
    batch_config: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | str | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
) -> tuple[Request, ExtensionBindings | None, dict[str, ExtensionBindings] | None, dict[str, ExtensionBindings]]:
    req_inputs = dict(inputs or {})
    norm: dict[str, Any] = {}
    for key, val in (
        ("batch_config_path", batch_config_path),
        ("config_path", config_path),
        ("seeds", seeds),
    ):
        in_val = req_inputs.pop(key, None)
        if val is not None and in_val is not None:
            raise _usage_err(
                key,
                f"Duplicate {key!r}: pass either the keyword argument or inputs[{key!r}], not both.",
            )
        norm[key] = val if val is not None else in_val
    batch_config_path = norm["batch_config_path"]
    config_path = norm["config_path"]
    seeds = norm["seeds"]

    sources = [
        key
        for key, val in (
            ("batch_config_path", batch_config_path),
            ("batch_config", batch_config),
            ("config_path", config_path),
            ("config", config),
        )
        if val is not None
    ]
    if len(sources) > 1:
        raise _usage_err(
            sources[0],
            f"Specify at most one batch config source, got {', '.join(sources)}.",
        )
    has_queue = (
        batch_config_path is not None
        or batch_config is not None
        or (isinstance(config, Mapping) and "tasks" in config)
    )
    if seeds is not None and has_queue:
        raise _usage_err(
            "seeds",
            "Cannot combine top-level seeds with a batch queue. Declare seeds per task instead.",
        )

    ov = normalize_overrides(overrides)
    if weights_path is not None:
        ov.setdefault("model", {})
        if isinstance(ov["model"], Mapping):
            ov["model"] = {**dict(ov["model"]), "weights_path": str(Path(weights_path).expanduser())}

    merged_named = _merge_named_extensions(named_extensions, req_inputs)
    has_explicit_source = bool(sources)

    if not has_explicit_source and seeds is not None:
        # Built-in default RbsB-Cortisol multi-seed sweep: compile per-seed wt_noisy init.
        queue = build_sbp_batch_config(_parse_seeds(seeds), overrides=ov)
        # Named refs take precedence over global bindings, so only revoke the auto 'sbp' alias here.
        named_sbp = named_extensions.get(SBP_DEFAULT_LOSS_REF) if named_extensions is not None else None
        for attr, impl_key, bind_key, ref_key in (
            ("opt_loss", "loss_impl", "loss_bindings", "loss_ref"),
            ("eval_loss", "eval_loss_impl", "eval_loss_bindings", "eval_loss_ref"),
        ):
            has_global = (
                (extensions is not None and getattr(extensions, attr) is not None)
                or req_inputs.get(impl_key) is not None
            )
            has_sbp_named = (
                (named_sbp is not None and getattr(named_sbp, attr) is not None)
                or SBP_DEFAULT_LOSS_REF in _cli_binding_keys(req_inputs.get(bind_key))
            )
            if has_global and not has_sbp_named:
                for task in queue.get("tasks", ()):
                    if task.get(ref_key) == SBP_DEFAULT_LOSS_REF:
                        task.pop(ref_key, None)
        req = Request(operation=operation, version=SCHEMA_VERSION, inputs=req_inputs, config=queue)
        return req, extensions, (dict(task_extensions) if task_extensions else None), merged_named

    if batch_config_path is not None:
        req_inputs["batch_config_path"] = str(Path(batch_config_path).expanduser())
    if config_path is not None:
        req_inputs["config_path"] = str(Path(config_path).expanduser())
    if seeds is not None:
        req_inputs["seeds"] = seeds if isinstance(seeds, str) else list(seeds)

    req_cfg: dict[str, Any] = {}
    if batch_config is not None:
        req_cfg = copy.deepcopy(dict(batch_config))
    elif config is not None:
        req_cfg = copy.deepcopy(dict(config))

    cfg_for_inspect = _try_load_config_dict(config_path, config) if (config_path or config) else None
    use_opt, use_eval = _detect_sbp_loss_usage(cfg_for_inspect, ov) if cfg_for_inspect is not None else (False, False)
    merged_ext = _merge_single_extensions(extensions, req_inputs, bind_opt_sbp=use_opt, bind_eval_sbp=use_eval)

    probed_tasks = _probe_batch_tasks_for_sbp(
        has_batch_spec=(batch_config_path is not None or batch_config is not None),
        has_any_spec=(has_explicit_source or seeds is not None),
        req_inputs=req_inputs,
        req_cfg=req_cfg,
        ov=ov,
    )
    merged_task_ext = _merge_batch_task_sbp_extensions(
        probed_tasks,
        request_overrides=ov,
        inputs=req_inputs,
        extensions=merged_ext,
        task_extensions=task_extensions,
    )
    req = Request(operation=operation, version=SCHEMA_VERSION, inputs=req_inputs, config=req_cfg, overrides=ov)
    return req, merged_ext, merged_task_ext, merged_named


def batch(
    *,
    output_dir: str | Path,
    batch_config_path: str | Path | None = None,
    batch_config: Mapping[str, Any] | None = None,
    config_path: str | Path | None = None,
    config: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | str | None = None,
    resume_mode: str | None = None,
    continue_on_error: bool | None = None,
    retry_failed: bool | None = None,
    overrides: Mapping[str, Any] | Sequence[str] | None = None,
    weights_path: str | Path | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    task_extensions: Mapping[str, ExtensionBindings] | None = None,
    named_extensions: Mapping[str, ExtensionBindings] | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_task_event: Callable[[str, Mapping[str, Any]], None] | None = None,
) -> Receipt:
    """Execute or resume a batch queue via ``hallucination_lab.api.batch``."""
    req_inputs = dict(inputs or {})
    req_inputs["output_dir"] = str(Path(output_dir).expanduser())
    if resume_mode is not None:
        req_inputs["resume_mode"] = resume_mode
    if continue_on_error is not None:
        req_inputs["continue_on_error"] = continue_on_error
    if retry_failed is not None:
        req_inputs["retry_failed"] = retry_failed

    req, merged_ext, merged_task_ext, merged_named = _prepare_batch_call(
        operation="batch",
        batch_config_path=batch_config_path,
        batch_config=batch_config,
        config_path=config_path,
        config=config,
        seeds=seeds,
        overrides=overrides,
        weights_path=weights_path,
        inputs=req_inputs,
        extensions=extensions,
        task_extensions=task_extensions,
        named_extensions=named_extensions,
    )
    return engine_api.batch(
        req,
        extensions=merged_ext,
        task_extensions=merged_task_ext,
        named_extensions=merged_named,
        adapter=adapter,
        on_task_event=on_task_event,
    )


def resume(
    *,
    output_dir: str | Path,
    run_dir: str | Path | None = None,
    snapshot_ref: str | Path | None = None,
    snapshot_id: str | None = None,
    inputs: Mapping[str, Any] | None = None,
    extensions: ExtensionBindings | None = None,
    adapter: AF3AdapterProtocol | None = None,
    on_run_started: Callable[[str, Path], None] | None = None,
) -> Receipt:
    """Resume a run from a confirmed snapshot via ``hallucination_lab.api.resume``."""
    req_inputs = dict(inputs or {})
    req_inputs["output_dir"] = str(Path(output_dir).expanduser())
    if run_dir is not None:
        req_inputs["run_dir"] = str(Path(run_dir).expanduser())
    if snapshot_ref is not None:
        req_inputs["snapshot_ref"] = str(Path(snapshot_ref).expanduser())
    if snapshot_id is not None:
        req_inputs["snapshot_id"] = snapshot_id
    use_opt, use_eval = _detect_snapshot_sbp_loss(
        run_dir=req_inputs.get("run_dir"), snapshot_ref=req_inputs.get("snapshot_ref")
    )
    merged_ext = _merge_single_extensions(extensions, req_inputs, bind_opt_sbp=use_opt, bind_eval_sbp=use_eval)
    req = Request(operation="resume", version=SCHEMA_VERSION, inputs=req_inputs)
    return engine_api.resume(req, extensions=merged_ext, adapter=adapter, on_run_started=on_run_started)


def status(*, run_dir: str | Path) -> Receipt:
    return engine_api.status(Request(operation="status", version=SCHEMA_VERSION, inputs={"run_dir": str(Path(run_dir).expanduser())}))


def checkpoint(*, run_dir: str | Path) -> Receipt:
    return engine_api.checkpoint(Request(operation="checkpoint", version=SCHEMA_VERSION, inputs={"run_dir": str(Path(run_dir).expanduser())}))


def stop(*, run_dir: str | Path) -> Receipt:
    return engine_api.stop(Request(operation="stop", version=SCHEMA_VERSION, inputs={"run_dir": str(Path(run_dir).expanduser())}))


def export(*, run_dir: str | Path, output_dir: str | Path, format: str = "json") -> Receipt:
    return engine_api.export(
        Request(
            operation="export",
            version=SCHEMA_VERSION,
            inputs={
                "run_dir": str(Path(run_dir).expanduser()),
                "output_dir": str(Path(output_dir).expanduser()),
                "format": format,
            },
        )
    )
