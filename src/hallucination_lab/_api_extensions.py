"""Explicit local extension loading, cross-process locatability, and identity verification.

Standalone subsystem extracted from ``api.py``. Resolves ``opt_loss``,
``eval_loss``, and ``optimizer`` exclusively from explicit caller bindings or
``pkg.mod:attr`` locators — never executing code from config files.

Dependencies: stdlib, ``contracts``, and ``_api_inputs`` (core loss/optimizer
validators are imported lazily on use; zero eager JAX/NumPy/AF3 imports).
"""

from __future__ import annotations

import functools
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import types
from types import MappingProxyType
from typing import Any, Literal, Mapping, Sequence

from hallucination_lab._api_inputs import (
    _contract_err,
    _integrity_err,
    _thaw_api,
    _usage_err,
)
from hallucination_lab.contracts import (
    Diagnostic,
    ErrorCode,
    ExtensionBindings,
    ExtensionIdentity,
    ExtensionRef,
    HallucinationLabError,
    LossMetadata,
    LossProtocol,
    OptimizerMetadata,
    OptimizerProtocol,
    canonical_typed_json_equal,
)

_BUILTIN_OPTIMIZER_LOCATORS: Mapping[str, str] = MappingProxyType({
    "hallucination_lab.sgd": "hallucination_lab.core.optimizer:SGDOptimizer",
    "hallucination_lab.adam": "hallucination_lab.core.optimizer:AdamOptimizer",
})


def _coerce_extension_ref(val: Any, field: str) -> ExtensionRef:
    if isinstance(val, ExtensionRef):
        return val
    if isinstance(val, str):
        try:
            return ExtensionRef(val)
        except ValueError as exc:
            raise _usage_err(
                field,
                f"Invalid extension locator syntax for {field!r}; expected 'pkg.mod:attr'.",
            ) from exc
    raise _usage_err(field, f"Extension locator {field!r} must be an ExtensionRef or 'pkg.mod:attr' string.")


# ---------------------------------------------------------------------------
# Explicit Local Extension Resolution & Strict Verification
# ---------------------------------------------------------------------------

def _merge_extension_provider(
    *,
    role: Literal["opt_loss", "eval_loss", "optimizer"],
    bindings: ExtensionBindings | None,
    inputs: Mapping[str, Any],
    input_key: str,
) -> Any:
    """Merge Python ``ExtensionBindings`` with ``inputs[input_key]`` (rejecting conflicts)."""
    if bindings is not None and not isinstance(bindings, ExtensionBindings):
        raise _usage_err("extensions", f"extensions must be ExtensionBindings or None, got {type(bindings).__name__}.")
    b_val = getattr(bindings, role, None) if bindings is not None else None
    i_val = inputs.get(input_key)
    if i_val is not None:
        i_ref = _coerce_extension_ref(i_val, f"inputs.{input_key}")
    else:
        i_ref = None

    b_coerced: Any = b_val
    if isinstance(b_val, str):
        b_coerced = _coerce_extension_ref(b_val, f"extensions.{role}")

    if b_coerced is not None and i_ref is not None:
        if isinstance(b_coerced, ExtensionRef) and b_coerced.spec == i_ref.spec:
            return i_ref
        raise _usage_err(
            f"inputs.{input_key}",
            f"Conflicting extension providers supplied for {role!r} via both extensions and inputs.{input_key}.",
        )
    if b_coerced is not None:
        return b_coerced
    return i_ref


def _find_independent_module_spec(
    name: str,
    search_path: list[str] | None,
) -> Any:
    """Resolve a module spec along normal local lookup paths without consulting sys.modules."""
    import importlib.machinery  # noqa: PLC0415

    try:
        spec = importlib.machinery.PathFinder.find_spec(name, search_path)
    except Exception:
        spec = None
    if spec is not None:
        return spec

    for finder in sys.meta_path:
        if finder is importlib.machinery.PathFinder:
            continue
        find_spec = getattr(finder, "find_spec", None)
        if not callable(find_spec):
            continue
        try:
            spec = find_spec(name, search_path, None)
        except TypeError:
            try:
                spec = find_spec(name, search_path)
            except Exception:
                spec = None
        except Exception:
            spec = None
        if spec is not None:
            return spec
    return None


def _specs_match_independent_origin(
    found_spec: Any,
    loaded_spec: Any,
    *,
    allow_namespace: bool,
) -> bool:
    """Verify that a loaded ModuleSpec matches an independently discovered spec on local paths."""
    import importlib.machinery  # noqa: PLC0415

    if found_spec is None or loaded_spec is None:
        return False
    if getattr(found_spec, "name", None) != getattr(loaded_spec, "name", None):
        return False
    found_origin = getattr(found_spec, "origin", None)
    loaded_origin = getattr(loaded_spec, "origin", None)

    if found_origin is None or found_origin == "namespace":
        if not allow_namespace:
            return False
        if loaded_origin not in (None, "namespace"):
            return False
        found_locs = getattr(found_spec, "submodule_search_locations", None)
        if found_locs is None:
            return False
        found_loc_list = [str(p) for p in found_locs]
        if not found_loc_list:
            return False
        loaded_locs = getattr(loaded_spec, "submodule_search_locations", None)
        if loaded_locs is not None:
            try:
                f_set = {Path(p).resolve() for p in found_loc_list}
                l_set = {Path(str(p)).resolve() for p in loaded_locs}
            except OSError:
                return False
            if not l_set or not (f_set & l_set):
                return False
        return True

    if found_origin in ("built-in", "frozen"):
        return (
            loaded_origin == found_origin
            and getattr(found_spec, "loader", None) is not None
            and getattr(loaded_spec, "loader", None) is not None
        )

    if not isinstance(found_origin, str) or not found_origin:
        return False
    if not isinstance(loaded_origin, str) or loaded_origin in ("", "built-in", "frozen", "namespace"):
        return False
    found_loader = getattr(found_spec, "loader", None)
    loaded_loader = getattr(loaded_spec, "loader", None)
    if found_loader is None or loaded_loader is None:
        return False
    try:
        p_found = Path(found_origin).resolve()
        p_loaded = Path(loaded_origin).resolve()
    except OSError:
        return False
    if p_found != p_loaded:
        return False
    file_loaders = (
        importlib.machinery.SourceFileLoader,
        importlib.machinery.SourcelessFileLoader,
        importlib.machinery.ExtensionFileLoader,
    )
    if isinstance(found_loader, file_loaders) and not p_found.is_file():
        return False
    return True


def _is_module_cross_process_locatable(module_name: str, mod: Any) -> bool:
    """Return True iff ``module_name`` resolves independently along local lookup paths."""
    if not isinstance(module_name, str) or not module_name:
        return False
    if module_name == "__main__" or module_name.startswith("__main__."):
        return False
    mod_spec = getattr(mod, "__spec__", None)
    if mod_spec is None or getattr(mod_spec, "name", None) != module_name:
        return False
    parts = module_name.split(".")
    if any(not p for p in parts):
        return False
    search_path: list[str] | None = None
    for i in range(len(parts)):
        prefix = ".".join(parts[: i + 1])
        is_leaf = i == len(parts) - 1
        found_spec = _find_independent_module_spec(prefix, search_path)
        if found_spec is None:
            return False
        if not is_leaf:
            locs = getattr(found_spec, "submodule_search_locations", None)
            if locs is None:
                return False
            loc_list = [str(p) for p in locs]
            if not loc_list:
                return False
            parent_mod = sys.modules.get(prefix)
            if parent_mod is not None:
                parent_spec = getattr(parent_mod, "__spec__", None)
                if not _specs_match_independent_origin(found_spec, parent_spec, allow_namespace=True):
                    return False
            search_path = loc_list
        else:
            return _specs_match_independent_origin(found_spec, mod_spec, allow_namespace=False)
    return False


_CLEAN_LOCATOR_PROBE_TIMEOUT_S: float = 15.0
_CLEAN_LOCATOR_PROBE_SCRIPT: str = (
    "import functools, importlib, json, pathlib, sys, types\n"
    "_orig_out = sys.stdout\n"
    "sys.stdout = sys.stderr\n"
    "payload = json.loads(sys.stdin.read())\n"
    "sys.path[:] = payload['sys_path']\n"
    "sys.path_importer_cache.clear()\n"
    "importlib.invalidate_caches()\n"
    "specs = payload['specs']\n"
    "out = {}\n"
    "for spec_str in specs:\n"
    "    mod_name, attr_path = spec_str.split(':', 1)\n"
    "    try:\n"
    "        mod = importlib.import_module(mod_name)\n"
    "        ms = getattr(mod, '__spec__', None)\n"
    "        origin = getattr(ms, 'origin', None)\n"
    "        if isinstance(origin, str) and origin not in ('built-in', 'frozen', 'namespace'):\n"
    "            origin = str(pathlib.Path(origin).resolve())\n"
    "        elif origin not in ('built-in', 'frozen'):\n"
    "            origin = None\n"
    "        obj = mod\n"
    "        for part in attr_path.split('.'):\n"
    "            obj = getattr(obj, part)\n"
    "        kind = ('module' if isinstance(obj, types.ModuleType) else "
    "('type' if isinstance(obj, type) else ('callable' if callable(obj) else 'instance')))\n"
    "        fn_mod = getattr(obj, '__module__', None)\n"
    "        fn_qn = getattr(obj, '__qualname__', None)\n"
    "        p_mod = getattr(obj.func, '__module__', None) if isinstance(obj, functools.partial) else None\n"
    "        p_qn = getattr(obj.func, '__qualname__', None) if isinstance(obj, functools.partial) else None\n"
    "        out[spec_str] = {\n"
    "            'ok': True,\n"
    "            'origin': origin,\n"
    "            'kind': kind,\n"
    "            'module': fn_mod if isinstance(fn_mod, str) else None,\n"
    "            'qualname': fn_qn if isinstance(fn_qn, str) else None,\n"
    "            'type_module': type(obj).__module__,\n"
    "            'type_qualname': type(obj).__qualname__,\n"
    "            'partial_module': p_mod if isinstance(p_mod, str) else None,\n"
    "            'partial_qualname': p_qn if isinstance(p_qn, str) else None,\n"
    "        }\n"
    "    except Exception as exc:\n"
    "        out[spec_str] = {'ok': False, 'error_type': type(exc).__name__}\n"
    "print(json.dumps(out), file=_orig_out, flush=True)\n"
)


def _extract_target_locator_descriptor(mod: Any, target: Any) -> dict[str, Any]:
    """Build compact stable descriptor for parent vs clean-subprocess locator comparison."""
    ms = getattr(mod, "__spec__", None)
    origin = getattr(ms, "origin", None)
    if isinstance(origin, str) and origin not in ("built-in", "frozen", "namespace"):
        try:
            origin = str(Path(origin).resolve())
        except OSError:
            origin = None
    elif origin not in ("built-in", "frozen"):
        origin = None
    kind = (
        "module"
        if isinstance(target, types.ModuleType)
        else ("type" if isinstance(target, type) else ("callable" if callable(target) else "instance"))
    )
    fn_mod = getattr(target, "__module__", None)
    fn_qn = getattr(target, "__qualname__", None)
    p_mod = getattr(target.func, "__module__", None) if isinstance(target, functools.partial) else None
    p_qn = getattr(target.func, "__qualname__", None) if isinstance(target, functools.partial) else None
    return {
        "ok": True,
        "origin": origin,
        "kind": kind,
        "module": fn_mod if isinstance(fn_mod, str) else None,
        "qualname": fn_qn if isinstance(fn_qn, str) else None,
        "type_module": type(target).__module__,
        "type_qualname": type(target).__qualname__,
        "partial_module": p_mod if isinstance(p_mod, str) else None,
        "partial_qualname": p_qn if isinstance(p_qn, str) else None,
    }


def _should_probe_extension_module(module_name: str) -> bool:
    """Cheap pre-filter rejecting only obviously non-locatable module names before batch probe.

    Avoids multi-level ``PathFinder.find_spec`` traversal (whose ``_NamespacePath`` raises
    ``KeyError`` on nested PEP 420 namespace packages before parent modules are in
    ``sys.modules``). The clean child subprocess is authoritative for nested package,
    PEP 420 namespace, module, and attribute-chain verification.
    """
    if not isinstance(module_name, str) or not module_name:
        return False
    if module_name == "__main__" or module_name.startswith("__main__."):
        return False
    parts = module_name.split(".")
    if any(not p for p in parts):
        return False
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        loaded_spec = getattr(loaded, "__spec__", None)
        if loaded_spec is None or getattr(loaded_spec, "name", None) != module_name:
            return False
    # Top-level name has no parent module, so find_spec never consults sys.modules for parent
    # namespace __path__, while still skipping subprocesses for isolated top-level aliases.
    if _find_independent_module_spec(parts[0], None) is None:
        return False
    return True


def _collect_normalized_sys_path() -> list[str]:
    """Normalize parent ``sys.path`` string entries in exact original order.

    Resolves ``""`` to parent ``cwd`` ONLY when ``""`` is actually present in parent ``sys.path``,
    absolutizes relative entries against parent ``cwd``, and preserves full ordering across stdlib,
    ``site-packages``, and post-``site-packages`` entries without dropping or elevating paths.
    """
    cwd = os.getcwd()
    seen: set[str] = set()
    out: list[str] = []
    for entry in sys.path:
        if not isinstance(entry, str) or "\x00" in entry:
            continue
        try:
            os.fsencode(entry)
        except (UnicodeEncodeError, ValueError):
            continue
        if entry == "":
            norm = os.path.abspath(cwd)
        elif os.path.isabs(entry):
            norm = os.path.abspath(entry)
        else:
            norm = os.path.abspath(os.path.join(cwd, entry))
        if norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def _probe_extension_refs_in_clean_subprocess(
    refs: Sequence[ExtensionRef],
) -> dict[str, dict[str, Any]]:
    """Verify explicit ExtensionRef attribute chains in a single clean child process (no sys.modules copy).

    Uses ``-P`` so ``-c`` never spuriously injects ``cwd`` at ``sys.path[0]``, passes the parent's
    normalized ``sys.path`` in exact original order via JSON payload, inherits caller environment
    and ``cwd`` verbatim (only setting ``PYTHONDONTWRITEBYTECODE=1``, no forced CPU override, no
    ``PYTHONPATH`` rewrite), does not cache across requests, and never invokes constructors.
    """
    unique_specs: list[str] = []
    seen: set[str] = set()
    for r in refs:
        if r.spec not in seen and _should_probe_extension_module(r.module_name):
            seen.add(r.spec)
            unique_specs.append(r.spec)
    if not unique_specs:
        return {}
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    probe_payload = {
        "sys_path": _collect_normalized_sys_path(),
        "specs": unique_specs,
    }
    try:
        proc = subprocess.run(
            [sys.executable, "-P", "-c", _CLEAN_LOCATOR_PROBE_SCRIPT],
            input=json.dumps(probe_payload),
            cwd=os.getcwd(),
            env=env,
            capture_output=True,
            text=True,
            timeout=_CLEAN_LOCATOR_PROBE_TIMEOUT_S,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return {s: {"ok": False, "error_type": "ProbeError"} for s in unique_specs}
    if proc.returncode != 0:
        return {s: {"ok": False, "error_type": "ProbeNonZeroExit"} for s in unique_specs}
    try:
        parsed = json.loads(proc.stdout.strip())
    except (json.JSONDecodeError, ValueError):
        return {s: {"ok": False, "error_type": "ProbeDecodeError"} for s in unique_specs}
    if not isinstance(parsed, dict):
        return {s: {"ok": False, "error_type": "ProbeFormatError"} for s in unique_specs}
    out: dict[str, dict[str, Any]] = {}
    for s in unique_specs:
        entry = parsed.get(s)
        out[s] = entry if isinstance(entry, dict) else {"ok": False, "error_type": "ProbeMissing"}
    return out


def _import_and_instantiate_ref(
    ref: ExtensionRef,
    *,
    params: Mapping[str, Any],
    role: Literal["opt_loss", "eval_loss", "optimizer"],
    probe_results: Mapping[str, Mapping[str, Any]] | None = None,
) -> tuple[Any, bool]:
    """Import explicit local ``pkg.mod:attr`` (no auto-scan, no remote fetch) and instantiate with ``**params``."""
    try:
        mod = importlib.import_module(ref.module_name)
    except Exception as exc:
        raise _contract_err(
            f"extensions.{role}",
            f"Failed to import extension module for {role!r}: {type(exc).__name__}.",
            phase="extensions.import",
        ) from exc
    target: Any = mod
    target_chain: list[Any] = []
    for part in ref.attr_path.split("."):
        if not hasattr(target, part):
            raise _contract_err(
                f"extensions.{role}",
                f"Extension symbol for {role!r} not found in imported module.",
                phase="extensions.import",
            )
        target = getattr(target, part)
        target_chain.append(target)
    def _is_main_mod(name: Any) -> bool:
        return isinstance(name, str) and (name == "__main__" or name.startswith("__main__."))

    mod_spec = getattr(mod, "__spec__", None)
    is_locatable = (
        isinstance(ref.module_name, str)
        and bool(ref.module_name)
        and not _is_main_mod(ref.module_name)
        and mod_spec is not None
        and getattr(mod_spec, "name", None) == ref.module_name
        and not any(
            isinstance(obj, types.ModuleType) and _is_main_mod(getattr(obj, "__name__", None))
            for obj in target_chain
        )
    )
    if is_locatable:
        parent_desc = _extract_target_locator_descriptor(mod, target)
        if (
            parent_desc.get("origin") is None
            or _is_main_mod(parent_desc.get("module"))
            or _is_main_mod(parent_desc.get("type_module"))
            or _is_main_mod(parent_desc.get("partial_module"))
        ):
            is_locatable = False
        else:
            res_map = (
                _probe_extension_refs_in_clean_subprocess([ref])
                if probe_results is None
                else probe_results
            )
            child_desc = res_map.get(ref.spec)
            if (
                not isinstance(child_desc, Mapping)
                or child_desc.get("ok") is not True
                or child_desc.get("origin") is None
                or dict(child_desc) != parent_desc
            ):
                is_locatable = False

    # Distinguish already-instantiated protocol objects from factories / classes
    is_live_loss = hasattr(target, "metadata") and callable(getattr(target, "compute", None)) and not isinstance(target, type)
    is_live_opt = (
        hasattr(target, "metadata")
        and callable(getattr(target, "init", None))
        and callable(getattr(target, "step", None))
        and not isinstance(target, type)
    )
    if (role in ("opt_loss", "eval_loss") and is_live_loss) or (role == "optimizer" and is_live_opt):
        return target, is_locatable

    if not callable(target):
        raise _contract_err(
            f"extensions.{role}",
            f"Extension target for {role!r} is neither a protocol instance nor callable.",
            phase="extensions.instantiate",
        )
    try:
        return target(**_thaw_api(params)), is_locatable
    except HallucinationLabError:
        raise
    except Exception as exc:
        raise _contract_err(
            f"extensions.{role}",
            f"Failed to instantiate extension {role!r} with declared params: {type(exc).__name__}.",
            phase="extensions.instantiate",
        ) from exc


def _verify_and_build_loss_identity(
    instance: Any,
    *,
    role: Literal["opt_loss", "eval_loss"],
    cfg: Mapping[str, Any],
    locator: str | None,
    cross_process_locatable: bool,
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
) -> tuple[LossProtocol, ExtensionIdentity]:
    from hallucination_lab.core.engine import validate_opt_loss_for_optimization  # noqa: PLC0415
    from hallucination_lab.core.loss import validate_loss_protocol  # noqa: PLC0415

    meta: LossMetadata = validate_loss_protocol(instance)
    if role == "opt_loss":
        validate_opt_loss_for_optimization(instance, phase="extensions.verify")

    cfg_id = str(cfg["id"])
    cfg_ver = str(cfg["version"])
    cfg_params = _thaw_api(cfg.get("params", {}))
    meta_params = _thaw_api(meta.params)

    err_fn = _integrity_err if mismatch_code == ErrorCode.INTEGRITY else _contract_err
    if meta.loss_id != cfg_id:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.id",
            f"Resolved {role} metadata.loss_id disagrees with configured id.",
            phase="extensions.verify",
        )
    if meta.loss_version != cfg_ver:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.version",
            f"Resolved {role} metadata.loss_version disagrees with configured version.",
            phase="extensions.verify",
        )
    if not canonical_typed_json_equal(meta_params, cfg_params):
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.params",
            f"Resolved {role} metadata.params disagrees with configured params.",
            phase="extensions.verify",
        )
    if cfg.get("direction") is not None and meta.direction != cfg["direction"]:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.direction",
            f"Resolved {role} metadata.direction disagrees with configured direction.",
            phase="extensions.verify",
        )
    if cfg.get("comparability_scope") is not None and meta.comparability_scope != cfg["comparability_scope"]:
        raise err_fn(
            f"{'loss' if role == 'opt_loss' else 'eval.loss'}.comparability_scope",
            f"Resolved {role} metadata.comparability_scope disagrees with configured comparability_scope.",
            phase="extensions.verify",
        )

    try:
        ident = ExtensionIdentity(
            role=role,
            extension_id=meta.loss_id,
            extension_version=meta.loss_version,
            params=meta_params,
            cross_process_locatable=cross_process_locatable,
            locator=locator if cross_process_locatable else None,
            direction=meta.direction,
            comparability_scope=meta.comparability_scope,
            term_descriptions=dict(meta.term_descriptions),
        )
    except (TypeError, ValueError) as exc:
        raise err_fn(
            f"extensions.{role}",
            f"Resolved {role} metadata failed extension identity contract validation.",
            phase="extensions.verify",
        ) from exc
    return instance, ident


def _is_loaded_builtin_optimizer_instance(inst: Any, opt_id: Any) -> bool:
    """Return True iff ``inst`` is an exact already-loaded built-in optimizer instance (zero new imports)."""
    opt_mod = sys.modules.get("hallucination_lab.core.optimizer")
    if opt_mod is None:
        return False
    if opt_id == "hallucination_lab.sgd":
        cls = getattr(opt_mod, "SGDOptimizer", None)
        return cls is not None and type(inst) is cls
    if opt_id == "hallucination_lab.adam":
        cls = getattr(opt_mod, "AdamOptimizer", None)
        return cls is not None and type(inst) is cls
    return False


def _verify_and_build_optimizer_identity(
    instance: Any,
    *,
    opt_cfg: Mapping[str, Any],
    opt_id: str,
    opt_ver: str,
    opt_params: Mapping[str, Any],
    locator: str | None,
    cross_process_locatable: bool,
    mismatch_code: ErrorCode = ErrorCode.CONTRACT,
) -> tuple[OptimizerProtocol, ExtensionIdentity]:
    """Validate an optimizer instance against protocol and declared config metadata."""
    from hallucination_lab.core.optimizer import validate_optimizer_protocol  # noqa: PLC0415

    opt_meta: OptimizerMetadata = validate_optimizer_protocol(instance)
    opt_err_fn = _integrity_err if mismatch_code == ErrorCode.INTEGRITY else _contract_err
    if opt_meta.optimizer_id != opt_id:
        raise opt_err_fn(
            "optimizer.id",
            "Resolved optimizer metadata.optimizer_id disagrees with configured id.",
            phase="extensions.verify",
        )
    if opt_meta.optimizer_version != opt_ver:
        raise opt_err_fn(
            "optimizer.version",
            "Resolved optimizer metadata.optimizer_version disagrees with configured version.",
            phase="extensions.verify",
        )
    if not canonical_typed_json_equal(opt_meta.params, opt_params):
        raise opt_err_fn(
            "optimizer.params",
            "Resolved optimizer metadata.params disagrees with configured params.",
            phase="extensions.verify",
        )
    if type(opt_meta.state_version) is not int or opt_meta.state_version < 1:
        raise opt_err_fn(
            "optimizer.state_version",
            "Resolved optimizer metadata.state_version must be an integer >= 1 (not bool).",
            phase="extensions.verify",
        )
    if opt_cfg.get("state_version") is not None and (
        type(opt_cfg["state_version"]) is not int or opt_meta.state_version != opt_cfg["state_version"]
    ):
        raise opt_err_fn(
            "optimizer.state_version",
            "Resolved optimizer metadata.state_version disagrees with configured state_version.",
            phase="extensions.verify",
        )
    if not isinstance(opt_meta.restore_compatibility, str) or not opt_meta.restore_compatibility.strip():
        raise opt_err_fn(
            "optimizer.restore_compatibility",
            "Resolved optimizer metadata.restore_compatibility must be a non-empty string.",
            phase="extensions.verify",
        )
    if (
        opt_cfg.get("restore_compatibility") is not None
        and opt_meta.restore_compatibility != opt_cfg["restore_compatibility"]
    ):
        raise opt_err_fn(
            "optimizer.restore_compatibility",
            "Resolved optimizer metadata.restore_compatibility disagrees with configured restore_compatibility.",
            phase="extensions.verify",
        )

    try:
        opt_ident = ExtensionIdentity(
            role="optimizer",
            extension_id=opt_meta.optimizer_id,
            extension_version=opt_meta.optimizer_version,
            params=_thaw_api(opt_meta.params),
            cross_process_locatable=cross_process_locatable,
            locator=locator if cross_process_locatable else None,
            state_version=opt_meta.state_version,
            restore_compatibility=opt_meta.restore_compatibility,
        )
    except (TypeError, ValueError) as exc:
        raise opt_err_fn(
            "extensions.optimizer",
            "Resolved optimizer metadata failed extension identity contract validation.",
            phase="extensions.verify",
        ) from exc
    return instance, opt_ident


def _resolve_extensions(
    *,
    effective_cfg: Mapping[str, Any],
    inputs: Mapping[str, Any],
    bindings: ExtensionBindings | None,
    need_opt_loss: bool,
    need_optimizer: bool,
    require_cross_process_locatable: bool = False,
) -> tuple[
    LossProtocol | None,
    LossProtocol,
    OptimizerProtocol | None,
    dict[str, ExtensionIdentity],
    bool,
    tuple[str, ...],
]:
    """Resolve and strictly verify opt_loss, eval_loss, and optimizer."""
    # 0. Collect request usage provider/syntax/conflict errors across all roles in lexical order (direct callers).
    usage_errs: list[tuple[str, Diagnostic]] = []
    valid_bindings: ExtensionBindings | None = bindings if isinstance(bindings, ExtensionBindings) else None
    if bindings is not None and valid_bindings is None:
        usage_errs.append((
            "extensions",
            _usage_err(
                "extensions",
                f"extensions must be ExtensionBindings or None, got {type(bindings).__name__}.",
            ).diagnostic,
        ))
    merged_provs: dict[str, Any] = {}
    for role_name, in_key in (
        ("eval_loss", "eval_loss_impl"),
        ("opt_loss", "loss_impl"),
        ("optimizer", "optimizer_impl"),
    ):
        try:
            merged_provs[role_name] = _merge_extension_provider(
                role=role_name,  # type: ignore[arg-type]
                bindings=valid_bindings,
                inputs=inputs,
                input_key=in_key,
            )
        except HallucinationLabError as exc:
            usage_errs.append((exc.diagnostic.field or f"inputs.{in_key}", exc.diagnostic))
    if usage_errs:
        usage_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        raise HallucinationLabError(usage_errs[0][1])

    opt_loss_prov = merged_provs["opt_loss"]
    eval_loss_prov = merged_provs["eval_loss"]
    opt_prov = merged_provs["optimizer"]

    identities: dict[str, ExtensionIdentity] = {}
    non_resumable_reasons: list[str] = []
    mismatch_code = ErrorCode.INTEGRITY if require_cross_process_locatable else ErrorCode.CONTRACT

    loss_cfg = effective_cfg.get("loss")
    eval_section = effective_cfg.get("eval")
    eval_loss_cfg_explicit = eval_section.get("loss") if isinstance(eval_section, Mapping) else None
    eval_loss_cfg = eval_loss_cfg_explicit if eval_loss_cfg_explicit is not None else loss_cfg
    opt_cfg = effective_cfg.get("optimizer")

    # 1. Host-side declaration, missing-implementation, and in-process-instance precheck (no imports or probes).
    resolve_errs: list[tuple[str, Diagnostic]] = []
    if need_opt_loss:
        if not isinstance(loss_cfg, Mapping):
            resolve_errs.append((
                "loss",
                _contract_err(
                    "loss",
                    "Optimization requires a [loss] configuration section.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif opt_loss_prov is None:
            resolve_errs.append((
                "loss",
                _contract_err(
                    "loss",
                    "Optimization requires an explicit local Loss implementation (--loss-impl or ExtensionBindings.opt_loss).",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif require_cross_process_locatable and not isinstance(opt_loss_prov, ExtensionRef):
            resolve_errs.append((
                "extensions.opt_loss",
                _contract_err(
                    "extensions.opt_loss",
                    "In-process-only opt_loss instance cannot be used for cross-process resume; supply ExtensionRef / --loss-impl.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))

    if eval_loss_cfg_explicit is not None:
        # Explicit [eval.loss] is independent of opt_loss.
        if not isinstance(eval_loss_cfg_explicit, Mapping):
            resolve_errs.append((
                "eval.loss",
                _contract_err(
                    "eval.loss",
                    "Evaluation requires a [loss] or [eval.loss] configuration section.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif eval_loss_prov is None:
            resolve_errs.append((
                "eval.loss",
                _contract_err(
                    "eval.loss",
                    "Evaluation requires an explicit local Loss implementation (--eval-loss-impl / --loss-impl or ExtensionBindings).",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        elif require_cross_process_locatable and not isinstance(eval_loss_prov, ExtensionRef):
            resolve_errs.append((
                "extensions.eval_loss",
                _contract_err(
                    "extensions.eval_loss",
                    "In-process-only eval_loss instance cannot be used for cross-process resume; supply ExtensionRef / --eval-loss-impl.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
    else:
        # Default reuse of [loss] / opt_loss when [eval.loss] is omitted.
        if not isinstance(loss_cfg, Mapping):
            if not need_opt_loss:
                resolve_errs.append((
                    "eval.loss",
                    _contract_err(
                        "eval.loss",
                        "Evaluation requires a [loss] or [eval.loss] configuration section.",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))
        elif eval_loss_prov is not None:
            if require_cross_process_locatable and not isinstance(eval_loss_prov, ExtensionRef):
                resolve_errs.append((
                    "extensions.eval_loss",
                    _contract_err(
                        "extensions.eval_loss",
                        "In-process-only eval_loss instance cannot be used for cross-process resume; supply ExtensionRef / --eval-loss-impl.",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))
        elif not need_opt_loss:
            if opt_loss_prov is None:
                resolve_errs.append((
                    "eval.loss",
                    _contract_err(
                        "eval.loss",
                        "Evaluation requires an explicit local Loss implementation (--eval-loss-impl / --loss-impl or ExtensionBindings).",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))
            elif require_cross_process_locatable and not isinstance(opt_loss_prov, ExtensionRef):
                resolve_errs.append((
                    "extensions.eval_loss",
                    _contract_err(
                        "extensions.eval_loss",
                        "In-process-only eval_loss instance cannot be used for cross-process resume.",
                        phase="extensions.resolve",
                    ).diagnostic,
                ))

    if need_optimizer:
        if not isinstance(opt_cfg, Mapping):
            resolve_errs.append((
                "optimizer",
                _contract_err(
                    "optimizer",
                    "Optimization requires an [optimizer] configuration section.",
                    phase="extensions.resolve",
                ).diagnostic,
            ))
        else:
            opt_id_raw = opt_cfg.get("id")
            if opt_prov is None:
                if opt_id_raw not in ("hallucination_lab.sgd", "hallucination_lab.adam"):
                    resolve_errs.append((
                        "optimizer",
                        _contract_err(
                            "optimizer",
                            "Custom optimizer requires an explicit local implementation (--optimizer-impl or ExtensionBindings.optimizer).",
                            phase="extensions.resolve",
                        ).diagnostic,
                    ))
            elif require_cross_process_locatable and not isinstance(opt_prov, ExtensionRef):
                if not _is_loaded_builtin_optimizer_instance(opt_prov, opt_id_raw):
                    resolve_errs.append((
                        "extensions.optimizer",
                        _contract_err(
                            "extensions.optimizer",
                            "In-process-only optimizer instance cannot be used for cross-process resume; supply ExtensionRef / --optimizer-impl.",
                            phase="extensions.resolve",
                        ).diagnostic,
                    ))

    if resolve_errs:
        resolve_errs.sort(key=lambda item: (item[0], item[1].field or "", item[1].message))
        raise HallucinationLabError(resolve_errs[0][1])

    # 2. Batch-probe all explicit ExtensionRefs for this request in a single clean subprocess.
    batch_refs: list[ExtensionRef] = []
    if need_opt_loss and isinstance(opt_loss_prov, ExtensionRef):
        batch_refs.append(opt_loss_prov)
    if isinstance(eval_loss_prov, ExtensionRef):
        batch_refs.append(eval_loss_prov)
    elif eval_loss_prov is None and not need_opt_loss and eval_loss_cfg_explicit is None and isinstance(opt_loss_prov, ExtensionRef):
        batch_refs.append(opt_loss_prov)
    if need_optimizer and isinstance(opt_prov, ExtensionRef):
        batch_refs.append(opt_prov)
    probe_results = _probe_extension_refs_in_clean_subprocess(batch_refs)

    def _resolve_single_loss(
        prov: Any,
        cfg_map: Mapping[str, Any],
        role: Literal["opt_loss", "eval_loss"],
    ) -> tuple[LossProtocol, ExtensionIdentity]:
        if isinstance(prov, ExtensionRef):
            inst, is_loc = _import_and_instantiate_ref(
                prov, params=cfg_map.get("params", {}), role=role, probe_results=probe_results
            )
            if not is_loc and require_cross_process_locatable:
                raise _contract_err(
                    f"extensions.{role}",
                    f"In-process-only {role} reference cannot be used for cross-process resume; supply an importable module locator.",
                    phase="extensions.resolve",
                )
            obj, ident = _verify_and_build_loss_identity(
                inst,
                role=role,
                cfg=cfg_map,
                locator=prov.spec if is_loc else None,
                cross_process_locatable=is_loc,
                mismatch_code=mismatch_code,
            )
            if not is_loc:
                non_resumable_reasons.append(f"{role} uses an in-process-only reference without a cross-process locator.")
            return obj, ident
        obj, ident = _verify_and_build_loss_identity(
            prov,
            role=role,
            cfg=cfg_map,
            locator=None,
            cross_process_locatable=False,
            mismatch_code=mismatch_code,
        )
        non_resumable_reasons.append(f"{role} is an in-process-only instance without a cross-process locator.")
        return obj, ident

    # 3. Resolve losses in lexical/dependency order (independent eval_loss before opt_loss; default reuse clones opt_loss).
    opt_loss_obj: LossProtocol | None = None
    opt_loss_ident: ExtensionIdentity | None = None
    eval_loss_obj: LossProtocol
    eval_loss_ident: ExtensionIdentity
    eval_reuses_opt_loss = need_opt_loss and eval_loss_cfg_explicit is None and eval_loss_prov is None

    if eval_reuses_opt_loss:
        assert isinstance(loss_cfg, Mapping)
        opt_loss_obj, opt_loss_ident = _resolve_single_loss(opt_loss_prov, loss_cfg, "opt_loss")
        identities["opt_loss"] = opt_loss_ident
        eval_loss_obj = opt_loss_obj
        eval_loss_ident = ExtensionIdentity(
            role="eval_loss",
            extension_id=opt_loss_ident.extension_id,
            extension_version=opt_loss_ident.extension_version,
            params=dict(opt_loss_ident.params),
            cross_process_locatable=opt_loss_ident.cross_process_locatable,
            locator=opt_loss_ident.locator,
            direction=opt_loss_ident.direction,
            comparability_scope=opt_loss_ident.comparability_scope,
            term_descriptions=(
                None if opt_loss_ident.term_descriptions is None else dict(opt_loss_ident.term_descriptions)
            ),
        )
        identities["eval_loss"] = eval_loss_ident
    else:
        assert isinstance(eval_loss_cfg, Mapping)
        eff_eval_prov = eval_loss_prov if eval_loss_prov is not None else opt_loss_prov
        eval_loss_obj, eval_loss_ident = _resolve_single_loss(eff_eval_prov, eval_loss_cfg, "eval_loss")
        identities["eval_loss"] = eval_loss_ident
        if need_opt_loss:
            assert isinstance(loss_cfg, Mapping)
            opt_loss_obj, opt_loss_ident = _resolve_single_loss(opt_loss_prov, loss_cfg, "opt_loss")
            identities["opt_loss"] = opt_loss_ident

    # 3. Optimizer (if needed)
    optimizer_obj: OptimizerProtocol | None = None
    if need_optimizer:
        from hallucination_lab.core.optimizer import (  # noqa: PLC0415
            AdamOptimizer,
            SGDOptimizer,
        )

        opt_cfg = effective_cfg.get("optimizer")
        if not isinstance(opt_cfg, Mapping):
            raise _contract_err("optimizer", "Optimization requires an [optimizer] configuration section.")
        opt_id = str(opt_cfg["id"])
        opt_ver = str(opt_cfg["version"])
        opt_params = _thaw_api(opt_cfg.get("params", {}))

        if opt_prov is None:
            if opt_id == "hallucination_lab.sgd":
                inst = SGDOptimizer(**opt_params)
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            elif opt_id == "hallucination_lab.adam":
                inst = AdamOptimizer(**opt_params)
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            else:
                raise _contract_err(
                    "optimizer",
                    "Custom optimizer requires an explicit local implementation (--optimizer-impl or ExtensionBindings.optimizer).",
                    phase="extensions.resolve",
                )
        elif isinstance(opt_prov, ExtensionRef):
            inst, is_loc = _import_and_instantiate_ref(
                opt_prov, params=opt_params, role="optimizer", probe_results=probe_results
            )
            if not is_loc and require_cross_process_locatable:
                raise _contract_err(
                    "extensions.optimizer",
                    "In-process-only optimizer reference cannot be used for cross-process resume; supply an importable module locator.",
                    phase="extensions.resolve",
                )
            loc = opt_prov.spec if is_loc else None
            locatable = is_loc
            if not is_loc:
                non_resumable_reasons.append("optimizer uses an in-process-only reference without a cross-process locator.")
        else:
            inst = opt_prov
            if type(inst) is SGDOptimizer and opt_id == "hallucination_lab.sgd":
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            elif type(inst) is AdamOptimizer and opt_id == "hallucination_lab.adam":
                loc = _BUILTIN_OPTIMIZER_LOCATORS[opt_id]
                locatable = True
            else:
                if require_cross_process_locatable:
                    raise _contract_err(
                        "extensions.optimizer",
                        "In-process-only optimizer instance cannot be used for cross-process resume; supply ExtensionRef / --optimizer-impl.",
                        phase="extensions.resolve",
                    )
                loc = None
                locatable = False
                non_resumable_reasons.append("optimizer is an in-process-only instance without a cross-process locator.")

        optimizer_obj, identities["optimizer"] = _verify_and_build_optimizer_identity(
            inst,
            opt_cfg=opt_cfg,
            opt_id=opt_id,
            opt_ver=opt_ver,
            opt_params=opt_params,
            locator=loc,
            cross_process_locatable=locatable,
            mismatch_code=mismatch_code,
        )

    resumable = len(non_resumable_reasons) == 0
    return (
        opt_loss_obj,
        eval_loss_obj,
        optimizer_obj,
        identities,
        resumable,
        tuple(non_resumable_reasons),
    )
