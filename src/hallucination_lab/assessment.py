"""Paired objective measurements under explicitly fixed evaluation conditions.

These measure model objectives, not biological function. Conditions should be
chosen before seeing the results; report every start and every failed pair.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import numpy as np


def _json(value):
    def numpy_value(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(f"Cannot serialize assessment value {type(item).__name__}")
    return json.dumps(value, sort_keys=True, allow_nan=False, default=numpy_value)


def _digest(array):
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def score_hard_candidates(backend, candidates, *, key, controls=None, objective_id=None):
    """Score named snapshots as categorical inputs under one fixed model key.

    Pass a mapping such as {"endpoint": run.state.logits, "best": run.state.best_logits}
    after at least one update. Each distinct one-hot input is evaluated once in
    this call. Labels are preserved and ties keep input order. A training loss
    is never used as the score. The backend must be deterministic at a fixed
    input, key and controls. Set objective_id to identify the caller's objective
    when comparing reports. An evaluation error propagates to the caller.
    """
    from collections.abc import Mapping
    from .backends.common import inputs
    from .steps import _identities

    if not isinstance(candidates, Mapping) or not candidates:
        raise ValueError("Provide a nonempty mapping of named candidate logits")
    if any(not isinstance(name, str) or not name for name in candidates):
        raise ValueError("Each candidate needs a nonempty string label")
    if objective_id is not None and (not isinstance(objective_id, str) or not objective_id.strip()):
        raise ValueError("objective_id must be a nonempty string when supplied")
    metadata = json.loads(_json(backend.metadata))
    hard_controls = {**(controls or {}), "soft": 1.0, "hard": 1.0}
    rows = {}
    unique = {}
    for name, raw in candidates.items():
        values, key, hard_controls = inputs(raw, key, hard_controls, backend.design_length)
        ids = values.argmax(axis=-1)
        hard = np.eye(20, dtype=np.float32)[ids]
        identities = _identities(backend, values, hard_controls)
        if identities != _identities(backend, hard, hard_controls):
            raise ValueError(f"One-hot conversion changes native sequence identity for {name}")
        identity = _digest(hard)
        unique.setdefault(identity, hard)
        rows[name] = {"source_logits_sha256": _digest(values), "hard_input_sha256": identity,
                      "sequences": list(identities)}

    scores = {}
    for identity, hard in unique.items():
        evaluated = backend.evaluate(hard, key.copy(), deepcopy(hard_controls), gradient=False)
        loss = float(evaluated.loss)
        metrics = {k: float(v) for k, v in evaluated.metrics.items()}
        if not np.isfinite(loss) or not all(np.isfinite(v) for v in metrics.values()):
            raise FloatingPointError("Nonfinite hard candidate score")
        scores[identity] = {"loss": loss, "metrics": metrics}
    for row in rows.values():
        row.update(deepcopy(scores[row["hard_input_sha256"]]))
    return {"format": 1, "backend": metadata, "objective_id": objective_id,
            "candidates": rows, "unique_evaluations": len(scores),
            "best": min(rows, key=lambda name: rows[name]["loss"]),
            "key": key.tolist(), "controls": json.loads(_json(hard_controls))}


def paired_evaluate(backend, before_logits, after_logits, *, conditions, output=None):
    """Evaluate both endpoints with identical keys, controls, and backend.

    Each condition is {name: str, key: [uint32, uint32], controls: dict}.
    Ordinary backend exceptions are recorded, not omitted. Always inspect
    ``all_valid`` before using the report. Unexpected interrupts propagate.
    No gradients are requested; AF2's consistent score mode may compute them
    internally. Endpoints are supplied explicitly, never selected from a run.
    ``output`` writes a JSON report exclusively and refuses to overwrite.
    """
    endpoints = {}
    for name, value in (("before", before_logits), ("after", after_logits)):
        array = np.array(value, dtype=np.float32, copy=True)
        if array.shape != (backend.design_length, 20) or not np.isfinite(array).all():
            raise ValueError(f"{name}_logits must be finite [design_length,20]")
        endpoints[name] = array
    # JSON copying freezes the protocol and rejects non-serializable controls.
    protocol = json.loads(_json(list(conditions)))
    if not protocol:
        raise ValueError("At least one evaluation condition is required")
    names = set()
    for condition in protocol:
        if not isinstance(condition, dict) or set(condition) != {"name", "key", "controls"}:
            raise ValueError("Each condition requires exactly name, key, and controls")
        name, key, controls = (condition[k] for k in ("name", "key", "controls"))
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("Condition names must be nonempty and unique")
        names.add(name)
        if (not isinstance(key, list) or len(key) != 2
                or any(type(k) is not int or not 0 <= k < 2**32 for k in key)):
            raise ValueError("Condition key must contain two uint32 integers")
        if not isinstance(controls, dict):
            raise ValueError("Condition controls must be a dictionary")
    destination = Path(output) if output else None
    if destination is not None and destination.exists():
        raise FileExistsError(f"Refusing to overwrite assessment: {destination}")
    metadata = json.loads(_json(backend.metadata))
    report = {
        "format": 1, "interpretation": "model_objective_comparison_not_biological_validation",
        "backend": metadata, "conditions": protocol,
        "protocol_sha256": hashlib.sha256(_json({"backend": metadata,
                                                  "conditions": protocol}).encode()).hexdigest(),
        "endpoint_shape": list(endpoints["before"].shape), "endpoint_dtype": "float32",
        "endpoint_sha256": {name: _digest(value) for name, value in endpoints.items()},
        "pairs": [],
    }
    for condition in protocol:
        pair = {"condition": condition["name"]}
        for name, values in endpoints.items():
            try:
                result = backend.evaluate(values.copy(), np.array(condition["key"], np.uint32),
                                          deepcopy(condition["controls"]), gradient=False)
                loss = float(result.loss)
                metrics = {k: float(v) for k, v in result.metrics.items()}
                if not np.isfinite(loss) or not all(np.isfinite(v) for v in metrics.values()):
                    raise FloatingPointError("Nonfinite loss or metric")
                pair[name] = {"ok": True, "loss": loss, "metrics": metrics}
            except Exception as error:
                pair[name] = {"ok": False, "error_type": type(error).__name__,
                              "error": str(error)}
                from .numerics import NumericalAuditError
                if isinstance(error, NumericalAuditError):
                    pair[name]["audit"] = json.loads(_json(error.report))
        pair["ok"] = pair["before"]["ok"] and pair["after"]["ok"]
        if pair["ok"]:
            before, after = pair["before"], pair["after"]
            # Missing metrics are a contract mismatch, not a zero-valued metric.
            if before["metrics"].keys() != after["metrics"].keys():
                pair.update(ok=False, error="Endpoint metric names differ")
            else:
                delta = {"loss": after["loss"] - before["loss"], "metrics": {
                    k: after["metrics"][k] - before["metrics"][k] for k in before["metrics"]}}
                if (not np.isfinite(delta["loss"])
                        or not all(np.isfinite(v) for v in delta["metrics"].values())):
                    pair.update(ok=False, error="Nonfinite endpoint difference")
                else:
                    pair["delta"] = delta
        report["pairs"].append(pair)
    report["requested_pairs"] = len(protocol)
    report["complete_pairs"] = sum(pair["ok"] for pair in report["pairs"])
    report["improved_pairs"] = sum(pair["ok"] and pair["delta"]["loss"] < 0
                                   for pair in report["pairs"])
    report["all_valid"] = report["complete_pairs"] == report["requested_pairs"]
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("x") as file:
            file.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report
