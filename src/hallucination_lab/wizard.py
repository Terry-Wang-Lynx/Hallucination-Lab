"""Collect a compact task for hl init. Task validation stays in hl check."""

from __future__ import annotations

from pathlib import Path
import shlex

import hallucination_lab as hl
from hallucination_lab.api.task_config import TASKS


def _ask(prompt, default=None):
    try:
        value = input(prompt + " ").strip()
    except EOFError:
        raise ValueError(f"Missing input for {prompt}") from None
    if not value and default is None:
        raise ValueError(f"Required input missing for {prompt}")
    return value or default


def _length_or_sequence(value):
    if not value.lstrip("+-").isdecimal():
        return value
    length = int(value)
    if length < 1:
        raise ValueError("Specify a positive length.")
    return length


def _multichain():
    raw = _ask("Chains (A=80,B=80 or A=sequence,B=sequence) or multi-chain FASTA file")
    if "=" in raw:
        chains = {}
        for entry in raw.split(","):
            name, _, value = entry.partition("=")
            name, value = name.strip(), value.strip()
            if not name or not value or name in chains:
                raise ValueError("Specify each chain once, for example A=80,B=80.")
            chains[name] = _length_or_sequence(value)
        options = {"chains": chains}
    else:
        options = {"protein": raw}
    pairs = _ask("Interacting pairs (A:B or A:B,B:C)")
    options["interfaces"] = [pair.strip() for pair in pairs.split(",")]
    return options


def _sbp_constraints():
    print("Specify one apo layer and one holo window. Add more in the saved TOML if needed.")
    pair = _ask("Apo residue pair (two 1-based positions, e.g. 1,2)").split(",")
    if len(pair) != 2 or not all(value.strip().isdecimal() for value in pair):
        raise ValueError("Enter two positions for the apo pair, separated by a comma.")
    layer = {
        "pairs_1based": [[int(value) for value in pair]],
        "width_A": float(_ask("Apo width in angstroms (width_A)")),
        "ceiling": float(_ask("Apo ceiling (0 to 1)")),
        "coverage_scale": float(_ask("Apo coverage scale (coverage_scale)")),
        "weight": float(_ask("Apo weight")),
    }
    site = {
        "residue_1based": int(_ask("Holo residue position (1-based)")),
        "distance_cap_A": float(_ask("Holo distance cap in angstroms (distance_cap_A)")),
    }
    return {"apo_layers": [layer], "holo_windows": [{"sites": [site]}]}


def _custom(task):
    if task == "multichain":
        return _multichain()

    options = {}
    if task in ("binder", "vhh"):
        options["target"] = _ask("Target sequence or FASTA file")
    if task in ("pocket", "sbp"):
        options["protein"] = _ask("Protein sequence or FASTA file")
    if task in ("ligand_binder", "pocket", "sbp"):
        options["ligands"] = [_ask("Ligand (SDF file, ccd:CODE or smiles:SMILES)")]

    if task in ("denovo", "binder", "ligand_binder"):
        key = "binder" if task == "binder" else "protein"
        value = _length_or_sequence(_ask(f"{key.title()} length, sequence or FASTA file"))
        if isinstance(value, int):
            return {**options, "length": value}
        options[key] = value
        editable = _ask("Editable positions (1-based, inclusive, e.g. 2-4,7) [all]", "")
        if editable:
            options["editable"] = editable
    else:
        label = "Editable positions"
        if task == "vhh":
            options["vhh"] = _ask("VHH sequence or FASTA file")
            label = "Manually annotated CDR positions on the VHH"
        example = "2-4,7 or A:2-4,B:7" if task == "pocket" else "2-4,7"
        options["editable"] = _ask(f"{label} (1-based, inclusive, e.g. {example})")
    if task == "sbp":
        options.update(_sbp_constraints())
    return options


def init(args):
    import tomli_w

    task = args.task
    if args.length is not None:
        if task is not None and task != "denovo":
            raise ValueError("--length requires --task denovo.")
        task = "denovo"
    if not task:
        keys = tuple(TASKS)
        for index, (key, title) in enumerate(TASKS.items(), start=1):
            print(f"  {index}. {key:<15} {title}")
        task = _ask(f"Task name or number 1-{len(keys)} (Enter for default) [denovo]", "denovo")
        if task.isascii() and task.isdigit():
            index = int(task)
            if 1 <= index <= len(keys):
                task = keys[index - 1]
    if task not in TASKS:
        raise ValueError(f"Unknown task {task!r}. Choose from {', '.join(TASKS)}.")

    name = args.name
    if name is None:
        name = f"demo-{task}"
        if args.output is None:
            name = _ask(f"Run name [{name}]", name)
    draft = hl.Task(task, name=name)
    path = args.output or Path(f"{draft.name}.toml")
    if path.exists():
        raise FileExistsError(f"{path} already exists. Choose another name or use --output.")

    mode = args.mode
    if args.length is not None:
        mode = str(args.length)
    if mode is None:
        choices = "example/custom or a length" if task == "denovo" else "example/custom"
        mode = _ask(f"Input ({choices}) [example]", "example").lower()
    if mode == "example":
        options = {"input": "example"}
    elif mode == "custom":
        print("Enter paths relative to", path.resolve().parent)
        options = _custom(task)
    elif task == "denovo" and mode.lstrip("+-").isdecimal():
        options = {"length": _length_or_sequence(mode)}
    else:
        raise ValueError("Choose 'example' or 'custom'.")

    with path.open("xb") as stream:
        tomli_w.dump({"task": task, "name": draft.name, **options}, stream)
    print("Saved", path.resolve())
    print("Next", "hl check", shlex.quote(str(path.resolve() if str(path).startswith("-") else path)))
    return 0
