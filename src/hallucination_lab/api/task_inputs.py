"""Read compact task inputs and translate them to application builder arguments."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import errno
from pathlib import Path
import re
from string import ascii_uppercase

from hallucination_lab.engine.alphabet import AA_ALPHABET_AF3

INPUT_FIELDS = {
    "denovo": {"length", "protein", "editable"},
    "binder": {"target", "length", "binder", "editable"},
    "vhh": {"target", "vhh", "editable"},
    "ligand_binder": {"length", "protein", "ligands", "editable"},
    "pocket": {"protein", "ligands", "editable"},
    "multichain": {"protein", "chains", "interfaces"},
    "sbp": {"protein", "ligands", "editable", "hinge"},
}


def _sequence(value: str, field: str) -> str:
    seq = "".join(value.split())
    if not seq or not seq.isascii() or set(seq.upper()).difference(AA_ALPHABET_AF3):
        raise ValueError(f"{field} requires a non-empty sequence of standard amino acids or a FASTA file.")
    return seq.upper()


def _chain_id(value: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[^,:\s]+", value):
        raise ValueError(f"Invalid chain ID {value!r}. Use a name without whitespace, commas or colons.")
    return value


def _fasta(path: Path) -> dict[str, str]:
    records: dict[str, list[str]] = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            title = line[1:].split()
            if not title:
                raise ValueError(f"{path} has an empty FASTA header.")
            name = title[0]
            if name in records:
                raise ValueError(f"{path} has duplicate FASTA ID {name!r}.")
            records[name] = []
        elif not records:
            raise ValueError(f"{path} must begin with a FASTA header such as >A.")
        else:
            records[name].append(line)
    if not records:
        raise ValueError(f"{path} contains no FASTA records.")
    return {k: _sequence("".join(lines), f"{path} record {k}") for k, lines in records.items()}


@dataclass
class _Sources:
    base_dir: Path
    files: list[Path]

    def path(self, value: str | Path) -> Path:
        path = (self.base_dir / Path(value).expanduser()).resolve()
        self.files.append(path)
        return path

    def is_file(self, value: str | Path) -> bool:
        if isinstance(value, Path) or "/" in value or "." in value:
            return True
        try:
            return (self.base_dir / value).is_file()
        except OSError as exc:
            if exc.errno != errno.ENAMETOOLONG:
                raise
            return False  # Long inline sequences can exceed filesystem name limits.

    def proteins(self, value, field, *, chain_id=None, default="A", multiple=False) -> dict[str, str]:
        """One record can have a descriptive title. Multi-record IDs are always explicit."""
        if multiple and isinstance(value, Mapping) and value:
            if chain_id is not None:
                raise ValueError(f"Use either a chain ID or a chain table for {field}.")
            return {_chain_id(k): self.single(seq, field, k) for k, seq in value.items()}
        if not isinstance(value, (str, Path)):
            raise ValueError(f"{field} requires a protein sequence or FASTA path.")
        if not self.is_file(value):
            seq = _sequence(value, field)
        else:
            records = _fasta(self.path(value))
            if len(records) > 1:
                if not multiple or chain_id is not None:
                    raise ValueError(f"{field} requires a single FASTA record.")
                return {_chain_id(cid): seq for cid, seq in records.items()}
            name, seq = next(iter(records.items()))
            if re.fullmatch("[A-Z]", name):
                if chain_id is not None and chain_id != name:
                    raise ValueError(f"{field} FASTA ID {name!r} conflicts with chain ID {chain_id!r}.")
                chain_id = name
        return {_chain_id(default if chain_id is None else chain_id): seq}

    def single(self, value, field, cid):
        return self.proteins(value, field, chain_id=cid)[cid]


def _positions(raw, lengths: dict[str, int], field: str) -> dict[str, list[int]]:
    """Read inclusive ranges, retaining the current chain across comma-separated items."""
    if not isinstance(raw, str):
        raise ValueError(f"Use a range string such as 'A:2-4,7' for {field}.")
    cid = next(iter(lengths)) if len(lengths) == 1 else None
    sites: dict[str, set[int]] = {}
    for part in raw.split(","):
        if ":" in part:
            cid, part = map(str.strip, part.split(":", 1))
        if cid not in lengths:
            raise ValueError(f"Specify a chain ID for {field} from {list(lengths)}, e.g. 'A:2-4'.")
        match = re.fullmatch(r"([0-9]+)(?:\s*-\s*([0-9]+))?", part.strip())
        if not match:
            raise ValueError(f"Invalid {field} range {part!r}. Use '2-4,7' or 'A:2-4,B:6-8'.")
        start, end = match.groups()
        lo, hi = int(start), int(end or start)
        if not 1 <= lo <= hi <= lengths[cid]:
            raise ValueError(f"{field} range {part!r} must be within 1..{lengths[cid]} on chain {cid}.")
        positions = sites.setdefault(cid, set())
        span = range(lo, hi + 1)
        if not positions.isdisjoint(span):
            raise ValueError(f"Overlapping {field} range {part!r} on chain {cid}.")
        positions.update(span)
    return {k: sorted(v) for k, v in sites.items()}


def _put(options, field, value):
    if field in options:
        raise ValueError(f"Remove {field!r} when using its compact equivalent.")
    options[field] = value


def _multichain(options, sources):
    if "protein" in options:
        if "chains" in options:
            raise ValueError("Choose chains or protein.")
        seqs = sources.proteins(options.pop("protein"), "protein", multiple=True)
        _put(options, "chain_groups", [{"chain_id": k, "sequence": v} for k, v in seqs.items()])
    if "chains" in options:
        chains = options.pop("chains")
        if not isinstance(chains, Mapping) or not chains:
            raise ValueError("Use a chains table with one length or sequence per chain.")
        groups = []
        for cid, value in chains.items():
            group = {"chain_id": _chain_id(cid)}
            if isinstance(value, int):
                group["length"] = value
            else:
                group["sequence"] = sources.single(value, "chains", cid)
            groups.append(group)
        _put(options, "chain_groups", groups)
    if "interfaces" in options:
        pairs = options.pop("interfaces")
        if not isinstance(pairs, (list, tuple)) or not pairs or not all(
            isinstance(pair, str) and pair.count(":") == 1 for pair in pairs
        ):
            raise ValueError("Provide interfaces as a list of chain pairs such as ['A:B'].")
        _put(options, "interactions", [pair.split(":") for pair in pairs])
    if not options.get("chain_groups") or not options.get("interactions"):
        raise ValueError("Multi-chain design requires chains or a protein FASTA and explicit interfaces.")


def _protein(options, sources, field, *, default="A", multiple=False, chain_id=None):
    """Use the single-chain builder when possible so its MSA arguments remain available."""
    sequence = "sequence" if field == "protein" else field + "_sequence"
    chain_id = chain_id or field + "_chain_id"
    chains = field + "_chains"
    if field in options:
        if sequence in options or chains in options:
            raise ValueError(f"Choose {field} or {sequence if sequence in options else chains}.")
        seqs = sources.proteins(
            options.pop(field), field, chain_id=options.get(chain_id), default=default, multiple=multiple,
        )
        if len(seqs) == 1:
            options[chain_id], options[sequence] = next(iter(seqs.items()))
        else:
            if "target_unpaired_msa" in options or "target_unpaired_msa_path" in options:
                raise ValueError("Use target_chains to specify per-chain MSAs for a multi-chain target.")
            options[chains] = [{"chain_id": k, "sequence": v} for k, v in seqs.items()]
    if multiple and options.get(chains):
        return {c["chain_id"]: len(c["sequence"]) for c in options[chains]}
    if options.get(sequence):
        return {options.get(chain_id, default): len(options[sequence])}
    return {}


def _compact_proteins(task, options, sources):
    if task in ("binder", "vhh"):
        targets = _protein(options, sources, "target", multiple=True)
        if not targets:
            raise ValueError(f"{task} requires a target sequence or FASTA.")
        default = next((c for c in ascii_uppercase[1:] + "A" if c not in targets), "B1")
        designed = _protein(options, sources, task, default=default)
        options.setdefault(task + "_chain_id", default)
        if options[task + "_chain_id"] in targets:
            raise ValueError(f"Choose a {task} chain ID distinct from the target chains {list(targets)}.")
        if "length" in options:
            _put(options, "binder_length", options.pop("length"))
        if not designed and "binder_length" not in options:
            raise ValueError("Provide length or binder." if task == "binder" else "Provide a vhh sequence or FASTA.")
        return designed
    chain_id = "chain_id" if task == "denovo" else "protein_chain_id"
    chains = _protein(options, sources, "protein", multiple=task == "pocket", chain_id=chain_id)
    if not chains and "length" not in options and not options.get("chain_groups"):
        raise ValueError(f"Provide a protein sequence or FASTA for {task}.")
    return chains


def _ligands(task, options, chains, sources):
    from hallucination_lab.api.ligands import read_ligands

    if "ligands" not in options:
        if not options.get("ligand"):
            raise ValueError(f"{task} requires ligands.")
        return
    if "ligand" in options:
        raise ValueError("Choose either ligand or ligands.")
    used = set(chains)
    if "length" in options:
        used.add(options.get("protein_chain_id", "A"))
    for group in options.get("chain_groups") or ():
        if "chain_id" in group:
            used.add(group["chain_id"])
        used.update(group.get("chain_ids") or ())
        used.update(c["chain_id"] for c in group.get("copies") or ())
    ligands = read_ligands(options.pop("ligands"), base_dir=sources.base_dir, files=sources.files, used_ids=used)
    if task == "sbp":
        if len(ligands) != 1:
            raise ValueError("SBP requires exactly one ligand.")
        options["ligand"] = ligands[0]
    else:
        options["ligands"] = ligands


def _ranges(task, options, chains):
    editable = {
        "vhh": "cdr_residues_1based", "pocket": "pocket_residues_1based", "sbp": "mutable_residues_1based",
    }.get(task, "editable_residues_1based")
    if "editable" in options:
        if not chains:
            raise ValueError("editable requires an existing sequence.")
        values = _positions(options.pop("editable"), chains, "editable")
        _put(options, editable, values if task == "pocket" else next(iter(values.values())))
    elif task in ("vhh", "pocket", "sbp") and editable not in options and "cdr_spans_1based" not in options:
        raise ValueError(f"{task} requires explicit editable positions.")
    if "hinge" in options:
        values = _positions(options.pop("hinge"), chains, "hinge")
        _put(options, "hinge_residues_1based", next(iter(values.values())))


# Only general run settings may implicitly select the demo. Application-specific
# settings require actual inputs or an explicit demo selection.
_RUN_SETTINGS = {
    "weights_path", "model", "precision", "overrides", "root_seed", "eval_seed", "feature_seed",
    "schedule", "optimizer", "loss", "num_msa", "eval_recycle_count", "state_id", "token_buckets",
}
_EXPANDED_INPUTS = {
    "sequence", "target_sequence", "target_chains", "binder_sequence", "binder_length", "vhh_sequence",
    "protein_chains", "ligand", "chain_groups",
}


def normalize_inputs(task, options, base_dir: Path, files: list[Path], builder_fields):
    """Translate in place on the private copy held by build_task."""
    sources = _Sources(base_dir, files)
    if options.get("reference_structure") is not None:
        options["reference_structure"] = sources.path(options["reference_structure"])
    example = "input" in options
    if options.pop("input", "example") != "example":
        raise ValueError("Use input = 'example' to select the bundled input, or specify the task fields directly.")
    compact = options.keys() & INPUT_FIELDS[task]
    if options.get("preset") is not None:
        ligands = options.get("ligands")
        if ligands is not None and (
            not isinstance(ligands, (list, tuple)) or any(
                not isinstance(item, Mapping) or item.get("kind") == "sdf" or item.get("ligand_kind") == "sdf"
                for item in ligands
            )
        ):
            raise ValueError("Remove preset and supply the protein inputs for compact ligands, "
                             "or use native CCD, SMILES or user_ccd mappings with preset.")
        if compact - builder_fields:
            raise ValueError("Remove preset when supplying compact inputs.")
        return
    if example:
        if compact or options.keys() & _EXPANDED_INPUTS:
            raise ValueError("Remove input = 'example' when supplying custom inputs.")
        return
    if not compact and not options.keys() & _EXPANDED_INPUTS:
        if options.keys() - _RUN_SETTINGS:
            raise ValueError(f"Supply inputs for {task} or set input = 'example' to modify the example.")
        return
    options["preset"] = None
    if not compact:
        return
    if task == "multichain":
        _multichain(options, sources)
        return
    chains = _compact_proteins(task, options, sources)
    _ranges(task, options, chains)
    if task in ("ligand_binder", "pocket", "sbp"):
        _ligands(task, options, chains, sources)
