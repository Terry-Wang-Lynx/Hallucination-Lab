# Hallucination Lab Source Repository Rules

This repository implements the PR1 AlphaFold 3 Distogram Hallucination core reference engine (`hallucination-lab`).

## Architectural Boundaries

1. **One-way package dependencies**:
   - `contracts.py` and `core/alphabet.py` MUST depend only on the Python standard library.
   - Importing `hallucination_lab`, `hallucination_lab.contracts`, `hallucination_lab.core`, `hallucination_lab.core.alphabet`, `config`, `results`, `storage`, `reports`, or `cli` MUST NOT import `jax` or initialize accelerators.
   - `core/` modules may import only `contracts.py` and sibling `core/` modules. Never import `api`, `cli`, `runtime`, `storage`, `reports`, or external applications from `core/`.
2. **PR1 Engine Scope**:
   - Reference AF3 Trunk + Distogram only; PR1 design engine MUST NOT call Diffusion (`DiffusionHead`) or `ConfidenceHead`.
   - Protein standard 20 amino acids plus given ligands (CCD, SMILES, userCCD) as supported by AF3. Reject unsupported nucleic acids, non-standard amino acids, and PTMs explicitly.
   - Open research parameters and fully customizable user `Loss` and `Optimizer` interfaces; do not hardcode application-specific loss libraries in `core/`.
3. **Correctness & Cleanliness**:
   - Never fabricate or relax pre-registered numerical tolerances post hoc.
   - Keep this repository public-safe: never commit private review archives, local host paths, credentials, weights, or scratch artifacts.
   - Keep all caches and temporary outputs inside local project directories; never write to `/tmp` or mutate external read-only environments.
