"""Export a new CUDA weight bundle, or verify an existing one with --verify."""

import argparse
from pathlib import Path
import sys

# Support direct execution from a checkout before wheel installation.
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hallucination_lab.backends.cuda_weights import export_cuda_weight_bundle, verify_cuda_weight_bundle


def export(source: Path, target: Path) -> None:
    """Keep the original two-command workflow. The module CLI verifies by default."""
    export_cuda_weight_bundle(source, target, verify=False)


def confirm(source: Path, target: Path) -> None:
    verify_cuda_weight_bundle(source, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Official uncompressed af3.bin file.")
    parser.add_argument("target", type=Path, help="Bundle directory. Export requires a new directory.")
    parser.add_argument("--verify", action="store_true", help="Check the existing bundle against the source.")
    args = parser.parse_args()
    run = confirm if args.verify else export
    run(args.source, args.target)
