"""Check a Python extension or run it without writing results."""

from pathlib import Path
import argparse

import hallucination_lab as hl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Run after checking the inputs.")
    args = parser.parse_args()
    task = hl.load(Path(__file__).with_name("custom_extensions.toml"))
    options = dict(
        loss=hl.ExtensionRef("examples.engine.custom_extensions:build_contact_loss"),
        optimizer=hl.ExtensionRef("examples.engine.custom_extensions:build_clipped_rmsprop"),
        save=False,
    )
    if args.run:
        print(task.run(**options).best)
    else:
        print(task.check(**options))


if __name__ == "__main__":
    main()
