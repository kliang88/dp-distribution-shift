"""Generate the paper figures directly from a source checkout."""

from pathlib import Path
import sys


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

    from dp_shift.cli import main

    main(["paper-figures", *sys.argv[1:]])
