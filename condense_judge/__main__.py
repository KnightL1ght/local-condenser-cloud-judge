"""Module entrypoint for `python -m condense_judge`."""

import sys

from condense_judge.cli import main

if __name__ == "__main__":
    sys.exit(main())
