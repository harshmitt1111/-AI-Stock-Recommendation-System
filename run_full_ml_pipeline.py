"""Kept for backwards compatibility: same as `python run.py all`."""

import sys

from run import main

if __name__ == "__main__":
    sys.exit(main(["all", *sys.argv[1:]]))
