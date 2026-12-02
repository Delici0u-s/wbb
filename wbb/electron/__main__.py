"""python -m wbb.electron install | path"""

from __future__ import annotations

import argparse
import logging
import sys

from wbb.electron import ELECTRON_VERSION, ElectronUnavailable, ensure_electron, installed_binary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m wbb.electron", description=__doc__)
    ap.add_argument("command", choices=["install", "path"])
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        if args.command == "install":
            print(ensure_electron())
            return 0
        found = installed_binary()
    except ElectronUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    if found is None:
        print(f"Electron {ELECTRON_VERSION} is not installed; run: python -m wbb.electron install",
              file=sys.stderr)
        return 1
    print(found)
    return 0


if __name__ == "__main__":
    sys.exit(main())
