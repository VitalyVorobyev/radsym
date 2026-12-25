#!/usr/bin/env python3
"""Assert that every wheel and source package in a folder ships the type stubs.

    scripts/check-python-dist.py [--sdist] <folder>

With --sdist the folder must contain a source package; a wheel is always required.
"""

import argparse
import sys
import tarfile
import zipfile
from pathlib import Path

STUBS = ("radsym/__init__.pyi", "radsym/py.typed")
# maturin puts the `python-source` folder at the root of the sdist.
SDIST_SOURCE = "python/"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdist", action="store_true")
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()

    wheels = sorted(args.folder.glob("*.whl"))
    sdists = sorted(args.folder.glob("*.tar.gz"))
    errors = []
    if not wheels:
        errors.append(f"no wheel in {args.folder}")
    if args.sdist and not sdists:
        errors.append(f"no source package in {args.folder}")

    packages = []
    for path in wheels:
        with zipfile.ZipFile(path) as wheel:
            packages.append((path, set(wheel.namelist()), ""))
    for path in sdists:
        with tarfile.open(path) as sdist:
            root = path.name.removesuffix(".tar.gz")
            packages.append((path, set(sdist.getnames()), f"{root}/{SDIST_SOURCE}"))

    for path, names, prefix in packages:
        missing = [stub for stub in STUBS if prefix + stub not in names]
        errors += [f"{path.name}: {prefix}{stub} is missing" for stub in missing]
        if not missing:
            print(f"{path.name}: type stubs present")

    for error in errors:
        print(f"error: {error}", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
