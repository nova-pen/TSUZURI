# SPDX-License-Identifier: GPL-3.0-only
# Copyright (C) 2026 Novapen
# See LICENSE for the full license and warranty disclaimer.
"""Rebuild the standalone notebooks without installing or running their runtime."""

from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parent
    for relative in ("src/tagger/build_notebook.py", "src/trainer/build_dark_notebook.py"):
        subprocess.run([sys.executable, "-B", str(root / relative)], cwd=root, check=True)


if __name__ == "__main__":
    main()
