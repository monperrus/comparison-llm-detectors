#!/usr/bin/env python3
"""Run gpu1_files.py from ASSERT-KTH/gpu1, where it is maintained (put / get / rm / mkdir on gpu1).

Usage and options: see `gpu1_files.py --help` in https://github.com/ASSERT-KTH/gpu1 (tools/).
This file only finds that script: env GPU1_FILES, else `gpu1_files.py` on PATH
(link the repository's tools/ into ~/bin), and runs it with the same Python and arguments.
"""

from __future__ import annotations

import os
import shutil
import sys

here = os.path.realpath(__file__)
target = os.environ.get("GPU1_FILES") or shutil.which("gpu1_files.py")
if not target or os.path.realpath(target) == here:
    sys.exit("gpu1_files.py not found: clone https://github.com/ASSERT-KTH/gpu1 and link its tools/ into PATH, or set GPU1_FILES")
os.execv(sys.executable, [sys.executable, target, *sys.argv[1:]])
