"""Shared path constants for all analysis notebooks.

Import this instead of repeating the path-resolution boilerplate.
Author: Tomas Lajda - xlajdat00.
"""
from __future__ import annotations

import sys
from pathlib import Path

# Resolve analysis/ regardless of where the kernel was launched from.
ANALYSIS_DIR: Path = Path(__file__).resolve().parent
REPO_ROOT: Path = ANALYSIS_DIR.parent
FIGURES_DIR: Path = ANALYSIS_DIR / 'figures'

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

if str(ANALYSIS_DIR) not in sys.path:
    sys.path.insert(0, str(ANALYSIS_DIR))
