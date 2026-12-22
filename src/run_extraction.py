from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.extract_landmarks import extract_dataset_landmarks


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return 'not-installed'


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def _write_env_snapshot(path: Path, args: argparse.Namespace) -> dict:
    info = {
        'python': sys.version.split()[0],
        'python_executable': sys.executable,
        'platform': platform.platform(),
        'machine': platform.machine(),
        'packages': {name: _pkg_version(name) for name in [
            'mediapipe', 'numpy', 'opencv-python', 'opencv-contrib-python',
            'pandas', 'tqdm']},
        'config': {k: str(v) if isinstance(v, Path) else v
                   for k, v in vars(args).items()},
    }