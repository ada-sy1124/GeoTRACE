"""Resolve the vendored implementation inside this standalone project."""
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
ROUND = WORKSPACE / "GeoRound"
SOURCE = WORKSPACE / "GeoToken_Weight/sources/v3"
sys.path.insert(0, str(ROUND))

from recipes import read, write, flags, MODELS


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


runner = module("geoscale_original_runner", ROUND / "run.py")


def evaluation_imports():
    sys.path[:0] = [str(SOURCE), str(SOURCE / "raw"), str(SOURCE.parents[1])]
    import shared
    from evaluation import TokenSupport, auc, ranking
    return TokenSupport, auc, ranking
