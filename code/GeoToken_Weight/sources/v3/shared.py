"""Frozen GeoRefresh dependencies; no imports from sibling experiments."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
RAW_ROOT = ROOT / "raw"
sys.path.insert(0, str(ROOT))
sys.path.insert(1, str(RAW_ROOT))
sys.path.append(str(ROOT.parents[1]))
sys.path.append(str(ROOT.parents[2]/"GeoRound"))
