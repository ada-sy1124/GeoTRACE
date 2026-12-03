"""Shared geographic coordinate parsing; prompt remains in GeoScale/prompt.py."""
from pathlib import Path
from runpy import run_path
import sys

_WORKSPACE = Path(__file__).resolve().parents[3]
sys.path.append(str(_WORKSPACE))
COORDINATE_PROMPT = run_path(str(_WORKSPACE/'GeoScale/prompt.py'))['COORDINATE_PROMPT']
from code.GeoRound.coordinate_output import PARSER_ID, parse_coordinate_answer
