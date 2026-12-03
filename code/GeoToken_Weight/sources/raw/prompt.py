"""Compatibility import; edit GeoScale/prompt.py for the active experiment prompts."""

from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[3]))
from runpy import run_path

_prompt_config = run_path(str(Path(__file__).resolve().parents[3]/"GeoScale/prompt.py"))
GEO_PROMPT = _prompt_config['GEO_PROMPT']
COORDINATE_PROMPT = _prompt_config['COORDINATE_PROMPT']
