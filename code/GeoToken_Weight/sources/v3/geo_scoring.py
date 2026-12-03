"""Use the shared geographic evaluation policy for every current selector."""
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[3]))
from code.GeoRound.geo_scoring import (
    SCORING_ID, DEFAULT_COORDINATES, DISTANCE_RADII, TERMINATORS,
    zero_reason, score_draw, score_observation,
)
