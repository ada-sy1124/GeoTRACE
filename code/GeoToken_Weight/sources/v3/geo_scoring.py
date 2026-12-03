"""Use the shared geographic evaluation policy for every current selector."""
from pathlib import Path
import sys

from GeoRound.geo_scoring import (
    SCORING_ID, DEFAULT_COORDINATES, DISTANCE_RADII, TERMINATORS,
    zero_reason, score_draw, score_observation,
)
