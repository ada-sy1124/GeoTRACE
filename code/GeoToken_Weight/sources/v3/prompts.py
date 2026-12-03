"""Stage prompts all come from GeoScale/prompt.py."""
import GeoToken_Weight.sources.v3.shared as shared
from GeoScale.prompt import GEO_PROMPT
from GeoToken_Weight.sources.v3.coordinate_protocol import COORDINATE_PROMPT, PARSER_ID
from GeoRound.prompt_runtime import geographic_settings


def probe_prompt(args):
    return COORDINATE_PROMPT


def probe_token_limit(args):
    return geographic_settings(args)[1]


def probe_parser(args):
    return PARSER_ID
