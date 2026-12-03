"""Stage prompts all come from GeoScale/prompt.py."""
import shared
from prompt import GEO_PROMPT
from coordinate_protocol import COORDINATE_PROMPT, PARSER_ID
from prompt_runtime import geographic_settings


def probe_prompt(args):
    return COORDINATE_PROMPT


def probe_token_limit(args):
    return geographic_settings(args)[1]


def probe_parser(args):
    return PARSER_ID
