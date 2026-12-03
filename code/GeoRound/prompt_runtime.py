"""Resolve prompt roles and saved geographic references; no model or metric changes."""
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))
from runpy import run_path
from types import ModuleType

# Resolve this workspace explicitly; another GeoScale on PYTHONPATH must not win.
_prompt_path = Path(__file__).resolve().parents[1]/"GeoScale/prompt.py"
_prompt_key = "_geoscale_prompt:"+str(_prompt_path)
# This helper is imported under both prompt_runtime and GeoRound.prompt_runtime.
# Share one configuration per actual file, not per import spelling.
configuration = sys.modules.get(_prompt_key)
if configuration is None:
    configuration = ModuleType(_prompt_key)
    configuration.__dict__.update(run_path(str(_prompt_path)))
    sys.modules[_prompt_key] = configuration


def reference_token_limit(args):
    limit = getattr(configuration, "GEO_MAX_NEW_TOKENS", None)
    if limit is None:
        limit = getattr(args, "max_new_tokens", 512)
    return int(limit)


def geographic_settings(args, phase="screening"):
    evaluation = phase == "evaluation"
    text = configuration.GEO_EVAL_PROMPT if evaluation else configuration.COORDINATE_PROMPT
    limit = getattr(configuration, "GEO_EVAL_MAX_NEW_TOKENS" if evaluation else "COORDINATE_MAX_NEW_TOKENS", None)
    if limit is None:
        limit = getattr(args, "probe_max_new_tokens", None)
    return text, int(64 if limit is None else limit)


def geographic_early_stop():
    return bool(getattr(configuration, 'COORDINATE_EARLY_STOP', True))


def reference_identity(answer):
    if answer is None:
        return None
    return {key: answer.get(key) for key in ("prompt", "token_ids", "text", "coordinate", "finished")}


def matching_reference(reference, candidates, prompt, parser=None):
    """Same-prompt evaluation uses the actual original answer, even when invalid."""
    if reference.get("prompt") == prompt:
        if parser is None:
            from code.GeoToken_Weight.sources.v3.coordinate_protocol import parse_coordinate_answer
            from code.GeoRound.geo_scoring import TERMINATORS
            # Offline reuse has no tokenizer to decode the final token. Gemma's
            # saved text retains <end_of_turn>, unlike most other adapters.
            marker = next((m for m in TERMINATORS if reference["text"].rstrip().endswith(m)), None)
            parsed = parse_coordinate_answer(reference, terminal_marker=marker)
        else:
            parsed = parser(reference)
        return dict(parsed, prompt=prompt, reference_source="original_answer")
    for candidate in candidates:
        if candidate is not None and candidate.get("prompt") == prompt:
            from code.GeoRound.coordinate_output import parse_coordinate_answer
            return parse_coordinate_answer(candidate)
    return None


def cache_matches(value, reference, prompt, limit, legacy_reference=None):
    """Raw generated answers depend on prompt/budget; distances are recomputed later."""
    if "geographic_prompt" in value:
        return (value["geographic_prompt"] == prompt
                and value.get("geographic_max_new_tokens") == limit)
    # Old files predate per-point metadata. Require their saved original target.
    return (legacy_reference is not None
            and legacy_reference.get("prompt") == prompt
            and legacy_reference.get("max_new_tokens", limit) == limit)


def stamp(value, reference, prompt, limit):
    return dict(value, geographic_prompt=prompt, geographic_reference=reference_identity(reference),
                geographic_max_new_tokens=limit)
