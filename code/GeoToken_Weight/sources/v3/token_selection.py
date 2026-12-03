"""Geographic hard selection with frozen positive Pearson weights; full-answer TF control."""

from targets import Target
from prompts import GEO_PROMPT
from token_weights import correlation_weights
from token_weighting import task_coefficient_total, reference_token_count, token_loss_reduction


def combine(target, reference, core, geographic=None, visual=None, weight=False, weight_mode="correlation",
            visual_filter=False):
    eligible = set(target.positions)
    geo = set(geographic["positions"]) if geographic is not None else set()
    vis = set(visual["positions"]) if visual is not None else set()
    if target.scope:
        geo &= eligible
        vis &= eligible
    if core == "tf":
        selected = eligible
    elif core == "geo":
        selected = geo
    positions = [p for p in target.positions if p in selected]
    result = dict(core=core, token_ids=target.tokens, eligible_positions=target.positions,
        positions=positions, geographic_positions=sorted(geo), visual_positions=sorted(vis),
        reference_text=reference["text"], prompt=GEO_PROMPT,
        frozen_during_optimization=True, reduction="equal mean log probability",
        weight_requested=bool(weight), membership_weighting=False,
        formula="all non-special answer tokens" if core == "tf" else "G",
        geographic_rule="area-residual probability/geographic-support covariance > token_threshold",
        status="selected" if positions else "empty_token_selection",
        note="Unselected interior tokens stay in the RAW source TF prefix; no lexical place-name removal",
        **target.scope)
    if core == "geo" and weight and weight_mode == "correlation":
        result.update(correlation_weights(positions, geographic))
        result.update(membership_weighting=False,
                      reduction="correlation-weighted mean log probability; divide by sum of positive correlations")
    return result


def select(args, space, reference, geographic=None, visual=None):
    target = Target.for_attribution(space.teacher.processor.tokenizer, reference,
        getattr(args, "exclude_coordinate_tokens", False),
        exclude_first_n_tokens=getattr(args, "exclude_first_n_tokens", None))
    result = combine(target, reference, args.core, geographic, None, args.weight,
                     "correlation")
    reference_count = reference_token_count(reference, space.teacher.processor.tokenizer)
    total = task_coefficient_total(args, len(result["positions"]), reference_count=reference_count)
    normalized = bool(getattr(args, "normalize_token_loss", 1))
    result.update(normalize_token_loss=int(normalized), task_coefficient_sum=total,
                  task_weight=getattr(args, "task_weight", 100.),
                  reference_token_count=reference_count, reduction=token_loss_reduction(args))
    tokenizer = space.teacher.processor.tokenizer
    selected = set(result["positions"])
    result["tokens"] = [dict(position=p, token_id=target.tokens[p],
        token=tokenizer.decode([target.tokens[p]]), selected=p in selected,
        geographic=p in result["geographic_positions"], visual=p in result["visual_positions"])
        for p in target.positions]
    if "weights" in result:
        weights = dict(zip(result["positions"], result["weights"]))
        normalized = dict(zip(result["positions"], result["normalized_weights"]))
        for token in result["tokens"]:
            token.update(weight=weights.get(token["position"], 0),
                         normalized_weight=normalized.get(token["position"], 0.))
    if result.get("correlation_weighting") and "geographic_residual_std" in geographic:
        statistics = {t["position"]: t for t in geographic["tokens"]}
        for token in result["tokens"]:
            source = statistics[token["position"]]
            token.update(covariance=source["covariance"], correlation=source["correlation"],
                         probability_residual_std=source["probability_residual_std"])
        result["geographic_residual_std"] = geographic["geographic_residual_std"]
    return result, None
