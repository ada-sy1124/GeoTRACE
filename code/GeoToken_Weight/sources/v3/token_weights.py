"""Frozen token weights; the historical membership rule remains the default."""


def uses_correlation(args):
    return bool(args.weight and getattr(args, "weight_mode", "membership") == "correlation" and args.core == "geo")


def correlation_statistics(covariance, p_residual, q_residual):
    import numpy as np

    p_std = np.std(p_residual, axis=0)
    q_std = float(np.std(q_residual))
    scale = p_std*q_std
    # Constant responses have undefined correlation, not invented relevance.
    correlations = [float(c/s) if s > 0 else None for c, s in zip(covariance, scale)]
    return correlations, p_std.tolist(), q_std


def correlation_weights(positions, geographic):
    correlations = {t["position"]: t.get("correlation_weight", t["correlation"]) for t in geographic["tokens"]}
    weights = [correlations[p] for p in positions]
    total = sum(weights)
    return dict(weights=weights, normalized_weights=[w/total for w in weights],
                weight_mode="correlation", correlation_weighting=True,
                weight_source=(geographic["correlation_rule"] if "probe_sides" in geographic else
                               "positive area-residual probability/geographic-support Pearson correlation"))

