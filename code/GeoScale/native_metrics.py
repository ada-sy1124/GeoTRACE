"""Native-mask random controls and balanced effective-area scores.

Arithmetic is retained from the two former standalone evaluators. Only the
histogram-preserving shuffle control and equal-weight additive score remain.
"""
import hashlib
import json
import math

import numpy as np

PROTOCOL = 'native_shuffle_effective_area_v2_auc_scoring'
# Only score semantics changed; existing random masks and generated answers remain valid.
RANDOM_CACHE_PROTOCOL = 'native_shuffle_effective_area_v1'


def definition():
    return dict(protocol=PROTOCOL, random_control='shuffle',
                random_formula='(native_I-native_D)-mean(random_I-random_D)',
                effective_area='sum(mask)**2/(num_pixels*sum(mask**2)); zero mask: 0',
                effect_score='(native_I-native_D+1)/2', area_score='1-effective_area',
                effective_area_score='(effect_score+area_score)/2',
                invalid_coordinates='same as Geo AUC: completed explicit None and registered model-default coordinates score zero; '
                                    'other invalid answers and invalid references are missing; report coverage',
                grid_preservation='exact multiset on working grid; source pixels are approximated',
                native_intervention='saved model_masks, unchanged',
                area_domain='original source_mask pixels, not the random grid')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def array_digest(mask):
    a = np.ascontiguousarray(mask)
    return hashlib.sha256(str((a.shape, a.dtype)).encode() + a.tobytes()).hexdigest()


def mask_statistics(mask):
    m = np.asarray(mask, dtype=np.float64)
    if m.ndim != 2 or not m.size or not np.isfinite(m).all():
        raise ValueError('Expected a finite, nonempty 2-D source_mask.npy')
    if m.min() < 0 or m.max() > 1:
        raise ValueError('Expected actual importance strengths in [0, 1]')
    peak = float(m.max())
    if peak == 0:
        area = 0.
    else:
        u = m / peak  # numerical stability only; never changes interventions
        area = float(u.mean() ** 2 / np.square(u).mean())
    return dict(num_pixels=m.size, mask_min=float(m.min()), mask_max=peak,
                mean_strength=float(m.mean()), mean_squared_strength=float(np.square(m).mean()),
                support_area=float((m > 0).mean()), high_strength_area=float((m > .5).mean()),
                effective_area=area, effective_pixels=area*m.size)


def score_components(insertion, deletion, area):
    def finite(v):
        return v is not None and math.isfinite(float(v))
    gap = float(insertion)-float(deletion) if finite(insertion) and finite(deletion) else None
    effect = (gap+1)/2 if gap is not None else None
    space = 1-float(area) if finite(area) else None
    effect_part = effect/2 if effect is not None else None
    area_part = space/2 if space is not None else None
    score = effect_part+area_part if effect_part is not None and area_part is not None else None
    return dict(native_gap=gap, effect_score=effect, area_score=space,
                effect_contribution=effect_part, area_contribution=area_part,
                effective_area_score=score)


def working_mask(mask, grid_size=32):
    a = np.asarray(mask, dtype=np.float32)
    h, w = a.shape
    if not 0 < grid_size <= min(h, w):
        raise ValueError('random_grid_size must be positive and not exceed source dimensions')
    yy = np.linspace(0, h, grid_size + 1, dtype=int)
    xx = np.linspace(0, w, grid_size + 1, dtype=int)
    return np.array([[a[y0:y1, x0:x1].mean(dtype=np.float64)
                      for x0, x1 in zip(xx[:-1], xx[1:])]
                     for y0, y1 in zip(yy[:-1], yy[1:])], dtype=np.float32)


def shuffle_mask(mask, seed, sample, draw):
    # Identical permutation for the same image/draw across attribution methods.
    salt = hashlib.sha256(f'{seed}:{sample}:{draw}'.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(salt[:8], 'little'))
    values = np.asarray(mask, dtype=np.float32).reshape(-1)
    return values[rng.permutation(values.size)].reshape(mask.shape)


def expand_mask(mask, shape):
    h, w = shape
    yi = np.minimum(((np.arange(h) + .5) * mask.shape[0] / h).astype(int), mask.shape[0] - 1)
    xi = np.minimum(((np.arange(w) + .5) * mask.shape[1] / w).astype(int), mask.shape[1] - 1)
    return mask[yi[:, None], xi[None, :]]


def mean(values):
    values = [v for v in values if v is not None]
    return float(np.mean(values)) if values else None


def score_pairs(native, controls, score):
    ni, nd = (score(native[s]) for s in ('I', 'D'))
    pairs = [(score(c['I']), score(c['D'])) for c in controls]
    valid = [(i, d) for i, d in pairs if i is not None and d is not None]
    ri, rd = mean([i for i, _ in valid]), mean([d for _, d in valid])
    gap = ni - nd if ni is not None and nd is not None else None
    rgap = ri - rd if ri is not None else None
    adjusted = gap - rgap if gap is not None and rgap is not None else None
    gaps = np.array([i-d for i, d in valid])
    se = float(gaps.std(ddof=1) / np.sqrt(len(gaps))) if len(gaps) > 1 else None
    random_low = mean([(i if i is not None else 0.) - (d if d is not None else 1.) for i, d in pairs])
    random_high = mean([(i if i is not None else 1.) - (d if d is not None else 0.) for i, d in pairs])
    return dict(native_I=ni, native_D=nd, native_gap=gap,
                random_I=ri, random_D=rd, random_gap=rgap,
                delta_I=ni-ri if ni is not None and ri is not None else None,
                delta_D=rd-nd if nd is not None and rd is not None else None,
                adjusted_gap=adjusted, random_gap_mc_se=se,
                adjusted_gap_lower=gap-random_high if gap is not None and random_high is not None else None,
                adjusted_gap_upper=gap-random_low if gap is not None and random_low is not None else None,
                random_draws=len(pairs), valid_random_pairs=len(valid),
                random_pair_coverage=len(valid)/len(pairs) if pairs else 0.,
                complete_random_pairs=len(valid) == len(pairs) and bool(pairs))


def geographic_score(answer, reference, model, tau, power):
    # Share AUC's ordering: invalid reference, recognized zero output, invalid answer, distance.
    from code.GeoScale.scoring import score_observation
    return score_observation(dict(answers=[answer]), reference, model, tau, power)[0]


def random_controls(mask, sample, seed, grid_size, num_random, cache_path,
                    context, generate, *, can_generate=True):
    """Cache answers after each side; resume/appending draws does not repeat calls.

    generate(name, side, expanded_mask) reuses the main evaluator's loaded model.
    Tau and requested draw count do not enter the cache key. Offline placeholders
    never enter the cache. Random masks themselves are regenerated, not saved.
    """
    from code.GeoScale.originals import read, write
    from code.GeoRound.coordinate_output import parse_coordinate_answer
    mask_statistics(mask)
    grid = working_mask(mask, grid_size)
    key = fingerprint(dict(context, protocol=RANDOM_CACHE_PROTOCOL, source=array_digest(mask),
                           seed=seed, grid_size=grid_size, sample=sample))
    cache = read(cache_path) if cache_path.exists() else {}
    if cache.get('fingerprint') != key:
        cache = dict(fingerprint=key, context=context, points={})
    points = cache['points']
    identical = {record['mask_key']: name for name, record in points.items()}
    draws, unique = [], set()
    for draw in range(num_random):
        shuffled = expand_mask(shuffle_mask(grid, seed, sample, draw), mask.shape)
        digest = array_digest(shuffled)
        unique.add(digest)
        pair = {}
        for side in ('I', 'D'):
            name = f'shuffle_{draw:04d}_{side}'
            mask_key = f'{side}:{digest}'
            if name not in points:
                if mask_key in identical:
                    points[name] = dict(points[identical[mask_key]], reused_from=identical[mask_key])
                elif can_generate:
                    points[name] = dict(answer=generate(name, side, shuffled), mask_key=mask_key)
                if name in points:
                    identical.setdefault(mask_key, name)
                    if can_generate:
                        write(cache_path, cache)
            pair[side] = parse_coordinate_answer(points[name]['answer']) if name in points else dict(
                valid=False, error='not_evaluated', text='', finished=False)
        draws.append(pair)
    return draws, dict(random_grid_size=grid_size, unique_random_masks=len(unique),
                       grid_mean_strength=float(grid.mean()), grid_support_area=float((grid > 0).mean()))


def native_summary(mask, native, draws, reference, model, taus, power):
    stats = mask_statistics(mask)
    rows = []
    for tau in taus:
        reduced = score_pairs(native, draws, lambda a: geographic_score(a, reference, model, tau, power))
        rows.append(dict(reduced, **stats, **{k: v for k, v in score_components(
            reduced['native_I'], reduced['native_D'], stats['effective_area']).items() if k != 'native_gap'}))
    return rows
