"""Streaming interventions and one-time, area-adjusted token calibration."""
import json
from pathlib import Path
import shared
import numpy as np
import torch
from geo_eval import write_json
from prompts import GEO_PROMPT
from sam_probes import Proposals, area_requests
from token_weights import correlation_statistics, uses_correlation
from geography import FORMULAS
from geographic_probe import ProbeEngine

def geographic_selection(probabilities, support, areas, threshold=0.0):
    """Residualize both variables against [intercept, actual area], then covary."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    support, areas = (np.asarray(support, dtype=np.float64), np.asarray(areas, dtype=np.float64))
    p, q, a = (probabilities - probabilities[0], support - support[0], areas - areas[0])
    p, q, a = (p - p.mean(axis=0), q - q.mean(), a - a.mean())
    inverse = np.linalg.pinv(a[:, None])
    p = p - a[:, None] @ (inverse @ p)
    q = q - a * (inverse @ q)[0]
    covariance = (p * q[:, None]).mean(axis=0)
    return (covariance > threshold, covariance, p, q)

def run_probes(args, loaded, space, reference, image_path, directory, devices, sample_index):
    """Same proposal/path distribution for the area experiment and token calibration."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    proposals = Proposals(args.sam_masks_dir, image_path, space.image.size)
    with_tf = args.mode == 'attribute'
    area_mode = 'target'
    metadata = proposals.metadata()
    write_json(directory / 'proposals.json', metadata)
    engine = ProbeEngine(args, loaded, space, reference, directory, devices, with_tf=with_tf)
    rng = np.random.default_rng(np.random.SeedSequence([args.seed, sample_index, 1709]))
    requests = [args.probe_area] if with_tf else area_requests(args.area_step)
    count = args.probe_count if with_tf else args.area_paths
    observations = []
    original, blurred = engine.endpoints()
    for path_id in range(count):
        states = proposals.schedule(rng, requests, area_mode=area_mode)
        if path_id == 0 and args.mode == 'area':
            save_probe_preview(space, proposals, states, directory)
        for state in states:
            result = engine.query(proposals.union(state['sources']), with_tf=with_tf)
            answer = result['answer']
            row = dict(path_id=path_id, **state, mask_key=result['mask_key'], q=result['q'], distance_km=result['distance_km'], valid=result['valid'], coordinate=answer['coordinate'] if answer else None, four_decimals=answer['coordinate_four_decimals'] if answer else None, same_as_blur=answer['coordinate'] == blurred['answer']['coordinate'] if answer and blurred['answer'] and answer['valid'] and blurred['answer']['valid'] else None)
            observations.append(row)
            with (directory / 'observations.jsonl').open('a') as handle:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
            print(f"{directory.parent.name} probe path={path_id + 1}/{count} area={row['actual_area']:.4f} d_km={row['distance_km']} q={row['q']}", flush=True)
    valid = [r for r in observations if r['valid'] and r['q'] is not None]
    summary = dict(observations=len(observations), valid_observations=len(valid), unique_masks=len({r['mask_key'] for r in observations}), unique_valid_coordinates=len({tuple(r['coordinate']) for r in valid}), prompt_original=original, prompt_blur=blurred, probe_answer_mode=engine.answer_mode, probe_prompt=engine.prompt, probe_reference=engine.geographic_reference, **engine.counters())
    summary.update(probe_signal='distance', q=FORMULAS['distance'])
    summary['probe_area_mode'] = area_mode
    selection = None
    if with_tf:
        keys = list(engine.probabilities)
        if len(valid) >= 2:
            probabilities = np.stack([engine.probabilities[r['mask_key']] for r in valid])
            areas, q = ([r['actual_area'] for r in valid], [r['q'] for r in valid])
            selected, covariance, p_res, q_res = geographic_selection(probabilities, q, areas, args.token_threshold)
            positions = [p for p, keep in zip(engine.target.positions, selected) if keep]
            tokenizer = space.teacher.processor.tokenizer
            tokens = [dict(position=position, token_id=engine.target.tokens[position], token=tokenizer.decode([engine.target.tokens[position]]), covariance=float(c), selected=bool(keep)) for position, c, keep in zip(engine.target.positions, covariance, selected)]
            selection = dict(tokens=tokens, token_ids=engine.target.tokens, **engine.target.scope, eligible_positions=engine.target.positions, positions=positions, reference_text=reference['text'], prompt=GEO_PROMPT, probe_prompt=engine.prompt, probe_answer_mode=engine.answer_mode, probe_reference=engine.geographic_reference, formula='S={t: mean(residual(p_t)*residual(q)) > token_threshold}', residualizer='ordinary least-squares on intercept and actual source area', frozen_during_optimization=True, q=FORMULAS['distance'], target=engine.geographic_reference['coordinate'], token_threshold=args.token_threshold, reduction='equal mean log probability; unselected tokens remain in TF prefix')
            if uses_correlation(args):
                correlations, p_std, q_std = correlation_statistics(covariance, p_res, q_res)
                for token, correlation, std in zip(tokens, correlations, p_std):
                    token.update(correlation=correlation, probability_residual_std=std)
                selection.update(geographic_residual_std=q_std, correlation_formula='covariance / (std(residual(p_t)) * std(residual(q)))', correlation_note='Only weights change; hard positions still use covariance > token_threshold', reduction='correlation-weighted mean log probability; unselected tokens remain in TF prefix')
            write_json(directory / 'token_selection.json', selection)
            summary.update(status='selected' if positions else 'empty_token_selection', eligible_tokens=len(selected), selected_tokens=len(positions), selected_fraction=float(selected.mean()) if selected.size else 0.0, q_std=float(np.std(q)), residual_q_std=float(q_res.std()), actual_area_mean=float(np.mean(areas)), actual_area_std=float(np.std(areas)), requested_area=args.probe_area, max_area_error=float(np.max(np.abs(np.asarray(areas) - args.probe_area))), residual_degrees_of_freedom=len(valid) - int(np.linalg.matrix_rank(np.stack([np.ones(len(areas)), areas], axis=1))))
        else:
            summary['status'] = 'insufficient_valid_probes' if engine.geographic_reference['valid'] else 'invalid_probe_reference'
            selection = dict(tokens=[], token_ids=engine.target.tokens, **engine.target.scope, eligible_positions=engine.target.positions, positions=[], reference_text=reference['text'], prompt=GEO_PROMPT, probe_prompt=engine.prompt, probe_answer_mode=engine.answer_mode, probe_reference=engine.geographic_reference, status=summary['status'], token_threshold=args.token_threshold)
            write_json(directory / 'token_selection.json', selection)
    else:
        summary['status'] = 'area_measured' if engine.geographic_reference['valid'] else 'invalid_probe_reference'
    write_json(directory / 'summary.json', summary)
    return (selection, summary)

def save_probe_preview(space, proposals, states, directory):
    """First path, nearest area quartiles; selection uses geometry, never responses."""
    import cv2
    from PIL import Image, ImageDraw, ImageOps
    selected = sorted({int(np.argmin([abs(s['actual_area'] - a) for s in states])) for a in (0.0, 0.25, 0.5, 0.75, 1.0)})
    rgb = np.asarray(space.image)
    kernel = space.raw['get_kernel_size'](space.image.size)
    baseline = cv2.GaussianBlur(rgb, (kernel, kernel), sigmaX=kernel - 1)
    canvas = Image.new('RGB', (240 * len(selected), 270), 'white')
    draw = ImageDraw.Draw(canvas)
    for column, index in enumerate(selected):
        state = states[index]
        mask = proposals.union(state['sources'])
        perturbed = np.where(mask[..., None], baseline, rgb)
        preview = ImageOps.contain(Image.fromarray(perturbed), (240, 240))
        canvas.paste(preview, (column * 240, 25))
        draw.text((column * 240 + 4, 5), f"Deleted area: {state['actual_area']:.4f}", fill='black')
    canvas.save(directory / 'first_path_preview.png')
