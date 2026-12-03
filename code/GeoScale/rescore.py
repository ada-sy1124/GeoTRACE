"""Read original masks/answers. Reuse native preprocessing, ranking, TF and AUC."""
from pathlib import Path
import time
from types import SimpleNamespace

from GeoRound.models import MODELS
from GeoRound.io import read, write
from GeoScale.scoring import PROTOCOL, TOKEN_AUC_SCORING, TOKEN_SUPPORT_FORMULA, summarize_sample
from GeoRound.geo_scoring import SCORING_ID, DEFAULT_COORDINATES
from GeoRound.token_prefix import original_selection_positions
from GeoRound.sample_range import includes, sampling_metadata, selection_description
from GeoRound.result_storage import load_model_masks
from GeoRound.blur_baseline import settings as blur_settings, cache_matches_baseline
from GeoRound.prompt_runtime import geographic_settings, geographic_early_stop, matching_reference, cache_matches, stamp as stamp_geo
from GeoRound.coordinate_output import parse_coordinate_answer
from GeoScale.native_metrics import definition as native_definition, random_controls, native_summary, array_digest, fingerprint
from GeoRound.backbone_options import BACKBONE_KEYS
from GeoRound.models import checkpoint_name


def evaluate(options, extra, source, selection_root, root, *, random_seed=None,
             endpoint_root=None, model_state=None):
    start_sample = getattr(options, 'start_sample', 0)
    sampling = sampling_metadata(options)
    selected_indices = set(sampling['sample_indices']) if sampling else None
    requested = selection_description(options, sampling)
    from GeoToken_Weight.sources.v3.raw.evaluation import TokenSupport, auc, ranking
    import numpy as np
    saved = read(source / "config.json")
    evaluation_prompt, evaluation_limit = geographic_settings(SimpleNamespace(
        probe_max_new_tokens=(saved.get("probe_max_new_tokens", 64)
                              if options.probe_max_new_tokens is None else options.probe_max_new_tokens)),
        "evaluation")
    baseline = blur_settings(saved)
    num_random = getattr(extra, 'num_random', 16)
    random_grid_size = getattr(extra, 'random_grid_size', 32)
    family = MODELS[options.model]["model"]
    if saved["model"] != family:
        raise ValueError("--model does not match the saved attribution model")
    target_config = read(selection_root / "config.json")
    if target_config["model"] != family:
        raise ValueError("Common token target must use the same model")
    model_path = options.model_path or str(Path(options.model_cache)/MODELS[options.model]['checkpoint'])
    for config in (saved, target_config):
        if config.get('model_path') and checkpoint_name(config['model_path']) != checkpoint_name(model_path):
            raise ValueError('Evaluation and shared token target must use the same checkpoint, including model size')
    context = {k: saved.get(k) for k in ('attn_implementation', *BACKBONE_KEYS)}
    context.update(model=family, checkpoint=checkpoint_name(model_path),
                   dtype=options.dtype or saved.get('dtype'), seed=options.seed,
                   coordinate_early_stop=geographic_early_stop())
    previous_metadata = read(root/'experiment.json') if (root/'experiment.json').exists() else {}
    for name, value in (('input_dir', source), ('selection_from', selection_root)):
        if previous_metadata.get(name) and Path(previous_metadata[name]).resolve() != value.resolve():
            raise ValueError(f'Evaluation {name} changed; use a new output directory for a different source')
    output = root / "evaluation"
    metadata = dict(protocol=PROTOCOL, geographic_scoring=SCORING_ID, model=options.model, core=options.core,
        model_default_coordinates=[list(pair) for pair in sorted(DEFAULT_COORDINATES.get(saved["model"], ()))],
        perturbation_baseline=baseline,
        input_dir=str(source), selection_from=str(selection_root),
        attribution_prompt=saved["prompt"], token_prompt=target_config["prompt"],
        ell=saved.get("geo_length_km") if options.core == "distance" else None,
        method=saved.get("method"), regularizer=saved.get("regularizer"), mask_type=saved.get("mask_type"),
        comparison_representation="grid",
        taus=extra.taus, p=extra.p, start_sample=start_sample, max_samples=options.max_samples,
        eval_grid_size=options.eval_grid_size, eval_steps=options.eval_steps,
        probe_max_new_tokens=evaluation_limit, geographic_prompt=evaluation_prompt,
        coordinate_early_stop=geographic_early_stop(),
        geographic_formula="1/(1+(WGS84_distance_km/tau)**p)",
        token_formula=TOKEN_SUPPORT_FORMULA,
        token_auc_scoring=TOKEN_AUC_SCORING,
        token_auc_formula="area integral of (G(image)-G(full_blur))/(G(original)-G(full_blur)); G=token_formula",
        token_endpoint_policy="nonpositive or missing gap => missing Token AUC; no clipping or epsilon",
        token_target_mode="self" if selection_root == source else "explicit_shared",
        token_weights="equal; screening corr weights are not evaluation weights",
        endpoint_normalization=dict(Token_AUC=True, Geo_AUC=False, Token_native=False, Geo_native=False),
        missing="Existing GeoRound None/default-zero policy; all other invalid answers missing",
        geography_only=extra.geography_only, original_settings=saved, evaluation_context=context, **sampling)
    metadata['native_metrics'] = dict(native_definition(), num_random=num_random,
                                      random_grid_size=random_grid_size,
                                      enabled=random_seed is None, seed=options.seed)
    if random_seed is not None:
        metadata.update(ranking="uniform_random_permutation", random_seed=int(random_seed),
                        native_mask_evaluation=False, method="random_ranking", regularizer=None,
                        attribution_reused_for="shape and fixed targets only")
    write(root / "experiment.json", metadata)
    model_state = {} if model_state is None else model_state
    loaded, eval_args, runtime = (model_state.get(k) for k in ("loaded", "eval_args", "runtime"))
    if runtime is not None:
        write(root / "runtime.json", runtime)
    directories = sorted(p.parent for p in source.glob("*/source_mask.npy")
                         if (int(p.parent.name.split('_')[0]) in selected_indices
                             if selected_indices is not None else
                             includes(int(p.parent.name.split('_')[0]), start_sample, options.max_samples)))
    directories = [d for d in directories if not (d / "metrics.json").exists()
                   or read(d / "metrics.json").get("status") not in
                   ("invalid_reference", "undefined_attribution")]
    print(f"Evaluation: requested {requested}; {len(directories)} saved masks; "
          f"attribution: {source}; token target: {selection_root}; "
          f"mode={'cached arithmetic only' if extra.geography_only else 'fill missing model evaluations'}", flush=True)
    for directory in directories:
        sample_id = directory.name
        target_dir = selection_root / sample_id
        destination = output / sample_id
        destination.mkdir(parents=True, exist_ok=True)
        reference = read(target_dir / "reference.json")
        token_prompt = reference["prompt"]
        selection_path = target_dir / "token_selection.json"
        token_selection = read(selection_path) if selection_path.exists() else None
        # Attribution may remove N leading IDs; evaluation keeps the original prefix.
        selected = (original_selection_positions(token_selection, target_config)
                    if token_selection is not None else None)
        local_geo_path = ((endpoint_root / sample_id) if endpoint_root else destination) / "geo_reference.json"
        candidates = [target_dir/"evaluation/geo_reference.json", target_dir/"geo_reference.json", local_geo_path]
        saved_geo = {path: read(path) for path in candidates if path.exists()}
        geo_reference = matching_reference(reference, saved_geo.values(), evaluation_prompt)
        geo_path = next((path for path, answer in saved_geo.items() if answer is geo_reference), local_geo_path)
        # Never overwrite the screening reference with an evaluation under a different prompt.
        if geo_reference is not None and geo_reference.get("reference_source") == "original_answer":
            write(local_geo_path, geo_reference)
        # Changing selected positions only needs a new reduction, not a new TF.
        # A changed full reference, however, must not reuse old prefix logp.
        prior_targets = read(destination/"targets.json") if (destination/"targets.json").exists() else None
        cached_ids = prior_targets.get("reference_token_ids") if prior_targets else None
        if cached_ids is None and prior_targets and prior_targets.get("reference_matches_attribution"):
            cached_ids = read(directory/"reference.json")["token_ids"]
        cached_prompt = prior_targets.get("token_prompt", saved["prompt"]) if prior_targets else saved["prompt"]
        previous = source / "evaluation" / sample_id
        values = np.load(directory / "source_mask.npy")
        index = int(sample_id.split('_')[0])
        rank_seed = (options.seed+index if random_seed is None else
                     int(np.random.SeedSequence([random_seed, index]).generate_state(1)[0]))
        # Constant scores invoke the existing ranking's uniform tie permutation.
        # Neither mask strength nor its spatial pattern enters the random order.
        labels, order, scores, indices, areas = ranking(
            values if random_seed is None else np.zeros_like(values),
            options.eval_grid_size, options.eval_steps, rank_seed)
        reuse_own_curve = False
        current_grid = destination / "evaluation_grid.npz"
        if current_grid.exists():
            with np.load(current_grid) as old_grid:
                reuse_own_curve = (np.array_equal(labels, old_grid["labels"]) and
                                   np.array_equal(order, old_grid["order"]))
        mask_digest = array_digest(values)
        grid_digest = fingerprint(dict(labels=array_digest(labels), order=array_digest(order)))
        # Only reuse curve coordinates if the actual evaluated pixel order agrees.
        grid_path = previous / "evaluation_grid.npz"
        reuse_curve = False
        if grid_path.exists():
            with np.load(grid_path) as old_grid:
                reuse_curve = np.array_equal(labels, old_grid["labels"]) and np.array_equal(order, old_grid["order"])
        rank = np.empty_like(order)
        rank[order] = np.arange(len(order))
        points = {}
        counts = dict(new_token_tf_calls=0, new_coordinate_calls=0, reused_coordinate_points=0,
                      new_token_seconds=0., new_coordinate_seconds=0.,
                      new_random_coordinate_calls=0, new_random_coordinate_seconds=0.)
        started = time.perf_counter()
        space = support = channel = masks = None

        def initialize():
            nonlocal loaded, eval_args, runtime, space, support, masks
            if loaded is None:
                from GeoRound.evaluate_run import runtime_info, standalone_values
                from GeoToken_Weight.sources.v3.raw.adapters import load
                from GeoToken_Weight.sources.v3.raw.records import seed_all
                values = standalone_values(saved, output, options.eval_steps,
                                                        evaluation_limit)
                values.update(model_path=options.model_path or str(Path(options.model_cache)/MODELS[options.model]["checkpoint"]),
                              device_map=options.device_map, image_folder=options.image_folder, **baseline)
                if options.dtype:
                    values["dtype"] = options.dtype
                eval_args = SimpleNamespace(**values)
                seed_all(options.seed)
                loaded = load(eval_args)
                runtime = runtime_info(loaded[0])
                model_state.update(loaded=loaded, eval_args=eval_args, runtime=runtime)
                write(root / "runtime.json", runtime)
            if space is None:
                import torch
                from GeoToken_Weight.sources.v3.space import prepare
                from GeoToken_Weight.sources.v3.raw.records import seed_all
                eval_args.seed = options.seed+index
                seed_all(eval_args.seed)
                image_path = Path(reference["image_path"])
                image_path = Path(options.image_folder) / image_path.relative_to(target_config["image_folder"])
                space = prepare(eval_args, loaded, image_path, token_prompt)
                support = TokenSupport(space.teacher, reference)
                if selected is not None and not set(selected).issubset(support.positions):
                    raise ValueError(f"{sample_id}: selected positions are outside the fixed reference")
                if random_seed is None:
                    masks = torch.as_tensor(load_model_masks(directory), device=space.x.device,
                                            dtype=torch.float32)[:, None]
                    if masks.shape[0] != space.x.shape[0] or masks.shape[-2:] != space.x.shape[-2:]:
                        raise ValueError("Saved native mask and evaluation preprocessing differ")

        if geo_reference is None and not extra.geography_only:
            initialize()
            from GeoToken_Weight.sources.v3.geography import CoordinateChannel
            from GeoToken_Weight.sources.v3.raw.records import model_devices
            channel = CoordinateChannel(eval_args, loaded, space, destination, model_devices(loaded[0]),
                                        options.seed+index, phase="evaluation")
            stamp = time.perf_counter()
            geo_reference = channel.generate(space.x, False, "evaluation", "X")
            geo_reference = dict(geo_reference, prompt=evaluation_prompt, max_new_tokens=evaluation_limit)
            write(geo_path,geo_reference)
            counts["new_coordinate_calls"] += 1
            counts["new_coordinate_seconds"] += time.perf_counter()-stamp
        elif geo_reference is None:
            raise FileNotFoundError(f"{geo_path}: run evaluation without --geography_only to generate the coordinate reference")

        def pixels_for(key):
            import torch
            from GeoToken_Weight.sources.v3.raw.representations import project_mask
            if key == "X":
                return space.x
            if key == "B":
                return space.b
            if key.startswith("native_"):
                keep = masks if key == "native_I" else 1-masks
            else:
                _, side, k = key.split('_')
                keep = rank[labels] < int(k)
                if side == "D":
                    keep = ~keep
                scalar = torch.as_tensor(keep, device=space.x.device, dtype=torch.float32)[None, None]
                keep = project_mask(scalar, space.x, space.resolution, space.image.size)
            return space.x*keep + space.b*(1-keep)

        def point(key):
            nonlocal channel
            if key in points:
                return points[key]
            path = destination / "points" / (key+".json")
            cache_path = path
            if endpoint_root is not None and key in ("X", "B"):
                cache_path = endpoint_root / sample_id / "points" / (key+".json")
            input_signature = fingerprint(dict(context=context, image=reference['image_path'], key=key,
                mask=mask_digest if key.startswith('native_') else None,
                grid=grid_digest if key.startswith('curve_') else None))
            if cache_path.exists() and (reuse_own_curve or not key.startswith("curve_")):
                value = read(cache_path)
                if (value.get('input_signature', input_signature) != input_signature
                        or previous_metadata.get('evaluation_context', context) != context):
                    value = {}
                legacy = saved_geo.get(cache_path.parent.parent/"geo_reference.json")
                if legacy is None and prior_targets:
                    legacy_path = Path(prior_targets.get("geo_reference_from", ""))
                    legacy = saved_geo.get(legacy_path)
                    if legacy is None and legacy_path.is_file():
                        legacy = read(legacy_path)
                if not cache_matches(value, geo_reference, evaluation_prompt, evaluation_limit, legacy):
                    for field in ("distance", "coordinate_source"):
                        value.pop(field, None)
                if key != "X" and not cache_matches_baseline(value, previous_metadata.get('perturbation_baseline', saved)):
                    value = {}
                # Older caches contain answers without source metadata. Keep
                # the saved answer; identify the file it was actually read from.
                if "distance" in value:
                    value.setdefault("coordinate_source", str(path))
                if (value.get("reference_token_ids", cached_ids) != reference["token_ids"] or
                        value.get("token_prompt", cached_prompt) != token_prompt):
                    for field in ("token_logp", "token_positions", "Token"):
                        value.pop(field,None)
            else:
                old_path = previous / "points" / (key+".json")
                if random_seed is not None and key in ("X", "B"):
                    candidate = source.parent / "evaluation" / sample_id / "points" / (key+".json")
                    if candidate.exists():
                        old_path = candidate
                old = read(old_path) if old_path.exists() and (reuse_curve or not key.startswith("curve_")) else {}
                legacy_path = old_path.parent.parent/"geo_reference.json"
                legacy = read(legacy_path) if legacy_path.exists() else None
                if legacy is None:
                    legacy = saved_geo.get(target_dir/"geo_reference.json")
                if not cache_matches(old, geo_reference, evaluation_prompt, evaluation_limit, legacy):
                    old.pop("distance", None)
                if key != "X" and not cache_matches_baseline(old, saved):
                    old = {}
                if old.get('input_signature', input_signature) != input_signature:
                    old = {}
                value = {k: old[k] for k in ("distance",) if k in old}
                if old.get("token_prompt", saved["prompt"]) == token_prompt and "Token" in old:
                    value["Token"] = old["Token"]
                if random_seed is not None and key in ("X", "B"):
                    old_target_path = old_path.parent.parent / "targets.json"
                    old_targets = read(old_target_path) if old_target_path.exists() else {}
                    if (old_targets.get("reference_token_ids") == reference["token_ids"] and
                            old.get("token_prompt", old_targets.get("token_prompt", saved["prompt"])) == token_prompt):
                        value.update({k: old[k] for k in ("token_logp", "token_positions") if k in old})
                if "distance" in value:
                    value["coordinate_source"] = str(old_path)
                    counts["reused_coordinate_points"] += 1
            if key == "X":
                value["distance"] = dict(answers=[geo_reference])
                value["coordinate_source"] = str(geo_path)
            need_model = not extra.geography_only and ("distance" not in value or "token_logp" not in value)
            if need_model:
                import torch
                initialize()
                with torch.no_grad():
                    pixels = pixels_for(key)
                    if "distance" not in value:
                        if key == "X":
                            answer = geo_reference
                        else:
                            if channel is None:
                                from GeoToken_Weight.sources.v3.geography import CoordinateChannel
                                from GeoToken_Weight.sources.v3.raw.records import model_devices
                                channel = CoordinateChannel(eval_args, loaded, space, destination,
                                                            model_devices(loaded[0]), options.seed+index,
                                                            phase="evaluation")
                            stamp = time.perf_counter()
                            answer = channel.generate(pixels, False, "evaluation", key)
                            counts["new_coordinate_calls"] += 1
                            counts["new_coordinate_seconds"] += time.perf_counter()-stamp
                        value["distance"] = dict(answers=[answer])
                        value["coordinate_source"] = "greedy geographic evaluation; common fixed reference"
                    if "token_logp" not in value:
                        stamp = time.perf_counter()
                        value["token_logp"] = support.token_logprobs(pixels).cpu().tolist()
                        value["token_positions"] = support.positions
                        counts["new_token_seconds"] += time.perf_counter()-stamp
                        counts["new_token_tf_calls"] += 1
            if "distance" not in value:
                # Offline mode reports missing data; it never synthesizes a coordinate or launches a model.
                value["distance"] = dict(answers=[dict(valid=False, error="not_evaluated", text="", finished=False)])
                value["coordinate_source"] = "missing"
            else:
                value['distance'] = dict(value['distance'], answers=[
                    parse_coordinate_answer(answer) for answer in value['distance']['answers']])
            # Keep absent offline points out of the cache so a later GPU pass can fill them.
            if value["coordinate_source"] != "missing" and not extra.geography_only:
                value = stamp_geo(value, geo_reference, evaluation_prompt, evaluation_limit)
                value['perturbation_baseline'] = baseline
                value['input_signature'] = input_signature
                value["token_prompt"] = token_prompt
                value["reference_token_ids"] = reference["token_ids"]
                if endpoint_root is not None and key in ("X", "B"):
                    write(cache_path, value)
                write(path, value)
            points[key] = value
            return value

        native = {side: point("native_"+side) for side in ("I", "D")} if random_seed is None else None
        endpoints = {0: point("B"), len(order): point("X")}
        curves = []
        for k in indices:
            sides = {}
            for side in ("I", "D"):
                sides[side] = endpoints[k if side == "I" else len(order)-k] if k in endpoints else point(f"curve_{side}_{k}")
            curves.append(dict(area=float(areas[k]), selected_cells=k, **sides))
        rows = summarize_sample(curves, native, list(points.values()), geo_reference, family,
                                extra.taus, extra.p, selected, auc)
        if native is not None:
            def generate_random(key, side, random_mask):
                nonlocal channel
                import torch
                from GeoToken_Weight.sources.v3.raw.representations import project_mask
                initialize()
                if channel is None:
                    from GeoToken_Weight.sources.v3.geography import CoordinateChannel
                    from GeoToken_Weight.sources.v3.raw.records import model_devices
                    channel = CoordinateChannel(eval_args, loaded, space, destination,
                                                model_devices(loaded[0]), options.seed+index,
                                                phase='evaluation')
                with torch.no_grad():
                    scalar = torch.as_tensor(random_mask, device=space.x.device,
                                             dtype=torch.float32)[None, None]
                    mask = project_mask(scalar, space.x, space.resolution, space.image.size)
                    keep = mask if side == 'I' else 1-mask
                    pixels = space.x*keep + space.b*(1-keep)
                    stamp = time.perf_counter()
                    answer = channel.generate(pixels, False, 'evaluation', key)
                    elapsed = time.perf_counter()-stamp
                counts['new_random_coordinate_calls'] += 1
                counts['new_random_coordinate_seconds'] += elapsed
                # Totals include random calls; the random fields are a subset.
                counts['new_coordinate_calls'] += 1
                counts['new_coordinate_seconds'] += elapsed
                print(f'{sample_id}: random native mask {key}', flush=True)
                return answer

            context = {k: saved.get(k) for k in ('model', 'attn_implementation', *BACKBONE_KEYS)}
            context.update(model_path=options.model_path or str(Path(options.model_cache)/MODELS[options.model]['checkpoint']),
                           dtype=options.dtype or saved.get('dtype'), device_map=options.device_map,
                           image=str(reference['image_path']), prompt=evaluation_prompt,
                           max_new_tokens=evaluation_limit, coordinate_early_stop=geographic_early_stop(),
                           perturbation_baseline=baseline)
            draws, random_stats = ([], dict(random_grid_size=random_grid_size, unique_random_masks=0))
            if num_random:
                draws, random_stats = random_controls(values, sample_id, options.seed, random_grid_size,
                    num_random, destination/'native_random.json', context, generate_random,
                    can_generate=not extra.geography_only and bool(geo_reference.get('valid')))
            native_answers = {s: native[s]['distance']['answers'][0] for s in ('I', 'D')}
            for row, metrics in zip(rows, native_summary(values, native_answers, draws, geo_reference,
                                                        family, extra.taus, extra.p)):
                row.update(metrics, **random_stats, native_metrics_protocol=native_definition()['protocol'])
                # These copies allow the report to use one shared image cohort
                # for every term of the random-adjusted difference.
                row.update(random_native_I=metrics['native_I'], random_native_D=metrics['native_D'],
                           random_native_gap=metrics['native_gap'])
        native_metrics = read(directory / "metrics.json")
        for row in rows:
            row.update(sample=sample_id, model=options.model, core=options.core,
                       ell=metadata["ell"], mask_type="grid", attribution_mask_type=saved.get("mask_type"),
                       method=saved.get("method"), selection_from=str(selection_root),
                       attribution_seconds=native_metrics.get("attribution_seconds"),
                       mean_strength=row.get('mean_strength', native_metrics.get("mean_strength")),
                       support_area=row.get('support_area', native_metrics.get("support_area")),
                       high_strength_area=row.get('high_strength_area', native_metrics.get("high_strength_area")))
            if random_seed is not None:
                row.update(method="random_ranking", attribution_seconds=None, mean_strength=None,
                           support_area=None, high_strength_area=None)
        write(destination / "scores.json", rows)
        if random_seed is not None:
            # Curves can be inspected/reduced without loading a model again.
            write(destination / "curves.json", curves)
        if not extra.geography_only:
            np.savez_compressed(destination / "evaluation_grid.npz", labels=labels, order=order,
                                indices=indices, areas=areas, seed=rank_seed)
        write(destination / "targets.json", dict(reference_from=str(target_dir / "reference.json"),
            token_prompt=token_prompt, attribution_prompt=saved["prompt"],
            reference_token_ids=reference["token_ids"], geo_reference_from=str(geo_path), selected_positions=selected,
            geographic_prompt=evaluation_prompt, geographic_max_new_tokens=evaluation_limit,
            reference_matches_attribution=(reference["token_ids"] == read(directory / "reference.json")["token_ids"]
                                           and token_prompt == saved["prompt"])))
        costs = read(destination / "costs.json") if (destination / "costs.json").exists() else {k: 0 for k in counts}
        for key, value in counts.items():
            costs[key] = costs.get(key, 0) + value
        costs["wall_seconds_last_attempt"] = time.perf_counter()-started
        write(destination / "costs.json", costs)
        print(f"{sample_id}: " + " | ".join(f"tau={r['tau']:g} Geo I/D={r['Geo_I']}/{r['Geo_D']} "
              f"Token I/D={r['Token_I']}/{r['Token_D']}" for r in rows), flush=True)
    write(root / "missing_samples.json", [])
    write(root / "evaluation_coverage.json", dict(start_sample=start_sample,
        stop_sample=(start_sample+options.max_samples if options.max_samples else None) if not sampling else None,
        requested_samples=options.random_samples if sampling else options.max_samples,
        saved_masks=len(directories), evaluated_masks=len(directories), **sampling))
    print(f"Evaluation finished: {len(directories)} masks evaluated; "
          f"requested {requested}", flush=True)
    from GeoScale.report import report
    report([root], root / "summary")
