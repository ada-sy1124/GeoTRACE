"""Resume between samples using the saved overlay as the completion signal."""

import json
import shutil


def check_run_settings(previous, args, *, prompt=None):
    """Resume may extend the sample range, but cannot mix different experiments."""
    from recipes import checkpoint_name
    from backbone_options import BACKBONE_KEYS
    keys = ('model', 'mode', 'seed', 'dtype', 'attn_implementation', 'max_new_tokens',
            'image_key', 'data_sha256', 'exclude_first_n_tokens', *BACKBONE_KEYS)
    changed = [k for k in keys if k in previous and hasattr(args, k)
               and previous[k] != getattr(args, k)]
    if previous.get('model_path') and hasattr(args, 'model_path'):
        if checkpoint_name(previous['model_path']) != checkpoint_name(args.model_path):
            changed.append('model_path')
    if prompt is not None and previous.get('prompt') != prompt:
        changed.append('prompt')
    for key, default in (('blur_mode', 'gaussian'), ('blur_scale', 1.)):
        if (previous.get(key) or default) != default:
            changed.append(key)
    if changed:
        raise ValueError('Run settings changed (' + ', '.join(changed)
                         + '); use a new output directory')


def check_optimizer_resume(root, args, *, prompt=None):
    """Do not mix old W100/WN masks or different optimization settings with W1."""
    path = root / 'config.json'
    if not args.resume or not path.exists():
        return
    previous = json.loads(path.read_text(encoding='utf-8'))
    check_run_settings(previous, args, prompt=prompt)
    if getattr(args, 'mode', 'attribute') == 'area':
        return
    if previous.get('adaptive_regularization', 0):
        raise ValueError('Historical adaptive_regularization masks cannot resume as fixed regularization; '
                         'use a new output directory. Saved token selection can still be reused.')
    core = getattr(args, 'core', 'geo')
    normalized = previous.get('normalize_token_loss', 0 if core == 'raw' else 1)
    if normalized or (core == 'geo' and not previous.get('weight', 1)):
        raise ValueError('Task objective changed: this entry now uses fixed W1 '
                         '(normalize_token_loss=0, corr weights with mean one). '
                         'Use a new output directory; historical geographic token selection '
                         'can still be reused with --reuse_selection_from.')
    keys = ('core', 'method', 'lr', 'L1', 'L2', 'L3', 'size', 'iterations',
            'ig_iter', 'momentum', 'gamma', 'mask_type')
    changed = [key for key in keys if key in previous and hasattr(args, key)
               and previous[key] != getattr(args, key)]
    if changed:
        raise ValueError('Optimization settings changed (' + ', '.join(changed)
                         + '); use a new output directory')


def check_probe_resume(root, args, prompt=None, parser=None, answer_prompt=None, protocol=None,
                       mask_update_metric=None):
    path = root / "config.json"
    if not args.resume or not path.exists():
        return
    check_optimizer_resume(root, args)
    previous = json.loads(path.read_text(encoding="utf-8"))
    if mask_update_metric is not None and args.mode != 'area':
        old_metric = previous.get('mask_update_metric', 'euclidean')
        if old_metric != mask_update_metric:
            raise ValueError(
                f'Mask update metric changed ({old_metric} -> {mask_update_metric}); '
                'use a new output directory. Historical token selection may still be reused '
                'with --reuse_selection_from; old masks cannot be resumed as new updates.')
    old_reuse = previous.get('reuse_selection_from')
    new_reuse = getattr(args, 'reuse_selection_from', None)
    if old_reuse != new_reuse:
        raise ValueError('Cannot change reuse_selection_from when resuming; use a new output directory')
    keys = ('probe_count', 'geo_length_km', 'probe_sides', 'probe_area_mode',
            'probe_mask_type', 'token_threshold')
    if args.mode != 'area':
        keys += ('probe_area',)
    changed = [key for key in keys if key in previous and hasattr(args, key)
               and previous[key] != getattr(args, key)]
    if changed:
        raise ValueError('Screening settings changed (' + ', '.join(changed)
                         + '); use a new output directory')
    if answer_prompt is not None:
        expected = dict(prompt=answer_prompt, probe_prompt=prompt, evaluation_protocol=protocol,
                        probe_parser=parser, probe_signal=args.probe_signal)
        changed = [key for key, value in expected.items() if previous.get(key) != value]
        if changed:
            raise ValueError(f"Prompt/geographic protocol changed ({', '.join(changed)}); use a new output directory")
    if bool(previous.get("exclude_coordinate_tokens", False)) != bool(getattr(args, "exclude_coordinate_tokens", False)):
        raise ValueError("Cannot change exclude_coordinate_tokens when resuming; use a new output directory")
    if bool(previous.get("visual_filter", False)) != bool(getattr(args, "visual_filter", False)):
        raise ValueError("Cannot change visual_filter when resuming; use a new output directory")
    if args.mode != "area" and args.core != "geo":
        return
    if previous.get("probe_signal", "distance") != getattr(args, "probe_signal", "distance"):
        raise ValueError("Cannot change probe_signal when resuming; use a new output directory")
    old_mode = previous.get("probe_answer_mode", "free")
    if old_mode != args.probe_answer_mode:
        raise ValueError(
            f"Cannot resume {old_mode} probes with {args.probe_answer_mode} probes. "
            "Use a new output directory; the legacy free mode is no longer supported."
        )
    if old_mode == "coordinate" and previous.get("probe_max_new_tokens", 64) != args.probe_max_new_tokens:
        raise ValueError("Cannot change probe_max_new_tokens when resuming; use a new output directory")
    if old_mode == "coordinate" and (
        (prompt is not None and previous.get("probe_prompt") != prompt)
        or (parser is not None and previous.get("probe_parser") != parser)
    ):
        raise ValueError("Coordinate probe prompt/parser changed; use a new output directory")


def save_run_metadata(path, value, resume):
    if not (resume and path.exists()):
        path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def skip_sample(directory, resume, rows, mode="attribute", probe_areas=None, probe_count=32):
    if not resume or not directory.exists():
        return False
    # Area calibration produces no overlay; its final per-sample metrics mark completion.
    if mode == "area" and (directory/"metrics.json").exists():
        try:
            metrics = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        else:
            complete = metrics.get('status') in ('invalid_reference', 'invalid_probe_reference')
            if metrics.get('status') == 'area_measured':
                complete = bool(probe_areas)
                for area in probe_areas or ():
                    target = directory / 'probes' / ('area_' + str(area))
                    try:
                        row = json.loads((target / 'area_metrics.json').read_text())
                        complete = complete and row['requested_probes'] == probe_count
                        complete = complete and (target / 'attribution_selection.json').is_file()
                        complete = complete and (target / 'summary.json').is_file()
                    except (OSError, ValueError, KeyError):
                        complete = False
            if metrics.get("mode") == "area" and complete:
                rows.append(metrics)
                print(f"{directory.name}: resume skip (area experiment complete)", flush=True)
                return True
    if mode == 'area':
        print(f'{directory.name}: resume missing target areas; keep completed areas', flush=True)
        return False
    if any(path.is_file() and not path.name.startswith('absolute_')
           for path in directory.glob("*overlay.*")):
        print(f"{directory.name}: resume skip (overlay exists)", flush=True)
        # Existing metrics only rebuild the summary; they never decide completion.
        try:
            metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            print(f"{directory.name}: metrics unavailable; omitted from summary", flush=True)
        else:
            extra = {"insertion", "deletion", "image_size", "patch_shape", "anyres_resolution"}
            rows.append({key: value for key, value in metrics.items() if key not in extra})
        return True
    print(f"{directory.name}: resume remove unfinished sample and restart", flush=True)
    shutil.rmtree(directory)
    return False
