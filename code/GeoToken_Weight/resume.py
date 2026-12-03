"""Resume between samples using the saved overlay as the completion signal."""

import json
import shutil


def check_probe_resume(root, args, prompt=None, parser=None, answer_prompt=None, protocol=None,
                       mask_update_metric=None):
    path = root / "config.json"
    if not args.resume or not path.exists():
        return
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
    if new_reuse:
        keys = ('normalize_token_loss', 'weight', 'lr', 'L1', 'L2', 'L3', 'size',
                'iterations', 'ig_iter', 'momentum', 'gamma', 'mask_type')
        if getattr(args, 'normalize_token_loss', 1):
            keys += ('task_weight',)
        changed = [key for key in keys if previous.get(key) != getattr(args, key, None)]
        if changed:
            raise ValueError('Reused-target experiment settings changed (' + ', '.join(changed)
                             + '); use a new output directory')
    adaptive = bool(getattr(args, 'adaptive_regularization', 0))
    if bool(previous.get('adaptive_regularization', 0)) != adaptive:
        raise ValueError('Cannot change adaptive_regularization when resuming; use a new output directory')
    if adaptive:
        keys = ('reg_ratio_L1', 'reg_ratio_L2', 'reg_ratio_L3', 'gamma')
        changed = [key for key in keys if previous.get(key) != getattr(args, key)]
        if changed:
            raise ValueError(f"Adaptive regularization changed ({', '.join(changed)}); use a new output directory")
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
    if args.mode != "area" and args.core not in ("geo", "intersection", "union"):
        return
    if previous.get("probe_signal", "distance") != getattr(args, "probe_signal", "distance"):
        raise ValueError("Cannot change probe_signal when resuming; use a new output directory")
    old_mode = previous.get("probe_answer_mode", "free")
    if old_mode != args.probe_answer_mode:
        raise ValueError(
            f"Cannot resume {old_mode} probes with {args.probe_answer_mode} probes. "
            "Use a new output directory, or explicitly retain --probe_answer_mode free for a legacy run."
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


def skip_sample(directory, resume, rows, mode="attribute"):
    if not resume or not directory.exists():
        return False
    # Area calibration produces no overlay; its final per-sample metrics mark completion.
    if mode == "area" and (directory/"metrics.json").exists():
        try:
            metrics = json.loads((directory/"metrics.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            pass
        else:
            if metrics.get("mode") == "area" and metrics.get("status") in (
                    "area_measured", "invalid_reference", "invalid_probe_reference"):
                rows.append(metrics)
                print(f"{directory.name}: resume skip (area experiment complete)", flush=True)
                return True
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
