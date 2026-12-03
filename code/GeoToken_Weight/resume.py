"""Resume between samples using the saved overlay as the completion signal."""

import json
import shutil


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
