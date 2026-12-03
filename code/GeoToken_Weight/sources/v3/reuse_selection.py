"""Read-only replay of a historical geographic token target, without model calls."""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_name(path):
    """Ignore cache location/revision folder, but retain model family and size."""
    parts = str(path).replace('\\', '/').rstrip('/').split('/')
    if 'snapshots' in parts:
        parts = parts[:parts.index('snapshots')]
    return parts[-1].removeprefix('models--').split('--')[-1].lower()


class SelectionCache:
    def __init__(self, path, args):
        root = Path(path).expanduser().resolve()
        if (root / 'attribution/config.json').is_file():
            root /= 'attribution'
        self.root = root
        self.config_path = root / 'config.json'
        self.config = read(self.config_path)
        self.require_weights = args.core == 'geo' and bool(args.weight)
        if self.config.get('core') != 'geo':
            raise ValueError('reuse_selection_from requires a geographic-selection run, not a baseline/TF run')
        if self.config.get('model') != args.model or checkpoint_name(self.config.get('model_path', '')) != checkpoint_name(args.model_path):
            raise ValueError('reuse_selection_from uses a different model/checkpoint; check model and model_path')
        if args.probe_area is None:
            raise ValueError('Specify probe_area to identify the historical screening setting')
        self.area = float(args.probe_area)
        self.is_area = self.config.get('mode') == 'area'
        defaults = dict(probe_signal='distance', probe_mask_type='sam', probe_area_mode='target',
                        probe_sides='deletion', probe_count=32, geo_length_km=50., token_threshold=0.,
                        exclude_first_n_tokens=0, exclude_coordinate_tokens=0, visual_filter=0)
        changed = [k for k, default in defaults.items()
                   if self.config.get(k, default) != getattr(args, k, default)]
        if not self.is_area and self.config.get('probe_area') != args.probe_area:
            changed.append('probe_area')
        # These affect which image the model sees. Optimization representation,
        # grid resolution, lr, regularizers and W1/WN are deliberately unrestricted.
        for k in ('min_image_tiles', 'max_image_tiles', 'gemma_pan_and_scan',
                  'pan_and_scan_min_crop_size', 'pan_and_scan_max_num_crops',
                  'pan_and_scan_min_ratio_to_activate'):
            if self.config.get(k) != getattr(args, k, None):
                changed.append(k)
        if self.config.get('enable_thinking', 0) != getattr(args, 'enable_thinking', 0):
            changed.append('enable_thinking')
        for k, default in (('blur_mode', 'gaussian'), ('blur_scale', 1.)):
            if (self.config.get(k) or default) != (getattr(args, k, None) or default):
                changed.append(k)
        if changed:
            raise ValueError('Historical selection settings differ: ' + ', '.join(changed)
                             + '; use the source settings or another source directory')
        self.prompt = self.config['prompt']
        self.probe_prompt = self.config.get('probe_prompt')
        self.probe_parser = self.config.get('probe_parser')
        self.entries = {}
        self.by_stem = {}
        for directory in sorted(root.iterdir()):
            if not directory.is_dir() or not (directory / 'reference.json').is_file():
                continue
            reference = read(directory / 'reference.json')
            image_path = reference.get('image_path')
            if not image_path:
                continue
            item = (directory, reference)
            self.entries.setdefault(Path(image_path).name, []).append(item)
            self.by_stem.setdefault(Path(image_path).stem, []).append(item)
        self.loaded = {}

    def selection_path(self, directory):
        if not self.is_area:
            return directory / 'token_selection.json'
        candidates = [p / 'attribution_selection.json' for p in (directory / 'probes').glob('area_*')
                      if math.isclose(float(p.name[5:]), self.area, rel_tol=0., abs_tol=1e-12)]
        if len(candidates) != 1:
            raise FileNotFoundError(f'{directory}: no unique saved selection for probe_area={self.area}')
        return candidates[0]

    def get(self, image_path, index):
        """Match by image identity; the output sequence number is only a tie-break."""
        image_path = Path(image_path)
        key = (str(image_path), index)
        if key in self.loaded:
            return deepcopy(self.loaded[key])
        candidates = self.entries.get(image_path.name, self.by_stem.get(image_path.stem, []))
        if not candidates:
            raise FileNotFoundError(f'No historical reference/selection for {image_path.name} in {self.root}; no new probes were run')
        exact = [x for x in candidates if x[0].name == f'{index:05d}_{image_path.stem}']
        if exact:
            candidates = exact
        results = []
        for directory, reference in candidates:
            selection_path = self.selection_path(directory)
            selection = read(selection_path)
            if reference.get('prompt', self.prompt) != self.prompt or selection.get('prompt') != self.prompt:
                raise ValueError(f'{directory}: reference and selection prompts disagree')
            if not reference.get('finished') or not reference.get('valid'):
                raise ValueError(f'{directory}: source reference is incomplete or invalid')
            if selection.get('core') != 'geo' or selection.get('formula') not in (None, 'G'):
                raise ValueError(f'{selection_path}: not a plain geographic token selection')
            if selection.get('original_token_ids', reference['token_ids']) != reference['token_ids']:
                raise ValueError(f'{selection_path}: original token IDs disagree with reference')
            from token_prefix import answer_tokens
            if selection['token_ids'] != answer_tokens(reference, 'source', 0):
                raise ValueError(f'{selection_path}: selected sequence disagrees with the complete saved answer')
            positions, eligible = selection['positions'], selection['eligible_positions']
            if (len(set(eligible)) != len(eligible) or
                    any(type(p) is not int or p < 0 or p >= len(selection['token_ids']) for p in eligible) or
                    positions != [p for p in eligible if p in set(positions)]):
                raise ValueError(f'{selection_path}: invalid selected/eligible token positions')
            if self.require_weights and positions:
                weights = selection.get('weights', [])
                if (selection.get('weight_mode') != 'correlation' or len(weights) != len(positions) or
                        not all(isinstance(w, (float, int)) and math.isfinite(w) and w > 0 for w in weights)):
                    raise ValueError(f'{selection_path}: missing or invalid positive corr weights')
            metadata = dict(source_sample=str(directory), reference=str(directory / 'reference.json'),
                            selection=str(selection_path), reference_sha256=digest(directory / 'reference.json'),
                            selection_sha256=digest(selection_path), config_sha256=digest(self.config_path),
                            source_sample_index=directory.name.split('_', 1)[0], current_sample_index=index,
                            reference_generation_calls=0, probe_generation_calls=0, probe_tf_calls=0)
            results.append((reference, selection, metadata))
        signatures = {(tuple(r['token_ids']), tuple(s['positions']), tuple(s.get('weights', []))) for r, s, _ in results}
        if len(signatures) > 1:
            raise ValueError(f'{image_path.name}: multiple different historical selections; use an unambiguous source run')
        self.loaded[key] = results[0]
        return deepcopy(results[0])

    def preflight(self, items, args):
        output = Path(args.output_dir).resolve()
        if output == self.root or self.root in output.parents or output in self.root.parents:
            raise ValueError('Reuse output must be separate from the historical source directory')
        for index, sample in items:
            image = Path(args.image_folder) / sample[args.image_key]
            _, _, provenance = self.get(image, index)
            previous = output / f'{index:05d}_{image.stem}' / 'selection_reuse.json'
            if args.resume and previous.exists():
                old = read(previous)
                if any(old.get(k) != provenance[k] for k in ('reference_sha256', 'selection_sha256', 'config_sha256')):
                    raise ValueError(f'{previous.parent}: historical selection changed since this output was created')


def restore_selection(args, space, reference, saved):
    """Keep token positions/corr values; recompute only the requested loss scale."""
    from targets import Target
    from token_selection import select
    from token_weighting import reference_token_count, task_coefficient_total, token_loss_reduction

    target = Target.for_attribution(space.teacher.processor.tokenizer, reference,
                                   args.exclude_coordinate_tokens, exclude_first_n_tokens=0)
    if saved['token_ids'] != target.tokens or saved['eligible_positions'] != target.positions:
        raise ValueError('Historical token layout differs from the current tokenizer/exclusion policy')
    positions = saved['positions']
    if len(set(positions)) != len(positions) or any(p not in target.positions for p in positions):
        raise ValueError('Historical selected positions are duplicated or outside the eligible target')
    if positions != [p for p in target.positions if p in set(positions)]:
        raise ValueError('Historical selected positions are not in answer order')
    if args.core == 'tf':
        result = select(args, space, reference)[0]
        result['prompt'] = saved['prompt']
        return result
    result = deepcopy(saved)
    if args.weight and positions:
        weights = result.get('weights')
        if result.get('weight_mode') != 'correlation' or not weights or len(weights) != len(positions):
            raise ValueError('Historical selection lacks aligned corr weights; use a saved corr run')
        if not all(isinstance(w, (int, float)) and math.isfinite(w) and w > 0 for w in weights):
            raise ValueError('Historical corr weights must be positive finite numbers')
        result['normalized_weights'] = [w / sum(weights) for w in weights]
    elif not args.weight:
        for field in ('weights', 'normalized_weights', 'weight_source'):
            result.pop(field, None)
        for token in result.get('tokens', []):
            token.pop('weight', None)
            token.pop('normalized_weight', None)
    count = reference_token_count(reference, space.teacher.processor.tokenizer)
    result.update(weight_requested=bool(args.weight), correlation_weighting=bool(args.weight),
                  normalize_token_loss=int(args.normalize_token_loss), task_weight=args.task_weight,
                  reference_token_count=count, reduction=token_loss_reduction(args),
                  task_coefficient_sum=task_coefficient_total(args, len(positions), reference_count=count))
    return result
