"""Final distance/TF attribution and SAM-area calibration arguments."""
import argparse
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[3]/'GeoRound'))
from backbone_options import EXTENDED_MODELS, add_backbone_options
from blur_baseline import add_options as add_blur_options
from sample_range import add_start_option, add_random_option, nonnegative
from token_weighting import fixed_objective_metadata
from recipes import apply_optimization_defaults

def arguments(argv=None):
    p = argparse.ArgumentParser(description='Final geographic selection, matched TF, and area calibration', allow_abbrev=False)
    p.add_argument('--mode', choices=('area', 'attribute'), default='attribute')
    p.add_argument('--core', choices=('geo', 'tf'), default='geo', help='core')
    add_start_option(p)
    add_random_option(p)
    p.add_argument('--exclude_coordinate_tokens', type=int, choices=(0, 1), default=0,
                   help='Exclude parsed first/final coordinate tokens from selection and attribution scores; '
                        'keep their original IDs in the TF prefix')
    p.add_argument('--method', choices=('iGOS++',), default='iGOS++', help='method')
    p.add_argument('--model_path', required=True)
    p.add_argument('--model', choices=('qwen3', 'gemma3', 'llava_next', *EXTENDED_MODELS), default='qwen3')
    p.add_argument('--dtype', choices=('float32', 'bfloat16', 'float16'))
    p.add_argument('--device_map', default='auto')
    p.add_argument('--attn_implementation', choices=('sdpa', 'eager', 'flash_attention_2'), default='sdpa')
    p.add_argument('--data_path', required=True)
    p.add_argument('--image_folder', required=True)
    p.add_argument('--image_key', default='image_path')
    p.add_argument('--output_dir', required=True)
    p.add_argument('--attribution_only', action='store_true', help='attribution only')
    p.add_argument('--resume', action='store_true', help='resume')
    p.add_argument('--reuse_selection_from', help='Historical attribution/run/area directory; reuse reference, positions and corr weights without probes')
    p.add_argument('--max_samples', type=nonnegative, default=10)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--probe_signal', choices=('distance',), default='distance', help='probe signal')
    p.add_argument('--probe_answer_mode', choices=('coordinate',), default='coordinate', help='probe answer mode')
    p.add_argument('--probe_max_new_tokens', type=int, default=64, help='probe max new tokens')
    p.add_argument('--sam_masks_dir')
    p.add_argument('--mask_type', choices=('grid', 'sam'), default='grid',
                   help='SAM attribution divides the total task+regularizer gradient by region pixel fraction')
    p.add_argument('--probe_mask_type', choices=('sam',), default='sam', help='probe mask type')
    p.add_argument('--probe_areas', type=float, nargs='+',
                   help='Area calibration only: each target gets probe_count full selection probes')
    p.add_argument('--probe_area', type=float, help='probe area')
    p.add_argument('--probe_area_mode', choices=('target',), default='target', help='probe area mode')
    p.add_argument('--probe_count', type=int, default=32)
    p.add_argument('--probe_sides', choices=('deletion',), default='deletion', help='probe sides')
    p.add_argument('--geo_length_km', type=float, default=50.0)
    p.add_argument('--size', type=int)
    p.add_argument('--iterations', type=int)
    p.add_argument('--ig_iter', type=int)
    p.add_argument('--lr', type=float)
    p.add_argument('--momentum', type=float)
    p.add_argument('--L1', type=float)
    p.add_argument('--L2', type=float)
    p.add_argument('--L3', type=float)
    p.add_argument('--gamma', type=float)
    p.add_argument('--eval_grid_size', type=int, default=32)
    p.add_argument('--eval_steps', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--record_updates', action='store_true')
    add_backbone_options(p)
    add_blur_options(p)
    p.add_argument('--exclude_first_n_tokens', type=int, choices=(0,), default=0)
    a = p.parse_args(argv)
    apply_optimization_defaults(a)
    vars(a).update(fixed_objective_metadata(a.core))
    # Saved provenance only: Space.penalties always uses the fixed RAW formula.
    a.regularizer = 'raw'
    a.token_threshold = 0.0
    if a.reuse_selection_from and a.mode != 'attribute':
        p.error('reuse_selection_from is only for attribution, not a new area experiment')
    if a.mode == 'area' and not a.probe_areas:
        p.error('area calibration requires --probe_areas; each target uses --probe_count probes')
    if a.probe_count < 2:
        p.error('probe_count must be at least 2 to calculate covariance')
    if a.probe_area is None:
        # Native launches use the same model preset as the GeoScale launcher.
        from recipes import MODELS
        family = [m for m in MODELS.values() if m['model'] == a.model]
        a.probe_area = family[0]['probe_area'] if family else .25
    if a.probe_areas is not None:
        if a.mode != 'area':
            p.error('probe_areas is for area calibration; attribution uses one probe_area')
        if any(not 0 < value < 1 for value in a.probe_areas):
            p.error('probe_areas must be strictly between 0 and 1')
        a.probe_areas = sorted(set(a.probe_areas))
    a.dtype = a.dtype or ('float16' if a.model == 'llava_next' else 'bfloat16')
    a.attribution_only = True
    return a
