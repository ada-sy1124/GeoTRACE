"""Final distance/TF attribution and SAM-area calibration arguments."""
import argparse
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[3]/'GeoRound'))
from backbone_options import EXTENDED_MODELS, add_backbone_options
from blur_baseline import add_options as add_blur_options
from sample_range import add_start_option, add_random_option
from token_weighting import add_normalization_option
from regularization_options import add_adaptive_options

def arguments(argv=None):
    p = argparse.ArgumentParser(description='Final geographic selection, matched TF, and area calibration', allow_abbrev=False)
    p.add_argument('--mode', choices=('area', 'attribute'), default='attribute')
    p.add_argument('--core', choices=('geo', 'tf'), default='geo', help='core')
    add_start_option(p)
    add_random_option(p)
    p.add_argument('--weight', type=int, choices=(0, 1), default=1, help='weight')
    p.add_argument('--weight_mode', choices=('correlation',), default='correlation', help='weight mode')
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
    p.add_argument('--max_samples', type=int, default=10)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--probe_signal', choices=('distance',), default='distance', help='probe signal')
    p.add_argument('--probe_answer_mode', choices=('coordinate',), default='coordinate', help='probe answer mode')
    p.add_argument('--probe_max_new_tokens', type=int, default=64, help='probe max new tokens')
    p.add_argument('--sam_masks_dir')
    p.add_argument('--mask_type', choices=('grid', 'sam'), default='grid',
                   help='SAM attribution divides the total task+regularizer gradient by region pixel fraction')
    p.add_argument('--probe_mask_type', choices=('sam',), default='sam', help='probe mask type')
    p.add_argument('--area_paths', type=int, default=4, help='area paths')
    p.add_argument('--area_step', type=float, default=0.01, help='area step')
    p.add_argument('--area_bin_width', type=float, default=0.05, help='area bin width')
    p.add_argument('--probe_areas', type=float, nargs='+',
                   help='Area calibration only: each target gets probe_count full selection probes')
    p.add_argument('--probe_area', type=float, help='probe area')
    p.add_argument('--probe_area_mode', choices=('target',), default='target', help='probe area mode')
    p.add_argument('--probe_count', type=int, default=32)
    p.add_argument('--probe_sides', choices=('deletion',), default='deletion', help='probe sides')
    p.add_argument('--geo_length_km', type=float, default=50.0)
    p.add_argument('--token_threshold', type=float, default=0.0, help='token threshold')
    p.add_argument('--task_weight', type=float, default=100.0,
                   help='Multiplier for normalized token mean; ignored when normalize_token_loss=0')
    p.add_argument('--size', type=int, default=64)
    p.add_argument('--iterations', type=int, default=10)
    p.add_argument('--ig_iter', type=int, default=10)
    p.add_argument('--lr', type=float, default=0.05)
    p.add_argument('--momentum', type=float, default=5.0)
    p.add_argument('--regularizer', '--regularization', choices=('raw',), default='raw')
    p.add_argument('--L1', type=float, default=80.0)
    p.add_argument('--L2', type=float, default=0.01)
    p.add_argument('--L3', type=float, default=1000.0)
    p.add_argument('--gamma', type=float, default=0.2)
    p.add_argument('--eval_grid_size', type=int, default=32)
    p.add_argument('--eval_steps', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--record_updates', action='store_true')
    add_backbone_options(p)
    add_blur_options(p)
    p.add_argument('--exclude_first_n_tokens', type=int, choices=(0,), default=0)
    add_normalization_option(p, default=1)
    add_adaptive_options(p)
    a = p.parse_args(argv)
    if a.reuse_selection_from and a.mode != 'attribute':
        p.error('reuse_selection_from is only for attribution, not a new area experiment')
    if a.adaptive_regularization and a.gamma < 0:
        p.error('adaptive regularization requires gamma >= 0')
    if a.probe_areas is not None:
        if a.mode != 'area':
            p.error('probe_areas is for area calibration; attribution uses one probe_area')
        if any(not 0 < value < 1 for value in a.probe_areas):
            p.error('probe_areas must be strictly between 0 and 1')
        a.probe_areas = sorted(set(a.probe_areas))
        if a.probe_count < 2:
            p.error('probe_count must be at least 2 to calculate covariance')
    a.dtype = a.dtype or ('float16' if a.model == 'llava_next' else 'bfloat16')
    a.attribution_only = True
    return a
