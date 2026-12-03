"""Native baseline methods; no additional final-mask normalization."""
import argparse
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/'GeoRound'))
from backbone_options import EXTENDED_MODELS, add_backbone_options
from sample_range import add_start_option, add_random_option

def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    add_start_option(p)
    add_random_option(p)
    p.add_argument('--method', choices=('llavacam', 'attnlrp', 'tam'), required=True)
    p.add_argument('--model_path', required=True)
    p.add_argument('--model', choices=('qwen3', 'gemma3', 'llava_next', *EXTENDED_MODELS), default='qwen3')
    p.add_argument('--dtype', choices=('float32', 'float16', 'bfloat16'))
    p.add_argument('--device_map', default='auto')
    p.add_argument('--attn_implementation', choices=('sdpa', 'eager', 'flash_attention_2'), default='sdpa')
    p.add_argument('--mask_type', choices=('native', 'grid', 'sam'), default='native', help='Native map or optional mean projection to grid/SAM')
    p.add_argument('--size', type=int, default=None, help='size')
    p.add_argument('--sam_masks_dir')
    p.add_argument('--data_path', required=True)
    p.add_argument('--image_key', default='image_path')
    p.add_argument('--image_folder', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--attribution_only', action='store_true')
    p.add_argument('--prompt_file', help='Task prompt override; attribution math is unchanged')
    p.add_argument('--max_samples', type=int, default=10)
    p.add_argument('--max_new_tokens', type=int, default=512)
    p.add_argument('--eval_grid_size', type=int, default=32)
    p.add_argument('--eval_steps', type=int, default=10)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true', help='Skip completed overlay.png; overwrite incomplete samples')
    add_backbone_options(p)
    cam = p.add_argument_group('LLaVA-CAM: EAGLE floating-point smoothing, no display threshold')
    cam.add_argument('--cam_layer', type=int, default=0, help='Zero-based decoder layer; fixed, never chosen by evaluation')
    cam.add_argument('--cam_samples', type=int, default=50, help='Noisy CAM count; 0 means one clean CAM')
    cam.add_argument('--cam_noise_std', type=float, choices=(0.1,), default=0.1, help='Fixed EAGLE pixel noise standard deviation')
    cam.add_argument('--cam_seed', type=int, help='Optional noise-only seed, combined with the original sample index')
    p.add_argument('--exclude_first_n_tokens', type=int, choices=(0,), default=0)
    a = p.parse_args(argv)
    a.core, a.eval_token_mode = (a.method, 'all')
    a.size = a.size or 64
    a.dtype = a.dtype or ('float16' if a.model == 'llava_next' else 'bfloat16')
    a.attribution_only = True
    return a
