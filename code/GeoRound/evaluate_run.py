"""Model-loading settings reused by the final GeoScale evaluator."""
from code.GeoRound.backbone_options import BACKBONE_KEYS
from code.GeoRound.blur_baseline import KEYS as BLUR_KEYS

def runtime_info(model):
    import torch
    import transformers
    return dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda, gpus=[dict(name=torch.cuda.get_device_name(i), capability=list(torch.cuda.get_device_capability(i))) for i in range(torch.cuda.device_count())], device_map={k: str(v) for k, v in getattr(model, 'hf_device_map', {}).items()}, dtype=str(model.dtype), attention=getattr(model.config, '_attn_implementation', None))

def standalone_values(saved, output_dir, eval_steps, region_draws, probe_max_new_tokens=None):
    keys = ('model', 'model_path', 'dtype', 'device_map', 'data_path', 'image_folder', 'image_key', 'sam_masks_dir', 'seed', 'start_sample', 'max_samples', 'max_new_tokens', 'eval_grid_size', *BACKBONE_KEYS, *BLUR_KEYS)
    return dict({k: saved[k] for k in keys if k in saved}, output_dir=str(output_dir), core='tf', mask_type='grid', attn_implementation=saved.get('attn_implementation', 'sdpa'), eval_steps=eval_steps, probe_max_new_tokens=saved.get('probe_max_new_tokens', 64) if probe_max_new_tokens is None else probe_max_new_tokens)
