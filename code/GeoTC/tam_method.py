"""Official TAM with full sequential ECI history and model-specific token indices."""

import numpy as np
import torch

from code.GeoTC.official import tam_functions
from code.GeoTC.tam_model import hidden_states, Projection, LogitsView, sequence_layout, ProcessorView, map_to_source


@torch.no_grad()
def attribute(space, target, directory):
    hidden, head = hidden_states(space.native, target.tokens, space.args.model)
    prompt, visual, shapes, start, end = sequence_layout(space, target.tokens, len(hidden))
    p = len(prompt)
    config = space.native.model.config
    softcap = getattr(getattr(config, 'text_config', config), 'final_logit_softcapping', None)
    projection = Projection(hidden, head, softcap)
    logits = [LogitsView(projection, 0, p)] + [LogitsView(projection, p+i-1, p+i)
                                             for i in range(1, len(target.tokens))]
    ids = prompt+target.tokens
    for index in visual:
        ids[index] = -10001
    ids[start] = -10002
    # Mistral starts the answer directly after [/INST]. TAM also uses the
    # last prompt token as a class ID in round zero, so retain that real ID.
    # Other backbones keep their existing interior boundary marker.
    if end < p-1:
        ids[end] = -10003
    # These sentinel IDs only identify model-specific spatial/text boundaries.
    # Keep the actual last prompt ID; retain the author's round-zero behavior.
    special = dict(img_id=[-10001], prompt_id=[-10002, ids[end]], answer_id=[ids[p-4:p], -1])
    module = tam_functions()
    processor = ProcessorView(space.native.processor.tokenizer)
    shape = shapes if len(shapes) > 1 else shapes[0]
    image = [space.image]*len(shapes) if len(shapes) > 1 else space.image
    history, token_maps = [], []
    for index in range(len(target.tokens)):
        # Compute every round even when it is not included in the final mean:
        # its original context and ECI history are needed by later tokens.
        maps = module['TAM'](ids, shape, logits, special, image, processor, '', index, history, True)
        if index in target.positions:
            token_maps.append([np.asarray(m) for m in maps] if isinstance(maps, list) else [np.asarray(maps)])
        if (index+1) % 25 == 0 or index+1 == len(target.tokens):
            print(f'TAM: token {index+1}/{len(target.tokens)}; ECI history={len(history)}', flush=True)
    arrays = {f'branch_{j}': np.stack([m[j] for m in token_maps]) for j in range(len(shapes))}
    # Average official token maps before the existing answer-level mask adapter.
    maps = [arrays[f'branch_{j}'].astype(np.float32) for j in range(len(shapes))]
    source = map_to_source([m.mean(0) for m in maps], space)
    info = dict(tf_forward_calls=1, backward_calls=0, generation_calls=0,
                vision_shapes=shapes, image_token_positions=visual, prompt_length=p,
                user_text_span=[start+1, end], target_positions=target.positions,
                eci_history_count=len(history), rank_gaussian_kernel=3,
                aggregation='equal mean of non-special answer token TAMs',
                ov_fusion='equal mean of global and unpadded local maps' if len(shapes) > 1 else None,
                head='native indexed output logits, including model-defined softcap; no softmax',
                model_logit_softcap=softcap,
                alignment='native prompt IDs; official TAM return at every round; original token boundaries',
                normalization='official joint image/text minmax, ECI, rank Gaussian, uint8; no extra minmax')
    info.update(upstream='https://github.com/xmed-lab/TAM',
                upstream_commit='7c7df1d3df418bb9467ca68ff2f00ff1f26a6f4c',
                core_source='upstream/TAM/tam.py',
                adapter_version='official_tam_answer_mean_v1',
                round_zero='official first-prompt calibration map, as returned by TAM',
                aggregation_source='task adapter: equal pixelwise mean over non-special answer positions',
                task_adaptation='Original TAM per-round maps and full ECI history; '
                                'answer-level equal mean added outside the official core.')
    if space.args.model == 'internvl35':
        from code.GeoTC.internvl_maps import geometry_info
        info.update(internvl_geometry=geometry_info(space.native), ov_fusion=None,
                    adapter_version='official_tam_answer_mean_internvl_v1')
    elif space.args.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
        from code.GeoTC.gemma_maps import geometry_info
        info.update(gemma_geometry=geometry_info(space.native), ov_fusion=None,
                    adapter_version='official_tam_answer_mean_gemma_pan_scan_v1')
    info.update(source_min=float(source.min()), source_max=float(source.max()),
                source_mean=float(source.mean()),
                zero_selected_maps=sum(all(not np.any(m) for m in maps) for maps in token_maps))
    print(f"TAM: aggregate min={info['source_min']:.6g} max={info['source_max']:.6g} "
          f"mean={info['source_mean']:.6g}; {len(token_maps)} selected maps; "
          "before final mask normalization", flush=True)
    return source, info


@torch.no_grad()
def finalize_mask(source, info):
    """Existing TAM answer-level adaptation, independent of any generic mask flag."""
    source = source.float()
    minimum, maximum = source.min(), source.max()
    constant = bool(maximum == minimum)
    mask = torch.zeros_like(source) if constant else (source-minimum)/(maximum-minimum)
    info.update(adapter_version='official_tam_answer_mean_minmax_v2',
                token_normalization=info['normalization'],
                normalization='minmax_after_aggregation_and_projection',
                normalization_formula='(M-min(M))/(max(M)-min(M)); constant map -> zero',
                aggregate_min=float(minimum), aggregate_max=float(maximum),
                aggregate_mean=float(source.mean()), constant_aggregate=constant,
                source_min=float(mask.min()), source_max=float(mask.max()),
                source_mean=float(mask.mean()),
                task_adaptation=info['task_adaptation']+'; final aggregate min-max for saved mask, '
                                'native interventions and evaluation; upstream per-token maps unchanged')
    print(f"TAM: intervention mask min={info['source_min']:.6g} max={info['source_max']:.6g} "
          f"mean={info['source_mean']:.6g}; final aggregate min-max", flush=True)
    return mask
