"""Official AttnLRP at multimodal decoder inputs; no mask optimization."""
import math
import numpy as np
import torch
from contextlib import nullcontext
from code.GeoTC.attnlrp_rules import attnlrp, capture_inputs, language_decoder
from code.GeoTC.llava_cam import float_source, target_forward, visual_layout

def token_relevance(activation, gradient):
    return (activation.detach() * gradient.detach()).float().sum(-1)

def attribute(space, target, directory):
    decoder = language_decoder(space.native.model, space.args.model)
    with attnlrp(decoder) as counts, capture_inputs(decoder) as captured:
        score = target_forward(space, space.x.detach(), target)
        leaves = [captured['embeddings']] + captured['deepstack']
        gradients = torch.autograd.grad(score, leaves)
        relevance = [token_relevance(x, g) for x, g in zip(leaves, gradients)]
    base = relevance[0][0]
    indices, shapes = visual_layout(space, len(base), target.tokens)
    visual = base[indices].clone()
    branches = dict(input_relevance=base.cpu().numpy(), image_positions=np.asarray(indices))
    for i, extra in enumerate(relevance[1:]):
        positions = captured['visual_pos_masks'][0].nonzero().flatten().tolist()
        if positions != indices or extra.shape != visual.shape:
            raise ValueError('DeepStack visual positions differ from the source image layout')
        visual += extra.to(visual.device)
        branches[f'deepstack_{i}'] = extra.cpu().numpy()
    branches['visual_relevance'] = visual.cpu().numpy()
    pieces, start = ([], 0)
    for h, w in shapes:
        pieces.append(visual[start:start + h * w].reshape(h, w).cpu().numpy())
        start += h * w
    branches.update({f'spatial_{i}': piece for i, piece in enumerate(pieces)})
    if space.args.model == 'internvl35':
        from code.GeoTC.internvl_maps import project_source
        signed = project_source(space.native, pieces, space.image, space.x.device)
    elif space.args.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
        from code.GeoTC.gemma_maps import project_source
        signed = project_source(space.native, pieces, space.image, space.x.device)
    else:
        signed = float_source(pieces, space.image, space.x.device)
    positive = signed.clamp_min(0)
    maximum = float(positive.max())
    source = positive / maximum if maximum > 0 else positive
    image_absolute = float(visual.abs().sum())
    total_absolute = float(base.abs().sum()) + sum((float(v.abs().sum()) for v in relevance[1:]))
    numerics = dict(activation_nonfinite_counts=[int((~torch.isfinite(x.detach())).sum()) for x in leaves], gradient_nonfinite_counts=[int((~torch.isfinite(g.detach())).sum()) for g in gradients], input_relevance_nonfinite_positions=(~torch.isfinite(base)).nonzero().flatten().tolist(), visual_relevance_nonfinite_positions=(~torch.isfinite(visual)).nonzero().flatten().tolist(), source_mask_nonfinite_count=int((~torch.isfinite(source)).sum()))
    info = dict(tf_forward_calls=1, backward_calls=1, generation_calls=0, method='AttnLRP', implementation='pinned official LXT efficient rules; scoped decoder adaptation', precision='FP16 activation identity-rule ratio in FP32; exact native forward and official epsilon' if space.native.model.dtype == torch.float16 else 'official identity rule in native dtype; official input-dtype product then FP32 channel sum; no precision fallback', target='sum of non-special fixed-reference answer logits, including native Gemma softcap', target_positions=target.positions, target_logit_sum=float(score.detach()), attribution_boundary='projected visual inputs to language decoder; not pixel-level vision-tower LRP', image_token_positions=indices, vision_shapes=shapes, rules_applied=counts, deepstack_branches=len(relevance) - 1, deepstack_fusion='sum signed relevance of all visual injection paths', branch_fusion='equal global/local source-map mean' if len(pieces) > 1 else 'none', normalization='max(0, signed source relevance) / its maximum; no minimum subtraction or threshold', positive_max=maximum, signed_min=float(signed.min()), signed_max=float(signed.max()), first_input_token_relevance=float(base[0]), image_absolute_relevance=image_absolute, total_input_absolute_relevance=total_absolute, all_zero_cam=maximum == 0, constant_cam=bool(source.max() == source.min()), numerics=numerics, evaluation_uses_lrp=False)
    if space.args.model == 'internvl35':
        from code.GeoTC.internvl_maps import geometry_info
        info.update(geometry_info(space.native))
    elif space.args.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
        from code.GeoTC.gemma_maps import geometry_info
        info.update(geometry_info(space.native))
    nonfinite = {key: str(value) for key, value in info.items() if isinstance(value, float) and (not math.isfinite(value))}
    if any(numerics['activation_nonfinite_counts']) or any(numerics['gradient_nonfinite_counts']) or numerics['input_relevance_nonfinite_positions'] or numerics['visual_relevance_nonfinite_positions'] or numerics['source_mask_nonfinite_count'] or nonfinite:
        info = dict(method='AttnLRP', valid=False, failure_reason='nonfinite_attribution', numerics=numerics, nonfinite_statistics=nonfinite, tf_forward_calls=1, backward_calls=1, generation_calls=0)
    return (source.detach(), info)
