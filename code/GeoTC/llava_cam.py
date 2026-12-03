"""EAGLE LLaVA-CAM: normalize each noisy CAM, project, average, normalize."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from code.GeoTC.official import cam_functions
from code.GeoTC.tam_model import ov_layout, mistral_layout

def decoder_layer(model, family, index):
    if family == 'llava_next':
        decoder = model.get_model()
    elif family == 'gemma3':
        language = model.language_model if hasattr(model, 'language_model') else model.model.language_model
        decoder = language.model if hasattr(language, 'model') else language
    else:
        decoder = model.model.language_model if hasattr(model.model, 'language_model') else model.model
    if index >= len(decoder.layers):
        raise ValueError(f'cam_layer {index} exceeds decoder depth {len(decoder.layers)}')
    name = 'pre_feedforward_layernorm' if family == 'gemma3' else 'post_attention_layernorm'
    return (getattr(decoder.layers[index], name), f'decoder.layers.{index}.{name}')

def visual_layout(space, sequence_length, tokens):
    native, family = (space.native, space.args.model)
    if family == 'llava_next':
        prompt = native.prompt[0].tolist()
        start = prompt.index(-200)
        count = sequence_length - (len(prompt) + len(tokens) - 1) + 1
        indices, shapes = ov_layout(native, count)
        return ([start + i for i in indices], shapes)
    if family == 'internvl35':
        from code.GeoTC.internvl_maps import visual_layout as internvl_layout
        indices, shapes = internvl_layout(native)
    elif family == 'mistral3':
        indices, shapes = mistral_layout(native)
    elif family == 'gemma3' and hasattr(native, 'pan_scan_options'):
        from code.GeoTC.gemma_maps import visual_layout as gemma_layout
        indices, shapes = gemma_layout(native)
    else:
        config = native.model.config
        image_id = config.image_token_index if family == 'gemma3' else config.image_token_id
        indices = (native.inputs['input_ids'][0] == image_id).nonzero().flatten().tolist()
        if family == 'gemma3':
            side = int(len(indices) ** 0.5)
            shapes = [(side, side)]
        else:
            _, h, w = native.inputs['image_grid_thw'][0].tolist()
            m = native.processor.image_processor.merge_size
            shapes = [(h // m, w // m)]
    if sum((h * w for h, w in shapes)) != len(indices):
        raise ValueError('CAM image token count and spatial geometry differ')
    if sequence_length != native.prompt_length + len(tokens) - 1:
        raise ValueError('CAM hidden sequence does not match the causal reference input')
    return (indices, shapes)

class TargetCaptured(Exception):
    pass

def target_forward(space, pixels, target):
    """Same answer logits, without allocating sequence x full vocabulary."""
    native, model = (space.native, space.native.model)
    if space.args.model == 'llava_next':
        ids = torch.cat((native.prompt, torch.tensor([target.tokens[:-1]], device=native.device)), 1)
        embeds = model.prepare_inputs_labels_for_multimodal(ids, None, None, None, None, [pixels.to(model.dtype)], image_sizes=native.image_sizes)[4]
        positions = torch.arange(embeds.shape[1], device=embeds.device)[None]
        inputs = dict(input_ids=None, inputs_embeds=embeds, position_ids=positions, attention_mask=torch.ones_like(positions))
    else:
        inputs = native.inputs_for(pixels, target.tokens[:-1])
        if space.args.model == 'internvl35':
            inputs.pop('input_ids')
    head = model.get_output_embeddings()
    captured = []

    def score_head(module, inputs):
        hidden = inputs[0][0, -len(target.tokens):][target.positions]
        hidden = hidden.to(module.weight.device, module.weight.dtype)
        ids = torch.tensor([target.tokens[i] for i in target.positions], device=module.weight.device)
        logits = F.linear(hidden, module.weight[ids], None if module.bias is None else module.bias[ids]).diagonal()
        text_config = getattr(model.config, 'text_config', model.config)
        cap = getattr(text_config, 'final_logit_softcapping', None)
        if cap is not None:
            logits = (logits / cap).tanh() * cap
        value = logits.float()
        captured.append(value.sum())
        raise TargetCaptured()
    handle = head.register_forward_pre_hook(score_head)
    try:
        try:
            model(**inputs, use_cache=False, return_dict=True)
        except TargetCaptured:
            pass
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError('CAM expected one target projection')
    return captured[0]

def float_source(maps, image, device):
    resized = [torch.as_tensor(cv2.resize(np.asarray(m, dtype=np.float32), image.size),
                               device=device)[None, None] for m in maps]
    return torch.stack(resized).mean(0)

def attribute(space, target, directory):
    a = space.args
    module, name = decoder_layer(space.native.model, a.model, a.cam_layer)
    numeric_cam, add_noise = cam_functions()
    total, trace, layout, shapes = (None, [], None, None)
    if a.cam_samples < 0:
        raise ValueError('cam_samples must be nonnegative')
    calls = max(1, a.cam_samples)
    noise_rng = (np.random.RandomState(int(np.random.SeedSequence(
        [a.cam_seed, getattr(space, 'sample_index', 0)]).generate_state(1)[0]))
        if getattr(a, 'cam_seed', None) is not None else None)
    for index in range(calls):
        if a.cam_samples:
            if noise_rng is None:
                noisy = add_noise(space.image, a.cam_noise_std)
            else:
                state = np.random.get_state()
                try:
                    np.random.set_state(noise_rng.get_state())
                    noisy = add_noise(space.image, a.cam_noise_std)
                    noise_rng.set_state(np.random.get_state())
                finally:
                    np.random.set_state(state)
            pixels = space.native.preprocess(noisy).detach()
        else:
            pixels = space.x.detach()
        features = []

        def capture(layer, inputs, output):
            leaf = output.detach().requires_grad_(True)
            features.append(leaf)
            return leaf
        handle = module.register_forward_hook(capture)
        try:
            score = target_forward(space, pixels, target)
            if len(features) != 1:
                raise RuntimeError(f'Expected one decoder layer call; got {len(features)}')
            activation = features[0]
            gradient, = torch.autograd.grad(score, activation)
            layout, shapes = visual_layout(space, activation.shape[1], target.tokens)
            values = numeric_cam(activation[0, layout], gradient[0, layout])
            pieces, start = [], 0
            for h, w in shapes:
                pieces.append(values[start:start+h*w].reshape(h, w))
                start += h*w
            if a.model == 'internvl35':
                from code.GeoTC.internvl_maps import project_source
                current = project_source(space.native, pieces, space.image, space.x.device)
            elif a.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
                from code.GeoTC.gemma_maps import project_source
                current = project_source(space.native, pieces, space.image, space.x.device)
            else:
                current = float_source(pieces, space.image, space.x.device)
            # EAGLE accumulates the resized float32 maps, not raw CAM magnitudes.
            total = current.clone() if total is None else total + current
            trace.append(dict(sample=index, target_logit_sum=float(score.detach()), visual_gradient_norm=float(gradient[0, layout].float().norm()), normalized_cam_min=float(values.min()), normalized_cam_max=float(values.max())))
        finally:
            handle.remove()
        del features, activation, gradient, score, pixels
        print(f'LLaVA-CAM: perturbation {index + 1}/{calls}; layer={a.cam_layer}', flush=True)
    mean = total / calls
    maximum = float(mean.max())
    source = mean / maximum if maximum > 0 else mean
    info = dict(tf_forward_calls=calls, backward_calls=calls, generation_calls=0, layer=name, cam_layer=a.cam_layer, smoothing_samples=a.cam_samples, noise_std=a.cam_noise_std, noise_domain='EAGLE: original RGB + Gaussian std 25.5, clip [0,255], uint8, then native preprocessing', target='sum of non-special fixed-reference answer logits; correctly shifted causal positions', target_positions=target.positions, image_token_positions=layout, vision_shapes=shapes, gradient_rule='EAGLE ReLU gradients, spatial mean, mean weighted activations, positive CAM', normalization='EAGLE: per-draw maximum normalization, source projection, float32 mean, final maximum normalization; no threshold', feature_gradient='exact downstream derivative at native MLP-input normalized states; forward unchanged', branch_fusion='native tile geometry; equal global/local source-map mean' if len(pieces) > 1 else 'none', constant_cam=bool(source.max() == source.min()), all_zero_cam=bool(maximum == 0), perturbations=trace, implementation='eagle_llavacam_v1', clean_control=a.cam_samples == 0)
    if a.model == 'internvl35':
        from code.GeoTC.internvl_maps import geometry_info
        info.update(geometry_info(space.native))
    elif a.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
        from code.GeoTC.gemma_maps import geometry_info
        info.update(geometry_info(space.native))
    info['noise_seed'] = getattr(a, 'cam_seed', None)
    return (source.detach(), info)
