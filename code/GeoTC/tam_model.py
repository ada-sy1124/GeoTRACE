"""Model-specific sequence geometry for TAM. No attention or generation is altered."""

import math
import re
import ast
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class Captured(Exception):
    pass


@torch.no_grad()
def hidden_states(native, tokens, family):
    """Stop immediately before the LM head: exact final states, no S x vocabulary allocation."""
    model = native.model
    head = model.get_output_embeddings()
    captured = []

    def capture(module, inputs):
        captured.append(inputs[0].detach())
        raise Captured()

    if family == 'llava_next':
        ids = torch.cat((native.prompt, torch.tensor([tokens[:-1]], device=native.device)), dim=1)
        embeds = model.prepare_inputs_labels_for_multimodal(
            ids, None, None, None, None, [native.original.to(model.dtype)], image_sizes=native.image_sizes)[4]
        positions = torch.arange(embeds.shape[1], device=embeds.device)[None]
        inputs = dict(input_ids=None, inputs_embeds=embeds, position_ids=positions,
                      attention_mask=torch.ones_like(positions))
    else:
        inputs = native.inputs_for(native.original, tokens[:-1])
        if family == 'internvl35':
            # The adapter supplies IDs for generation bookkeeping alongside the
            # visual embeddings. The LM forward takes only the embeddings.
            inputs.pop('input_ids')
    handle = head.register_forward_pre_hook(capture)
    try:
        try:
            model(**inputs, use_cache=False, return_dict=True)
        except Captured:
            pass
    finally:
        handle.remove()
    if len(captured) != 1:
        raise RuntimeError('TAM expected one final LM-head input')
    return captured[0][0], head


class Projection:
    def __init__(self, hidden, head, softcap=None):
        self.hidden, self.head, self.cache = hidden, head, {}
        self.softcap = softcap

    def output_logits(self, values):
        return (values/self.softcap).tanh()*self.softcap if self.softcap is not None else values

    def column(self, token):
        token = int(token)
        if token not in self.cache:
            states = self.hidden.to(self.head.weight.device, self.head.weight.dtype)
            weight = self.head.weight[token:token+1]
            bias = None if self.head.bias is None else self.head.bias[token:token+1]
            self.cache[token] = self.output_logits(F.linear(states, weight, bias)).squeeze(-1)
        return self.cache[token]


class LogitsView:
    """Exact upstream indexing interface; columns shared across cached-generation rounds."""
    def __init__(self, projection, start, stop):
        self.projection, self.start, self.stop = projection, start, stop
        self.shape = (1, stop-start, projection.head.weight.shape[0])

    def __getitem__(self, index):
        batch, rows, *column = index
        if batch != 0:
            raise IndexError('Single reference expected')
        p = self.projection
        if column:
            return p.column(column[0])[self.start:self.stop][rows]
        states = p.hidden[self.start:self.stop][rows].to(p.head.weight.device, p.head.weight.dtype)
        return p.output_logits(p.head(states))


def ov_layout(native, total_visual):
    """Mirror native anyres-unpad geometry, excluding image-newline tokens from spatial maps."""
    path = Path(__file__).resolve().parent/'raw/llava_next/model/llava_arch.py'
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'unpad_image']
    scope = {}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
    unpad_image = scope['unpad_image']
    side = native.model.get_vision_tower().num_patches_per_side
    config = native.model.config
    merge = config.mm_patch_merge_type
    if merge != 'spatial_unpad':
        raise ValueError(f'TAM OV adapter supports native spatial_unpad, got {merge!r}')
    if native.original.shape[0] == 1:
        indices = list(range(side*side))
        shapes = [(side, side)]
        expected = side*side+1
    else:
        ph, pw = native.original.shape[-2:]
        tw, th = native.resolution
        canvas = torch.zeros(1, th//ph*side, tw//pw*side)
        h, w = unpad_image(canvas, native.image_sizes[0]).shape[-2:]
        match = re.fullmatch(r'anyres_max_(\d+)', config.image_aspect_ratio)
        if match:
            factor = math.sqrt(h*w/(int(match[1])*side**2))
            if factor > 1.1:
                h, w = int(h//factor), int(w//factor)
        indices = list(range(side*side)) + [side*side+y*(w+1)+x for y in range(h) for x in range(w)]
        shapes = [(side, side), (h, w)]
        expected = side*side+h*(w+1)
    if total_visual != expected:
        raise ValueError(f'OV image-token layout mismatch: observed {total_visual}, expected {expected}')
    return indices, shapes


def mistral_layout(native):
    """Pixtral's merged row-major patches, excluding row/end marker tokens."""
    config = native.model.config
    visual = (native.inputs['input_ids'][0] == config.image_token_index).nonzero().flatten().tolist()
    h, w = native.inputs['image_sizes'][0].tolist()
    stride = config.vision_config.patch_size * config.spatial_merge_size
    return visual, [(h//stride, w//stride)]


def sequence_layout(space, tokens, hidden_length):
    native, family = space.native, space.args.model
    if family == 'llava_next':
        prompt = native.prompt[0].tolist()
        start = prompt.index(-200)
        count = hidden_length-(len(prompt)+len(tokens)-1)+1
        spatial, shapes = ov_layout(native, count)
        prompt = prompt[:start]+[-999]*count+prompt[start+1:]
        visual = [start+i for i in spatial]
        prompt_start = start+count  # newline immediately following the image placeholder
    elif family == 'internvl35':
        from code.GeoTC.internvl_maps import visual_layout
        prompt = native.inputs['input_ids'][0].tolist()
        visual, shapes = visual_layout(native)
        prompt_start = visual[-1]+1  # </img>, after all tiles and thumbnail
    elif family == 'mistral3':
        prompt = native.inputs['input_ids'][0].tolist()
        visual, shapes = mistral_layout(native)
        # Native ImageChunk precedes TextChunk; its final patch is followed
        # by [IMG_END], then the actual user text, then [/INST].
        prompt_start = visual[-1]+1
    else:
        prompt = native.inputs['input_ids'][0].tolist()
        config = native.model.config
        image_id = (config.image_token_index if family == 'gemma3' else config.image_token_id)
        visual = [i for i, token in enumerate(prompt) if token == image_id]
        prompt_start = visual[-1]+1  # end-of-image marker
        if family == 'gemma3':
            if hasattr(native, 'pan_scan_options'):
                from code.GeoTC.gemma_maps import visual_layout
                visual, shapes = visual_layout(native)
            else:
                side = math.isqrt(len(visual))
                shapes = [(side, side)]
        else:
            _, h, w = native.inputs['image_grid_thw'][0].tolist()
            merge = native.processor.image_processor.merge_size
            shapes = [(h//merge, w//merge)]
    if sum(h*w for h, w in shapes) != len(visual):
        raise ValueError('Image token count and native spatial geometry differ')
    p = len(prompt)
    if hidden_length != p+len(tokens)-1:
        raise ValueError('TAM requires complete prefix states; truncated LM-head inputs are not valid')
    tokenizer = native.processor.tokenizer
    end_marker = ('[/INST]' if family == 'mistral3' else
                  '<end_of_turn>' if family == 'gemma3' else '<|im_end|>')
    end_id = native.eos_ids[0] if family == 'internvl35' else tokenizer.convert_tokens_to_ids(end_marker)
    prompt_end = max(i for i, token in enumerate(prompt) if token == end_id)
    limit = p if family == 'mistral3' else p-1
    if not prompt_start < prompt_end < limit:
        raise ValueError('Cannot locate the user text and assistant boundary')
    return prompt, visual, shapes, prompt_start, prompt_end


class TokenText(str):
    def __new__(cls, text, ids):
        value = super().__new__(cls, text)
        value.ids = ids
        return value


class ProcessorView:
    """Keep original token boundaries; decode/re-tokenize can shift Gemma's sentencepiece indices."""
    def __init__(self, tokenizer):
        self.original = tokenizer
        self.tokenizer = self

    def batch_decode(self, batches, **kwargs):
        return [TokenText(self.original.decode(list(ids), **kwargs), list(ids)) for ids in batches]

    def tokenize(self, text):
        return self.original.convert_ids_to_tokens(text.ids)


def map_to_source(maps, space):
    if not isinstance(maps, list):
        maps = [maps]
    if space.args.model == 'internvl35':
        from code.GeoTC.internvl_maps import project_source
        return project_source(space.native, [np.asarray(m, dtype=np.float32)/255 for m in maps],
                              space.image, space.x.device)
    if space.args.model == 'gemma3' and hasattr(space.native, 'pan_scan_options'):
        from code.GeoTC.gemma_maps import project_source
        return project_source(space.native, [np.asarray(m, dtype=np.float32)/255 for m in maps],
                              space.image, space.x.device)
    resized = [F.interpolate(torch.as_tensor(m, device=space.x.device).float()[None, None]/255,
                            size=(space.image.height, space.image.width), mode='bilinear', align_corners=False)
               for m in maps]
    # OV's local stream is already unpadded in the native language sequence.
    return torch.stack(resized).mean(0)
