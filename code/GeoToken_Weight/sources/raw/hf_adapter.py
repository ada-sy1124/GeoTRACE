"""Native model interfaces; load the untouched copied raw functions."""

import ast
import math
import os
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from code.GeoToken_Weight.sources.raw.geo_eval import decode_answer


class DevicePlacement(ast.NodeTransformer):
    def visit_Call(self, node):
        node = self.generic_visit(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
            node.func.attr = "to"
            node.args = [ast.Name(id="_device", ctx=ast.Load())]
        for keyword in node.keywords:
            if keyword.arg == "device" and isinstance(keyword.value, ast.Constant) and keyword.value.value == "cuda":
                keyword.value = ast.Name(id="_device", ctx=ast.Load())
        return node


class ObserveUpdates(ast.NodeTransformer):
    """Read-only hooks in the loaded function; never edit the upstream file."""

    def visit_For(self, node):
        if isinstance(node.target, ast.Name) and node.target.id == "i":
            node.body[0:0] = ast.parse("""
if kwargs.get('update_observer') is not None:
    _before_update = masks.detach().clone()
""").body
            node.body[-1:-1] = ast.parse("""
if kwargs.get('update_observer') is not None:
    kwargs['update_observer'](i+1, _before_update, masks.detach().clone(),
                              masks.detach().clamp(0, 1), total_grads.detach().clone())
""").body
        return node


class ObserveDualUpdates(ast.NodeTransformer):
    """Read-only iGOS++ hooks and one control pair per source image."""

    def visit_FunctionDef(self, node):
        # Native crops are views of one image, not independently optimized samples.
        for statement in node.body:
            if (isinstance(statement, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'masks_ins' for t in statement.targets)
                    and isinstance(statement.value, ast.Call)
                    and isinstance(statement.value.func, ast.Attribute)
                    and statement.value.func.attr == 'ones'):
                statement.value.args[0].elts[0] = ast.Constant(value=1)
        loop = next(n for n in node.body if isinstance(n, ast.For))
        loop.body[0:0] = ast.parse("""
if kwargs.get('update_observers') is not None:
    _before_d, _before_i = masks_del.detach().clone(), masks_ins.detach().clone()
""").body
        clip = next(i for i, n in enumerate(loop.body)
                    if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
                    and isinstance(n.value.func, ast.Attribute) and n.value.func.attr == 'clamp_')
        loop.body[clip:clip] = ast.parse("""
if kwargs.get('update_observers') is not None:
    _proposal_d, _proposal_i = masks_del.detach().clone(), masks_ins.detach().clone()
""").body
        loop.body.extend(ast.parse("""
if kwargs.get('update_observers') is not None:
    kwargs['update_observers']['D'](i+1, _before_d, _proposal_d,
                                   masks_del.detach().clone(), total_grads1.detach().clone())
    kwargs['update_observers']['I'](i+1, _before_i, _proposal_i,
                                   masks_ins.detach().clone(), total_grads2.detach().clone())
""").body)
        node.body[-1:-1] = ast.parse("""
if kwargs.get('branch_observer') is not None:
    kwargs['branch_observer'](masks_del.detach().clone(), masks_ins.detach().clone())
""").body
        return node


def raw_functions(device):
    """Load original raw functions without importing its legacy model packages."""
    scope = dict(torch=torch, F=F, math=math, np=np, cv2=cv2, os=os,
                 Variable=torch.autograd.Variable, UpsamplingBilinear2d=torch.nn.UpsamplingBilinear2d,
                 _device=device)
    sources = {
        "methods_helper.py": {"phi", "upscale", "exp_decay", "bilateral_tv_norm", "interval_score",
                              "integrated_gradient", "metric", "score_output"},
        "methods.py": {"iGOS_p", "iGOS_pp"},
        "utils.py": {"get_kernel_size", "save_heatmaps", "find_keywords"},
    }
    for filename, names in sources.items():
        path = Path(__file__).parent / filename
        tree = ast.parse(path.read_text())
        if filename == "utils.py":
            assignment = next(n for n in tree.body if isinstance(n, ast.Assign)
                              and any(isinstance(t, ast.Name) and t.id == "special_ids" for t in n.targets))
            scope["special_ids"] = ast.literal_eval(assignment.value)
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        if filename == "methods.py":
            tree.body = [(ObserveDualUpdates() if n.name == 'iGOS_pp' else ObserveUpdates()).visit(n)
                         for n in tree.body]
        tree = ast.fix_missing_locations(DevicePlacement().visit(tree))
        exec(compile(tree, str(path), "exec"), scope)
    return scope


def load_model(args):
    from transformers import (AutoProcessor, Gemma3ForConditionalGeneration,
                              Qwen3VLForConditionalGeneration, Qwen2_5_VLForConditionalGeneration)

    cls = {"gemma3": Gemma3ForConditionalGeneration, "qwen3": Qwen3VLForConditionalGeneration,
           "qwen25": Qwen2_5_VLForConditionalGeneration}[args.model]
    model = cls.from_pretrained(
        args.model_path, torch_dtype=getattr(torch, args.dtype), device_map=args.device_map,
        attn_implementation=args.attn_implementation).eval().requires_grad_(False)
    processor = AutoProcessor.from_pretrained(args.model_path, **({"use_fast": False} if args.model == "gemma3" else {}))
    return model, processor


class RawImage:
    """Subclasses provide native preprocessing and inputs_for; the task is shared."""

    def teacher_logits(self, image, tokens):
        inputs = self.inputs_for(image, tokens[:-1])
        output = self.model(**inputs, use_cache=False, logits_to_keep=len(tokens), return_dict=True)
        return output.logits[0]

    def probabilities(self, image, tokens):
        logits = self.teacher_logits(image, tokens).float()
        ids = torch.tensor(tokens, dtype=torch.long, device=logits.device)
        return logits.softmax(-1).gather(1, ids[:, None]).squeeze(1)

    def logprobs(self, image, tokens):
        return self.probabilities(image, tokens).log()

    @torch.no_grad()
    def generate(self, image):
        from code.GeoRound.coordinate_generation import generation_kwargs
        inputs = self.inputs_for(image)
        output = self.model.generate(**inputs, do_sample=False, num_beams=1, use_cache=True,
                                     max_new_tokens=self.max_new_tokens, return_dict_in_generate=False,
                                     **generation_kwargs(self))
        ids = output[0, self.prompt_length:].tolist()
        tokenizer = self.processor.tokenizer
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        marker = tokenizer.decode(ids[-1:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answer = decode_answer(text, ids, self.eos_ids, terminal_marker=marker)
        content = ids[:-1] if answer["finished"] else ids
        return answer, torch.tensor([content], dtype=torch.long, device=self.device)

    def integrated_gradient(self, args, model, model_name, image, baseline, label, up_masks,
                            num_iter, noise=True, **kwargs):
        intervals = torch.linspace(1/num_iter, 1, num_iter, device=image.device).view(-1, 1, 1, 1)
        interval_masks = up_masks.unsqueeze(1)*intervals
        local_images = image.unsqueeze(1)*interval_masks + baseline.unsqueeze(1)*(1-interval_masks)
        if noise:
            local_images = local_images + .2*torch.randn_like(local_images)
        local_images = local_images.transpose(0, 1)
        image_grads = torch.empty_like(local_images)
        total = 0.
        for i, value in enumerate(local_images):
            pixels = value.detach().to(self.model.dtype).requires_grad_(True)
            score = self.logprobs(pixels, label[0].tolist())[kwargs["positions"]].sum()
            gradient, = torch.autograd.grad(score/num_iter, pixels)
            image_grads[i].copy_(gradient)
            total += float(score.detach())/num_iter
            del pixels, score, gradient
        # Same raw IG average; retain only the shared mask graph between I and D.
        local_images.backward(image_grads, retain_graph=True)
        return total


class GemmaImage(RawImage):
    def __init__(self, model, processor, image, prompt, max_new_tokens):
        self.model, self.processor, self.max_new_tokens = model, processor, max_new_tokens
        self.device = model.get_input_embeddings().weight.device
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        # This is Gemma3Processor's standard single-image mode, not a resized shortcut.
        self.inputs = dict(processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True,
            return_tensors="pt", do_pan_and_scan=False).to(self.device))
        self.original = self.inputs["pixel_values"].float()
        self.prompt_length = self.inputs["input_ids"].shape[1]
        eos = model.generation_config.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)

    def preprocess(self, image):
        return self.processor.image_processor(
            images=[image], return_tensors="pt", do_pan_and_scan=False)["pixel_values"].to(self.device).float()

    def inputs_for(self, image, prefix=()):
        inputs = dict(self.inputs)
        inputs["pixel_values"] = image.to(self.model.dtype)
        suffix = torch.tensor([prefix], dtype=torch.long, device=self.device)
        inputs["input_ids"] = torch.cat((inputs["input_ids"], suffix), dim=1)
        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(suffix)), dim=1)
        # Preserve image-block bidirectional attention; new text stays causal.
        inputs["token_type_ids"] = torch.cat((inputs["token_type_ids"], torch.zeros_like(suffix)), dim=1)
        return inputs


class QwenImage(RawImage):
    """Processor-exact still-image packing, reused from GeoCalib's Qwen interface."""

    def __init__(self, model, processor, image, prompt, max_new_tokens):
        self.model, self.processor, self.max_new_tokens = model, processor, max_new_tokens
        self.device = model.get_input_embeddings().weight.device
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        self.inputs = dict(processor(text=[text], images=[image], return_tensors="pt").to(self.device))
        _, h, w = self.inputs["image_grid_thw"][0].tolist()
        self.target_size = (h*processor.image_processor.patch_size, w*processor.image_processor.patch_size)
        self.prompt_length = self.inputs["input_ids"].shape[1]
        eos = model.generation_config.eos_token_id
        self.eos_ids = [eos] if isinstance(eos, int) else list(eos)
        self.original = self.unpack(self.inputs["pixel_values"])

    def unpack(self, packed):
        ip = self.processor.image_processor
        p, t, m = ip.patch_size, ip.temporal_patch_size, ip.merge_size
        h, w = self.target_size[0]//p, self.target_size[1]//p
        patches = packed.reshape(1, h//m, w//m, m, m, 3, t, p, p)
        return patches.permute(0, 6, 5, 1, 3, 7, 2, 4, 8).reshape(t, 3, *self.target_size)[:1].float()

    def preprocess(self, image):
        prepared = self.processor.image_processor(images=[image], return_tensors="pt")
        return self.unpack(prepared["pixel_values"].to(self.device))

    def inputs_for(self, image, prefix=()):
        ip = self.processor.image_processor
        p, t, m = ip.patch_size, ip.temporal_patch_size, ip.merge_size
        h, w = self.target_size[0]//p, self.target_size[1]//p
        frames = image.repeat(t, 1, 1, 1).reshape(1, t, 3, h//m, m, p, w//m, m, p)
        packed = frames.permute(0, 3, 6, 4, 7, 2, 1, 5, 8).reshape(h*w, 3*t*p*p)
        inputs = dict(self.inputs)
        inputs["pixel_values"] = packed.to(self.model.dtype)
        suffix = torch.tensor([prefix], dtype=torch.long, device=self.device)
        inputs["input_ids"] = torch.cat((inputs["input_ids"], suffix), dim=1)
        inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(suffix)), dim=1)
        for key in ("token_type_ids", "mm_token_type_ids"):
            if key in inputs:
                inputs[key] = torch.cat((inputs[key], torch.zeros_like(suffix)), dim=1)
        return inputs
