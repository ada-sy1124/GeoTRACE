"""Native differentiable Gemma Pan-and-Scan, Mistral and InternVL image adapters. Tiling stays in torch."""

import copy
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from GeoToken_Weight.sources.v3.raw.hf_adapter import RawImage, QwenImage
from GeoRound.backbone_options import backbone_values, PAN_SCAN_KEYS


def append_text(inputs, prefix, device):
    inputs = dict(inputs)
    suffix = torch.tensor([prefix], dtype=torch.long, device=device)
    inputs["input_ids"] = torch.cat((inputs["input_ids"], suffix), dim=1)
    inputs["attention_mask"] = torch.cat((inputs["attention_mask"], torch.ones_like(suffix)), dim=1)
    for key in ("token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            inputs[key] = torch.cat((inputs[key], torch.zeros_like(suffix)), dim=1)
    return inputs


def init_image(adapter, model, processor, max_new_tokens):
    adapter.model, adapter.processor = model, processor
    adapter.max_new_tokens = max_new_tokens
    adapter.device = model.get_input_embeddings().weight.device
    eos = model.generation_config.eos_token_id
    adapter.eos_ids = [eos] if isinstance(eos, int) else list(eos)


def messages_for(image, prompt):
    return [{"role": "user", "content": [
        {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]






def chat_text(processor, image, prompt, thinking=False):
    return processor.apply_chat_template(messages_for(image, prompt), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=thinking)


class MistralImageProcessor:
    """Metadata and native mistral-common image encoding, without an HF surrogate."""

    def __init__(self, tokenizer):
        from mistral_common.tokens.tokenizers.image import DATASET_MEAN, DATASET_STD
        self.encoder = tokenizer.tokenizer.instruct_tokenizer.image_encoder
        self.image_mean, self.image_std = list(DATASET_MEAN), list(DATASET_STD)

    def encode(self, image):
        from mistral_common.protocol.instruct.chunk import ImageChunk
        return self.encoder(ImageChunk(image=image)).image

    def to_dict(self):
        from dataclasses import asdict
        return dict(image_processor_type="mistral-common.ImageEncoder",
                    image_mean=self.image_mean, image_std=self.image_std,
                    **asdict(self.encoder.image_config))


class MistralImage(RawImage):
    """Native Tekken chat, Pixtral pixels and spatial merging; one masked canvas.

    PIL/native preprocessing happens only while constructing original/blur inputs.
    Every forward receives the current differentiable image, including generation,
    teacher forcing and baseline attribution. Row/end markers remain text tokens.
    """

    def __init__(self, model, processor, image, prompt, max_new_tokens):
        from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
        from mistral_common.protocol.instruct.messages import UserMessage
        from mistral_common.protocol.instruct.request import ChatCompletionRequest
        init_image(self, model, processor, max_new_tokens)
        request = ChatCompletionRequest(messages=[UserMessage(content=[
            ImageChunk(image=image), TextChunk(text=prompt)])])
        encoded = processor.tokenizer.tokenizer.encode_chat_completion(request)
        ids = torch.tensor([encoded.tokens], dtype=torch.long, device=self.device)
        self.original = torch.from_numpy(encoded.images[0].copy()).to(self.device).float()[None]
        self.inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
            image_sizes=torch.tensor([self.original.shape[-2:]], device=self.device))
        self.prompt_length = ids.shape[1]
        stride = model.config.vision_config.patch_size * model.config.spatial_merge_size
        self.image_layout = dict(adapter="MistralImage", source_size=list(image.size),
            canvas_hw=list(self.original.shape[-2:]),
            merged_grid_hw=[int(s)//stride for s in self.original.shape[-2:]],
            visual_tokens=int((ids == model.config.image_token_index).sum()),
            preprocessing="official mistral-common Tekken image encoder",
            packing="native Pixtral patch merger; row-major, row/end markers excluded from spatial maps")

    def preprocess(self, image):
        pixels = self.processor.image_processor.encode(image)
        return torch.from_numpy(pixels.copy()).to(self.device).float()[None]

    def inputs_for(self, image, prefix=()):
        inputs = append_text(self.inputs, prefix, self.device)
        inputs["pixel_values"] = image.to(self.model.dtype)
        return inputs










class SourceImage(RawImage):
    """A normalized source canvas, projected to all crops inside inputs_for."""

    def preprocess(self, image):
        rgb = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).to(self.device).float()[None]/255
        return (rgb-self.mean)/self.std

    def set_canvas(self, image):
        ip = self.processor.image_processor
        self.mean = torch.tensor(ip.image_mean, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(ip.image_std, device=self.device).view(1, 3, 1, 1)
        self.original = self.preprocess(image)








class GemmaPanScanImage(SourceImage):
    """One source-image mask feeds the official global view and every PaS crop.

    Explicit PaS=0 uses this same canvas and float processor as PaS=1, so the
    two arms differ only in the native crop option. Unspecified PaS keeps the
    old GemmaImage adapter. No numpy/PIL conversion occurs in the gradient path.
    """

    def __init__(self, model, processor, image, prompt, max_new_tokens):
        init_image(self, model, processor, max_new_tokens)
        self.set_canvas(image)
        text = chat_text(processor, image, prompt)
        rgb = (self.original*self.std+self.mean)*255
        ip = processor.image_processor
        self.pan_scan_options = dict(do_pan_and_scan=bool(ip.do_pan_and_scan),
                                    **{key: getattr(ip, key) for key in PAN_SCAN_KEYS})
        # Processor defaults otherwise override image_processor attributes!
        self.inputs = dict(processor(text=[text], images=[rgb[0]], return_tensors="pt",
                                     **self.pan_scan_options).to(self.device))
        self.prompt_length = self.inputs["input_ids"].shape[1]
        self.image_layout = dict(adapter="GemmaPanScanImage", source_size=list(image.size),
            canvas_hw=list(self.original.shape[-2:]),
            pan_and_scan=bool(ip.do_pan_and_scan),
            **{key: getattr(ip, key) for key in PAN_SCAN_KEYS},
            image_views=int(self.inputs["pixel_values"].shape[0]),
            local_crops=int(self.inputs["pixel_values"].shape[0])-1,
            visual_tokens=int((self.inputs["input_ids"] == model.config.image_token_index).sum()),
            processor=type(ip).__name__, interpolation="native torch float; no uint8 round-trip",
            mask_domain="single source canvas shared by global image and crops")

    def inputs_for(self, image, prefix=()):
        rgb = (image.float()*self.std+self.mean)*255
        processed = self.processor.image_processor(images=[rgb[0]], return_tensors="pt", **self.pan_scan_options)
        inputs = append_text(self.inputs, prefix, self.device)
        inputs["pixel_values"] = processed["pixel_values"].to(device=self.device, dtype=self.model.dtype)
        return inputs


def internvl_grid(width, height, tile_size, minimum, maximum):
    """Official dynamic_preprocess aspect-ratio and tie-breaking rule."""
    ratios = {(i, j) for n in range(minimum, maximum+1)
              for i in range(1, n+1) for j in range(1, n+1) if minimum <= i*j <= maximum}
    best, difference = (1, 1), float("inf")
    for ratio in sorted(ratios, key=lambda x: x[0]*x[1]):
        delta = abs(width/height-ratio[0]/ratio[1])
        if delta < difference or (delta == difference and width*height > .5*tile_size**2*ratio[0]*ratio[1]):
            best, difference = ratio, delta
    return best


class InternVLImage(SourceImage):
    """Official InternVL feature extractor + conversation, ordinary LM teacher forcing.

    Instruct is a remote-code InternVLChatModel checkpoint, not the HF-converted
    InternVL used in raw's example. Use its own pixel shuffle, projector and template.
    Tiling uses float bicubic resize instead of PIL uint8 rounding to retain gradients.
    """

    def __init__(self, model, processor, image, prompt, max_new_tokens):
        self.multimodal_model = model
        init_image(self, model.language_model, processor, max_new_tokens)
        self.set_canvas(image)
        cfg = model.config
        self.tile_size = cfg.force_image_size or cfg.vision_config.image_size
        minimum = processor.geoscale_options.get("min_image_tiles", cfg.min_dynamic_patch)
        maximum = processor.geoscale_options.get("max_image_tiles", cfg.max_dynamic_patch)
        self.columns, self.rows = (internvl_grid(image.width, image.height, self.tile_size,
                                   minimum, maximum) if cfg.dynamic_image_size else (1, 1))
        self.thumbnail = bool(cfg.use_thumbnail and self.columns*self.rows > 1)
        self.num_tiles = self.columns*self.rows+int(self.thumbnail)
        self.image_layout = dict(adapter="InternVLImage", source_size=list(image.size),
            canvas_hw=list(self.original.shape[-2:]), tile_size=self.tile_size,
            min_image_tiles=minimum, max_image_tiles=maximum,
            tile_columns=self.columns, tile_rows=self.rows,
            local_tiles=self.columns*self.rows, thumbnail=self.thumbnail,
            total_views=self.num_tiles, visual_tokens=model.num_image_token*self.num_tiles)
        template = copy.deepcopy(model.conv_template)
        template.system_message = model.system_message
        template.append_message(template.roles[0], "<image>\n"+prompt)
        template.append_message(template.roles[1], None)
        image_tokens = "<img>"+"<IMG_CONTEXT>"*(model.num_image_token*self.num_tiles)+"</img>"
        query = template.get_prompt().replace("<image>", image_tokens, 1)
        self.inputs = dict(processor.tokenizer(query, return_tensors="pt").to(self.device))
        self.prompt_length = self.inputs["input_ids"].shape[1]
        self.image_token_id = processor.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>")
        self.eos_ids = [processor.tokenizer.convert_tokens_to_ids(template.sep.strip())]

    def tile_pixels(self, image):
        size = self.tile_size
        # Resize raw RGB, then normalize, matching the native preprocessing order.
        rgb = image.float()*self.std+self.mean
        resized = F.interpolate(rgb, (self.rows*size, self.columns*size), mode="bicubic",
                                align_corners=False, antialias=True)
        tiles = resized.reshape(1, 3, self.rows, size, self.columns, size).permute(
            0, 2, 4, 1, 3, 5).reshape(-1, 3, size, size)
        if self.thumbnail:
            tiles = torch.cat((tiles, F.interpolate(rgb, (size, size), mode="bicubic",
                                                   align_corners=False, antialias=True)))
        return (tiles-self.mean)/self.std

    def inputs_for(self, image, prefix=()):
        inputs = append_text(self.inputs, prefix, self.device)
        vision = self.multimodal_model.vision_model
        parameter = next(vision.parameters())
        pixels = self.tile_pixels(image).to(device=parameter.device, dtype=parameter.dtype)
        features = self.multimodal_model.extract_feature(pixels).to(self.device)
        embeds = self.model.get_input_embeddings()(inputs["input_ids"])
        selected = inputs["input_ids"] == self.image_token_id
        if int(selected.sum()) != features.shape[0]*features.shape[1]:
            raise ValueError("InternVL image placeholder count does not match native visual features")
        inputs["inputs_embeds"] = embeds.masked_scatter(selected[..., None], features.to(embeds.dtype))
        return inputs

    def teacher_logits(self, image, tokens):
        inputs = self.inputs_for(image, tokens[:-1])
        inputs.pop("input_ids")
        return self.model(**inputs, use_cache=False, logits_to_keep=len(tokens), return_dict=True).logits[0]

    @torch.no_grad()
    def generate(self, image):
        from GeoToken_Weight.sources.v3.raw.geo_eval import decode_answer
        from GeoRound.coordinate_generation import generation_kwargs
        output = self.model.generate(**self.inputs_for(image), do_sample=False, num_beams=1,
            use_cache=True, max_new_tokens=self.max_new_tokens, eos_token_id=self.eos_ids,
            return_dict_in_generate=False, **generation_kwargs(self))
        ids = output[0, self.prompt_length:].tolist()
        tokenizer = self.processor.tokenizer
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        marker = tokenizer.decode(ids[-1:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answer = decode_answer(text, ids, self.eos_ids, terminal_marker=marker)
        return answer, torch.tensor([ids[:-1] if answer["finished"] else ids], device=self.device, dtype=torch.long)


class InternVLProcessor:
    image_mean = [.485, .456, .406]
    image_std = [.229, .224, .225]

    def __init__(self, config, options):
        self.config, self.options = config, options

    def to_dict(self):
        return dict(image_processor_type="InternVLDifferentiableDynamicTiles", image_mean=self.image_mean,
                    image_std=self.image_std, size=self.config.force_image_size,
                    min_dynamic_patch=self.options.get("min_image_tiles", self.config.min_dynamic_patch),
                    max_dynamic_patch=self.options.get("max_image_tiles", self.config.max_dynamic_patch),
                    use_thumbnail=self.config.use_thumbnail, interpolation="bicubic_float_antialias",
                    mask_domain="one normalized source canvas; shared across local tiles and thumbnail")


def load_extended(args):
    import transformers
    options = backbone_values(args)
    options.setdefault("enable_thinking", 0)
    if args.model == "mistral3":
        # This official checkpoint ships tekken.json, not an HF processor config.
        from transformers import MistralCommonBackend, Mistral3ForConditionalGeneration
        tokenizer = MistralCommonBackend.from_pretrained(args.model_path)
        processor = SimpleNamespace(tokenizer=tokenizer,
            image_processor=MistralImageProcessor(tokenizer), geoscale_options=options)
        model = Mistral3ForConditionalGeneration.from_pretrained(
            args.model_path, dtype=getattr(torch, args.dtype), device_map=args.device_map,
            attn_implementation=args.attn_implementation)
        adapter = MistralImage
    elif args.model == "gemma3":
        from transformers.models.gemma3.processing_gemma3 import Gemma3ProcessorKwargs
        model = transformers.Gemma3ForConditionalGeneration.from_pretrained(
            args.model_path, torch_dtype=getattr(torch, args.dtype), device_map=args.device_map,
            attn_implementation=args.attn_implementation)
        processor = transformers.AutoProcessor.from_pretrained(args.model_path, use_fast=True)
        ip = processor.image_processor
        ip.do_pan_and_scan = bool(options["gemma_pan_and_scan"])
        for key in PAN_SCAN_KEYS:
            value = options.get(key, getattr(ip, key, None))
            if value is None:
                value = Gemma3ProcessorKwargs._defaults["images_kwargs"][key]
            setattr(ip, key, value)
        processor.geoscale_options = options
        adapter = GemmaPanScanImage
    elif args.model == "internvl35":
        from transformers import AutoModel, AutoTokenizer
        model = AutoModel.from_pretrained(args.model_path, trust_remote_code=True,
            torch_dtype=getattr(torch, args.dtype), device_map=args.device_map,
            use_flash_attn=args.attn_implementation == "flash_attention_2")
        # InternVL's constructor only chooses eager/FA2; set the requested text backend explicitly.
        if args.attn_implementation == "sdpa":
            model.language_model.set_attn_implementation("sdpa")
        processor = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(
            args.model_path, trust_remote_code=True, use_fast=False),
            image_processor=InternVLProcessor(model.config, options), geoscale_options=options)
        adapter = InternVLImage
    else:
        raise ValueError(args.model)
    model.eval().requires_grad_(False)
    return model, processor, adapter
