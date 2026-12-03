"""Native Qwen/Gemma/OneVision interfaces, with no geographic objective."""

from types import SimpleNamespace

import torch
from torch.utils.checkpoint import checkpoint

from code.GeoTC.raw.hf_adapter import GemmaImage, QwenImage, RawImage, load_model
from code.GeoTC.raw.geo_eval import decode_answer


class Teacher:
    """One ordinary-TF interface for the common evaluator."""

    def __init__(self, native):
        self.native = native
        self.model, self.processor = native.model, native.processor
        self.original, self.device = native.original, native.device
        self.resolution = getattr(native, "resolution", self.original.shape[-2:])

    def teacher_logits(self, image, tokens):
        return self.native.teacher_logits(image, tokens)

    def logprobs(self, image, tokens):
        return self.native.logprobs(image, tokens)


class OneVisionImage(RawImage):
    """Native OneVision anyres inputs and TF alignment, as used by RawGeo."""

    def __init__(self, model, processor, image, prompt, max_new_tokens):
        from code.GeoTC.raw.llava_next.conversation import conv_qwen
        from code.GeoTC.raw.llava_next.mm_utils import process_images_next, tokenizer_image_token
        from code.GeoTC.raw.llava_next.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX

        self.model, self.processor = model, processor
        self.device = model.get_input_embeddings().weight.device
        self.max_new_tokens = max_new_tokens
        self.image_sizes = [image.size]
        x, self.resolution = process_images_next([image], processor.image_processor, model.config)
        self.original = x[0].to(device=self.device, dtype=self.model.dtype)
        conv = conv_qwen.copy()
        conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN+"\n"+prompt)
        conv.append_message(conv.roles[1], None)
        self.prompt = tokenizer_image_token(conv.get_prompt(), processor.tokenizer, IMAGE_TOKEN_INDEX,
                                            return_tensors="pt").unsqueeze(0).to(self.device)

    def preprocess(self, image):
        from code.GeoTC.raw.llava_next.mm_utils import process_images_next
        x, _ = process_images_next([image], self.processor.image_processor, self.model.config)
        return x[0].to(device=self.device, dtype=self.model.dtype)

    @torch.no_grad()
    def generate(self, image):
        from code.GeoRound.coordinate_generation import generation_kwargs
        # SigLIP returns features in its input image dtype. Match the model's
        # projector after an explicit FP32 conversion as well as native FP16.
        ids = self.model.generate(self.prompt, images=[image.to(dtype=self.model.dtype)], image_sizes=self.image_sizes,
                                  do_sample=False, num_beams=1, max_new_tokens=self.max_new_tokens,
                                  use_cache=True, **generation_kwargs(self))[0].tolist()
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else eos
        tokenizer = self.processor.tokenizer
        text = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        marker = tokenizer.decode(ids[-1:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        answer = decode_answer(text, ids, eos, terminal_marker=marker)
        content = ids[:-1] if answer['finished'] else ids
        return answer, torch.tensor([content], dtype=torch.long, device=self.device)

    def teacher_logits(self, image, tokens):
        # FP32 masks promote mixed pixels; match the native vision/projector precision.
        image = image.to(dtype=self.model.dtype)
        label = torch.tensor([tokens], device=self.device)
        prompt = torch.cat((self.prompt, label), dim=1)

        def prepare(ids, pixels):
            return self.model.prepare_inputs_labels_for_multimodal(
                ids, None, None, None, None, [pixels], image_sizes=self.image_sizes)[4]

        # Recompute vision activations during backward, without changing the TF target.
        embeds = (checkpoint(prepare, prompt, image, use_reentrant=False)
                  if image.requires_grad else prepare(prompt, image))
        positions = torch.arange(embeds.shape[1], device=embeds.device).unsqueeze(0)
        logits = self.model(input_ids=None, inputs_embeds=embeds, position_ids=positions,
                            attention_mask=torch.ones_like(positions), use_cache=False,
                            return_dict=True).logits
        return logits[0, -len(tokens)-1:-1]

    def probabilities(self, image, tokens):
        logits = self.teacher_logits(image, tokens)
        ids = torch.tensor(tokens, device=logits.device)
        # Preserve native raw's FP16 softmax -> gather -> log convention for OV.
        return logits.softmax(-1).gather(1, ids[:, None]).squeeze(1)


def image_processor_config(processor):
    """Record native SigLip settings without changing the processor itself."""
    if hasattr(processor, "to_dict"):
        return processor.to_dict()
    # OneVision's vendored SigLip processor is not an HF BaseImageProcessor.
    return dict(image_processor_type=type(processor).__name__,
                image_mean=list(processor.image_mean), image_std=list(processor.image_std),
                size=processor.size, crop_size=dict(processor.crop_size),
                resample=int(processor.resample), rescale_factor=processor.rescale_factor,
                data_format=processor.data_format)


def load(args):
    if getattr(args, 'method', None) == 'eagle':
        from pathlib import Path
        import sys
        sys.path.append(str(Path(__file__).resolve().parents[2]/"GeoRound"))
        from backbone_options import EXTENDED_MODELS
        if args.model in EXTENDED_MODELS or (args.model == 'gemma3' and
                getattr(args, 'gemma_pan_and_scan', None) is not None):
            # EAGLE needs only native generation/TF; no architecture-specific
            # gradient or relevance hooks. Reuse the candidate's exact adapter.
            from backbones import load_extended
            return load_extended(args)
    if args.model in ("qwen35", "mistral3", "internvl35", "gemma4", "onevision15", "minicpmv45", "muse_glimmer") or (
            args.model == 'gemma3' and getattr(args, 'gemma_pan_and_scan', None) is not None):
        from pathlib import Path
        import sys
        sys.path.append(str(Path(__file__).resolve().parents[2]/"GeoRound"))
        from backbones import load_extended
        return load_extended(args)
    if args.model != "llava_next":
        model, processor = load_model(args)
        return model, processor, GemmaImage if args.model == "gemma3" else QwenImage
    from code.GeoTC.raw.llava_next.model.builder import load_pretrained_model_next
    tokenizer, model, processor, _ = load_pretrained_model_next(
        args.model_path, None, "llava_qwen", device_map=args.device_map,
        torch_dtype="float16", attn_implementation=args.attn_implementation)
    model.eval().requires_grad_(False)
    return model, SimpleNamespace(tokenizer=tokenizer, image_processor=processor), OneVisionImage
