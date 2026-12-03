from types import SimpleNamespace as NS
import torch
from backbones import MistralImage, MistralImageProcessor

class TinyTekken:
    """Synthetic text IDs only; native pixel encoding and row markers are retained."""
    all_special_ids = [0, 1, 2, 3, 4, 10, 12, 13]

    def __init__(self):
        from mistral_common.tokens.tokenizers.image import ImageEncoder, ImageConfig, SpecialImageIDs
        self.instruct_tokenizer = NS(image_encoder=ImageEncoder(ImageConfig(image_patch_size=14, max_image_size=1540, spatial_merge_size=2), SpecialImageIDs(img=10, img_break=12, img_end=13)))
        self.tokenizer = self

    def encode_chat_completion(self, request):
        encoded = self.instruct_tokenizer.image_encoder(request.messages[0].content[0])
        return NS(tokens=[1, 3] + encoded.tokens + [7, 4], images=[encoded.image])

    def decode(self, ids, **kwargs):
        return ' '.join((str(i) for i in ids))

def mistral_fixture(tokenizer=None):
    from transformers import Mistral3Config, Mistral3ForConditionalGeneration
    tokenizer = tokenizer or TinyTekken()
    cfg = Mistral3Config(image_token_index=10, spatial_merge_size=2, text_config=dict(vocab_size=64 if isinstance(tokenizer, TinyTekken) else tokenizer.vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16, bos_token_id=1, eos_token_id=2, pad_token_id=0), vision_config=dict(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, head_dim=16, patch_size=14, image_size=1540))
    model = Mistral3ForConditionalGeneration(cfg).eval().requires_grad_(False)
    processor = NS(tokenizer=tokenizer, image_processor=MistralImageProcessor(tokenizer), geoscale_options=dict(enable_thinking=0))
    return (model, processor, MistralImage)

def hooks(model):
    return [(tuple(m._forward_hooks.items()), tuple(m._forward_pre_hooks.items())) for m in model.modules()]
