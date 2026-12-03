"""Use existing GeoScale model adapters unchanged, with caller-supplied prompts."""
from pathlib import Path
import sys
from types import SimpleNamespace

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.append(str(WORKSPACE/'GeoRound'))
from recipes import MODELS
from backbone_options import add_backbone_options, backbone_values


class Generator:
    def __init__(self, args):
        source = WORKSPACE/'GeoToken_Weight/sources/v3'
        # The reused geo_eval imports GeoScale's GEO_PROMPT for legacy helpers.
        # Actual generation below always receives this project's explicit prompt.
        sys.path[:0] = [str(source), str(source/'raw'), str(source.parents[1]),
                       str(WORKSPACE/'GeoRound'), str(WORKSPACE/'GeoScale'), str(WORKSPACE)]
        import torch
        from adapters import load
        from records import seed_all, model_devices, timestamp
        self.torch, self.seed_all, self.timestamp = torch, seed_all, timestamp
        family = MODELS[args.model]
        self.options = SimpleNamespace(**dict(vars(args), model=family['model']))
        seed_all(args.seed)
        self.model, self.processor, self.adapter = load(self.options)
        self.devices = model_devices(self.model)
        import transformers
        self.runtime = dict(torch_version=torch.__version__, transformers_version=transformers.__version__,
                            cuda_version=torch.version.cuda,
                            devices=[torch.cuda.get_device_name(i) for i in self.devices])

    def generate(self, image_path, prompt, max_new_tokens, seed):
        from PIL import Image
        self.seed_all(seed)
        started = self.timestamp(self.devices)
        with Image.open(image_path) as original:
            image = original.convert('RGB')
        with self.torch.no_grad():
            native = self.adapter(self.model, self.processor, image, prompt, max_new_tokens)
            pixels = native.original
            if self.options.image_condition == 'blur':
                from blur_baseline import make
                from hf_adapter import raw_functions
                # Build the adapter from the original image, then preprocess the
                # blur through it, exactly as attribution Space.prepare does.
                blur = make(image, self.options, raw_functions(native.device)['get_kernel_size'])
                pixels = native.preprocess(blur)
            answer, _ = native.generate(pixels)
        ids = answer.get('token_ids', [])
        marker = (self.processor.tokenizer.decode(ids[-1:], skip_special_tokens=False,
                  clean_up_tokenization_spaces=False) if ids else None)
        seconds = self.timestamp(self.devices)-started
        del native
        return answer, marker, seconds
