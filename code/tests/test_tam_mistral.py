"""TAM on native Mistral3/Pixtral, including its final [/INST] boundary.

Uses small randomly initialized native HF models, not a substitute forward.
GEOSCALE_MISTRAL_TEKKEN optionally points to the released checkpoint's tokenizer.
"""
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/"GeoTC"),str(ROOT/"GeoRound"),str(ROOT)]
import shared
from config import arguments
from main import run
from official import tam_functions
from tam_method import attribute
from tam_model import hidden_states, Projection, LogitsView, ProcessorView, sequence_layout, map_to_source
from targets import Target
from space import Space
from prompt import GEO_PROMPT
# The older backbone fixture puts its own project first on sys.path. Keep this
# runner's real GeoTC imports when reusing only its small-model constructors.
_paths = list(sys.path)
try:
    from code.tests.mistral_fixtures import TinyTekken, mistral_fixture, hooks
finally:
    sys.path[:] = _paths


class NativeTestTokenizer(TinyTekken):
    def convert_tokens_to_ids(self, token):
        return {'[/INST]': 4, '[IMG_END]': 13}[token]

    def convert_ids_to_tokens(self, ids):
        return [str(int(i)) for i in ids]


def make_space(size=(81, 55), dtype=torch.float32, backend='eager', tokenizer=None,
               prompt='Where was this photo taken?'):
    torch.manual_seed(17)
    model, processor, adapter = mistral_fixture(tokenizer or NativeTestTokenizer())
    model.to(dtype).set_attn_implementation(backend)
    image = Image.fromarray(np.random.default_rng(4).integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))
    native = adapter(model, processor, image, prompt, 8)
    return NS(native=native, image=image, x=native.original, args=NS(model='mistral3', method='tam'))


class MistralTAMTests(unittest.TestCase):
    def check_native_maps(self, space, tokens):
        native = space.native
        target = Target(tokens, list(range(len(tokens))))
        inputs = native.inputs_for(space.x, tokens[:-1])
        # Initialize HF's own lazy hooks before checking that ours are removed.
        with torch.no_grad():
            dense_logits = native.model(**inputs, use_cache=False, return_dict=True).logits[0]
        original_hooks = hooks(native.model)
        hidden, head = hidden_states(native, tokens, 'mistral3')
        self.assertEqual(hooks(native.model), original_hooks)
        prompt, visual, shapes, start, end = sequence_layout(space, tokens, len(hidden))
        p = len(prompt)
        self.assertEqual(end, p-1)
        self.assertEqual(prompt[end], native.processor.tokenizer.convert_tokens_to_ids('[/INST]'))
        self.assertEqual(prompt[start], native.processor.tokenizer.convert_tokens_to_ids('[IMG_END]'))
        self.assertEqual(len(visual), shapes[0][0]*shapes[0][1])
        self.assertTrue(all(prompt[i] == native.model.config.image_token_index for i in visual))
        stride = native.model.config.vision_config.patch_size * native.model.config.spatial_merge_size
        h, w = native.inputs['image_sizes'][0].tolist()
        self.assertEqual(shapes, [(h//stride, w//stride)])
        projection = Projection(hidden, head)
        tol = .02 if hidden.dtype == torch.bfloat16 else 1e-6
        for token in tokens:
            torch.testing.assert_close(projection.column(token), dense_logits[:, token], rtol=tol, atol=tol)
        # Call the unchanged repository with native positive IDs and dense
        # sequence boundaries, independently of our sentinel index mapping.
        module = tam_functions()
        logits = [LogitsView(projection, 0, p)] + [LogitsView(projection, p+i-1, p+i)
                                                 for i in range(1, len(tokens))]
        special = dict(img_id=[native.model.config.image_token_index],
                       prompt_id=[prompt[start], prompt[end]], answer_id=[prompt[-4:], -1])
        history = []
        official = np.stack([module['TAM'](prompt+tokens, shapes[0], logits, special, space.image,
            ProcessorView(native.processor.tokenizer), '', i, history, True) for i in range(len(tokens))])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'native').mkdir()
            before_ids = native.inputs['input_ids'].clone()
            source, info = attribute(space, target, root/'native')
            self.assertFalse((root/'native/tam_token_maps.npz').exists())
            self.assertFalse((root/'native/tam_context_activations.npz').exists())
            torch.testing.assert_close(source, map_to_source([official.astype(np.float32).mean(0)], space))
            self.assertTrue(torch.isfinite(source).all())
            self.assertEqual(info['user_text_span'], [start+1, end])
            self.assertEqual(info['eci_history_count'], end-start+len(tokens)-1)
            torch.testing.assert_close(native.inputs['input_ids'], before_ids, rtol=0, atol=0)
            self.assertEqual(hooks(native.model), original_hooks)
            with torch.no_grad():
                after = native.model(**inputs, use_cache=False, return_dict=True).logits[0]
            torch.testing.assert_close(after, dense_logits, rtol=0, atol=0)

    def test_native_layout_official_maps(self):
        for size, dtype, backend in (((81, 55), torch.float32, 'eager'),
                                     ((55, 81), torch.float32, 'sdpa'),
                                     ((81, 55), torch.bfloat16, 'sdpa')):
            with self.subTest(size=size, dtype=dtype, backend=backend):
                self.check_native_maps(make_space(size, dtype, backend), [15, 16, 17])

    @unittest.skipUnless(os.environ.get('GEOSCALE_MISTRAL_TEKKEN'), 'Official tekken.json not provided')
    def test_released_tokenizer_with_native_model(self):
        from transformers import MistralCommonBackend
        tokenizer = MistralCommonBackend(os.environ['GEOSCALE_MISTRAL_TEKKEN'])
        space = make_space(tokenizer=tokenizer, prompt=GEO_PROMPT)
        self.check_native_maps(space, tokenizer.encode('Street buildings in Paris.', add_special_tokens=False))

    def test_runner_saves_tam_answer_normalized_interventions(self):
        from backbones import MistralImage
        model, processor, adapter = mistral_fixture(NativeTestTokenizer())
        answer = dict(text='Street buildings', token_ids=[15, 16, 17, 2], finished=True,
                      valid=False, coordinate=None, coordinate_text=None)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            Image.new('RGB', (81, 55), (180, 120, 100)).save(root/'image.png')
            (root/'data.jsonl').write_text(json.dumps(dict(image_path='image.png'))+'\n')
            for mode in ('native',):
                args = arguments(['--method', 'tam', '--model', 'mistral3', '--model_path', 'tiny',
                    '--dtype', 'float32', '--data_path', str(root/'data.jsonl'), '--image_folder', str(root),
                    '--output_dir', str(root/mode), '--attribution_only'])
                with patch('adapters.load', return_value=(model, processor, adapter)), \
                     patch.object(MistralImage, 'generate', return_value=(answer, None)), \
                     contextlib.redirect_stdout(io.StringIO()):
                    run(args)
                sample = root/mode/'00000_image'
                self.assertTrue((sample/'overlay.png').exists())
                self.assertFalse((sample/'absolute_overlay.png').exists())
                self.assertFalse((sample/'mask.png').exists())
                self.assertFalse((sample/'blur.png').exists())
                mask = np.load(sample/'source_mask.npy')
                self.assertEqual(mask.shape, (55, 81))
                self.assertTrue(np.isfinite(mask).all())
                info = json.loads((sample/'attribution.json').read_text())
                self.assertEqual(info['core_source'], 'upstream/TAM/tam.py')
                self.assertEqual(info['normalization'], 'minmax_after_aggregation_and_projection')
                self.assertAlmostEqual(float(mask.min()), 0)
                self.assertAlmostEqual(float(mask.max()), 0 if info['constant_aggregate'] else 1)
                self.assertFalse((sample/'tam_token_maps.npz').exists())



if __name__ == '__main__':
    unittest.main()
