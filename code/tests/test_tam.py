import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoTC'), str(ROOT/'GeoRound'), str(ROOT)]
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import shared
import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from official import tam_functions
from types import SimpleNamespace

def settings(**kw): return SimpleNamespace(model="qwen3", **kw)
def make_space(args):
    return SimpleNamespace(args=args, image=Image.new("RGB", (8,8)), x=torch.zeros(1),
        native=SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace()), processor=SimpleNamespace()))
from targets import Target
from tam_model import hidden_states, Projection, LogitsView, sequence_layout, ProcessorView, map_to_source, ov_layout
from tam_method import attribute as tam

class MethodsTests(unittest.TestCase):

    def test_answer_mask_adapter_restores_range_without_changing_order_or_input(self):
        from tam_method import finalize_mask
        # Distinct token-specific peaks become weak after full-answer averaging.
        aggregate=torch.tensor([[[[.002,.004,.01,.006]]]])
        original=aggregate.clone()
        info=dict(normalization='official per-token',task_adaptation='answer mean')
        mask=finalize_mask(aggregate,info)
        torch.testing.assert_close(mask,torch.tensor([[[[0.,.25,1.,.5]]]]))
        torch.testing.assert_close(aggregate,original)
        torch.testing.assert_close(torch.argsort(mask.flatten()),torch.argsort(aggregate.flatten()))
        self.assertEqual(info['token_normalization'],'official per-token')
        self.assertAlmostEqual(info['aggregate_max'],.01)

    def test_constant_tam_aggregate_retains_existing_zero_mask_behavior(self):
        from tam_method import finalize_mask
        for value in (0.,.1):
            info=dict(normalization='official per-token',task_adaptation='answer mean')
            mask=finalize_mask(torch.full((1,1,3,3),value),info)
            torch.testing.assert_close(mask,torch.zeros_like(mask))
            self.assertTrue(info['constant_aggregate'])

    def test_onevision_hidden_capture_uses_expanded_sequence_and_native_dtype(self):

        class Model(torch.nn.Module):
            dtype = torch.float16

            def __init__(self):
                super().__init__()
                self.embedding = torch.nn.Embedding(32, 6).half()
                self.head = torch.nn.Linear(6, 32).half()
                self.config = SimpleNamespace(mm_patch_merge_type='spatial_unpad', image_aspect_ratio='anyres_max_9')
                self.seen_dtype = None

            def get_output_embeddings(self):
                return self.head

            def get_vision_tower(self):
                return SimpleNamespace(num_patches_per_side=2)

            def prepare_inputs_labels_for_multimodal(self, ids, a, b, c, d, images, image_sizes):
                self.seen_dtype = images[0].dtype
                at = ids[0].tolist().index(-200)
                visual = torch.linspace(-1, 1, 14 * 6).reshape(1, 14, 6).half() + images[0].mean()
                embeds = torch.cat((self.embedding(ids[:, :at]), visual, self.embedding(ids[:, at + 1:])), 1)
                return (None, None, None, None, embeds, None)

            def forward(self, inputs_embeds, **kwargs):
                return SimpleNamespace(logits=self.head(inputs_embeds.cumsum(1)))

        class Tokenizer:

            def convert_tokens_to_ids(self, text):
                return 17
        model = Model().eval().requires_grad_(False)
        native = SimpleNamespace(model=model, device=torch.device('cpu'), original=torch.zeros(3, 3, 4, 4), resolution=(8, 4), image_sizes=[(8, 4)], prompt=torch.tensor([[1, -200, 8, 9, 17, 18, 19]]), processor=SimpleNamespace(tokenizer=Tokenizer()))
        tokens = [21, 22, 23]
        hidden, head = hidden_states(native, tokens, 'llava_next')
        expected = model.prepare_inputs_labels_for_multimodal(torch.cat((native.prompt, torch.tensor([tokens[:-1]])), 1), None, None, None, None, [native.original.half()], image_sizes=native.image_sizes)[4][0].cumsum(0)
        torch.testing.assert_close(hidden, expected)
        self.assertEqual(model.seen_dtype, torch.float16)
        self.assertEqual(len(head._forward_pre_hooks), 0)
        space = SimpleNamespace(native=native, args=SimpleNamespace(model='llava_next'))
        prompt, visual, shapes, start, end = sequence_layout(space, tokens, len(hidden))
        self.assertEqual(len(prompt), 20)
        self.assertEqual(len(visual), 12)
        self.assertEqual((start, end), (15, 17))
        self.assertEqual(shapes, [(2, 2), (2, 4)])

    def test_indexed_lm_head_equals_dense_projection(self):
        torch.manual_seed(7)
        hidden, head = (torch.randn(13, 6), torch.nn.Linear(6, 29))
        p = Projection(hidden, head)
        dense = head(hidden)
        view = LogitsView(p, 2, 9)
        for token in (3, 11, 3):
            torch.testing.assert_close(view[0, :, token], dense[2:9, token])
        torch.testing.assert_close(view[0, -1], dense[8])
        self.assertEqual(len(p.cache), 2)
        capped = LogitsView(Projection(hidden, head, softcap=0.3), 2, 9)
        expected = (dense / 0.3).tanh() * 0.3
        torch.testing.assert_close(capped[0, :, 11], expected[2:9, 11])
        torch.testing.assert_close(capped[0, -1], expected[8])

    def test_qwen_and_gemma_layout_and_no_retokenization(self):

        class Tokenizer:

            def convert_tokens_to_ids(self, token):
                return 17

            def convert_ids_to_tokens(self, ids):
                return [str(i) for i in ids]

            def decode(self, ids, **kwargs):
                return ' '.join((str(i) for i in ids))
        for family in ('qwen3', 'gemma3'):
            prompt = [1, 2, 4, 4, 4, 4, 5, 8, 9, 17, 18, 19]
            native = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(image_token_id=4, image_token_index=4)), processor=SimpleNamespace(tokenizer=Tokenizer(), image_processor=SimpleNamespace(merge_size=2)), inputs={'input_ids': torch.tensor([prompt]), 'image_grid_thw': torch.tensor([[1, 4, 4]])})
            s = SimpleNamespace(native=native, args=SimpleNamespace(model=family))
            returned, visual, shapes, start, end = sequence_layout(s, [10, 11], 13)
            self.assertEqual(visual, [2, 3, 4, 5])
            self.assertEqual(shapes, [(2, 2)])
            self.assertEqual((start, end), (6, 9))
            view = ProcessorView(Tokenizer())
            self.assertEqual(view.tokenize(view.batch_decode([[8, 9]])[0]), ['8', '9'])

    def test_official_tam_returns_full_history_and_answer_mean(self):

        class Tokenizer:

            def decode(self, ids, **kwargs):
                return ' '.join((str(int(i)) for i in ids))

            def convert_ids_to_tokens(self, ids):
                return [str(int(i)) for i in ids]
        torch.manual_seed(3)
        hidden = torch.rand(14, 10)
        head = torch.nn.Linear(10, 32, bias=False)
        head.weight.data.uniform_(0.1, 1.0)
        prompt = [1, 2, 4, 4, 4, 4, 5, 8, 9, 10, 17, 18]
        s = make_space(settings(mask_type='native'))
        s.native.processor.tokenizer = Tokenizer()
        target = Target([21, 22, 23], [0, 1, 2])
        layout = (prompt, [2, 3, 4, 5], [(2, 2)], 6, 10)
        with tempfile.TemporaryDirectory() as folder, patch('tam_method.hidden_states', return_value=(hidden, head)), patch('tam_method.sequence_layout', return_value=layout):
            result, info = tam(s, target, Path(folder))
            self.assertEqual(info['eci_history_count'], 6)
            self.assertEqual(info['tf_forward_calls'], 1)
            self.assertFalse((Path(folder) / 'tam_token_maps.npz').exists())
            self.assertFalse((Path(folder) / 'tam_context_activations.npz').exists())
            self.assertTrue(torch.isfinite(result).all())
            module = tam_functions()
            processing = module['multimodal_process']
            captured = []

            def collect(*a, **kw):
                output = processing(*a, **kw)
                captured.append(output[1])
                return output
            module['multimodal_process'] = collect
            ids = prompt + target.tokens
            ids[2:6] = [-10001] * 4
            ids[6], ids[10] = (-10002, -10003)
            dense = head(hidden)[None]
            logits = [dense[:, :12], dense[:, 12:13], dense[:, 13:14]]
            history = []
            special = dict(img_id=[-10001], prompt_id=[-10002, -10003], answer_id=[ids[8:12], -1])
            expected = []
            for i in range(3):
                returned = module['TAM'](ids, (2, 2), logits, special, s.image, ProcessorView(Tokenizer()), '', i, history, True)
                expected.append(returned)
                if i == 0:
                    np.testing.assert_array_equal(returned, captured[0])
                    self.assertFalse(np.array_equal(returned, captured[-1]))
            arrays = np.stack(expected)
            torch.testing.assert_close(result, map_to_source([arrays.astype(np.float32).mean(0)], s))
            self.assertEqual(info['core_source'], 'upstream/TAM/tam.py')
            self.assertEqual(info['adapter_version'], 'official_tam_answer_mean_v1')
    def test_ov_unpad_geometry_and_global_local_map_fusion(self):
        native = SimpleNamespace(model=SimpleNamespace(config=SimpleNamespace(mm_patch_merge_type='spatial_unpad', image_aspect_ratio='anyres_max_9'), get_vision_tower=lambda: SimpleNamespace(num_patches_per_side=2)), original=torch.zeros(3, 3, 4, 4), resolution=(8, 4), image_sizes=[(8, 4)])
        indices, shapes = ov_layout(native, 14)
        self.assertEqual(shapes, [(2, 2), (2, 4)])
        self.assertEqual(len(indices), 12)
        self.assertNotIn(8, indices)
        s = SimpleNamespace(x=torch.zeros(1), image=Image.new('RGB', (8, 4)), args=SimpleNamespace(model='llava_next'))
        result = map_to_source([np.full((2, 2), 51), np.full((2, 4), 153)], s)
        torch.testing.assert_close(result, torch.full((1, 1, 4, 8), 0.4))
if __name__ == '__main__':
    unittest.main()
