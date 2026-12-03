"""CPU checks of real adapter generate methods, coordinate extraction and token spans."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace, ModuleType
import unittest
from unittest.mock import patch
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from code.GeoRound.coordinate_output import first_block, parse_coordinate_answer
from code.GeoRound.coordinate_generation import CoordinateBoundary, generation_kwargs, geographic_answer

class Tokenizer:
    all_special_ids = [0]

    def decode(self, ids, skip_special_tokens=True, **kwargs):
        return ''.join((chr(i) if i else '' if skip_special_tokens else '<eos>' for i in ids))

class Tensor:
    device = 'cpu'

    def __init__(self, values):
        self.array = np.asarray(values)

    def tolist(self):
        return self.array.tolist()

    def __getitem__(self, index):
        return Tensor(self.array[index])

def answer(text, finished=False):
    return dict(text=text, token_ids=list(map(ord, text)) + ([0] if finished else []), finished=finished)

class CoordinateTests(unittest.TestCase):

    def test_completed_first_pair_without_eos_preserves_ids(self):
        raw = answer('36.7188, -4.4289\n')
        result = geographic_answer(raw)
        self.assertTrue(result['valid'])
        self.assertFalse(result['finished'])
        self.assertTrue(result['stopped_after_coordinate'])
        self.assertEqual(result['coordinate'], [36.7188, -4.4289])
        self.assertEqual(result['token_ids'], raw['token_ids'])
        self.assertEqual(result['text'], raw['text'])

    def test_two_line_block_does_not_stop_at_latitude(self):
        self.assertIsNone(first_block('Latitude: 40.7128\n'))
        self.assertIsNone(first_block('Latitude: 40.7128\nLongitude: -74.00'))
        self.assertIsNotNone(first_block('Latitude: 40.7128\nLongitude: -74.0060\n'))

    def test_first_pair_takes_precedence_over_later_numbers(self):
        result = parse_coordinate_answer(answer('10.0000, 20.0000\nBuildings.\n30.0000, 40.0000', True))
        self.assertEqual(result['coordinate'], [10.0, 20.0])
        self.assertEqual(result['coordinate_position'], 'first')
        self.assertEqual(parse_coordinate_answer(answer('Explanation\n30.0000, 40.0000', True))['coordinate'], [30.0, 40.0])

    def test_blank_lines_labels_precision_and_partial_numbers(self):
        for text in ('\n\nLatitude: 40.7128, Longitude: -74.0060\n', '40.7128,-74.0060\n', 'Estimated latitude and longitude: 40.7128, -74.0060\n'):
            self.assertEqual(parse_coordinate_answer(answer(text))['coordinate'], [40.7128, -74.006])
        spaced = parse_coordinate_answer(answer('13. 6585, 123. 6752\n'))
        self.assertTrue(spaced['valid'])
        self.assertFalse(spaced['four_decimal_format'])
        for text in ('\n', '40.7128, -74.00', 'Latitude: 40.7128\n', 'None', 'The building is 12, 34 metres tall.\n'):
            self.assertIsNone(first_block(text))
            self.assertFalse(parse_coordinate_answer(answer(text))['valid'])

    def test_range_failure_can_stop_but_is_not_a_valid_coordinate(self):
        raw = answer('43.2357, 197.8564\n')
        self.assertIsNotNone(first_block(raw['text']))
        parsed = geographic_answer(raw)
        self.assertTrue(parsed['stopped_after_coordinate'])
        self.assertFalse(parsed['valid'])
        self.assertIsNone(parsed['coordinate'])
        self.assertFalse(parse_coordinate_answer(answer('None', True))['valid'])

    def test_prompt_is_not_checked_and_newline_can_share_a_token_with_prose(self):
        words = {1: '40.7128, -74.0060\n', 2: 'Latitude:', 3: ' 1.0000\nLongitude: 2.0000', 4: '\nExplanation'}
        tokenizer = SimpleNamespace(decode=lambda ids, **kw: ''.join((words[i] for i in ids)))
        stopper = CoordinateBoundary(tokenizer)
        self.assertEqual(stopper.completed([[1, 2]]), [False])
        self.assertEqual(stopper.completed([[1, 2, 3]]), [False])
        self.assertEqual(stopper.completed([[1, 2, 3, 4]]), [True])
        raw = dict(text=tokenizer.decode([2, 3, 4]), token_ids=[2, 3, 4], finished=False)
        parsed = geographic_answer(raw, terminal_marker=words[4])
        self.assertTrue(parsed['valid'])
        self.assertTrue(parsed['stopped_after_coordinate'])
        self.assertEqual(parsed['coordinate'], [1.0, 2.0])
        self.assertEqual(parsed['text'], raw['text'])
        self.assertEqual(parsed['token_ids'], raw['token_ids'])

    def test_coordinate_target_is_aligned_to_first_occurrence_without_retokenizing(self):
        text = '10.0000, 20.0000\nThe other place was 10.0000, 20.0000'
        parsed = parse_coordinate_answer(answer(text, True))
        tokenizer = Tokenizer()
        for project in ('GeoToken_Weight',):
            path = ROOT / project / 'coordinate_tokens.py'
            spec = importlib.util.spec_from_file_location(project + '_tokens', path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            scope = module.coordinate_exclusion(tokenizer, parsed['token_ids'][:-1], parsed)
            self.assertEqual(scope['coordinate_char_span'], [0, len('10.0000, 20.0000')])
            self.assertEqual(tokenizer.decode([parsed['token_ids'][i] for i in scope['excluded_coordinate_positions']]), '10.0000, 20.0000')

    def test_real_native_generate_bodies_forward_stopper_only_on_geographic_calls(self):
        fake_torch = ModuleType('torch')
        fake_torch.tensor = lambda data, **kwargs: Tensor(data)
        fake_torch.long, fake_torch.bool = ('long', 'bool')
        fake_hf = ModuleType('transformers')
        fake_hf.StoppingCriteriaList = list
        tokenizer = Tokenizer()
        text = 'Latitude: 40.7128\nLongitude: -74.0060\n\nThe buildings suggest a location.'
        prompt = list(map(ord, 'Prompt includes 1.0000, 2.0000\nPlease answer.'))
        cases = [(ROOT / 'GeoToken_Weight/sources/v3/raw/hf_adapter.py', 'RawImage', 'hf'), (ROOT / 'GeoToken_Weight/sources/v3/raw/adapters.py', 'OneVisionImage', 'ov'), (ROOT / 'GeoRound/backbones.py', 'InternVLImage', 'hf')]
        for path, class_name, kind in cases:
            tree = ast.parse(path.read_text())
            cls = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name))
            method = next((n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'generate'))
            method.decorator_list = []
            observed = []

            def generate(*args, **kwargs):
                observed.append(kwargs)
                ids = [] if kind == 'ov' else list(prompt)
                for token in list(map(ord, text)) + [0]:
                    ids.append(token)
                    tensor = Tensor([ids])
                    if any((bool(c(tensor, None).tolist()[0]) for c in kwargs.get('stopping_criteria', []))):
                        break
                return Tensor([ids])
            native = SimpleNamespace(processor=SimpleNamespace(tokenizer=tokenizer), device='cpu', model=SimpleNamespace(generate=generate, generation_config=SimpleNamespace(eos_token_id=0)), prompt=Tensor([prompt]), prompt_length=len(prompt), eos_ids=[0], image_sizes=[(8, 8)], max_new_tokens=512, inputs_for=lambda image: dict(input_ids=Tensor([prompt])))
            image = SimpleNamespace(half=lambda: 'image')

            def decode(text, ids, eos_ids, terminal_marker=None):
                return parse_coordinate_answer(dict(text=text, token_ids=ids, finished=ids[-1] in eos_ids), terminal_marker)
            namespace = dict(torch=fake_torch, decode_answer=decode)
            module = ModuleType('geo_eval')
            module.decode_answer = decode
            with patch.dict(sys.modules, {'torch': fake_torch, 'transformers': fake_hf, 'geo_eval': module}):
                exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), 'exec'), namespace)
                full, _ = namespace['generate'](native, image)
                native.coordinate_early_stop = True
                short, _ = namespace['generate'](native, image)
            with self.subTest(kind=kind, path=str(path)):
                self.assertNotIn('stopping_criteria', observed[0])
                self.assertIn('stopping_criteria', observed[1])
                self.assertEqual(full['text'], text)
                self.assertEqual(short['text'], 'Latitude: 40.7128\nLongitude: -74.0060\n')
                self.assertEqual(full['coordinate'], short['coordinate'])
                self.assertTrue(short['valid'])
                self.assertFalse(short['finished'])
                self.assertTrue(full['finished'])
if __name__ == '__main__':
    unittest.main()
