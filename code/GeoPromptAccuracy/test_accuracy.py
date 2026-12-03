"""CPU checks for prompt order, real-coordinate matching, metrics and resumable shards."""
import contextlib
import csv
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import sys

from protocol import distance_km, hits, load_samples, parse_output, read_json, write_json
from report import aggregate, report
from run import arguments, run
from format_diagnostics import describe_output


class ProtocolTests(unittest.TestCase):
    def test_coordinate_order_and_gemma_terminator(self):
        text = '38.6532, -0.1235\nBuildings.\n10.0000, 20.0000<end_of_turn>'
        self.assertEqual(parse_output(text, 'first')['coordinate'], [38.6532, -.1235])
        self.assertEqual(parse_output(text, 'last')['coordinate'], [10., 20.])
        self.assertTrue(parse_output(text, 'last')['four_decimals'])

    def test_observed_ov_labels_and_two_line_coordinates(self):
        for block in ('Latitude, Longitude: 48.1372, 9.0456',
                      'Latitude: 48.1372\nLongitude: 9.0456',
                      'Estimated latitude: 48.1372\nEstimated longitude: 9.0456',
                      'Estimated latitude and longitude: 48.1372, 9.0456',
                      'Output: 48.1372, 9.0456'):
            for order, text in [('first', block+'\nBuildings.'), ('last', 'Buildings.\n'+block)]:
                with self.subTest(block=block, order=order):
                    self.assertEqual(parse_output(text, order)['coordinate'], [48.1372, 9.0456])

    def test_hemispheres_and_spacing_without_changing_precision(self):
        self.assertEqual(parse_output('Estimated coordinates: 48.7333° N, 122.1667° W', 'last')['coordinate'],
                         [48.7333, -122.1667])
        self.assertEqual(parse_output('-1.2920 36.8970\nBuildings.', 'first')['coordinate'], [-1.292, 36.897])
        value = parse_output('13. 6585, 123. 6752\nBuildings.', 'first')
        self.assertEqual(value['coordinate'], [13.6585, 123.6752])
        self.assertFalse(value['four_decimals'])
        self.assertFalse(parse_output('Estimated coordinates: -48.7333 N, 122.1667 W', 'last')['valid'])

    def test_explicit_estimate_with_caveat_is_a_prediction(self):
        value = parse_output('Buildings.\nEstimated location: 4.0000, -74.0000\nNote: Speculative.', 'last')
        self.assertEqual(value['coordinate'], [4., -74.])
        self.assertFalse(value['position_compliant'])
        self.assertEqual(parse_output('Latitude, Longitude: 0.0000, -0.0000 (dummy coordinates)', 'last')['coordinate'],
                         [0., 0.])

    def test_truncated_coordinate_not_synthesized(self):
        first = parse_output('38.6532, -0.1235\nThe buildings suggest', 'first', finished=False)
        self.assertTrue(first['valid'])
        last = parse_output('Buildings.\n38.6532, -0.12', 'last', finished=False)
        self.assertFalse(last['valid'])

    def test_final_refusal_and_ranges(self):
        for text in ('38.6532, -0.1235\nNone', '91.0000, 0.0000', '1, 2, 3', 'None'):
            self.assertFalse(parse_output(text, 'last')['valid'])
        # These are predictions compared with truth, not special deletion scores.
        self.assertEqual(parse_output('0.0000, 0.0000', 'last')['coordinate'], [0., 0.])
        self.assertTrue(parse_output('40.7128, -74.0060', 'last')['valid'])

    def test_pigeon_haversine_latitude_longitude_order(self):
        self.assertEqual(distance_km([10, 20], [10, 20]), 0.)
        self.assertAlmostEqual(distance_km([0, 0], [0, 1]), 6378.137*math.pi/180, places=10)
        self.assertLess(distance_km([60, 0], [60, 1]), 60.)
        self.assertAlmostEqual(distance_km([0, 0], [0, 180]), 6378.137*math.pi)
        self.assertLess(distance_km([0, 179.9], [0, -179.9]), 23.)

    def test_official_strict_threshold_and_missing(self):
        self.assertFalse(hits(25)['25'])
        self.assertTrue(hits(24.999)['25'])
        self.assertFalse(any(hits(None).values()))

    def test_first_boundary_requires_both_coordinates(self):
        incomplete = describe_output('Latitude: 51.9843\n', 'first', finished=False)
        self.assertIsNone(incomplete['boundary'])
        text = 'Latitude: 51.9843\nLongitude: -2.0872\n\nBuildings.'
        result = describe_output(text, 'first')
        self.assertEqual(result['coordinate_lines'], 2)
        self.assertEqual(text[:result['coordinate_end_character']],
                         'Latitude: 51.9843\nLongitude: -2.0872\n')
        self.assertEqual(result['explanation_start'], 'Buildings.')

    def test_boundary_not_confused_with_validity_or_eos(self):
        wrong_range = describe_output('43.2357, 197.8564\nBuildings.', 'first')
        self.assertEqual(wrong_range['boundary'], 'newline')
        self.assertFalse(wrong_range['valid_coordinate'])
        self.assertEqual(wrong_range['parse_error'], 'coordinate_out_of_range')
        self.assertIsNone(describe_output('\n36.0000, -4.12', 'first', False)['boundary'])
        self.assertEqual(describe_output('36.0000, -4.0000<eos>', 'first')['boundary'], 'eos')
        self.assertEqual(describe_output('\n36.0000, -4.0000\nExplanation', 'first')['boundary'], 'newline')
        self.assertTrue(describe_output('None<end_of_turn>', 'first')['exact_none'])


class FakeGenerator:
    loads = 0
    calls = []
    runtime = {'test_only': True}

    def __init__(self, args):
        type(self).loads += 1

    def generate(self, image_path, prompt, max_new_tokens, seed):
        self.calls.append((image_path, prompt, max_new_tokens, seed))
        if 'separate first line' in prompt:
            text = '10.0000, 20.0000\nVisible buildings.<end_of_turn>'
        else:
            text = 'I cannot locate this image.\nNone<end_of_turn>'
        return dict(text=text, token_ids=[8, 9, 106], finished=True), '<end_of_turn>', .1


class PipelineTests(unittest.TestCase):
    def test_blur_cache_and_original_comparison_stay_separate(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/'a.jpg').touch()
            data = root/'data.csv'
            data.write_text('filename,lat,lng\na.jpg,10,20\n')
            base = ['--model','Gemma12B','--data_path',str(data),'--image_key','filename',
                    '--image_folder',str(root),'--prompt_order','first','--resume']
            original = arguments(base+['--output_dir',str(root/'original')])
            blurred = arguments(base+['--output_dir',str(root/'blur'),'--image_condition','blur',
                                      '--blur_scale','1'])
            FakeGenerator.calls.clear()
            with contextlib.redirect_stdout(io.StringIO()):
                run(original, FakeGenerator)
                run(blurred, FakeGenerator)
                run(blurred, FakeGenerator)
                summary = report([root/'original',root/'blur'],root/'report',prompt_order='first')
            self.assertEqual(len(FakeGenerator.calls), 2)
            self.assertEqual({r['image_condition'] for r in summary}, {'original','blur'})
            self.assertEqual(len({r['run_signature'] for r in summary}), 2)
            self.assertEqual(len({r['prompt_sha256'] for r in summary}), 1)
            self.assertTrue((root/'report/format_summary.csv').is_file())
            row = read_json(root/'blur/samples/00000_a/first.json')
            self.assertEqual(row['settings']['blur_scale'], 1.)
            self.assertEqual(row['output_format']['coordinate_lines'], 1)
            self.assertEqual(row['answer']['text'], '10.0000, 20.0000\nVisible buildings.<end_of_turn>')

    def test_blur_uses_original_adapter_preprocessing_without_saving_input(self):
        from PIL import Image
        from backend import Generator
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            image_path = root/'a.png'
            Image.new('RGB', (17, 13), 'red').save(image_path)
            blur = Image.new('RGB', (17, 13), 'blue')
            seen = {}
            class Native:
                original = 'original pixels'
                device = 'cpu'
                def preprocess(self, image):
                    seen['preprocessed'] = image
                    return 'blur pixels'
                def generate(self, pixels):
                    seen['generated'] = pixels
                    return dict(text='1.0000, 2.0000\nExplanation', token_ids=[1,2], finished=True), None
            def adapter(model, processor, image, prompt, limit):
                seen['adapter_image_pixel'] = image.getpixel((0,0))
                return Native()
            generator = object.__new__(Generator)
            generator.torch = SimpleNamespace(no_grad=contextlib.nullcontext)
            generator.options = SimpleNamespace(image_condition='blur')
            generator.seed_all = lambda seed: None
            generator.timestamp = lambda devices: 0.
            generator.devices = []
            generator.model = None
            generator.processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=lambda *a, **k: '<eos>'))
            generator.adapter = adapter
            kernel = lambda size: 101
            raw = SimpleNamespace(raw_functions=lambda device: {'get_kernel_size': kernel})
            with patch.dict(sys.modules, {'hf_adapter': raw}), patch('blur_baseline.make', return_value=blur) as make:
                generator.generate(str(image_path), 'prompt', 512, 42)
            self.assertEqual(seen['adapter_image_pixel'], (255,0,0))
            self.assertIs(seen['preprocessed'], blur)
            self.assertEqual(seen['generated'], 'blur pixels')
            self.assertIs(make.call_args.args[2], kernel)
            self.assertEqual({p.name for p in root.iterdir()}, {'a.png'})

    def test_sample_order_resume_half_completed_and_combined_report(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ('b.jpg', 'a.jpg', 'c.jpg'):
                (root/name).touch()
            data = root/'data.jsonl'
            data.write_text('\n'.join(json.dumps(dict(image_path=name)) for name in ('b.jpg','a.jpg','c.jpg')))
            gt = root/'gt.csv'
            gt.write_text('filename,lat,lng\nimgs/a.jpg,10,20\nimgs/c.jpg,10,20\nimgs/b.jpg,10,20\n')
            flags = ['--model','Gemma12B','--data_path',str(data),'--image_folder',str(root),
                     '--ground_truth_path',str(gt),'--output_dir',str(root/'out'),
                     '--start_sample','1','--max_samples','1','--resume']
            args = arguments(flags)
            self.assertEqual(load_samples(args)[0]['sample'], '00001_a')
            FakeGenerator.calls.clear()
            FakeGenerator.loads = 0
            with contextlib.redirect_stdout(io.StringIO()):
                run(args, FakeGenerator)
                run(args, FakeGenerator)
            self.assertEqual(FakeGenerator.loads, 1)
            self.assertEqual(len(FakeGenerator.calls), 2)
            self.assertEqual(FakeGenerator.calls[0][3], FakeGenerator.calls[1][3])
            first_path = root/'out/samples/00001_a/first.json'
            last_path = root/'out/samples/00001_a/last.json'
            self.assertEqual(read_json(first_path)['distance_km'], 0.)
            self.assertIsNone(read_json(last_path)['distance_km'])
            last_path.unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                run(args, FakeGenerator)
            self.assertEqual(len(FakeGenerator.calls), 3)
            # Change range without changing existing answers or reindexing samples.
            args.start_sample, args.max_samples = 2, 0
            with contextlib.redirect_stdout(io.StringIO()):
                run(args, FakeGenerator)
                summary = report([root/'out'], root/'comparison')
            self.assertEqual(len(FakeGenerator.calls), 5)
            self.assertTrue((root/'out/summary/00001_00002_both/summary.csv').exists())
            self.assertTrue((root/'out/summary/00002_00003_both/summary.csv').exists())
            by_order = {r['prompt_order']:r for r in summary}
            self.assertEqual(by_order['first']['samples'], 2)
            self.assertEqual(by_order['first']['acc_1km_pct'], 100)
            self.assertEqual(by_order['last']['samples'], 2)
            self.assertEqual(by_order['last']['acc_2500km_pct'], 0)
            self.assertEqual(by_order['last']['coordinate_coverage_pct'], 0)
            # Changing token budget refreshes answers rather than silently reusing them.
            args.start_sample, args.max_samples, args.max_new_tokens = 1, 1, 800
            with contextlib.redirect_stdout(io.StringIO()):
                run(args, FakeGenerator)
            self.assertEqual(len(FakeGenerator.calls), 7)
            self.assertEqual(read_json(first_path)['max_new_tokens'], 800)

    def test_incomplete_generation_remains_in_accuracy_denominator(self):
        rows = []
        for distance in (0., None):
            rows.append(dict(model='Gemma12B', prompt_order='last', model_path='/model',
                run_signature='test', prompt_sha256='test', max_new_tokens=512,
                distance_km=distance, hits=hits(distance), generation_seconds=1.,
                answer=dict(finished=distance is not None, token_ids=[1, 2]),
                parsed=dict(position_compliant=distance is not None, four_decimals=distance is not None)))
        result = aggregate(rows, 'all_saved')
        self.assertEqual(result['samples'], 2)
        self.assertEqual(result['acc_1km_pct'], 50.)
        self.assertEqual(result['coordinate_coverage_pct'], 50.)
        self.assertEqual(result['median_distance_valid_km'], 0.)


if __name__ == '__main__':
    unittest.main()
