"""Historical selection replay, loss scaling and CLI routing; no checkpoint needed."""
from copy import deepcopy
import ast
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import csv
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import time
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'GeoToken_Weight/sources/v3'
sys.path[:0] = [str(SOURCE), str(ROOT / 'GeoRound'), str(ROOT / 'GeoToken_Weight'), str(ROOT)]
from reuse_selection import SelectionCache, restore_selection


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Target construction uses no tensor operations. A lightweight import
        # stub permits these IO/target tests even on a CPU host without PyTorch.
        cls.torch_stub = None
        if importlib.util.find_spec('torch') is None:
            cls.torch_stub = patch.dict(sys.modules, {'torch': ModuleType('torch')})
            cls.torch_stub.start()

    @classmethod
    def tearDownClass(cls):
        if cls.torch_stub:
            cls.torch_stub.stop()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        self.source = self.base / 'old/attribution'
        self.directory = self.source / '00007_423'
        self.config = dict(core='geo', mode='attribute', model='qwen3',
                           model_path='/old/cache/Qwen--Qwen3-VL-8B-Instruct/snapshots/master',
                           probe_area=.2, prompt='saved reference prompt', probe_prompt='saved screening prompt',
                           probe_parser='historical-parser', enable_thinking=0)
        self.reference = dict(token_ids=[10, 11, 12, 99], text='saved answer', valid=True, finished=True,
                              prompt=self.config['prompt'], image_path='/old/images/423.jpg')
        self.selection = dict(core='geo', formula='G', token_ids=[10, 11, 12],
                              original_token_ids=[10, 11, 12, 99], eligible_positions=[0, 1, 2],
                              positions=[0, 2], geographic_positions=[0, 2], visual_positions=[],
                              weights=[.2, .8], normalized_weights=[.2, .8],
                              weight_mode='correlation', weight_source='saved correlations',
                              reference_text='saved answer', prompt=self.config['prompt'],
                              tokens=[], normalize_token_loss=0, task_weight=1., task_coefficient_sum=2.)
        write(self.source / 'config.json', self.config)
        self.save_sample()
        self.args = SimpleNamespace(core='geo', model='qwen3',
                                    model_path='/new/cache/Qwen3-VL-8B-Instruct', probe_area=.2,
                                    weight=1, normalize_token_loss=0, task_weight=1.,
                                    exclude_first_n_tokens=0, exclude_coordinate_tokens=0,
                                    enable_thinking=0, output_dir=str(self.base/'new/attribution'),
                                    image_folder='/new/images', image_key='image_path', resume=False)
        tokenizer = SimpleNamespace(all_special_ids=[99], decode=lambda ids, **kw: str(ids))
        self.space = SimpleNamespace(teacher=SimpleNamespace(processor=SimpleNamespace(tokenizer=tokenizer)))

    def save_sample(self):
        write(self.directory / 'reference.json', self.reference)
        write(self.directory / 'token_selection.json', self.selection)

    def cache(self):
        return SelectionCache(self.source, self.args)

    def test_run_root_and_renumbered_sample(self):
        cache = SelectionCache(self.source.parent, self.args)
        ref, sel, info = cache.get('/new/images/423.jpg', 0)
        self.assertEqual(ref, self.reference)
        self.assertEqual(sel, self.selection)
        self.assertEqual(info['source_sample_index'], '00007')
        self.assertEqual(info['current_sample_index'], 0)
        self.assertEqual(info['probe_generation_calls'], 0)
        self.assertEqual(cache.prompt, 'saved reference prompt')
        ref['token_ids'][0] = -1
        self.assertEqual(cache.get('/new/images/423.jpg', 0)[0], self.reference)

    def test_area_source_uses_requested_area_not_config_default(self):
        self.config.update(mode='area', probe_area=.25)
        write(self.source/'config.json', self.config)
        write(self.directory/'probes/area_0.2/attribution_selection.json', self.selection)
        self.assertEqual(self.cache().get('/new/images/423.jpg', 0)[1], self.selection)
        self.args.probe_area = .4
        with self.assertRaises(FileNotFoundError):
            self.cache().get('/new/images/423.jpg', 0)

    def test_missing_sample_never_screens(self):
        with self.assertRaisesRegex(FileNotFoundError, 'no new probes'):
            self.cache().preflight([(0, {'image_path': 'missing.jpg'})], self.args)

    def test_checkpoint_size_and_selection_settings(self):
        self.args.model_path = '/new/Qwen3-VL-32B-Instruct'
        with self.assertRaisesRegex(ValueError, 'checkpoint'):
            self.cache()
    def test_source_is_protected_and_resume_detects_changes(self):
        self.args.output_dir = str(self.source/'new')
        with self.assertRaisesRegex(ValueError, 'separate'):
            self.cache().preflight([], self.args)
        self.args.output_dir = str(self.base/'new/attribution')
        cache = self.cache()
        _, _, info = cache.get('/new/images/423.jpg', 0)
        write(Path(self.args.output_dir)/'00000_423/selection_reuse.json', info)
        self.args.resume = True
        self.selection['weights'] = [.3, .7]
        self.save_sample()
        with self.assertRaisesRegex(ValueError, 'changed'):
            self.cache().preflight([(0, {'image_path': '423.jpg'})], self.args)

    def test_ambiguous_numbering_requires_explicit_record(self):
        other = deepcopy(self.selection)
        other['weights'] = [.3, .7]
        write(self.source/'00008_423/reference.json', self.reference)
        write(self.source/'00008_423/token_selection.json', other)
        with self.assertRaisesRegex(ValueError, 'multiple different'):
            self.cache().get('/new/images/423.jpg', 0)
        self.assertEqual(self.cache().get('/new/images/423.jpg', 7)[1], self.selection)


    def test_corrupt_positions_ids_weights_fail_preflight(self):
        for field, value in [('positions', [0, 0]), ('positions', [5]),
                             ('token_ids', [1, 2, 3]), ('weights', [.2]), ('weights', [.2, -1.])]:
            old = self.selection[field]
            self.selection[field] = value
            self.save_sample()
            with self.assertRaises(ValueError, msg=field):
                self.cache().get('/new/images/423.jpg', 0)
            self.selection[field] = old
        self.save_sample()

    def test_w1_wn_w100_preserve_tokens_and_correlations(self):
        original = deepcopy(self.selection)
        for normalize, n in [(0, 1.), (1, 68.), (1, 66.5), (1, 100.)]:
            historical = dict(self.selection, normalize_token_loss=normalize, task_weight=n)
            result = restore_selection(self.args, self.space, self.reference, historical)
            self.assertEqual(result['positions'], [0, 2])
            self.assertEqual(result['token_ids'], [10, 11, 12])
            self.assertEqual(result['weights'], [.2, .8])
            self.assertEqual(result['task_coefficient_sum'], 2)
            self.assertEqual(result['task_weight'], 1.)
            self.assertEqual(result['normalize_token_loss'], 0)
            coefficients = [2*w/sum(result['weights']) for w in result['weights']]
            self.assertAlmostEqual(sum(coefficients), 2)
            self.assertEqual(historical['task_weight'], n)
        self.assertEqual(self.selection, original)

    def test_plain_tf_keeps_full_prefix_and_all_eligible_tokens(self):
        self.args.core = 'tf'
        self.args.weight = 0
        result = restore_selection(self.args, self.space, self.reference, self.selection)
        self.assertEqual(result['positions'], [0, 1, 2])
        self.assertEqual(result['token_ids'], [10, 11, 12])
        self.assertEqual(result['prompt'], self.config['prompt'])
        self.assertNotIn('weights', result)

    def test_tokenizer_exclusion_mismatch_and_empty_selection(self):
        self.space.teacher.processor.tokenizer.all_special_ids = [12, 99]
        with self.assertRaisesRegex(ValueError, 'tokenizer'):
            restore_selection(self.args, self.space, self.reference, self.selection)
        self.space.teacher.processor.tokenizer.all_special_ids = [99]
        self.selection.update(positions=[], geographic_positions=[], weights=[], normalized_weights=[])
        self.save_sample()
        saved = self.cache().get('/new/images/423.jpg', 0)[1]
        self.assertEqual(restore_selection(self.args, self.space, self.reference, saved)['positions'], [])
