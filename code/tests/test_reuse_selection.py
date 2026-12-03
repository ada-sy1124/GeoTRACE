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
        self.args.model_path = '/new/Qwen3-VL-8B-Instruct'
        self.args.probe_area = .25
        with self.assertRaisesRegex(ValueError, 'probe_area'):
            self.cache()
        self.args.probe_area = .2
        self.args.exclude_coordinate_tokens = 1
        with self.assertRaisesRegex(ValueError, 'exclude_coordinate_tokens'):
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

    def test_resume_cannot_mix_wn_coefficients_or_optimizer_settings(self):
        spec = importlib.util.spec_from_file_location('replay_resume', ROOT/'GeoToken_Weight/resume.py')
        resume = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(resume)
        self.args.resume = True
        self.args.reuse_selection_from = str(self.source)
        self.args.mode, self.args.probe_answer_mode = 'attribute', 'coordinate'
        self.args.probe_max_new_tokens = 64
        directory = self.base/'resume'
        write(directory/'config.json', vars(self.args))
        resume.check_probe_resume(directory, self.args)
        saved = dict(vars(self.args), normalize_token_loss=1, task_weight=68.)
        write(directory/'config.json', saved)
        with self.assertRaisesRegex(ValueError, 'Task objective changed'):
            resume.check_probe_resume(directory, self.args)
        saved.update(normalize_token_loss=0, task_weight=1., lr=.06)
        write(directory/'config.json', saved)
        self.args.lr = .03
        with self.assertRaisesRegex(ValueError, 'lr'):
            resume.check_probe_resume(directory, self.args)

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

    def test_actual_main_replay_skips_generation_and_probes(self):
        # Run the actual entry body with model/optimizer/rendering boundaries
        # mocked. Removing imports lets this CPU-only test supply those seams.
        from targets import Target
        spec = importlib.util.spec_from_file_location('reuse_runtime_config', SOURCE/'config.py')
        parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parser)
        data_path = self.base/'data.jsonl'
        data_path.write_text(json.dumps({'image_path': '423.jpg'})+'\n')
        args = parser.arguments(['--model_path', self.args.model_path, '--data_path', str(data_path),
                                 '--image_folder', '/new/images', '--output_dir', self.args.output_dir,
                                 '--reuse_selection_from', str(self.source), '--probe_area', '.2',
                                 '--size', '32', '--iterations', '5'])
        tree = ast.parse((SOURCE/'main.py').read_text())
        run = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        run.body = [n for n in run.body if not isinstance(n, (ast.Import, ast.ImportFrom))]
        script = ast.fix_missing_locations(ast.Module(body=[run], type_ignores=[]))
        no_call = Mock(side_effect=AssertionError('Replay must not generate or screen'))
        processor = SimpleNamespace(tokenizer=self.space.teacher.processor.tokenizer, image_processor=object())

        class Tensor:
            shape = (1, 3, 2, 2)
            def detach(self):
                return self

        space = SimpleNamespace(native=SimpleNamespace(generate=no_call), teacher=self.space.teacher,
                                x=Tensor(), b=Tensor(), regions=None, image=SimpleNamespace(size=(2, 2)),
                                raw={}, resolution=(2, 2), retention_pixels=lambda r: .25,
                                source_mask=lambda r: .75)
        seen = {}

        class Objective:
            def __init__(self, space, reference, record, positions, weights):
                seen['positions'], seen['weights'] = positions, weights
                self.target = Target.for_attribution(processor.tokenizer, reference, exclude_first_n_tokens=0)
                self.target.positions = positions
                self.reference_token_count = 3
                self.tf_forward_calls = 1

        def prepare(args, loaded, path, prompt=None):
            self.assertEqual(prompt, self.config['prompt'])
            return space

        def metadata(path, value, resume):
            write(path, value)

        from token_prefix import prefix_metadata
        from token_weighting import task_coefficient_total, token_loss_reduction
        from dual_optimizer import update_metadata
        namespace = dict(__file__=str(SOURCE/'main.py'), csv=csv, hashlib=hashlib, json=json,
                         Path=Path, sys=sys, time=time, shared=SimpleNamespace(ROOT=SOURCE, RAW_ROOT=SOURCE/'raw'),
                         reference_token_limit=lambda a: 512, geographic_early_stop=lambda: True,
                         samples=lambda data, args: enumerate(data), indices=lambda n,a: range(n),
                         torch=SimpleNamespace(__version__='test', version=SimpleNamespace(cuda=None),
                                               random=SimpleNamespace(fork_rng=lambda **kw: nullcontext())),
                         transformers=SimpleNamespace(__version__='test'), image_processor_config=lambda p: {},
                         load=lambda a: (object(), processor, None), model_devices=lambda m: [],
                         seed_all=lambda s: None, timestamp=lambda devices: time.perf_counter(),
                         Objective=Objective, optimize_dual=lambda *a,**kw: ([Tensor()], {}),
                         update_metadata=update_metadata,
                         save_dual=Mock(), save_results=Mock(), write_summary=Mock(), PROTOCOL='test',
                         SCALES_KM=[], mask_statistics=lambda m: dict(mean_strength=m), write_json=write,
                         GEO_PROMPT='different current-file prompt', probe_prompt=lambda a: 'different current probe',
                         probe_parser=lambda a:'current-parser', probe_token_limit=lambda a:512,
                         prepare=prepare, Target=Target, prefix_metadata=prefix_metadata,
                         select=no_call, run_probes=no_call, run_targets=no_call, CoordinateChannel=no_call,
                         FORMULAS={'distance':'test'}, task_coefficient_total=task_coefficient_total,
                         token_loss_reduction=token_loss_reduction, SelectionCache=SelectionCache,
                         restore_selection=restore_selection, check_probe_resume=lambda *a,**kw:None,
                         save_run_metadata=metadata, skip_sample=lambda *a,**kw:False)
        exec(compile(script, str(SOURCE/'main.py'), 'exec'), namespace)
        with redirect_stdout(io.StringIO()):
            namespace['run'](args)
        no_call.assert_not_called()
        namespace['save_results'].assert_called_once()
        output = Path(args.output_dir)/'00000_423'
        target = json.loads((output/'tf_target.json').read_text())
        metrics = json.loads((output/'metrics.json').read_text())
        self.assertEqual(seen, dict(positions=[0,2], weights=[.2,.8]))
        self.assertEqual(target['effective_coefficients'], [.4, 1.6])
        self.assertEqual(metrics['reference_generation_calls'], 0)
        self.assertEqual(metrics['calibration_generation_calls'], 0)
        self.assertEqual(metrics['calibration_tf_forward_calls'], 0)
        self.assertEqual(metrics['status'], 'attributed')
        self.assertEqual(json.loads((output/'reference.json').read_text())['token_ids'], self.reference['token_ids'])
        self.assertEqual(json.loads((output/'token_selection.json').read_text())['prompt'], self.config['prompt'])


class RouteTests(unittest.TestCase):
    def test_both_representations_and_both_cores_forward_reuse(self):
        sys.path.insert(0, str(ROOT / 'GeoScale'))
        from originals import runner, flags
        spec = importlib.util.spec_from_file_location('reuse_native_config', SOURCE/'config.py')
        parser = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(parser)
        for model in runner.MODELS:
            for representation in ('grid', 'sam'):
                for core in ('distance', 'tf'):
                    args = runner.arguments(['--model', model, '--core', core, '--output_dir', '/tmp/new',
                                             '--mask_type', representation, '--reuse_selection_from', '/tmp/old'])
                    native = parser.arguments(flags(runner.recipe(args)['parameters']))
                    self.assertEqual(native.reuse_selection_from, '/private/tmp/old' if Path('/tmp').resolve() == Path('/private/tmp') else '/tmp/old')
                    self.assertEqual(native.task_weight, 1.)
                    self.assertEqual(native.normalize_token_loss, 0)
                    self.assertEqual(native.mask_type, representation)
        for core in ('raw', 'tam', 'llavacam', 'attnlrp'):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                runner.arguments(['--model', 'Qwen8B', '--core', core, '--output_dir', '/tmp/new', '--reuse_selection_from', '/tmp/old'])


if __name__ == '__main__':
    unittest.main()
