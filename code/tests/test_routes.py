"""Check every final model/core route against its actual native argument parser."""
import ast
import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'GeoScale'),str(ROOT/'GeoRound'),str(ROOT)]

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_all_routes_and_matched_control():
    scale=load(ROOT/'GeoScale/run.py','scale_check')
    from originals import runner,flags
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','candidate_check')
    for model in runner.MODELS:
        for representation in ('grid','sam'):
            jobs=[]
            for core in ('distance','tf'):
                _,args=scale.arguments(['--model',model,'--core',core,'--output_dir','/tmp/final-route', '--mask_type',representation,
                    '--random_samples','11','--seed','73','--start_sample','55','--max_samples','2'])
                job=runner.recipe(args); native=parser.arguments(flags(job['parameters']))
                assert native.exclude_first_n_tokens==0 and native.exclude_coordinate_tokens==0
                assert native.normalize_token_loss==0 and native.task_weight==1
                assert native.weight == (core == 'distance')
                assert native.regularizer=='raw' and native.method=='iGOS++'
                assert native.random_samples==11 and native.seed==73
                jobs.append(job['parameters'])
            changed={k for k in jobs[0] if jobs[0][k]!=jobs[1][k]}
            assert changed=={'core'}
        for core in ('raw','llavacam','attnlrp','tam'):
            _,args=scale.arguments(['--model',model,'--core',core,'--output_dir','/tmp/final-route',
                '--random_samples','11','--seed','73'])
            job=runner.recipe(args)
            # Read only the native parser AST: no GPU/model imports at parse time.
            path=ROOT/job['entry'] if core=='raw' else ROOT/'GeoTC/config.py';tree=ast.parse(path.read_text())
            functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='arguments']
            namespace={'argparse':__import__('argparse'),'sys':sys,'Path':Path,'__file__':str(path),'__doc__':''}
            if core!='raw':
                from backbone_options import EXTENDED_MODELS,add_backbone_options
                from sample_range import add_start_option, add_random_option
                namespace.update(EXTENDED_MODELS=EXTENDED_MODELS,add_backbone_options=add_backbone_options,
                    add_start_option=add_start_option,add_random_option=add_random_option)
            exec(compile(ast.Module(body=functions,type_ignores=[]),str(path),'exec'),namespace)
            native=namespace['arguments'](flags(job['parameters']))
            assert native.exclude_first_n_tokens==(1 if core=='raw' else 0)
            assert native.random_samples==11 and native.seed==73
            assert not hasattr(native, 'baseline_target')


def test_shared_optimizer_defaults_and_overrides_reach_all_three_cores():
    scale=load(ROOT/'GeoScale/run.py','scale_sum_check')
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','candidate_sum_check')
    from originals import runner, flags
    from recipes import OPTIMIZER_KEYS
    raw_path=ROOT/'GeoToken_Weight/sources/raw/experiment.py'
    functions=[n for n in ast.parse(raw_path.read_text()).body
               if isinstance(n,ast.FunctionDef) and n.name=='arguments']
    scope=dict(argparse=__import__('argparse'),sys=sys,Path=Path,__file__=str(raw_path),__doc__='')
    exec(compile(ast.Module(body=functions,type_ignores=[]),str(raw_path),'exec'),scope)
    for model in runner.MODELS:
        for representation in ('grid','sam'):
            for overrides in ([], ['--lr','.055','--L1','20','--L2','.1','--L3','250',
                                  '--size','64','--iterations','10','--ig_iter','7',
                                  '--momentum','3','--gamma','.4']):
                values=[]
                for core in ('distance','tf','raw'):
                    _,args=scale.arguments(['--model',model,'--core',core,
                        '--output_dir','/tmp/final-sum-route','--mask_type',representation,*overrides])
                    parameters=runner.recipe(args)['parameters']
                    parse=scope['arguments'] if core=='raw' else parser.arguments
                    native=parse(flags(parameters))
                    assert native.normalize_token_loss==0 and native.task_weight==1
                    assert not {'weight','weight_mode','normalize_token_loss','task_weight',
                                'regularizer','regularization'} & parameters.keys()
                    actual={k:getattr(native,k) for k in OPTIMIZER_KEYS}
                    assert actual=={k:parameters[k] for k in OPTIMIZER_KEYS}
                    values.append(actual)
                    # A direct native launch must have exactly the same omitted defaults.
                    if not overrides:
                        stripped={k:v for k,v in parameters.items() if k not in OPTIMIZER_KEYS}
                        direct=parse(flags(stripped))
                        assert {k:getattr(direct,k) for k in OPTIMIZER_KEYS}==actual
                assert values[0]==values[1]==values[2]


def test_removed_objective_switches_are_rejected():
    import pytest
    from originals import runner, flags
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','fixed_objective_check')
    for core in ('distance','tf','raw','llavacam','attnlrp','tam'):
        base=['--model','Qwen8B','--core',core,'--output_dir','/tmp/fixed-objective']
        for option,value in (('--weight','0'),('--weight_mode','correlation'),
                             ('--task_weight','100'),('--normalize_token_loss','1'),
                             ('--regularizer','raw'),('--regularization','raw'),
                             ('--adaptive_regularization','0'),('--reg_ratio_L1','.1'),
                             ('--method','iGOS+')):
            with pytest.raises(SystemExit):
                runner.arguments(base+[option,value])
            if core in ('distance','tf'):
                native=flags(runner.recipe(runner.arguments(base))['parameters'])
                with pytest.raises(SystemExit):
                    parser.arguments(native+[option,value])


def test_area_route_has_no_mask_optimization():
    area=load(ROOT/'GeoScale/area.py','area_check')
    args,command=area.command(['--model','InternVL35_8B','--output_dir','/tmp/area-check','--dry_run',
        '--random_samples','17','--seed','73','--probe_areas','.1','.2'])
    assert command[command.index('--mode')+1]=='area'
    assert '--probe_areas' in command and '--area_step' not in command
    assert command[command.index('--random_samples')+1]=='17'
    assert command[command.index('--seed')+1]=='73'


def test_evaluation_accepts_fixed_blur_for_every_model_and_core():
    scale=load(ROOT/'GeoScale/run.py','blur_scale_check')
    evaluator=load(ROOT/'GeoRound/evaluate_run.py','blur_eval_check')
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','blur_candidate_check')
    from originals import runner, flags
    from blur_baseline import settings
    for model in runner.MODELS:
        for core in ('distance','tf','raw','llavacam','attnlrp','tam'):
            _,args=scale.arguments(['--model',model,'--core',core,'--output_dir','/tmp/blur-eval'])
            saved=runner.recipe(args)['parameters']
            # Exercise both old configs without blur keys and explicit metadata.
            for config in (saved, dict(saved, **settings(saved))):
                values=evaluator.standalone_values(config,'/tmp/blur-eval/evaluation',10,1,512)
                values.update(settings(config))
                native=parser.arguments(flags(values))
                assert native.model==saved['model']
                assert native.blur_mode=='gaussian' and native.blur_scale==1.0
                assert native.probe_max_new_tokens==512


def test_gemma_pan_scan_routes_and_evaluation_keep_crop_options():
    scale=load(ROOT/'GeoScale/run.py','pan_scan_scale_check')
    area=load(ROOT/'GeoScale/area.py','pan_scan_area_check')
    evaluator=load(ROOT/'GeoRound/evaluate_run.py','pan_scan_eval_check')
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','pan_scan_candidate_check')
    from originals import runner, flags
    keys=('gemma_pan_and_scan','pan_and_scan_min_crop_size',
          'pan_and_scan_max_num_crops','pan_and_scan_min_ratio_to_activate')
    for model in ('Gemma12B','Gemma27B'):
        for enabled in (0,1):
            options=['--gemma_pan_and_scan',str(enabled),'--pan_and_scan_min_crop_size','256',
                     '--pan_and_scan_max_num_crops','4','--pan_and_scan_min_ratio_to_activate','1.0']
            for core in ('distance','tf','raw','llavacam','attnlrp','tam'):
                _,args=scale.arguments(['--model',model,'--core',core,'--output_dir','/tmp/pas',*options])
                parameters=runner.recipe(args)['parameters']
                assert [parameters[k] for k in keys]==[enabled,256,4,1.0]
                values=evaluator.standalone_values(parameters,'/tmp/pas/evaluation',10,1)
                native=parser.arguments(flags(values))
                assert [getattr(native,k) for k in keys]==[enabled,256,4,1.0]
            _,command=area.command(['--model',model,'--output_dir','/tmp/pas-area',*options,
                                   '--probe_areas','.15','.2','--dry_run'])
            native=parser.arguments(command[3:])
            assert [getattr(native,k) for k in keys]==[enabled,256,4,1.0]
        _,args=scale.arguments(['--model',model,'--core','distance','--output_dir','/tmp/no-pas'])
        assert not any(k in runner.recipe(args)['parameters'] for k in keys)


def test_explicit_area_targets_reach_native_parser_for_every_model():
    area=load(ROOT/'GeoScale/area.py','target_area_check')
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','target_area_native')
    from originals import runner
    for model in runner.MODELS:
        _,command=area.command(['--model',model,'--output_dir','/tmp/target-area-check',
            '--random_samples','50','--seed','42','--probe_areas','.1','.25','.45','.6',
            '--probe_count','32','--geo_length_km','50','--resume','--dry_run'])
        native=parser.arguments(command[3:])
        assert native.mode=='area' and native.probe_areas==[.1,.25,.45,.6]
        assert native.probe_count==32 and native.random_samples==50
        assert native.weight==1 and native.weight_mode=='correlation' and native.resume


def test_prompt_and_ranges():
    import runpy
    p=runpy.run_path(str(ROOT/'GeoScale/prompt.py'))
    assert p['GEO_PROMPT']==p['COORDINATE_PROMPT']==p['GEO_EVAL_PROMPT']
    assert p['COORDINATE_EARLY_STOP'] is True
    from sample_range import includes
    assert includes(10,10,3) and includes(12,10,3) and not includes(13,10,3)
    assert includes(10000,10,0)


def test_removed_baseline_target_is_not_accepted():
    import pytest
    from originals import runner
    for core in ('raw','llavacam','attnlrp','tam'):
        with pytest.raises(SystemExit):
            runner.arguments(['--model','Qwen8B','--core',core,'--output_dir','/tmp/no-A',
                              '--baseline_target','geo'])
    assert not (ROOT/'GeoRound/baseline_selection.py').exists()


def test_coordinate_exclusion_reaches_selection_and_matched_tf():
    scale=load(ROOT/'GeoScale/run.py','coordinate_scale_check')
    area=load(ROOT/'GeoScale/area.py','coordinate_area_check')
    parser=load(ROOT/'GeoToken_Weight/sources/v3/config.py','coordinate_candidate_check')
    from originals import runner, flags
    for model in runner.MODELS:
        for representation in ('grid','sam'):
            jobs=[]
            for core in ('distance','tf'):
                _,args=scale.arguments(['--model',model,'--core',core,'--output_dir','/tmp/coordinate-route',
                    '--mask_type',representation,'--exclude_coordinate_tokens','1'])
                job=runner.recipe(args)
                native=parser.arguments(flags(job['parameters']))
                assert native.exclude_coordinate_tokens==1 and native.exclude_first_n_tokens==0
                jobs.append(job['parameters'])
            assert {k for k in jobs[0] if jobs[0][k]!=jobs[1][k]}=={'core'}
        _,command=area.command(['--model',model,'--output_dir','/tmp/coordinate-area',
            '--probe_areas','.15','.2','--exclude_coordinate_tokens','1','--dry_run'])
        assert parser.arguments(command[3:]).exclude_coordinate_tokens==1
        for core in ('raw','llavacam','attnlrp','tam'):
            base=['--model',model,'--core',core,'--output_dir','/tmp/coordinate-baseline']
            native=runner.recipe(runner.arguments(base))
            # Coordinate exclusion is a candidate option, not a baseline selector.
            ignored=runner.recipe(runner.arguments(base+['--exclude_coordinate_tokens','1']))
            assert native==ignored
