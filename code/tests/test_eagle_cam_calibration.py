"""Compare adapter arithmetic with EAGLE source and exercise all calibration routes."""
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import cv2
import numpy as np
from PIL import Image
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoTC'), str(ROOT/'GeoRound'), str(ROOT/'GeoScale'), str(ROOT)]
from official import cam_functions


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_numeric_cam_matches_eagle_including_each_draw_normalization(dtype):
    tree = ast.parse((ROOT/'GeoTC/upstream/EAGLE/llavacam.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'generate_cam')
    begin = next(i for i,n in enumerate(method.body) if isinstance(n,ast.Assign)
                 and ast.unparse(n.targets[0]) == 'self.image_gradients' and 'ReLU' in ast.unparse(n.value))
    end = next(i for i,n in enumerate(method.body) if isinstance(n,ast.AugAssign)
               and ast.unparse(n.target) == 'heatmap')
    code = compile(ast.Module(body=method.body[begin:end+1], type_ignores=[]), 'eagle_exact_cam', 'exec')
    torch.manual_seed(7)
    features = torch.randn(12, 16).to(dtype)
    gradients = torch.randn_like(features)
    state = NS(image_feature_maps=features[None].reshape(1,3,4,16),
               image_gradients=gradients[None].reshape(1,3,4,16))
    scope = dict(self=state, torch=torch, nn=torch.nn, np=np)
    exec(code, scope)
    actual, _ = cam_functions()
    np.testing.assert_allclose(actual(features, gradients), scope['heatmap'].reshape(-1), rtol=1e-6, atol=1e-7)


def test_noise_matches_original_eagle_path_branch(tmp_path):
    image = Image.fromarray(np.arange(7*9*3, dtype=np.uint8).reshape(7,9,3))
    path = tmp_path/'rgb.png'; image.save(path)
    tree = ast.parse((ROOT/'GeoTC/upstream/EAGLE/llavacam.py').read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef))
    original = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == 'add_noise')
    scope = dict(np=np, Image=Image)
    exec(compile(ast.Module(body=[original], type_ignores=[]), 'eagle_noise', 'exec'), scope)
    _, noise = cam_functions()
    np.random.seed(42); expected = scope['add_noise'](None, str(path), .1)
    np.random.seed(42); actual = noise(image, .1)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_smoothing_uses_per_draw_normalization_and_final_source_max(tmp_path, monkeypatch):
    import llava_cam as cam
    layer = torch.nn.Identity()
    model = NS(model=NS(layers=[NS(post_attention_layernorm=layer)]))
    native = NS(model=model, preprocess=lambda image: torch.zeros(1,3,2,2))
    space = NS(args=NS(model='qwen3',cam_layer=0,cam_samples=3,cam_noise_std=.1),
               native=native, image=Image.new('RGB',(2,1)), x=torch.zeros(1,3,2,2))
    raw = iter([np.array([10.,0.]), np.array([0.,1.]), np.array([0.,1.])])
    def numeric(*unused):
        v=next(raw); return v/v.max()
    monkeypatch.setattr(cam,'cam_functions',lambda:(numeric,lambda image,std:image))
    monkeypatch.setattr(cam,'target_forward',lambda s,p,t:layer(torch.ones(1,2,2)).sum())
    monkeypatch.setattr(cam,'visual_layout',lambda *unused:([0,1],[(1,2)]))
    mask, info = cam.attribute(space,NS(tokens=[1],positions=[0]),tmp_path)
    np.testing.assert_allclose(mask.numpy().reshape(-1),[.5,1.])
    assert info['tf_forward_calls']==3 and info['implementation']=='eagle_llavacam_v1'


def test_no_extra_mask_normalization_flag_and_cam_route():
    run=load('cam_run_route',ROOT/'GeoRound/run.py')
    for core in ('distance','tf','raw','llavacam','attnlrp','tam'):
        args=['--model','Qwen8B','--core',core,'--output_dir','/tmp/cam-route']
        with pytest.raises(SystemExit):
            run.arguments(args+['--mask_minmax','1'])
        job=run.recipe(run.arguments(args))
        assert 'mask_minmax' not in job['parameters']
    job=run.recipe(run.arguments(['--model','Qwen8B','--core','llavacam',
        '--cam_layer','13','--cam_samples','150','--output_dir','/tmp/cam-route']))
    assert job['parameters']['cam_layer']==13 and job['parameters']['cam_samples']==150


def test_calibration_full_matrix_and_native_arguments(tmp_path):
    run=load('cam_calibration',ROOT/'BaselineCalibration/run.py')
    (tmp_path/'config.json').write_text(json.dumps({'text_config':{'num_hidden_layers':4}}))
    base=['--model','Qwen8B','--model_path',str(tmp_path),'--output_dir',str(tmp_path/'results'),
          '--layers','all','--max_samples','100','--dry_run']
    _,_,depth,pairs,commands=run.jobs(base)
    assert depth==4 and len(pairs)==4*(1+3*(len(run.DEFAULT_COUNTS)-1))
    assert len(commands)==len(pairs)
    for cmd in commands:
        extra,args=run.scale.arguments(cmd[3:])
        job=run.runner.recipe(args)
        native=load('cam_native_parser',ROOT/'GeoTC/config.py').arguments(run.flags(job['parameters']))
        assert native.cam_samples==args.cam_samples and native.cam_layer==args.cam_layer
        assert native.cam_noise_std==.1 and args.max_samples==100
    all_commands=[cmd[cmd.index('--output_dir')+1] for cmd in commands]
    assert len(all_commands)==len(set(all_commands))==124


def test_zero_gradient_does_not_invent_saliency():
    numeric,_=cam_functions()
    np.testing.assert_array_equal(numeric(torch.ones(4,8),torch.zeros(4,8)),np.zeros(4))


def test_noise_seed_isolated_and_nested_draws(tmp_path, monkeypatch):
    import llava_cam as cam
    layer=torch.nn.Identity()
    images=[]
    def preprocess(image):
        images.append(np.array(image))
        return torch.zeros(1,3,4,4)
    native=NS(model=NS(model=NS(layers=[NS(post_attention_layernorm=layer)])),preprocess=preprocess)
    space=NS(args=NS(model='qwen3',cam_layer=0,cam_samples=2,cam_noise_std=.1,cam_seed=42),
             native=native,image=Image.fromarray(np.full((4,4,3),128,dtype=np.uint8)),
             x=torch.zeros(1,3,4,4),sample_index=5)
    monkeypatch.setattr(cam,'target_forward',lambda s,p,t:layer(torch.ones(1,2,2)).sum())
    monkeypatch.setattr(cam,'visual_layout',lambda *unused:([0,1],[(1,2)]))
    target=NS(tokens=[1],positions=[0])
    np.random.seed(123)
    expected=np.random.random(10)
    np.random.seed(123)
    cam.attribute(space,target,tmp_path)
    np.testing.assert_array_equal(np.random.random(10),expected)
    first=images[:]; images.clear()
    space.args.cam_samples=3
    cam.attribute(space,target,tmp_path)
    for a,b in zip(first,images):
        np.testing.assert_array_equal(a,b)
    assert not np.array_equal(images[0],images[1])
    images.clear(); space.args.cam_seed=43
    cam.attribute(space,target,tmp_path)
    assert not np.array_equal(first[0],images[0])


def test_report_keeps_paired_coverage_and_seed_variation(tmp_path, monkeypatch):
    import csv
    report=load('cam_calibration_report_test',ROOT/'BaselineCalibration/report.py')
    source=tmp_path/'runs'; output=tmp_path/'comparison'
    for seed,values in ((42,[.2,.9]),(43,[.4,None])):
        run=source/f'L000_N050_S{seed}'
        run.mkdir(parents=True)
        (run/'experiment.json').write_text(json.dumps({'model':'Qwen8B'}))
        for index,value in enumerate(values):
            sid=f'{index:05d}_{index}'
            attr=run/'attribution'/sid; attr.mkdir(parents=True)
            (attr/'metrics.json').write_text(json.dumps({'status':'attributed'}))
            (attr/'attribution.json').write_text(json.dumps({'all_zero_cam':index==1}))
            ev=run/'evaluation'/sid; ev.mkdir(parents=True)
            (ev/'scores.json').write_text(json.dumps([dict(model='Qwen8B',mask_type='native',
                sample=sid,tau=50,p=2,Geo_I=value,Geo_D=value,Token_I=.5,Token_D=.2)]))
    monkeypatch.setattr(sys,'argv',['report.py','--input_dir',str(source),'--output_dir',str(output)])
    report.main()
    with (output/'across_noise_seeds.csv').open(encoding='utf-8-sig') as handle:
        rows={r['cohort']:r for r in csv.DictReader(handle)}
    assert float(rows['paired_common']['Geo_I'])==pytest.approx(.3)
    assert float(rows['paired_common']['Geo_I_seed_std'])==pytest.approx(2**.5*.1)
    assert rows['paired_common']['Geo_I_minimum_n']=='1'
    assert rows['paired_common']['noise_seed_count']=='2'
    assert float(rows['available']['Geo_I'])==pytest.approx(.475)
    with (output/'completion.csv').open(encoding='utf-8-sig') as handle:
        counts=list(csv.DictReader(handle))
    assert all(r['completed_masks']=='2' and r['zero_cams']=='1' for r in counts)
