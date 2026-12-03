"""Final masks remain lossless, usable for evaluation, and resume-complete."""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoRound'), str(ROOT/'GeoScale'), str(ROOT),
                str(ROOT/'GeoToken_Weight/sources/v3'), str(ROOT/'GeoToken_Weight/sources/v3/raw'), str(ROOT/'GeoToken_Weight')]
from result_storage import save_masks, load_model_masks, save_mask_view
from originals import runner


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value








def test_legacy_mask_read_and_exact_native_interventions(tmp_path):
    rng = np.random.default_rng(42)
    array = rng.random((5,20,20)).astype(np.float32)
    np.save(tmp_path/'model_masks.npy',array)
    np.testing.assert_array_equal(load_model_masks(tmp_path),array)
    masks=torch.from_numpy(array)[:,None]
    save_masks(tmp_path,masks,masks[:1])
    restored=torch.from_numpy(load_model_masks(tmp_path))[:,None]
    x=torch.randn(5,3,20,20); b=torch.randn_like(x)
    torch.testing.assert_close(x*masks+b*(1-masks), x*restored+b*(1-restored),rtol=0,atol=0)
    torch.testing.assert_close(x*(1-masks)+b*masks, x*(1-restored)+b*restored,rtol=0,atol=0)






def test_original_absolute_preview_does_not_mark_sample_complete(tmp_path):
    resume = load('production_resume_preview', ROOT/'GeoToken_Weight/resume.py')
    directory = tmp_path/'sample'
    directory.mkdir()
    image=Image.new('RGB',(2,2))
    mask=torch.full((1,1,2,2), .2)
    save_mask_view(directory,image,mask,prefix='absolute_',source='unnormalized')
    assert not resume.skip_sample(directory,True,[])
    directory.mkdir()
    save_mask_view(directory,image,mask)
    assert resume.skip_sample(directory,True,[])


@pytest.mark.parametrize('source', ['GeoToken_Weight/sources/v3/raw','GeoToken_Weight/sources/raw','GeoTC/raw'])
@pytest.mark.parametrize('constant',[False, True])
def test_saved_results_include_previews_and_resume_without_diagnostics(tmp_path,source,constant):
    records = load('production_records',ROOT/source/'records.py')
    hf = load('production_hf',ROOT/source/'hf_adapter.py')
    resume = load('production_resume',ROOT/'GeoToken_Weight/resume.py')
    x = torch.linspace(0,1,3*16*16).reshape(1,3,16,16)
    b = x*.1
    r = torch.full((1,1,4,4),.8) if constant else torch.linspace(.6,.9,16).reshape(1,1,4,4)
    m = F.interpolate(1-r,(16,16),mode='bilinear',align_corners=True)
    ip = NS(image_mean=[0,0,0],image_std=[1,1,1])
    image = Image.new('RGB',(16,16),(100,100,100))
    records.save_results(tmp_path,(r,[],[],[],[],[]),x,b,m,m,image,ip,hf.raw_functions('cpu'),None,4)
    files={p.name for p in tmp_path.iterdir()}
    assert {'source_mask.npy','model_masks.npz','control_grid.npy',
            'insertion.png','deletion.png','visualization.json'} <= files
    assert {'overlay.png','heatmap.png'} <= files
    assert not files & {'absolute_overlay.png','absolute_heatmap.png','0_0_overlay.jpg','0_0_heatmap.jpg'}
    assert not files & {'original.png','source.png','mask.png','blur.png',
                        'model_masks.npy','retention_grid.npy','mask.npy','trace.jsonl'}
    (tmp_path/'metrics.json').write_text(json.dumps({'status':'attributed'}))
    rows=[]
    assert resume.skip_sample(tmp_path,True,rows)
    assert rows[0]['status']=='attributed'
    # The saved native previews use the same float mask as the evaluator.
    restored = torch.from_numpy(load_model_masks(tmp_path))[:,None]
    expected=np.rint((x*restored+b*(1-restored))[0].permute(1,2,0).numpy()*255).astype(np.uint8)
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/'insertion.png')),expected)
    # Even a weak or constant mask must retain its true fixed-scale color.
    from matplotlib import colormaps
    color=colormaps['jet'](m[0,0].numpy())[...,:3]
    rgb=np.asarray(image,dtype=np.float32)/255
    np.testing.assert_array_equal(np.asarray(Image.open(tmp_path/'overlay.png')),
                                  np.rint(255*(.5*rgb+.5*color)).astype(np.uint8))
