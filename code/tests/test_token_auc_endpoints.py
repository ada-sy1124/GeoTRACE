"""Token-only scoring change: exact examples, missing bounds and report versions."""
import importlib.util
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoScale'), str(ROOT/'GeoRound'), str(ROOT)]
from GeoRound.io import read, write
from GeoToken_Weight.sources.v3.raw.evaluation import TokenSupport, auc, ranking
from scoring import TOKEN_AUC_SCORING, summarize_sample


@pytest.fixture
def geography(monkeypatch):
    geodesic = SimpleNamespace(Geodesic=SimpleNamespace(WGS84=SimpleNamespace(
        Inverse=lambda a,b,c,d: dict(s12=100000*abs(a-c)))))
    monkeypatch.setitem(sys.modules, 'geographiclib', SimpleNamespace(geodesic=geodesic))
    monkeypatch.setitem(sys.modules, 'geographiclib.geodesic', geodesic)


def point(probabilities, latitude=0):
    p = dict(distance=dict(answers=[dict(valid=True,coordinate=[latitude,0],text='coordinate',finished=True)]))
    if probabilities is not None:
        # Position zero is not selected and must not enter the mean.
        p.update(token_positions=[0,2,5],token_logp=[math.log(.999),*[math.log(x) for x in probabilities]])
    return p


def summarize(x,b,i,d,native=None):
    from GeoToken_Weight.sources.v3.raw.evaluation import auc
    curves=[dict(area=0.,I=b,D=x),dict(area=.5,I=i,D=d),dict(area=1.,I=x,D=b)]
    return summarize_sample(curves,native,[x,b,i,d],dict(valid=True,coordinate=[0,0]),
                            'qwen3',[25,50],2,[2,5],auc)


def test_geometric_endpoints_only_change_auc(geography):
    x,b = point([.81,.49]),point([.04,.09],1)
    i,d = point([.64,.36],.25),point([.09,.16],.75)
    rows = summarize(x,b,i,d,dict(I=point([.25,.36]),D=point([.09,.25])))
    for row in rows:
        # G(X)=.63, G(B)=.06; raw insertion/deletion integrals .4125/.2325.
        assert row['Token_I'] == pytest.approx(.3525/.57)
        assert row['Token_D'] == pytest.approx(.1725/.57)
        assert row['Token_I_lower'] == row['Token_I_upper'] == row['Token_I']
        assert row['Token_C_I'] == pytest.approx(.3)
        assert row['Token_C_D'] == pytest.approx(.15)
        assert row['token_original_support'] == pytest.approx(.63)
        assert row['token_blur_support'] == pytest.approx(.06)
        assert row['token_auc_scoring'] == TOKEN_AUC_SCORING
        tau = row['tau']
        assert row['Geo_I'] == pytest.approx((1/(1+(100/tau)**2)+2/(1+(25/tau)**2)+1)/4)
        assert row['Geo_D'] == pytest.approx((1+2/(1+(75/tau)**2)+1/(1+(100/tau)**2))/4)
    assert rows[0]['Token_I'] == rows[1]['Token_I']


@pytest.mark.parametrize('x,b,status', [
    ([.5,.5],[.5,.5],'nonpositive_endpoint_gap'),
    ([.4,.4],[.6,.6],'nonpositive_endpoint_gap'),
    (None,[.2,.2],'missing_endpoint_support'),
])
def test_unusable_endpoints_are_missing_without_affecting_native_or_geo(geography,x,b,status):
    middle=point([.7,.7]);rows=summarize(point(x),point(b),middle,middle,dict(I=middle,D=middle))
    for row in rows:
        assert row['Token_I'] is None and row['Token_D'] is None
        assert row['Token_I_lower'] is None and row['Token_I_upper'] is None
        assert row['Token_I_valid_points'] == 0
        assert row['token_endpoint_status'] == status
        assert row['Token_C_I'] == pytest.approx(.7)
        assert row['Geo_I'] == row['Geo_D'] == 1.


def test_missing_curve_point_bounds_are_transformed_from_probability_bounds(geography):
    rows=summarize(point([.8,.8]),point([.2,.2]),point(None),point([.5,.5]))
    for row in rows:
        assert row['Token_I'] is None
        assert row['Token_I_valid_points'] == 2
        assert row['Token_I_lower'] == pytest.approx((.25-.2)/.6)
        assert row['Token_I_upper'] == pytest.approx((.75-.2)/.6)
        assert row['Token_D'] == pytest.approx(.5)


def test_normalized_auc_is_not_clipped(geography):
    rows=summarize(point([.6,.6]),point([.4,.4]),point([.9,.9]),point([.1,.1]))
    for row in rows:
        assert row['Token_I'] == pytest.approx(1.5)
        assert row['Token_D'] == pytest.approx(-.5)


def test_report_cannot_mix_old_and_new_auc_under_one_label(tmp_path):
    spec=importlib.util.spec_from_file_location('token_endpoint_report',ROOT/'GeoScale/report.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    a,b=tmp_path/'a',tmp_path/'b'
    row=dict(sample='00000_image',model='Qwen8B',mask_type='grid',tau=50.,p=2.,Token_I=.7,Token_D=.3)
    for root in (a,b):
        write(root/'experiment.json',{})
        write(root/'evaluation/00000_image/scores.json',[row])
    write(b/'evaluation/00000_image/scores.json',[dict(row,token_auc_scoring=TOKEN_AUC_SCORING)])
    with pytest.raises(ValueError,match='Token AUC scoring differs'):
        module.report([a,b],tmp_path/'mixed')
    assert not (tmp_path/'mixed/comparison.csv').exists()
    write(a/'evaluation/00000_image/scores.json',[dict(row,token_auc_scoring=TOKEN_AUC_SCORING)])
    result=module.report([a,b],tmp_path/'matched')
    assert all(r['token_auc_scoring']==TOKEN_AUC_SCORING for r in result)
    assert read(a/'evaluation/00000_image/scores.json')[0]['Token_I']==.7
