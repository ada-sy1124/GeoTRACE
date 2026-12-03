"""Real SAM scheduling/covariance/corr; deterministic synthetic model responses."""
from copy import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

# This worker supplies synthetic distances and never calls the geodesic solver.
# Fail if that assumption changes, while keeping the scheduling test CPU-only.
def unexpected_geodesic(*args, **kwargs):
    raise AssertionError('The synthetic area worker must not call WGS84')
geo = SimpleNamespace(Geodesic=SimpleNamespace(WGS84=SimpleNamespace(Inverse=unexpected_geodesic)))
sys.modules['geographiclib'] = SimpleNamespace(geodesic=geo)
sys.modules['geographiclib.geodesic'] = geo

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'GeoToken_Weight/sources/v3'), str(ROOT/'GeoRound'), str(ROOT)]
import shared
import GeoToken_Weight.sources.v3.calibration as calibration
from GeoToken_Weight.sources.v3.area_targets import run_targets, aggregate_targets
from sam_probes import mask_key
from targets import Target
from token_selection import select


class Tokenizer:
    all_special_ids = [0]

    def decode(self, ids, **kwargs):
        return ''.join(chr(i) for i in ids if i)


class Engine:
    def __init__(self, args, loaded, space, reference, directory, devices, with_tf=False):
        self.args = args
        self.target = Target.for_attribution(Tokenizer(), reference, exclude_first_n_tokens=0)
        self.probabilities, self.cache = {}, {}
        self.prompt, self.answer_mode = 'geographic', 'coordinate'
        self.geographic_reference = dict(coordinate=[0.,0.], valid=True)

    def query(self, mask, with_tf=False):
        key = mask_key(mask)
        area = float(mask.mean())
        # Content-specific response, plus area effect: the real residualizer
        # must remove the latter independently for each target.
        damage = float((mask*np.arange(1,65).reshape(8,8)).sum())/2080.
        q = 1.-damage
        self.cache[key] = dict(mask_key=key, actual_area=area, q=q, valid=True,
            distance_km=50*(1/q-1) if q else None,
            answer=dict(valid=True, coordinate=[damage,0.], coordinate_four_decimals=True))
        if with_tf:
            self.probabilities[key] = np.array([.1+.8*q, .9-.8*q, .5])
        return self.cache[key]

    def endpoints(self):
        return self.query(np.zeros((8,8),dtype=bool)), self.query(np.ones((8,8),dtype=bool))

    def counters(self):
        return dict(generation_calls=len(self.cache)-1, generated_tokens=len(self.cache)*10,
            generation_seconds=float(len(self.cache)), tf_forward_calls=len(self.probabilities),
            tf_seconds=float(len(self.probabilities)))


def read(path):
    return json.loads(path.read_text())


def main(root):
    masks = []
    for i in range(16):
        mask = np.zeros((8,8),dtype=bool)
        y,x = divmod(i,4)
        mask[2*y:2*y+2,2*x:2*x+2] = True
        masks.append(mask)
    sam = root/'sam'/'image'
    sam.mkdir(parents=True)
    np.savez(sam/'masks.npz', masks=masks)
    args = SimpleNamespace(mode='area', core='geo', probe_areas=[.1,.25,.45,.6],
        probe_count=32, area_paths=4, area_step=.01, sam_masks_dir=str(root/'sam'),
        seed=42, weight=1, weight_mode='correlation', token_threshold=0.,
        probe_area=.25, geo_length_km=50, normalize_token_loss=0, task_weight=1.,
        exclude_coordinate_tokens=0, exclude_first_n_tokens=0)
    reference = dict(text='ABC', token_ids=[65,66,67,0], finished=True)
    space = SimpleNamespace(image=SimpleNamespace(size=(8,8)),
                            teacher=SimpleNamespace(processor=SimpleNamespace(tokenizer=Tokenizer())))
    calibration.ProbeEngine = Engine
    sample = root/'run'/'00040_image'
    _,totals = run_targets(args, None, space, reference, Path('image.jpg'), sample/'probes', [], 40)
    assert totals['status']=='area_measured' and totals['probes_per_area']==32
    generation = tf = 0
    for area in args.probe_areas:
        directory = sample/'probes'/('area_'+str(area))
        summary = read(directory/'summary.json')
        assert summary['observations']==32 and summary['requested_area']==area
        assert summary['selected_tokens']>0
        rows = [json.loads(line) for line in (directory/'observations.jsonl').read_text().splitlines()]
        assert len(rows)==32 and all(row['requested_areas']==[area] for row in rows)
        assert read(directory/'area_metrics.json')['requested_probes']==32
        generation += summary['generation_calls']; tf += summary['tf_forward_calls']
        # A standalone attribution selector for the same target must match bit for bit.
        native = copy(args)
        native.mode, native.probe_area = 'attribute', area
        comparison = root/('standalone_'+str(area))
        geographic, native_summary = calibration.run_probes(native, None, space, reference,
            Path('image.jpg'), comparison, [], 40)
        target,_ = select(native, space, reference, geographic)
        assert target == read(directory/'attribution_selection.json')
        assert geographic == read(directory/'token_selection.json')
        assert summary == native_summary
        # Returned token covariances/corr and weights were compared above; no
        # diagnostic matrices are written by production selection.
        assert not (directory/'residuals.npz').exists()
        assert not (comparison/'residuals.npz').exists()
        assert np.isclose(sum(target['normalized_weights']),1.)
    assert totals['generation_calls']==generation and totals['tf_forward_calls']==tf
    (sample.parent/'samples.json').write_text(json.dumps([dict(status='area_measured')]))
    summaries = aggregate_targets(sample.parent,args.probe_areas,selected_indices={40})
    assert len(summaries)==4
    assert all(row['measured_images']==1 and row['observations_mean']==32 for row in summaries)
    assert read(sample.parent/'area_report/summary.json')['target_areas']==args.probe_areas
    excluded = aggregate_targets(sample.parent,args.probe_areas,selected_indices={0})
    assert all(row['measured_images']==0 for row in excluded)
    # Appending target areas must preserve the completed selections and logs.
    args.resume = True
    original = (sample/'probes/area_0.1/observations.jsonl').read_bytes()
    args.probe_areas = [.1,.2]
    run_targets(args, None, space, reference, Path('image.jpg'), sample/'probes', [], 40)
    assert (sample/'probes/area_0.1/observations.jsonl').read_bytes() == original
    assert len((sample/'probes/area_0.2/observations.jsonl').read_text().splitlines()) == 32
    # A failed partial target restarts, without appending duplicate observations.
    (sample/'probes/area_0.2/area_metrics.json').unlink()
    run_targets(args, None, space, reference, Path('image.jpg'), sample/'probes', [], 40)
    assert len((sample/'probes/area_0.2/observations.jsonl').read_text().splitlines()) == 32
    assert (sample/'probes/area_0.1/observations.jsonl').read_bytes() == original
    print('Target probes match standalone selection; resume only fills missing areas.')


if __name__=='__main__':
    main(Path(sys.argv[1]))
