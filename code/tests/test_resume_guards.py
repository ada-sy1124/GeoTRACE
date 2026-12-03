import json
from GeoToken_Weight import resume


def test_area_resume_checks_each_requested_target(tmp_path):
    directory = tmp_path/'00000_image'
    target = directory/'probes/area_0.1'
    target.mkdir(parents=True)
    (directory/'metrics.json').write_text(json.dumps(dict(mode='area', status='area_measured')))
    for name, content in [('area_metrics.json', {'requested_probes': 32}),
                          ('attribution_selection.json', {}), ('summary.json', {})]:
        (target/name).write_text(json.dumps(content))
    assert resume.skip_sample(directory, True, [], mode='area', probe_areas=[.1])
    assert not resume.skip_sample(directory, True, [], mode='area', probe_areas=[.1,.2])
    assert not resume.skip_sample(directory, True, [], mode='area', probe_areas=[.1], probe_count=16)
    assert (target/'area_metrics.json').exists()


def test_legacy_blur_metadata_is_checked():
    from blur_baseline import cache_matches_baseline
    assert cache_matches_baseline({})
    assert cache_matches_baseline({'perturbation_baseline': {'blur_scale': 1.}})
    assert not cache_matches_baseline({'perturbation_baseline': {'blur_scale': 4.}})
    assert not cache_matches_baseline({'blur_mode': 'mean'})
    assert not cache_matches_baseline({'blur_scale': 0.})
    assert not cache_matches_baseline({}, {'blur_scale': 4.})
    assert cache_matches_baseline({'perturbation_baseline': {'blur_scale': 1.}}, {'blur_scale': 4.})
