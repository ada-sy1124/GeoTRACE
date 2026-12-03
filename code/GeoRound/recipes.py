"""Native argument presets for independent experiments; no experiment plans."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
MODELS = {'Qwen8B': dict(model='qwen3', dtype='bfloat16', lr=0.06, L1=80, L3=4000, probe_area=0.25, checkpoint='modelscope/models/Qwen--Qwen3-VL-8B-Instruct/snapshots/master'), 'Gemma12B': dict(model='gemma3', dtype='bfloat16', lr=0.025, L1=200, L3=12000, probe_area=0.25, checkpoint='gemma-3-12b-it'), 'OV7B': dict(model='llava_next', dtype='float16', lr=0.3, L1=10, L3=1000, probe_area=0.45, checkpoint='llava-onevision-qwen2-7b-ov'), 'Mistral32_24B': dict(model='mistral3', dtype='bfloat16', lr=0.06, L1=80, L3=4000, probe_area=0.25, checkpoint='Mistral-Small-3.2-24B-Instruct-2506'), 'InternVL35_8B': dict(model='internvl35', dtype='bfloat16', lr=0.06, L1=80, L3=4000, probe_area=0.25, checkpoint='InternVL3_5-8B-Instruct')}
# Same-family optimization parameters are intentional; area calibration is per backbone.
MODELS["Qwen32B"] = dict(MODELS["Qwen8B"],
    checkpoint="modelscope/models/Qwen--Qwen3-VL-32B-Instruct/snapshots/master")
MODELS["Gemma27B"] = dict(MODELS["Gemma12B"], checkpoint="gemma-3-27b-it")
PROJECTS = {"distance": "GeoToken_Weight"}
PROTOCOL = "geotoken_final_distance_v1"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix+".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def constant(path, name):
    if Path(path).name == "prompt.py" and Path(path).parent.name == "GeoScale":
        import runpy
        return runpy.run_path(str(path))[name]
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(f"{path}: {name}")


def flags(values):
    result = []
    for key, value in values.items():
        if value is True:
            result.append("--"+key)
        elif value is not False and value is not None:
            result.append("--"+key)
            result.extend(str(v) for v in (value if isinstance(value, list) else [value]))
    return result


def candidate_recipe(options, common):
    m = MODELS[options.model]
    values = dict(common, model=m["model"], dtype=m["dtype"],
        model_path=str(Path(options.model_cache)/m["checkpoint"]), max_samples=options.max_samples,
        core="tf" if options.core == "tf" else "geo", mode="attribute", mask_type=options.mask_type,
        probe_signal="distance" if options.core == "tf" else options.core, probe_answer_mode="coordinate",
        probe_mask_type="sam", probe_count=32, probe_area=m["probe_area"], geo_length_km=50., token_threshold=0.,
        weight=options.weight, weight_mode="correlation",
        exclude_coordinate_tokens=getattr(options, 'exclude_coordinate_tokens', 0),
        method=options.method, regularizer=options.regularizer,
        size=64, iterations=10, ig_iter=10, task_weight=100, normalize_token_loss=1, lr=m["lr"], momentum=5,
        L1=m["L1"], L2=.01, L3=m["L3"], gamma=.2, record_updates=False,
        attribution_only=True)
    project = PROJECTS.get(options.core, "GeoToken_Weight")
    return dict(entry=f"{project}/sources/v3/main.py", parameters=values)


def baseline_recipe(options, common, prompt_file):
    m = MODELS[options.model]
    values = dict(common, model=m["model"], dtype=m["dtype"],
        model_path=str(Path(options.model_cache)/m["checkpoint"]), attribution_only=True,
        prompt_file=str(prompt_file))
    if options.core == "raw":
        # Published repository README defaults; explicit flags override them.
        values.update(core="raw", method=options.method, token_selection="source", mask_type=options.mask_type,
            size=32, iterations=5, ig_iter=10, lr=10., momentum=5., L1=1., L2=.1, L3=10., gamma=1., record_updates=False)
        entry = "GeoToken_Weight/sources/raw/experiment.py"
    else:
        values.update(method=options.core, mask_type="native", size=64)
        entry = "GeoTC/main.py"
    return dict(entry=entry, parameters=values)
