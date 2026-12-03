"""Backbone checkpoints and shared optimizer defaults."""
MODELS = {
    'Qwen8B': dict(
        model='qwen3', dtype='bfloat16', lr=.06, L1=80, L2=.01, L3=4000, probe_area=.25,
        checkpoint='modelscope/models/Qwen--Qwen3-VL-8B-Instruct/snapshots/master'),
    'Gemma12B': dict(
        model='gemma3', dtype='bfloat16', lr=.025, L1=200, L2=.01, L3=12000, probe_area=.25,
        checkpoint='gemma-3-12b-it'),
    'OV7B': dict(
        model='llava_next', dtype='float16', lr=.3, L1=10, L2=.01, L3=1000, probe_area=.45,
        checkpoint='llava-onevision-qwen2-7b-ov'),
    'Mistral32_24B': dict(
        model='mistral3', dtype='bfloat16', lr=.06, L1=80, L2=.01, L3=4000, probe_area=.25,
        checkpoint='Mistral-Small-3.2-24B-Instruct-2506'),
    'InternVL35_8B': dict(
        model='internvl35', dtype='bfloat16', lr=.06, L1=80, L2=.01, L3=4000, probe_area=.25,
        checkpoint='InternVL3_5-8B-Instruct'),
}
# Same-family optimization parameters are intentional; area calibration is per backbone.
MODELS["Qwen32B"] = dict(MODELS["Qwen8B"],
    checkpoint="modelscope/models/Qwen--Qwen3-VL-32B-Instruct/snapshots/master")
MODELS["Gemma27B"] = dict(MODELS["Gemma12B"], checkpoint="gemma-3-27b-it")

OPTIMIZER_DEFAULTS = dict(size=32, iterations=5, ig_iter=10, momentum=5., gamma=.2)
OPTIMIZER_KEYS = (*OPTIMIZER_DEFAULTS, 'lr', 'L1', 'L2', 'L3')


def checkpoint_name(path):
    """Checkpoint identity independent of cache root; retain family and size."""
    parts = str(path).replace('\\', '/').rstrip('/').split('/')
    if 'snapshots' in parts:
        parts = parts[:parts.index('snapshots')]
    return parts[-1].removeprefix('models--').split('--')[-1].lower()


