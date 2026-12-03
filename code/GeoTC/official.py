"""Load pinned official numerical code without legacy model or PDF-renderer imports."""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent / 'upstream'


def functions(relative, names, namespace):
    path = ROOT / relative
    tree = ast.parse(path.read_text())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    if {n.name for n in nodes} != set(names):
        raise ValueError(f'Upstream functions changed: {path}')
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), namespace)
    return namespace


def tam_functions():
    import cv2
    import numpy as np
    import torch
    from scipy.optimize import minimize_scalar
    return functions('TAM/tam.py', ('rank_guassian_filter', 'least_squares', 'id2idx',
                     'multimodal_process', 'TAM'), dict(cv2=cv2, np=np, torch=torch, minimize_scalar=minimize_scalar))


def cam_functions():
    """EAGLE's CAM arithmetic and source-RGB noise, without model-specific imports."""
    import numpy as np
    import torch
    path = ROOT / 'EAGLE/llavacam.py'
    tree = ast.parse(path.read_text())
    classes = {n.name: n for n in tree.body if isinstance(n, ast.ClassDef)}
    method = next(n for n in classes['LLaVACAM'].body if isinstance(n, ast.FunctionDef) and n.name == 'generate_cam')
    start = next(i for i, n in enumerate(method.body) if isinstance(n, ast.Assign)
                 and ast.unparse(n.targets[0]) == 'self.image_gradients' and 'ReLU' in ast.unparse(n.value))
    stop = next(i for i, n in enumerate(method.body) if isinstance(n, ast.Assign)
                and ast.unparse(n.targets[0]) == 'heatmap' and 'np.maximum' in ast.unparse(n.value))
    fn = ast.parse('def numeric_cam(self):\n    pass\n').body[0]
    fn.body = method.body[start:stop+1] + [ast.Return(value=ast.Name(id='heatmap', ctx=ast.Load()))]
    noise_method = next(n for n in classes['LLaVACAM'].body if isinstance(n, ast.FunctionDef) and n.name == 'add_noise')
    noise_start = next(i for i, n in enumerate(noise_method.body) if isinstance(n, ast.Assign)
                       and ast.unparse(n.targets[0]) == 'img_arr')
    noise = ast.parse('def add_noise(pil_img, noise_std):\n    pass\n').body[0]
    # Use the official pixel arithmetic. Input dispatch is our PIL adapter;
    # this avoids EAGLE's image.clone() call on a PIL image.
    noise.body = noise_method.body[noise_start:]
    from PIL import Image
    scope = dict(np=np, torch=torch, nn=torch.nn, Image=Image)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn, noise], type_ignores=[])), str(path), 'exec'), scope)

    def cam(activations, gradients):
        # A 1 x S spatial layout preserves the official spatial channel average.
        obj = SimpleNamespace(image_feature_maps=activations.detach()[None, None, :, :],
                              image_gradients=gradients.detach()[None, None, :, :])
        values = np.asarray(scope['numeric_cam'](obj), dtype=np.float32).reshape(-1)
        peak = values.max()
        # An identically zero CAM has no importance; do not invent a ranking.
        return values / peak if peak > 0 else values

    return cam, scope['add_noise']
