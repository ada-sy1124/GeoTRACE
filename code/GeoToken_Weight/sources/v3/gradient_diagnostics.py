"""Optional control-space diagnostics. Never select or modify an optimizer update."""
from pathlib import Path

import numpy as np


def magnitude(value):
    value = np.asarray(value, dtype=np.float64)
    return dict(norm=float(np.linalg.norm(value.ravel())),
                rms=float(np.sqrt(np.mean(value**2))),
                mean_abs=float(np.mean(np.abs(value))),
                max_abs=float(np.max(np.abs(value))),
                positive_fraction=float(np.mean(value > 0)),
                negative_fraction=float(np.mean(value < 0)))


def cosine(left, right):
    left, right = (np.asarray(x, dtype=np.float64).ravel() for x in (left, right))
    denominator = np.linalg.norm(left) * np.linalg.norm(right)
    return float(left @ right / denominator) if denominator else None


def mask_statistics(value):
    return dict(mean=float(value.mean()), maximum=float(value.max()),
                fraction_gt_01=float((value > .1).mean()),
                fraction_gt_05=float((value > .5).mean()),
                zero_fraction=float((value == 0).mean()))


class GradientRecorder:
    def __init__(self, sample_directory):
        self.directory = Path(sample_directory) / 'optimization_steps'
        self.directory.mkdir(parents=True, exist_ok=True)

    def __call__(self, step, before, proposal, after, task, regularization, total, components,
                 *, update_gradient=None, region_areas=None):
        tensors = dict(retention_before=before, retention_proposal=proposal,
                       retention_after=after, gradient_task=task,
                       gradient_regularization=regularization, gradient_total=total,
                       **{f'gradient_{name}': value for name, value in components.items()})
        if update_gradient is not None:
            tensors.update(update_gradient=update_gradient, region_areas=region_areas)
        arrays = {name: value.detach().float().cpu().numpy().copy() for name, value in tensors.items()}
        arrays['importance_before'] = 1 - arrays['retention_before'][0]*arrays['retention_before'][1]
        arrays['importance_after'] = 1 - arrays['retention_after'][0]*arrays['retention_after'][1]
        filename = f'step_{step:03d}.npz'
        np.savez_compressed(self.directory / filename, **arrays)
        gradients = {name.removeprefix('gradient_'): value for name, value in arrays.items()
                     if name.startswith('gradient_')}
        row = dict(
            gradient_file=f'optimization_steps/{filename}',
            gradient_variable='retention; positive gradient decreases retention and increases importance in gradient descent',
            gradient_branch_order=['D', 'I'],
            importance_statistics_domain='control elements; pixel-area mean is the top-level mean_strength',
            gradient_statistics={name: magnitude(value) for name, value in gradients.items()},
            branch_gradient_statistics={branch: {name: magnitude(value[index]) for name, value in gradients.items()}
                                        for index, branch in enumerate(('D', 'I'))},
            task_cosine={name: cosine(gradients['task'], gradients[name])
                         for name in ('L1', 'L2', 'L3', 'regularization')},
            importance_before=mask_statistics(arrays['importance_before']),
            importance_after=mask_statistics(arrays['importance_after']),
            proposed_update=magnitude(arrays['retention_proposal']-arrays['retention_before']),
            applied_update=magnitude(arrays['retention_after']-arrays['retention_before']),
            clipping_correction=magnitude(arrays['retention_after']-arrays['retention_proposal']),
            clipping_fraction=float(np.mean((arrays['retention_proposal'] < 0) | (arrays['retention_proposal'] > 1))))
        if update_gradient is not None:
            row.update(
                gradient_preconditioning='gradient_* are raw; update_gradient=gradient_total/region_areas',
                update_gradient_statistics=magnitude(arrays['update_gradient']),
                branch_update_gradient_statistics={branch: magnitude(arrays['update_gradient'][index])
                                                   for index, branch in enumerate(('D', 'I'))})
        return row
