"""Raw iGOS+ recurrence on SAM scalars; only the mask representation changes."""

from types import SimpleNamespace

import torch


def regularization(args, raw, regions, retention, image, resolution, step):
    importance = 1-retention.flatten()
    grid = regions.regularization_grid(retention, args.size)
    l1 = args.L1*(regions.areas*importance.abs()).sum()
    l2 = raw['exp_decay'](args.L2, step, args.gamma)*args.size**2*(regions.areas*importance.square()).sum()
    btv = args.L3*raw['bilateral_tv_norm'](image, grid, resolution, tv_beta=2, sigma=.01).sum()
    return l1, btv, l2


def optimize(args, native, regions, raw, image, baseline, label, positions, resolution, observer=None):
    retention = regions.initial().requires_grad_(True)
    previous_cita = torch.zeros(1, device=image.device)
    history = [[] for _ in range(5)]
    for step in range(args.iterations):
        up_retention = 1-regions.model_mask(retention, image, resolution)
        loss_d = native.integrated_gradient(args, native.model, args.model, image, baseline, label,
                                            up_retention, args.ig_iter, positions=positions)
        gradient = retention.grad.clone()
        retention.grad.zero_()
        loss_i = native.integrated_gradient(args, native.model, args.model, baseline, image, label,
                                            up_retention, args.ig_iter, positions=positions)
        gradient -= retention.grad
        retention.grad.zero_()
        l1, spatial, l2 = regularization(args, raw, regions, retention, image, resolution, step)
        (l1+spatial+l2).backward()
        gradient += retention.grad
        retention.grad.zero_()
        with torch.no_grad():
            before = retention.clone()
            cita = retention-args.lr*gradient
            proposal = cita + step/(step+args.momentum)*(cita-previous_cita)
            retention.copy_(proposal.clamp(0, 1))
            previous_cita = cita
            if observer is not None:
                observer(step+1, before, proposal, retention.clone(), gradient)
        values = (loss_d, loss_i, float(l1.detach()), float(spatial.detach()), float(l2.detach()))
        for series, value in zip(history, values):
            series.append(value)
        print(f'iteration: {step} lr: {args.lr:.4f} loss_del: {loss_d:.4f}, loss_ins: {loss_i:.4f}, '
              f'loss_l1: {values[2]:.4f}, loss_tv: {values[3]:.4f}, loss_l2: {values[4]:.4f}', flush=True)
    return retention.detach(), *history, None, None


def optimize_dual(args, native, regions, raw, image, baseline, label, positions, resolution, observers=None):
    """Reuse the existing raw-equivalent four-term solver on SAM parameters."""
    from code.GeoToken_Weight.sources.v3.dual_optimizer import optimize as dual_optimize, task_gradient

    settings = SimpleNamespace(**dict(vars(args), regularizer='raw'))
    space = SimpleNamespace(
        args=settings, x=image, b=baseline, initial=regions.initial,
        retention_pixels=lambda retention: 1-regions.model_mask(retention, image, resolution),
        source_mask=regions.source_mask,
        penalties=lambda retention, step: regularization(args, raw, regions, retention, image, resolution, step))
    objective = SimpleNamespace(
        args=settings, space=space, model=native.model,
        target=SimpleNamespace(tokens=label[0].tolist(), positions=positions),
        integrated_gradient=native.integrated_gradient, record=lambda *unused: None)
    objective.dual_gradient = lambda retention, step: task_gradient(objective, retention)
    return dual_optimize(settings, space, objective, observers)
