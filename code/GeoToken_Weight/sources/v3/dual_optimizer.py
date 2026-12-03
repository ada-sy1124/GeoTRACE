"""iGOS++ with RAW penalties; SAM uses pixel-area-preconditioned NAG."""
import torch
import math


def update_metadata(mask_type):
    sam = mask_type == 'sam'
    return dict(
        mask_update_metric='region_pixel_fraction' if sam else 'euclidean',
        mask_update_formula='(task_gradient + regularizer_gradient) / region_pixel_fraction'
                            if sam else 'task_gradient + regularizer_gradient',
        mask_update_area_definition='disjoint residual region pixels / original image pixels'
                                    if sam else None,
        mask_update_rule='existing NAG recurrence and [0,1] projection',
    )


def region_update_areas(space, retention):
    """One positive pixel fraction per SAM control, broadcast over both branches.

    Grid retains its historical Euclidean update, including its learning-rate
    scale. SAM divides the entire objective gradient, not only the task term.
    """
    regions = getattr(space, 'regions', None)
    if regions is None:
        return None
    areas = regions.areas.detach().to(device=retention.device, dtype=retention.dtype)
    if (areas.numel() != retention[0].numel()
            or not bool(torch.isfinite(areas).all()) or not bool((areas > 0).all())
            or not bool((areas <= 1).all())):
        raise ValueError('SAM update requires one finite pixel fraction in (0,1] per region')
    return areas.reshape_as(retention[0]).unsqueeze(0)


def adaptive_penalties(args, space, retention, step, task):
    """Balance current unweighted penalty gradients; never rescale task gradients.

    Coefficients are detached constants for this step. L2's target retains RAW's
    exp(-gamma*step) schedule. Norms include both retention branches together.
    """
    terms = space.penalties(retention[0] * retention[1], step, unit=True)
    task_norm = task.detach().float().norm()
    components, coefficients, targets, norms, ratios = {}, {}, {}, {}, {}
    values = []
    for index, (name, term) in enumerate(zip(('L1', 'L3', 'L2'), terms)):
        unit_gradient, = torch.autograd.grad(term, retention, retain_graph=index < 2)
        unit_gradient = unit_gradient.detach()
        unit_norm = unit_gradient.float().norm()
        target = getattr(args, 'reg_ratio_'+name)
        if name == 'L2':
            target *= math.exp(-args.gamma * step)
        coefficient = torch.where(unit_norm > 0, target * task_norm / (unit_norm + 1e-12),
                                  torch.zeros_like(unit_norm)).detach()
        component = unit_gradient * coefficient
        components[name] = component
        values.append(term.detach() * coefficient)
        coefficients[name] = float(coefficient)
        targets[name] = target
        norms[name] = float(unit_norm)
        ratios[name] = float(component.float().norm() / task_norm) if task_norm > 0 else None
    info = dict(adaptive_regularization=True, regularizer_coefficients=coefficients,
                regularizer_ratio_targets=targets, regularizer_gradient_ratios=ratios,
                regularizer_unit_gradient_norms=norms)
    return values, sum(components.values()), components, info

def task_gradient(objective, retention):
    """Raw iGOS++: product D/I followed by separate D/I, averaged by two."""
    s, a = (objective.space, objective.args)
    r = retention.detach().requires_grad_(True)
    up_d, up_i = (s.retention_pixels(r[0]), s.retention_pixels(r[1]))
    combined = up_d * up_i
    label = torch.tensor([objective.target.tokens], device=s.x.device)
    losses = []
    gradient = torch.zeros_like(r)
    for image, baseline, up, sign in ((s.x, s.b, combined, 1), (s.b, s.x, combined, -1), (s.x, s.b, up_d, 1), (s.b, s.x, up_i, -1)):
        loss = objective.integrated_gradient(a, objective.model, a.model, image, baseline, label, up, a.ig_iter, positions=objective.target.positions)
        gradient.add_(r.grad, alpha=sign)
        r.grad.zero_()
        losses.append(loss)
    cd, ci, d, i = losses
    return (gradient.div_(2).detach(), dict(loss_D=d, loss_I=i, combined_loss_D=cd, combined_loss_I=ci, task_loss=(cd - ci + d - i) / 2, tf_forward_calls=4 * a.ig_iter))

def optimize(args, space, objective, observers=None, diagnostics=None):
    retention = torch.stack((space.initial(), space.initial())).requires_grad_(True)
    update_areas = region_update_areas(space, retention)
    metadata = update_metadata('sam' if update_areas is not None else 'grid')
    if update_areas is not None:
        print('SAM update: divide task + L1/L2/L3 gradients by each region pixel fraction; '
              'lr is in the pixel-area metric', flush=True)
    previous_cita = torch.zeros(1, device=retention.device)
    history = [[] for _ in range(7)]
    for step in range(args.iterations):
        gradient, info = objective.dual_gradient(retention, step)
        adaptive_info = {}
        if getattr(args, 'adaptive_regularization', 0):
            (area, spatial, strength), penalty_gradient, components, adaptive_info = adaptive_penalties(
                args, space, retention, step, gradient)
        else:
            area, spatial, strength = space.penalties(retention[0] * retention[1], step)
            penalty_gradient, = torch.autograd.grad(area + spatial + strength, retention,
                                                   retain_graph=diagnostics is not None)
            # Preserve the fixed-coefficient summed backward exactly. Diagnostics
            # add mask-only backwards, without model calls or random draws.
            components = {}
            if diagnostics is not None:
                for index, (name, term) in enumerate((('L1', area), ('L3', spatial), ('L2', strength))):
                    component, = torch.autograd.grad(term, retention, retain_graph=index < 2)
                    components[name] = component.detach()
        total = gradient + penalty_gradient
        # Keep the raw derivatives for diagnostics. Apply the same positive
        # preconditioner to task and every regularizer exactly once, before NAG.
        update_gradient = total if update_areas is None else total / update_areas
        with torch.no_grad():
            before = retention.clone()
            cita = retention - args.lr * update_gradient
            proposal = cita + step / (step + args.momentum) * (cita - previous_cita)
            retention.copy_(proposal.clamp(0, 1))
            previous_cita = cita
            if observers is not None:
                for branch, name in enumerate(('D', 'I')):
                    observers[name](step + 1, before[branch], proposal[branch], retention[branch].clone(), update_gradient[branch])
        values = (info['loss_D'], info['loss_I'], float(area.detach()), float(spatial.detach()), float(strength.detach()), info['combined_loss_D'], info['combined_loss_I'])
        for series, value in zip(history, values):
            series.append(value)
        mean_strength = float(space.source_mask(retention[0].detach() * retention[1].detach()).mean())
        extra_diagnostics = {} if update_areas is None else dict(
            update_gradient=update_gradient, region_areas=update_areas.flatten())
        diagnostic_values = {} if diagnostics is None else diagnostics(
            step + 1, before, proposal, retention, gradient, penalty_gradient, total, components,
            **extra_diagnostics)
        objective.record('optimization.jsonl', dict(step=step + 1, method='iGOS++', task_loss=info['task_loss'], area_penalty=values[2], spatial_penalty=values[3], strength_penalty=values[4], task_gradient_norm=float(gradient.norm()), proposal_gradient_norm=float(total.norm()), update_gradient_norm=float(update_gradient.norm()), mean_strength=mean_strength, actual_update_norm=float((retention.detach() - before).norm()), branch_task_gradient_norms={name: float(gradient[i].norm()) for i, name in enumerate(('D', 'I'))}, regularizer='raw', update='explicit', measurement='losses before update; combined mask strength after update; gradient_* are raw derivatives, update_gradient is used by NAG', **metadata, **adaptive_info, **diagnostic_values))
        adaptive_text = ''
        if adaptive_info:
            adaptive_text = ' adaptive ' + ' '.join(
                f"{name}={adaptive_info['regularizer_coefficients'][name]:.5g}"
                for name in ('L1', 'L2', 'L3'))
        print(f"iteration {step + 1}/{args.iterations} iGOS++ task={info['task_loss']:.4f} area={values[2]:.4f} spatial={values[3]:.4f} strength={values[4]:.4f} |g|={float(gradient.norm()):.5g} mean_mask={mean_strength:.4f}{adaptive_text}", flush=True)
    branches = retention.detach()
    return ((branches[0] * branches[1], *history), branches)
