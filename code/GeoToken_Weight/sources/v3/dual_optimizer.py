"""iGOS++ on continuous grid masks with fixed RAW penalties and NAG updates."""
import torch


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
    previous_cita = torch.zeros(1, device=retention.device)
    history = [[] for _ in range(7)]
    for step in range(args.iterations):
        gradient, info = objective.dual_gradient(retention, step)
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
        with torch.no_grad():
            before = retention.clone()
            cita = retention - args.lr * total
            proposal = cita + step / (step + args.momentum) * (cita - previous_cita)
            retention.copy_(proposal.clamp(0, 1))
            previous_cita = cita
            if observers is not None:
                for branch, name in enumerate(('D', 'I')):
                    observers[name](step + 1, before[branch], proposal[branch], retention[branch].clone(), total[branch])
        values = (info['loss_D'], info['loss_I'], float(area.detach()), float(spatial.detach()), float(strength.detach()), info['combined_loss_D'], info['combined_loss_I'])
        for series, value in zip(history, values):
            series.append(value)
        mean_strength = float(space.source_mask(retention[0].detach() * retention[1].detach()).mean())
        diagnostic_values = {} if diagnostics is None else diagnostics(
            step + 1, before, proposal, retention, gradient, penalty_gradient, total, components)
        objective.record('optimization.jsonl', dict(step=step + 1, method='iGOS++', task_loss=info['task_loss'], area_penalty=values[2], spatial_penalty=values[3], strength_penalty=values[4], task_gradient_norm=float(gradient.norm()), proposal_gradient_norm=float(total.norm()), update_gradient_norm=float(total.norm()), mean_strength=mean_strength, actual_update_norm=float((retention.detach() - before).norm()), branch_task_gradient_norms={name: float(gradient[i].norm()) for i, name in enumerate(('D', 'I'))}, regularizer='raw', update='explicit', measurement='losses before update; combined mask strength after update; gradient_total is used by NAG', **diagnostic_values))
        print(f"iteration {step + 1}/{args.iterations} iGOS++ task={info['task_loss']:.4f} area={values[2]:.4f} spatial={values[3]:.4f} strength={values[4]:.4f} |g|={float(gradient.norm()):.5g} mean_mask={mean_strength:.4f}", flush=True)
    branches = retention.detach()
    return ((branches[0] * branches[1], *history), branches)
