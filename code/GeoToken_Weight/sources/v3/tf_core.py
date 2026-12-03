"""Plain TF on RAW's source prefix, retaining the existing score and noisy IG."""

import shared
import torch
from hf_adapter import RawImage
from targets import Target, token_scores
from token_weighting import task_coefficient_total, reference_token_count


class PlainTF(RawImage):
    def __init__(self, space, reference):
        self.space, self.teacher = space, space.teacher
        self.args, self.model = space.args, space.native.model
        self.reference_token_count = reference_token_count(reference, space.teacher.processor.tokenizer)
        self.target = Target.for_attribution(self.teacher.processor.tokenizer, reference,
            getattr(self.args, "exclude_coordinate_tokens", False),
            exclude_first_n_tokens=getattr(self.args, "exclude_first_n_tokens", None))

    def logprobs(self, image, tokens):
        count = len(self.target.positions)
        total = task_coefficient_total(self.args, count, reference_count=self.reference_token_count)
        return total/count*token_scores(self.teacher, image, self.target)

    def gradient(self, retention):
        s, a = self.space, self.args
        r = retention.detach().requires_grad_(True)
        up = s.retention_pixels(r)
        label = torch.tensor([self.target.tokens], device=s.x.device)
        d = self.integrated_gradient(a, self.model, a.model, s.x, s.b, label, up, a.ig_iter,
                                     positions=self.target.positions)
        g = r.grad.clone()
        r.grad.zero_()
        i = self.integrated_gradient(a, self.model, a.model, s.b, s.x, label, up, a.ig_iter,
                                     positions=self.target.positions)
        g -= r.grad
        return g.detach(), dict(loss_D=d, loss_I=i, task_loss=d-i, tf_forward_calls=2*a.ig_iter)
