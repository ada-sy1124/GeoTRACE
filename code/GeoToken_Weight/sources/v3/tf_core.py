"""Plain TF on RAW's source prefix, retaining the existing score and noisy IG."""

import GeoToken_Weight.sources.v3.shared as shared
import torch
from GeoToken_Weight.sources.v3.raw.hf_adapter import RawImage
from GeoToken_Weight.sources.v3.targets import Target, token_scores
from GeoRound.token_weighting import reference_token_count


class PlainTF(RawImage):
    def __init__(self, space, reference):
        self.space, self.teacher = space, space.teacher
        self.args, self.model = space.args, space.native.model
        self.reference_token_count = reference_token_count(reference, space.teacher.processor.tokenizer)
        self.target = Target.for_attribution(self.teacher.processor.tokenizer, reference,
            getattr(self.args, "exclude_coordinate_tokens", False),
            exclude_first_n_tokens=getattr(self.args, "exclude_first_n_tokens", None))

    def logprobs(self, image, tokens):
        return token_scores(self.teacher, image, self.target)
