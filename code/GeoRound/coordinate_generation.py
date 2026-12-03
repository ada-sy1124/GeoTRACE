"""Stop geographic-only calls after the initial coordinate block, without logit changes."""
from code.GeoRound.coordinate_output import first_block, parse_coordinate_answer


class CoordinateBoundary:
    """Callable accepted by HF StoppingCriteriaList across our Transformers versions."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.start = None

    def completed(self, rows):
        # Our native paths use ordinary one-token decoding, without speculative
        # decoding. HF calls this after the first new token. OV inputs_embeds
        # may have an empty ID prefix; other adapters include the text prompt.
        if self.start is None:
            self.start = len(rows[0])-1
        return [first_block(self.tokenizer.decode(row[self.start:], skip_special_tokens=True,
                    clean_up_tokenization_spaces=False), finished=False) is not None for row in rows]

    def __call__(self, input_ids, scores, **kwargs):
        import torch
        return torch.tensor(self.completed(input_ids.tolist()), dtype=torch.bool, device=input_ids.device)


def generation_kwargs(native):
    if not getattr(native, 'coordinate_early_stop', False):
        return {}
    from transformers import StoppingCriteriaList
    return dict(stopping_criteria=StoppingCriteriaList([CoordinateBoundary(native.processor.tokenizer)]))


def geographic_answer(answer, terminal_marker=None, enabled=True):
    parsed = parse_coordinate_answer(answer, terminal_marker)
    stopped = bool(enabled and not answer['finished'] and parsed['coordinate_boundary'] == 'newline')
    return dict(parsed, coordinate_early_stop=bool(enabled), stopped_after_coordinate=stopped,
                generation_stop_reason=('coordinate_boundary' if stopped else 'eos' if answer['finished'] else 'max_new_tokens'))
