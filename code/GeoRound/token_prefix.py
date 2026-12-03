"""Shared answer-prefix controls; never applied to generation or evaluation TF."""
def answer_tokens(reference, policy, requested=None):
    """Remove a real terminal EOS, never a normal final token after early stopping."""
    count = requested or 0
    ids = reference['token_ids']
    end = -1 if reference['finished'] else None
    return list(ids[count:end])


def prefix_metadata(requested=None, policy='source'):
    count = requested or 0
    preparation = ('keep_first; remove_terminal_eos_only_if_finished' if count == 0 else
                   f'ids[{count}:]; remove_terminal_eos_only_if_finished')
    return dict(token_preparation=preparation, reference_position_offset=count,
                excluded_first_n_tokens=count,
                prefix_policy=f'Remove first {count} answer token IDs from attribution TF; '
                              'unselected interior tokens stay in the TF prefix')


def original_selection_positions(selection, config):
    """Attribution-local positions -> unchanged full-answer evaluation positions."""
    offset = selection.get('reference_position_offset')
    if offset is None:
        # Preserve compatibility with results saved before the explicit offset.
        offset = (1 if 'original_token_ids' in selection and
                  config.get('token_preparation') == 'ids[1:-1]' else 0)
    return [position + offset for position in selection['positions']]
