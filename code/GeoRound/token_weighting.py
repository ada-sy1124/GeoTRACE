"""Fixed W1 objective: selected corr coefficients have mean one; TF/RAW sum."""


def fixed_objective_metadata(core):
    # Retain explicit historical field names in saved configs for resume checks.
    # These are metadata constants, not command-line switches or runtime scales.
    return dict(weight=int(core == 'geo'), weight_mode='correlation',
                normalize_token_loss=0, task_weight=1.)


def reference_token_count(reference, tokenizer):
    special = set(tokenizer.all_special_ids)
    return sum(token not in special for token in reference['token_ids'])


def task_coefficient_total(count):
    return count


def token_loss_reduction():
    return 'RAW token sum; weighted coefficients have mean one'

