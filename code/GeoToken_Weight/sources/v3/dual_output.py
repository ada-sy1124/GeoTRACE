"""Describe the final iGOS++ product without saving diagnostic branch tensors."""


def save_dual(directory, branches, result):
    """Record mathematical provenance; the final control is stored by records.py."""
    from GeoToken_Weight.sources.v3.raw.geo_eval import write_json

    write_json(directory/"mask_parameterization.json", dict(method="iGOS++",
        variables="separate retention_D and retention_I in memory; diagnostic branch arrays not saved",
        final_control="retention_D * retention_I; final importance = 1-product",
        task_projection="product of individually projected retention masks, following raw iGOS++",
        output_projection="project product control, following raw output/evaluation",
        task_loss="(separate_D - separate_I + combined_D - combined_I)/2",
        regularization="raw penalties on product control; not on each branch separately"))
