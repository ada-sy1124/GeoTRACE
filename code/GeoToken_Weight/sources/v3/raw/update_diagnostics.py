"""Read-only snapshots of raw's control-grid updates, without model calls."""

import json
from pathlib import Path

import numpy as np
import torch


def magnitude(values):
    return dict(mean_abs=float(np.abs(values).mean()), max_abs=float(np.abs(values).max()),
                rms=float(np.sqrt(np.square(values).mean())))


def grid_statistics(grid):
    return dict(mean_strength=float(grid.mean()), minimum=float(grid.min()), maximum=float(grid.max()),
                zero_fraction=float((grid == 0).mean()), one_fraction=float((grid == 1).mean()),
                polarization=float((4*grid*(1-grid)).mean()))


class UpdateRecorder:
    def __init__(self, sample_directory):
        self.directory = Path(sample_directory) / "update_diagnostics"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.trace = self.directory / "summary.jsonl"
        self.trace.write_text("")

    @torch.no_grad()
    def __call__(self, step, retention_before, retention_proposal, retention_after, retention_gradient):
        # Importance is 1-retention. Preserve out-of-range proposals without clipping.
        grids = dict(
            control_before_update=(1-retention_before).cpu().numpy()[0, 0],
            control_before_clip=(1-retention_proposal).cpu().numpy()[0, 0],
            control_after_clip=(1-retention_after).cpu().numpy()[0, 0],
            control_gradient=(-retention_gradient).cpu().numpy()[0, 0])
        filename = f"step_{step:03d}.npz"
        np.savez(self.directory / filename, **grids)
        before, proposal, after, gradient = (value.astype(np.float64) for value in grids.values())
        row = dict(
            step=step, grid_file=filename, orientation="importance = 1-retention",
            before=grid_statistics(before), after=grid_statistics(after),
            gradient=magnitude(gradient),
            proposed_update=magnitude(proposal-before),
            applied_update=magnitude(after-before),
            clipping_correction=magnitude(after-proposal),
            below_zero_fraction=float((proposal < 0).mean()),
            above_one_fraction=float((proposal > 1).mean()),
            out_of_bounds_fraction=float(((proposal < 0) | (proposal > 1)).mean()))
        with self.trace.open("a") as handle:
            handle.write(json.dumps(row)+"\n")
