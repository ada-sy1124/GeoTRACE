"""One independent job: original attribution (optional), then geographic score scales."""
import argparse
from pathlib import Path
import sys

from originals import runner, flags


def arguments(argv=None):
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    p.add_argument("--input_dir", help="Optional existing attribution directory; default: OUTPUT/attribution")
    p.add_argument("--selection_from", help="Shared evaluation reference and selected tokens for every method, including TF; default: own attribution")
    p.add_argument("--taus", nargs="+", type=float, default=[25., 50., 100., 200.])
    p.add_argument("--p", type=float, default=2.)
    p.add_argument("--geography_only", action="store_true", help="Arithmetic-only rescoring of existing coordinates; no model calls")
    p.add_argument("--num_random", type=int, default=16,
                   help="Native-mask histogram shuffles per image; 0 skips random generation (default: 16)")
    p.add_argument("--random_grid_size", type=int, default=32,
                   help="Working grid for native-mask histogram shuffles (default: 32)")
    if argv and any(x in argv for x in ("--help", "-h")):
        print(__doc__)
        p.print_help()
        runner.arguments(["--help"])
    extra, remaining = p.parse_known_args(argv)
    # Preserve original public baseline presets; default our candidates to the requested ++/corr setup.
    if "--core" in remaining:
        core = remaining[remaining.index("--core")+1]
        if core in ("distance", "tf"):
            if "--method" not in remaining:
                remaining += ["--method", "iGOS++"]
            if "--weight" not in remaining:
                remaining += ["--weight", "0" if core == "tf" else "1"]
    args = runner.arguments(remaining)
    if extra.p <= 0 or any(t <= 0 for t in extra.taus):
        p.error("tau and p must be positive")
    if extra.num_random < 0 or extra.random_grid_size < 1:
        p.error("num_random must be nonnegative; random_grid_size must be positive")
    return extra, args


def main(argv=None):
    extra, args = arguments(sys.argv[1:] if argv is None else argv)
    root = Path(args.output_dir).resolve()
    source = Path(extra.input_dir).resolve() if extra.input_dir else root / "attribution"
    selection = Path(extra.selection_from).resolve() if extra.selection_from else source
    if source == root:
        raise ValueError("output_dir must be separate from input_dir; original results are read-only")
    if not extra.input_dir and args.phase != "evaluation" and not extra.geography_only:
        native = dict(vars(args), output_dir=str(source), phase="attribution")
        runner.main(flags(native))
    if args.phase == "attribution" and not extra.geography_only:
        return
    if args.dry_run:
        print(f"Evaluate {source}\nToken target: {selection}\n"
              f"Scales: {[(t, extra.p) for t in extra.taus]}; output: {root / 'evaluation'}\n"
              f"Native shuffle: {extra.num_random} draws, {extra.random_grid_size}x{extra.random_grid_size}; "
              "balanced effective-area score included.\n"
              "Reuse saved coordinates; fill missing evaluations only; attribution is unchanged.")
        return
    from rescore import evaluate
    evaluate(args, extra, source, selection, root)


if __name__ == "__main__":
    main()
