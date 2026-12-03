"""Run one attribution method and evaluate its saved masks."""
from pathlib import Path
from types import SimpleNamespace
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from GeoScale.config import arguments
from GeoRound.models import MODELS


def attribute(args, output, *, area=False):
    native = SimpleNamespace(**vars(args))
    native.model = MODELS[args.model]['model']
    native.output_dir = str(output)
    native.mode = 'area' if area else 'attribute'
    native.probe_areas = args.probe_areas if area else None
    if args.core in ('distance', 'tf'):
        from GeoToken_Weight.sources.v3.main import run
        native.core = 'tf' if args.core == 'tf' else 'geo'
    elif args.core == 'raw':
        from GeoToken_Weight.sources.raw.experiment import run
    else:
        from GeoTC.main import run
        native.method = args.core
    run(native)


def main(argv=None):
    args = arguments(argv)
    root = Path(args.output_dir).resolve()
    source = Path(args.input_dir).resolve() if args.input_dir else root / 'attribution'
    selection = Path(args.selection_from).resolve() if args.selection_from else source
    if args.dry_run:
        print(f'Method: {args.core}; backbone: {args.model}; phase: {args.phase}\n'
              f'Attribution: {source}\nEvaluation token target: {selection}\n'
              f'Scales: {args.taus}; p={args.p}; output: {root}')
        return
    if not args.input_dir and args.phase != 'evaluation' and not args.geography_only:
        attribute(args, source)
        # Attribution has returned; release its model before loading the evaluator.
        import gc
        import torch
        gc.collect()
        torch.cuda.empty_cache()
    if args.phase == 'attribution' and not args.geography_only:
        return
    from GeoScale.rescore import evaluate
    evaluate(args, args, source, selection, root)


if __name__ == '__main__':
    main()
