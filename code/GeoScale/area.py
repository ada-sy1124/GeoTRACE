"""SAM target-area experiment: probe_count independent perturbations per area."""
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from GeoScale.config import arguments
from GeoScale.run import attribute


def main(argv=None):
    args = arguments(argv, area=True)
    if args.dry_run:
        print(f'{args.model}: {args.probe_areas}, {args.probe_count} probes per area')
        return
    attribute(args, Path(args.output_dir).resolve(), area=True)
    print(Path(args.output_dir).resolve() / 'area_report', flush=True)


if __name__ == '__main__':
    main()
