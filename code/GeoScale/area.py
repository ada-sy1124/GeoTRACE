"""Run the existing SAM area calibration with GeoScale backbone settings."""
import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from code.GeoScale.originals import WORKSPACE, runner, flags, module

scale_arguments = module('geoscale_area_runner', Path(__file__).with_name('run.py')).arguments


def command(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--probe_areas', type=float, nargs='+',
                        help='Explicit target areas, each with probe_count full geographic/token probes')
    if '--help' in argv or '-h' in argv:
        parser.print_help()
    area, remaining = parser.parse_known_args(argv)
    if area.probe_areas is not None:
        if any(not 0 < value < 1 for value in area.probe_areas):
            parser.error('probe_areas must be strictly between 0 and 1')
        area.probe_areas = sorted(set(area.probe_areas))
    if '--core' not in remaining:
        remaining += ['--core', 'distance']
    _, args = scale_arguments(remaining)
    if args.core != 'distance':
        parser.error('area calibration uses the distance selector; --core must be distance')
    if args.reuse_selection_from:
        parser.error('area calibration measures new probes; reuse_selection_from is for attribution')
    if not area.probe_areas:
        parser.error('provide --probe_areas, for example: --probe_areas 0.1 0.2 0.3 0.4')
    job = runner.recipe(args)
    # Explicit targets reuse the exact attribution selector; no mask optimization.
    job['entry'] = 'GeoToken_Weight/sources/v3/main.py'
    job['parameters'].update(mode='area', core='geo', probe_signal='distance',
        probe_sides='deletion', **vars(area))
    native = [sys.executable, '-u', str(WORKSPACE/job['entry']), *flags(job['parameters'])]
    if args.resume:
        native.append('--resume')
    return args, native


def main(argv=None):
    args, native = command(list(sys.argv[1:] if argv is None else argv))
    print(shlex.join(native), flush=True)
    if not args.dry_run:
        subprocess.run(native, cwd=WORKSPACE, check=True)
        print(Path(args.output_dir).resolve()/'area_report', flush=True)


if __name__ == '__main__':
    main()
