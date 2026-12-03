"""Dataset matching, coordinate extraction and PIGEON-style accuracy. No model imports."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

RADII_KM = (1, 25, 200, 750, 2500)
EARTH_RADIUS_KM = 6378.137  # PIGEON preprocessing/geo_utils.py: rad_np=6378137 m.
METRIC_SOURCE = 'https://github.com/LukasHaas/PIGEON/blob/main/evaluation/metrics.py'
DISTANCE_SOURCE = 'https://github.com/LukasHaas/PIGEON/blob/main/preprocessing/geo_utils.py'
EOS_MARKERS = ('<end_of_turn>', '<eos>', '</s>', '<|im_end|>', '<|endoftext|>', '<|eot_id|>')
NUMBER = r'[+-]?\d+(?:\.[ \t]*\d+)?'
LAT = rf'(?P<lat>{NUMBER})\s*(?:°\s*)?(?P<ns>[NS])?'
LON = rf'(?P<lon>{NUMBER})\s*(?:°\s*)?(?P<ew>[EW])?'
LABEL = r'(?:(?:estimated\s+)?(?:coordinates?|location|latitude\s*(?:,|and)\s*longitude)|output)'
PAIR = re.compile(rf'\s*(?:(?P<label>{LABEL})\s*:\s*)?[(\[{{]?\s*{LAT}'
                  rf'(?:\s*,\s*|\s+){LON}\s*[)\]}}]?'
                  rf'(?P<annotation>\s*\([^()\n]*\))?\s*', re.I)
LABELLED_PAIR = re.compile(rf'\s*(?:estimated\s+)?(?:latitude|lat)\s*:\s*{LAT}'
                           rf'(?:\s*,\s*|\s+)(?:estimated\s+)?(?:longitude|lon|lng)\s*:\s*{LON}\s*', re.I)


def signed_number(number, hemisphere):
    value = float(re.sub(r'\s+', '', number))
    if hemisphere:
        negative = hemisphere.upper() in ('S', 'W')
        if (number.startswith('-') and not negative) or (number.startswith('+') and negative):
            raise ValueError('Coordinate sign conflicts with hemisphere')
        value = -abs(value) if negative else abs(value)
    return value


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    """Commit each completed sample separately; interrupted writes remain resumable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.'+path.name, suffix='.tmp', delete=False) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        temporary = handle.name
    os.replace(temporary, path)


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read_table(path):
    path = Path(path)
    with path.open(encoding='utf-8-sig') as handle:
        if path.suffix.lower() == '.csv':
            return list(csv.DictReader(handle))
        if path.suffix.lower() == '.json':
            return json.load(handle)
        return [json.loads(line) for line in handle if line.strip()]


def coordinate(lat, lon):
    lat, lon = float(lat), float(lon)
    if not (math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180):
        raise ValueError(f'Invalid latitude/longitude: {lat}, {lon}')
    return [lat, lon]


def load_samples(args):
    rows = read_table(args.data_path)
    truth = {}
    if args.ground_truth_path:
        for row in read_table(args.ground_truth_path):
            key = Path(row[args.gt_image_key]).name
            value = coordinate(row[args.lat_key], row[args.lon_key])
            if key in truth and truth[key] != value:
                raise ValueError(f'Conflicting ground-truth coordinates for {key}')
            truth[key] = value
    stop = args.start_sample+args.max_samples if args.max_samples else len(rows)
    output = []
    for index in range(args.start_sample, min(stop, len(rows))):
        row = rows[index]
        image = Path(args.image_folder)/row[args.image_key]
        if not image.is_file():
            raise FileNotFoundError(image)
        if args.ground_truth_path:
            if image.name not in truth:
                raise ValueError(f'No ground-truth coordinates for {image.name} in {args.ground_truth_path}')
            gt = truth[image.name]
        else:
            gt = coordinate(row[args.lat_key], row[args.lon_key])
        output.append(dict(index=index, sample=f'{index:05d}_{image.stem}',
                           sample_id=row.get('id', image.stem), image_path=str(image.resolve()),
                           ground_truth=gt))
    return output


def parse_output(text, order, finished=True, terminal_marker=None):
    """Read complete coordinate lines, first/last as requested; never rewrite text.

    A truncated explanation does not invalidate an already completed first line.
    An unfinished last line is not accepted as a complete coordinate number.
    """
    body = text
    for marker in ((terminal_marker if finished else None), *EOS_MARKERS):
        if marker and body.rstrip().endswith(marker):
            body = body.rstrip()[:-len(marker)]
    if not finished and body and not body.endswith(('\n', '\r')):
        body = body.rsplit('\n', 1)[0] if '\n' in body else ''
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    # Accept a two-line Latitude/Longitude block at the requested boundary.
    candidates = []
    for count in (2, 1):
        if len(lines) >= count:
            start = 0 if order == 'first' else len(lines)-count
            candidates.append((start, count, False))
    # A separately labelled final estimate followed by a Note remains an explicit
    # prediction. Do not search arbitrary prose or override a final None/refusal.
    if order == 'last' and lines and lines[-1].lower().startswith('note:'):
        for count in (2, 1):
            if len(lines) > count:
                candidates.append((len(lines)-1-count, count, True))
    for index, count, note_follows in candidates:
        block = '\n'.join(lines[index:index+count]).strip('`* ')
        pair = PAIR.fullmatch(block)
        labelled = LABELLED_PAIR.fullmatch(block)
        match = pair or labelled
        if not match:
            continue
        if pair and pair.group('annotation') and not pair.group('label'):
            continue
        if note_follows and not (labelled or pair.group('label')):
            continue
        try:
            value = coordinate(signed_number(match.group('lat'), match.group('ns')),
                               signed_number(match.group('lon'), match.group('ew')))
        except ValueError:
            return dict(coordinate=None, valid=False, error='coordinate_out_of_range',
                        coordinate_text=block, position_compliant=False, four_decimals=False)
        return dict(coordinate=value, valid=True, error=None, coordinate_text=block,
                    position_compliant=(index == 0 if order == 'first' else index+count == len(lines)),
                    four_decimals=all(re.fullmatch(r'[+-]?\d+\.\d{4}', match.group(k)) is not None
                                      for k in ('lat', 'lon')))
    return dict(coordinate=None, valid=False, error='no_complete_coordinate_line',
                coordinate_text=None, position_compliant=False, four_decimals=False)


def distance_km(prediction, truth):
    """PIGEON's Haversine convention, with external pairs in latitude,longitude order."""
    lat1, lon1 = map(math.radians, prediction)
    lat2, lon2 = map(math.radians, truth)
    a = math.sin((lat2-lat1)/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin((lon2-lon1)/2)**2
    return EARTH_RADIUS_KM*2*math.asin(math.sqrt(min(1., max(0., a))))


def hits(distance):
    # Official percentage_within_radius uses strict <, not <=.
    return {str(radius): distance is not None and distance < radius for radius in RADII_KM}
