"""Observe output boundaries and repeated coordinates; never stop or change generation."""
from collections import Counter, defaultdict

from protocol import EOS_MARKERS, parse_output


def describe_output(text, order, finished=True, terminal_marker=None):
    body = text
    for marker in ((terminal_marker if finished else None), *EOS_MARKERS):
        if marker and body.rstrip().endswith(marker):
            body = body.rstrip()[:-len(marker)]
    lines = body.splitlines(keepends=True)
    parsed = parse_output(text, order, finished, terminal_marker)
    result = dict(first_line=lines[0].strip() if lines else '',
                  leading_blank=bool(lines and not lines[0].strip()),
                  exact_none=body.strip().casefold() == 'none',
                  valid_coordinate=parsed['valid'], four_decimals=parsed['four_decimals'],
                  parse_error=parsed['error'], coordinate_block=parsed['coordinate_text'],
                  coordinate_lines=None, coordinate_end_character=None,
                  boundary=None, explanation_start=None)
    if order != 'first':
        return result
    # Diagnose only the requested beginning, never search the explanation for
    # arbitrary numbers. Two-line Latitude/Longitude is already supported by
    # the existing parser. A complete out-of-range pair has a boundary too.
    occupied = [i for i, line in enumerate(lines) if line.strip()]
    for count in (1, 2):
        if len(occupied) < count:
            continue
        last = occupied[count-1]
        prefix = ''.join(lines[:last+1])
        closed = lines[last].endswith(('\n', '\r'))
        if not closed and not finished:
            continue
        candidate = parse_output(prefix, 'first', finished=True)
        if candidate['coordinate_text'] is None:
            continue
        result.update(coordinate_lines=count, coordinate_block=candidate['coordinate_text'],
                      coordinate_end_character=len(prefix),
                      boundary='newline' if closed else 'eos',
                      explanation_start=body[len(prefix):].lstrip()[:300])
        break
    return result


def tables(rows):
    """Group original/blur runs separately, including failed predictions."""
    groups = defaultdict(list)
    details = []
    for row in rows:
        condition = row.get('image_condition', row['settings'].get('image_condition', 'original'))
        info = describe_output(row['answer']['text'], row['prompt_order'],
                               row['answer']['finished'], row.get('terminal_marker'))
        details.append(dict(model=row['model'], image_condition=condition,
                            run_signature=row['run_signature'], prompt_order=row['prompt_order'],
                            sample=row['sample'], **info))
        groups[(row['model'], row['run_signature'], row['prompt_order'], row['prompt_sha256'])].append((row, info))
    summary, frequencies = [], []
    for _, members in sorted(groups.items()):
        row = members[0][0]
        condition = row.get('image_condition', row['settings'].get('image_condition', 'original'))
        base = dict(model=row['model'], image_condition=condition,
                    run_signature=row['run_signature'], prompt_order=row['prompt_order'],
                    prompt_sha256=row['prompt_sha256'], samples=len(members))
        count = Counter()
        coordinates = Counter()
        examples = defaultdict(list)
        for item, info in members:
            count['valid_coordinates'] += info['valid_coordinate']
            count['four_decimals'] += info['four_decimals']
            count['one_line_coordinate_blocks'] += info['coordinate_lines'] == 1
            count['two_line_coordinate_blocks'] += info['coordinate_lines'] == 2
            count['newline_boundaries'] += info['boundary'] == 'newline'
            count['eos_boundaries'] += info['boundary'] == 'eos'
            count['no_coordinate_boundary'] += item['prompt_order'] == 'first' and info['boundary'] is None
            count['explicit_none'] += info['exact_none']
            count['out_of_range'] += info['parse_error'] == 'coordinate_out_of_range'
            count['truncated_answers'] += not item['answer']['finished']
            coordinate = item['parsed']['coordinate']
            if coordinate is not None:
                key = tuple(coordinate)
                coordinates[key] += 1
                if len(examples[key]) < 5:
                    examples[key].append(item['sample'])
        summary.append(dict(base, **count))
        for coordinate, n in coordinates.most_common():
            frequencies.append(dict(base, latitude=coordinate[0], longitude=coordinate[1],
                                    count=n, percent=100*n/len(members),
                                    example_samples=';'.join(examples[coordinate])))
    return summary, details, frequencies
