"""Coordinate blocks at the answer beginning; retain historical terminal parsing.

No answer rewriting, forced tokens, or model calls. A complete coordinate block
and natural EOS are separate facts: stopping after its newline does not add EOS.
"""
import math
import re

PARSER_ID = 'coordinate_boundary_v5'
EOS_MARKERS = ('<end_of_turn>', '<eos>', '</s>', '<|im_end|>', '<|endoftext|>', '<|eot_id|>')
NUMBER = r'[+-]?\d+(?:\.[ \t]*\d+)?'
LATITUDE = rf'(?P<lat>{NUMBER})\s*(?:°\s*)?(?P<lat_hemi>[NS])?'
LONGITUDE = rf'(?P<lon>{NUMBER})\s*(?:°\s*)?(?P<lon_hemi>[EW])?'
SEPARATOR = r'(?:\s*,\s*|\s+)'
PAIR = rf'{LATITUDE}{SEPARATOR}{LONGITUDE}'
LABELED = rf'(?:estimated\s+)?(?:latitude|lat)\s*:\s*{LATITUDE}{SEPARATOR}(?:estimated\s+)?(?:longitude|lon|lng)\s*:\s*{LONGITUDE}'
BRACED_VALUES = rf'\{{\s*{LATITUDE}\s*\}}{SEPARATOR}\{{\s*{LONGITUDE}\s*\}}'
LABEL = r'(?:(?:estimated\s+)?(?:coordinates?|location|latitude\s*(?:,|and)\s*longitude)|best\s+estimate|output)'
COORD_RE = re.compile(rf'\s*({NUMBER})\s*,\s*({NUMBER})\s*')
PAIR_PATTERNS = tuple(
    re.compile(rf'(?:{LABEL}\s*:\s*)?{pattern}', re.I)
    for content in (PAIR, LABELED, BRACED_VALUES)
    for pattern in (content, rf'\(\s*{content}\s*\)', rf'\[\s*{content}\s*\]', rf'\{{\s*{content}\s*\}}')
)
NUMERIC_TAIL = re.compile(r'[\d+\-.,\s]+[)\]}*`。!?！？.\s]*\Z')
NUMERIC_PAIR = re.compile(PAIR, re.I)


def clean_body(text, terminal_marker=None):
    for marker in (terminal_marker, *EOS_MARKERS):
        if marker and text.rstrip().endswith(marker):
            text = text.rstrip()[:-len(marker)]
    return text


def block_match(text):
    candidate = text.strip('`* \t\r\n')
    for pattern in PAIR_PATTERNS:
        match = pattern.fullmatch(candidate)
        if match:
            return match
    return None


def first_block(body, finished=False):
    """Return only a completed initial one/two-line block, never prose numbers.

    The last block line must end in newline or actual EOS. Range/precision are
    checked later, so an out-of-range completed pair need not generate an essay.
    """
    lines = body.splitlines(keepends=True)
    occupied = [i for i, line in enumerate(lines) if line.strip()]
    for count in (1, 2):
        if len(occupied) < count:
            continue
        last = occupied[count-1]
        newline = lines[last].endswith(('\n', '\r'))
        if not newline and not finished:
            continue
        prefix = ''.join(lines[:last+1])
        text = prefix.strip()
        match = block_match(text)
        if match:
            return dict(text=text, match=match, boundary='newline' if newline else 'eos',
                        end=len(prefix), lines=count)
    return None


def final_pair(body):
    lines = body.strip().split('\n')
    for count in (min(2, len(lines)), 1):
        text = '\n'.join(lines[-count:]).strip()
        match = block_match(text)
        if match:
            return text, match
    tail = NUMERIC_TAIL.search(body.rstrip())
    if tail:
        start = tail.start()
        if start and not body[start].isspace() and (body[start-1].isalnum() or body[start-1] == '_'):
            return None, None
        text = tail.group().strip()
        match = NUMERIC_PAIR.fullmatch(text.rstrip(')]}*`。!?！？. \t\r\n'))
        if match:
            return text, match
    return None, None


def signed_value(number, hemisphere):
    value = float(re.sub(r'[ \t]', '', number))
    if hemisphere:
        negative = hemisphere.upper() in ('S', 'W')
        if (number.startswith('-') and not negative) or (number.startswith('+') and negative):
            return None
        value = -abs(value) if negative else abs(value)
    return value


def parse_coordinate_answer(answer, terminal_marker=None, order='auto'):
    """Auto reads a complete initial block first, otherwise the historical tail.

    Explicit order='last' is available for historical last-coordinate audits.
    The original text, IDs, and natural-EOS flag are always preserved.
    """
    finished = answer['finished']
    # Adapters pass the decoded last token here. After a custom stop it can
    # contain ordinary digits/newline/prose, rather than an EOS marker.
    body = clean_body(answer['text'], terminal_marker if finished else None)
    first = first_block(body, finished) if order != 'last' else None
    position, complete = None, False
    if first:
        text, match = first['text'], first['match']
        position, complete = 'first', True
    elif order != 'first':
        text, match = final_pair(body)
        position, complete = ('last', bool(finished)) if match else (None, False)
    else:
        text, match = None, None
    coordinate, precision, start, end = None, False, None, None
    if match:
        values = [signed_value(match.group(axis), match.group(axis+'_hemi')) for axis in ('lat', 'lon')]
        if all(v is not None and math.isfinite(v) and abs(v) <= limit for v, limit in zip(values, (90, 180))):
            coordinate = values
        precision = all(re.fullmatch(r'[+-]?\d+\.\d{4}', match.group(axis)) for axis in ('lat', 'lon'))
        start = body.find(text) if position == 'first' else body.rfind(text)
        end = start+len(text)
    preceding = bool(match and body[:start].strip())
    following = bool(match and body[end:].strip())
    bare = bool(match and '\n' not in text and COORD_RE.fullmatch(text))
    valid = complete and coordinate is not None
    return dict(answer, coordinate=coordinate, valid=valid,
                coordinate_text=text if coordinate is not None else None,
                coordinate_char_span=[start, end] if coordinate is not None else None,
                coordinate_position=position, coordinate_complete=complete,
                coordinate_boundary=first['boundary'] if first else ('eos' if match and finished else None),
                coordinate_format=('bare' if bare else 'formatted') if match else None,
                coordinate_four_decimals=bool(precision), four_decimal_format=bool(precision),
                has_preceding_text=preceding, has_following_text=following,
                coordinate_only_format=bool(valid and precision and bare and not preceding and not following),
                coordinate_parser=PARSER_ID,
                error=None if valid else ('invalid_coordinate' if complete or finished else 'truncated_output'))
