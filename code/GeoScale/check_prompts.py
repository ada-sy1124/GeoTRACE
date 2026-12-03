"""Print actual import paths and compare prompts with a saved run. No model loading or writes."""
from pathlib import Path
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse
from collections import Counter
import difflib
import hashlib
import importlib
import json


def fingerprint(text):
    if not isinstance(text, str):
        return repr(text)
    return f"length={len(text)} sha256={hashlib.sha256(text.encode()).hexdigest()[:16]}"


def compare(label, saved, current):
    equal = saved == current
    print(f"\n{label}: {'MATCH' if equal else 'DIFFERENT'}")
    print('  saved:  ', fingerprint(saved))
    print('  current:', fingerprint(current))
    if not equal and isinstance(saved, str) and isinstance(current, str):
        print(''.join(difflib.unified_diff(saved.splitlines(keepends=True), current.splitlines(keepends=True),
                                        fromfile='saved', tofile='current')), end='\n')
        for index in range(min(len(saved), len(current))):
            if saved[index] != current[index]:
                break
        else:
            index = min(len(saved), len(current))
        print(f'  first difference at character {index}:')
        print('  saved:  ', repr(saved[max(0,index-35):index+80]))
        print('  current:', repr(current[max(0,index-35):index+80]))
    return equal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input_dir', type=Path, required=True)
    parser.add_argument('--project', choices=('GeoToken_Weight',),
                        default='GeoToken_Weight')
    args = parser.parse_args()
    workspace = Path(__file__).resolve().parents[1]
    expected_file = workspace/'GeoScale/prompt.py'
    namespace = {'__file__': str(expected_file), '__name__': '_prompt_disk_audit'}
    # Read the actual file text, independently of import caches and package lookup.
    exec(compile(expected_file.read_text(encoding='utf-8'), str(expected_file), 'exec'), namespace)
    source = workspace/args.project/'sources/v3'

    from GeoToken_Weight.sources.v3 import prompts
    import GeoScale.prompt as prompt
    from GeoRound import prompt_runtime
    coordinate = importlib.import_module('GeoToken_Weight.sources.v3.coordinate_protocol')
    print('Python:', sys.executable)
    print('Workspace:', workspace)
    print('Expected central file:', expected_file)
    for name, module in (('prompt', prompt), ('prompts', prompts), ('coordinate_protocol', coordinate),
                         ('prompt_runtime', prompt_runtime), ('central configuration', prompt_runtime.configuration)):
        print(f'{name}: {module.__file__}')
    actual_reference = prompts.GEO_PROMPT
    actual_probe = prompts.probe_prompt(type('Options', (), {'probe_answer_mode': 'coordinate'})())
    compare('REFERENCE: disk vs actual attribution import', namespace['GEO_PROMPT'], actual_reference)
    compare('PROBE: disk vs actual screening import', namespace['COORDINATE_PROMPT'], actual_probe)
    compare('GEO_EVAL: disk vs actual evaluator configuration', namespace['GEO_EVAL_PROMPT'],
            prompt_runtime.configuration.GEO_EVAL_PROMPT)
    root = args.input_dir.resolve()
    if (root/'attribution/config.json').is_file():
        root = root/'attribution'
    path = root/'config.json'
    saved = json.loads(path.read_text(encoding='utf-8'))
    print('\nSaved config:', path)
    compare('CONFIG prompt vs actual reference prompt', saved.get('prompt'), actual_reference)
    compare('CONFIG probe_prompt vs actual probe prompt', saved.get('probe_prompt'), actual_probe)
    completed = Counter()
    examples = {}
    for sample in sorted(root.iterdir()):
        if not sample.is_dir() or not any(p.is_file() for p in sample.glob('*overlay.*')):
            continue
        reference = sample/'reference.json'
        if not reference.is_file():
            key = 'completed but reference.json missing'
        else:
            text = json.loads(reference.read_text(encoding='utf-8')).get('prompt')
            key = (text == actual_reference, text == saved.get('prompt'), fingerprint(text))
        completed[key] += 1
        examples.setdefault(key, sample.name)
    print('\nCompleted samples (overlay exists):', sum(completed.values()))
    print('Groups: (matches current prompt, matches config prompt, fingerprint)')
    for key, count in completed.items():
        print(f'  {key}: {count}; example={examples[key]}')
    print('\nRead-only audit complete. No files changed and no model loaded.')


if __name__ == '__main__':
    main()
