"""Geographic channel with stage-specific prompt; free generation has no fixed explanation prefix."""
import hashlib
from types import SimpleNamespace
import json
from pathlib import Path
from geographiclib.geodesic import Geodesic
import torch
from GeoToken_Weight.sources.v3.coordinate_protocol import COORDINATE_PROMPT, PARSER_ID, parse_coordinate_answer
from GeoToken_Weight.sources.v3.raw.geo_eval import SCALES_KM, decode_answer, write_json
from GeoToken_Weight.sources.v3.geo_scoring import SCORING_ID, score_draw, score_observation
from GeoToken_Weight.sources.v3.raw.records import timestamp
from GeoToken_Weight.sources.v3.targets import Target, token_scores
from GeoRound.prompt_runtime import geographic_settings, matching_reference, geographic_early_stop
from GeoRound.coordinate_generation import generation_kwargs, geographic_answer
FORMULAS = {'distance': 'length/(length+WGS84_distance_km)'}


def draw_seed(seed, phase, key, draw):
    text = f'{seed}:{phase}:{key}:{draw}'.encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:4], 'little')

class CoordinateChannel:

    def __init__(self, args, loaded, space, directory, devices, seed, *, phase='screening', reference=None):
        self.prompt, self.max_new_tokens = geographic_settings(args, phase)
        self.args = args
        self.space, self.devices, self.seed = (space, devices, seed)
        self.phase, self.original_reference = (phase, reference)
        self.directory = Path(directory)
        model, processor, adapter_type = loaded
        self.native = adapter_type(model, processor, space.image, self.prompt, self.max_new_tokens)
        self.native.coordinate_early_stop = geographic_early_stop()
        resolution = getattr(self.native, 'resolution', self.native.original.shape[-2:])
        if self.native.original.shape != space.x.shape or resolution != space.resolution:
            raise ValueError('Coordinate and natural-answer channels must share image preprocessing')
        self.reference = self.target = None
        self.counts = dict(generation_calls=0, generated_tokens=0, tf_forward_calls=0, generation_seconds=0.0, tf_seconds=0.0)

    def snapshot(self):
        return dict(self.counts)

    def since(self, before):
        return {key: value - before[key] for key, value in self.counts.items()}

    @torch.no_grad()
    def generate(self, pixels, sample, phase, key, draw=0):
        seed = draw_seed(self.seed, phase, key, draw)
        started = timestamp(self.devices)
        with torch.random.fork_rng(devices=self.devices):
            torch.manual_seed(seed)
            answer, _ = self.native.generate(pixels)
            marker = self.native.processor.tokenizer.decode(answer['token_ids'][-1:], skip_special_tokens=False, clean_up_tokenization_spaces=False)
            answer = geographic_answer(answer, marker, self.native.coordinate_early_stop)
        self.counts['generation_calls'] += 1
        self.counts['generated_tokens'] += len(answer['token_ids'])
        self.counts['generation_seconds'] += timestamp(self.devices) - started
        return dict(answer, sampling_seed=seed, sampled=sample)

    def initialize_reference(self):
        if self.reference is not None:
            return self.reference
        if self.original_reference is not None:
            tokenizer = self.native.processor.tokenizer

            def parse_original(answer):
                ids = answer.get('token_ids', [])
                marker = tokenizer.decode(ids[-1:], skip_special_tokens=False, clean_up_tokenization_spaces=False) if ids else None
                return parse_coordinate_answer(answer, marker)
            self.reference = matching_reference(self.original_reference, [], self.prompt, parse_original)
        if self.reference is None:
            self.reference = self.generate(self.space.x, False, 'reference', 'X')
        self.reference = dict(self.reference, prompt=self.prompt)
        tokenizer = self.native.processor.tokenizer
        if self.reference['valid']:
            from GeoToken_Weight.coordinate_tokens import coordinate_exclusion
            complete = Target.from_answer(tokenizer, self.reference)
            scope = coordinate_exclusion(tokenizer, complete.tokens, self.reference)
            positions = scope['excluded_coordinate_positions']
            ids = complete.tokens[positions[0]:positions[-1] + 1]
            self.target = Target(ids, [i for i, t in enumerate(ids) if t not in tokenizer.all_special_ids])
        write_json(self.directory / 'geo_reference.json', dict(self.reference, prompt=self.prompt, parser=PARSER_ID, max_new_tokens=self.max_new_tokens, scored_token_ids=self.target.tokens if self.target else [], scored_positions=self.target.positions if self.target else [], scored_text=tokenizer.decode(self.target.tokens) if self.target else None, note='Original answer reused when prompts match; otherwise independent geographic reference'))
        return self.reference

    @torch.no_grad()
    def observe(self, pixels, mode, phase, key):
        reference = self.initialize_reference()
        count = 1
        answers, distances = ([], [])
        for draw in range(count):
            answer = reference if mode == 'distance' and key == 'X' else self.generate(pixels, False, phase, key, draw)
            distance = Geodesic.WGS84.Inverse(*reference['coordinate'], *answer['coordinate'])['s12'] / 1000 if reference['valid'] and answer['valid'] else None
            answers.append(answer)
            distances.append(distance)
            record = dict(phase=phase, condition=key, draw=draw, distance_km=distance, answer=answer)
            if phase == 'evaluation':
                scored = score_draw(answer, distance, reference['valid'], self.args.model, mode, SCALES_KM)
                record.update(geographic_score=scored['score'], score_reason=scored['reason'], scoring=SCORING_ID)
            if phase == 'evaluation':
                raw_distance = distance if distance is not None else 'unavailable'
                print(f"{self.directory.name}: {phase} {key} mode={mode} draw={draw + 1}/{count} d_km={raw_distance} geo_score={scored['score']} reason={scored['reason']} answer={answer['text']!r}", flush=True)
        d = distances[0]
        result = dict(q=sum((max(0.0, 1 - d / r) for r in SCALES_KM)) / len(SCALES_KM) if d is not None else None, valid=d is not None, draws=1, valid_draws=int(d is not None), coverage=float(d is not None), by_radius={})
        observation = dict(result, answers=answers, distance_km=distances[0] if mode == 'distance' else None, distances_km=distances, reference_valid=reference['valid'], mode=mode)
        return score_observation(observation, self.args.model, SCALES_KM) if phase == 'evaluation' else observation
