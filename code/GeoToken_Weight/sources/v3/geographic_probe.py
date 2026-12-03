"""Single-sided proposals; only the scalar geographic signal is configurable."""
import json
from pathlib import Path
import numpy as np
import torch
from GeoToken_Weight.sources.v3.raw.geo_eval import write_json
from GeoToken_Weight.sources.v3.geography import CoordinateChannel, FORMULAS
from GeoToken_Weight.sources.v3.prompts import GEO_PROMPT, probe_prompt
from GeoToken_Weight.sources.v3.raw.records import timestamp
from GeoToken_Weight.sources.v3.raw.representations import project_mask
from GeoToken_Weight.sources.v3.sam_probes import mask_key
from GeoToken_Weight.sources.v3.targets import Target, token_scores

class ProbeEngine:

    def __init__(self, args, loaded, space, reference, directory, devices, with_tf=False):
        self.args, self.space, self.devices = (args, space, devices)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        if not hasattr(space, 'geography'):
            space.geography = CoordinateChannel(args, loaded, space, self.directory, devices, args.seed, reference=dict(reference, prompt=GEO_PROMPT))
        self.channel = space.geography
        self.before = self.channel.snapshot()
        self.geographic_reference = self.channel.initialize_reference()
        self.prompt, self.answer_mode = (probe_prompt(args), 'coordinate')
        self.target = Target.for_attribution(space.teacher.processor.tokenizer, reference,
            getattr(args, 'exclude_coordinate_tokens', False), exclude_first_n_tokens=0) if with_tf else None
        self.cache, self.probabilities = ({}, {})
        self.answer_tf_calls, self.answer_tf_seconds = (0, 0.0)
        write_json(self.directory / 'reference.json', dict(self.geographic_reference, prompt=self.prompt))

    @torch.no_grad()
    def query(self, mask, with_tf=False):
        key = mask_key(mask)
        source = torch.as_tensor(mask, device=self.space.x.device, dtype=torch.float32)[None, None]
        projected = project_mask(source, self.space.x, self.space.resolution, self.space.image.size)
        pixels = self.space.x * (1 - projected) + self.space.b * projected
        if key not in self.cache:
            signal = 'distance'
            observation = self.channel.observe(pixels, signal, 'screening', 'X' if not mask.any() else key)
            distance = observation['distance_km']
            q = self.args.geo_length_km / (self.args.geo_length_km + distance) if distance is not None else observation['q']
            answer = observation['answers'][0]
            result = dict(mask_key=key, actual_area=float(mask.mean()), q=q, valid=q is not None, distance_km=distance, answer=answer, observation=observation, probe_signal=signal)
            self.cache[key] = result
            with (self.directory / 'geographic_scores.jsonl').open('a') as handle:
                handle.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
        if with_tf and key not in self.probabilities:
            started = timestamp(self.devices)
            scores = token_scores(self.space.teacher, pixels, self.target)[self.target.positions]
            self.probabilities[key] = scores.exp().cpu().numpy()
            self.answer_tf_calls += 1
            self.answer_tf_seconds += timestamp(self.devices) - started
        return self.cache[key]

    def endpoints(self):
        shape = (self.space.image.height, self.space.image.width)
        original = self.query(np.zeros(shape, dtype=bool))
        blurred = self.query(np.ones(shape, dtype=bool))
        write_json(self.directory / 'endpoints.json', dict(original=original, blur=blurred, reference_coordinate=self.geographic_reference['coordinate'], prompt=self.prompt, reference_valid=self.geographic_reference['valid'], q=FORMULAS['distance']))
        return (original, blurred)

    def counters(self):
        result = self.channel.since(self.before)
        result['geo_tf_forward_calls'] = result['tf_forward_calls']
        result['tf_forward_calls'] += self.answer_tf_calls
        result['tf_seconds'] += self.answer_tf_seconds
        return result
