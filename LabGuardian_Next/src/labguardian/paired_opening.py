"""Seal and replay the complete multi-stage opening for paired comparisons."""

from hashlib import sha256 as hash_bytes
import json
from pathlib import Path

from .files import read_json, save, sha256
from .provider import Reply


def digest(value):
    return hash_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                  separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def seal_opening(run, opening, registry):
    payload = {'format': 'paired_opening_v1', 'model_config': run.config.get('model_config'),
               'opening': opening, 'registry': registry,
               'original_images': list(run.opening_records),
               'public_calibration': {'views': run.images.views, 'holes': run.images.holes,
                                      'board': run.images.board, 'given_external': run.images.known},
               'runtime': {path.name: sha256(path) for path in sorted(Path(__file__).parent.glob('*.py'))}}
    bundle = {'sha256': digest(payload), 'payload': payload}
    save(run.output / 'OPENING_BUNDLE.json', bundle)
    return bundle


def read_bundle(path):
    bundle = read_json(path)
    if bundle.get('sha256') != digest(bundle.get('payload')):
        raise ValueError('opening bundle checksum mismatch')
    return bundle


def verify_paired_openings(*predictions):
    hashes = [read_bundle(Path(root) / 'OPENING_BUNDLE.json')['sha256'] for root in predictions]
    if not hashes or len(set(hashes)) != 1:
        raise ValueError('paired arms differ in their opening scene, identity evidence, images or runtime')
    return hashes[0]


class OpeningReplayProvider:
    """Reuse a sealed Direct opening without issuing a second opening API call.

    Every regenerated opening request must match exactly. Before the first review
    request, compare the entire opening bundle, not just the S0 scene.
    """

    name = 'paired_opening_replay'

    def __init__(self, source_prediction, review_provider, destination):
        self.source = Path(source_prediction)
        self.destination = Path(destination)
        self.review_provider = review_provider
        seal = read_json(self.source / 'PREDICTION_SEAL.json')
        self.source_seal = sha256(self.source / 'PREDICTION_SEAL.json')
        self.files = seal['files']
        for name in ('RUN.json', 'RESULT.json', 'timeline.json', 'OPENING_BUNDLE.json'):
            self._verify(name)
        config, result = read_json(self.source / 'RUN.json'), read_json(self.source / 'RESULT.json')
        if config['mode'] != 'direct' or not config.get('opening_contacts') or result['status'] != 'finished':
            raise ValueError('shared opening requires a finished Direct donor with opening_contacts enabled')
        self.bundle = read_bundle(self.source / 'OPENING_BUNDLE.json')
        self.rows = [row for row in read_json(self.source / 'timeline.json') if row['stage'] == 'opening']
        self.position = 0
        self.checked = False

    def _verify(self, name):
        if name not in self.files or sha256(self.source / name) != self.files[name]:
            raise ValueError(f'shared opening source was changed: {name}')

    def complete(self, request):
        if request['stage'] != 'opening':
            if self.position != len(self.rows):
                raise ValueError('review started before all shared opening replies were consumed')
            if not self.checked:
                verify_paired_openings(self.source, self.destination)
                self.checked = True
            return self.review_provider.complete(request)
        if self.position >= len(self.rows):
            raise ValueError('this arm asked for an extra opening request')
        row = self.rows[self.position]
        folder = f'round_{row["index"]:03d}'
        self._verify(f'{folder}/request.json')
        if digest(request) != digest(read_json(self.source / folder / 'request.json')):
            raise ValueError('shared opening request differs from its sealed input')
        raw = None
        if row.get('response_sha256'):
            self._verify(f'{folder}/raw_reply.txt')
            raw = (self.source / folder / 'raw_reply.txt').read_bytes()
        self.position += 1
        # Replay is not a newly billed model request. Preserve provenance separately.
        receipt = {'opening_replay': {'source_prediction_seal': self.source_seal,
                                     'source_index': row['index'], 'response_sha256': row.get('response_sha256'),
                                     'source_usage': row.get('original_usage')}}
        for key in ('http_status', 'finish'):
            if key in (row.get('original_usage') or {}):
                receipt[key] = row['original_usage'][key]
        return Reply(raw=raw, dispatched=row['dispatched'], delivered=row['delivered'],
                     error=row.get('provider_error'), receipt=receipt, network_request=False)
