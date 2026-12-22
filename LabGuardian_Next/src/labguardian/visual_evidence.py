"""Append-only evidence shared by local tools, the reader and board inference."""

from collections import defaultdict
from copy import deepcopy
import json


class EvidenceBook:
    """Record data and provenance separately from the derived hypothesis weights."""

    def __init__(self):
        self.events = []
        self._seen = set()
        self.passive = defaultdict(lambda: defaultdict(list))
        self.poses = defaultdict(list)
        self.passive_revisions = defaultdict(dict)

    def add(self, kind, owner, data, source=None):
        event = {'kind': kind, 'object_id': owner, 'data': data, 'source': source}
        signature = json.dumps(event, sort_keys=True)
        if signature not in self._seen:
            self._seen.add(signature)
            self.events.append(deepcopy(event))

    def add_passive(self, owner, observation):
        revision = tuple((row['view_id'], tuple(row['rect_native']), tuple(map(tuple, row.get('body_points_native', ()))))
                         for row in observation.sources)
        # Active geometry follows the current registration; old measurements remain in the journal.
        if self.passive_revisions.get(owner) != revision:
            self.passive_revisions[owner] = revision
            self.passive[owner].clear()
        fitted = {end['direction']: end['candidates'] for end in observation.proof.get('ends', ())}
        for pin, measurement in observation.ends.items():
            for row in (*measurement['candidates'], *fitted.get(measurement['direction'], ())):
                if row not in self.passive[owner][pin]:
                    self.passive[owner][pin].append(deepcopy(row))
        self.add('passive_measurement', owner, {'primary_view': observation.primary, 'sources': observation.sources,
                                               'fit': observation.proof, 'ends': observation.ends})

    def add_pose(self, owner, proposal, frames, bindings=()):
        if proposal and bindings:
            reading = deepcopy({'proposal': proposal, 'frames': frames, 'bindings': list(bindings)})
            if reading not in self.poses[owner]:
                self.poses[owner].append(reading)
            self.add('package_measurement', owner, reading)

    def record_request(self, request, row):
        frames = [{key: image[key] for key in ('frame', 'sha256', 'content_rgb_sha256', 'marked_sha256')
                   if key in image} for image in request['images']]
        data = {'index': request['index'], 'frames': frames, 'status': row['status'],
                'returned_image_answer': row['dispatched'] and row['delivered'] and 'response_sha256' in row}
        for field in ('current_target', 'candidates_by_pin', 'joint_contact_review', 'comparison',
                      'latest_observation', 'board_review_summary', 'next_observation_options'):
            if field in request:
                data[field] = request[field]
        self.add('observation', row.get('review_target'), data, row.get('response_sha256'))
