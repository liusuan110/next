"""Separate finding a physical instance from matching it in other cameras."""

from collections import defaultdict
from math import ceil, dist, floor
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .electrical import CATALOG, INSTRUMENTS
from .files import sha256
from .focus import FocusPlanner
from .geometry import to_display
from .instance_entries import entry_path_proposals, entry_sheet
from .instance_surfaces import WITNESS, surface_sheets
from .instance_consistency import assess_inventory, identity_competitions
from .instance_recovery import register_observations, merge_observations
from .provisional_opening import acquisition_objects, unknown_pin
from .reader_encoding import decode_model_reply
from .som_grounding import foreground_regions
from .tool_loop_opening import OpeningSchemaError, validate_opening


DISCOVER = """Inventory the board from the three original images. Give each visible component,
probe, and wire one ID. Use a category from catalog. For each instance pick just one view with
a clear body or visible insulation segment and give a coarse box around that feature. Use
left, top, right, bottom in 0–1000 coordinates relative to the actual picture inside the
ruler margins. For crossing wires anchor on a distinctive visible segment. Do not guess a
contact or a hidden body. You may add a short appearance description to distinguish lookalikes.
Off-board instruments and external connections are already registered. For a wire you can
trace to a named margin entry, use that wire's canonical ID, or give its unique public
terminal as "external" (for example "FG1.out") alongside your own ID. The margin entry is
the wire's origin in the frame. Color alone is insufficient to identify a lead.
Return {"objects":[{"id":"R1","category":"resistor","image_id":"obs_01",
"box":[400,520,470,570],"appearance":"left axial resistor"}]} only."""

DISCOVER_CONTACTS = """An optional contacts object inside an individual object can map catalog pin labels to clearly visible hole names.
For an acquisition lead, only pin "2" can be reported. Omitted pins remain unknown."""

MATCH = """Match the already identified instances against the other original images.
A label on an image marks a body or insulation region observed in that image. Search windows
in the context are predictions at several heights. Use visible appearance and nearby objects
to confirm the same physical instance. Each window is in 0–1000 picture coordinates and
is only a guide. If the same instance is clearly outside the window, report the actual box.
Do not repeat the already marked view, guess an obscured instance or infer a contact.
Omit uncertain matches. Return {"matches":[{"id":"R1","image_id":"obs_03",
"box":[500,360,570,415]}]}. Boxes are relative to picture content inside the rulers.
If you use raw image pixels instead, include "box_space":"native" for that box.
If you can now trace a previously unnamed wire to a margin entry, add
"lead_bindings":[{"id":"W1","external":"FG1.out"}]. Only use terminals listed under
acquisition_leads. You can also give a box for a missed acquisition lead under its
canonical ID in matches if you can trace it from the marked entry. Leave blocked or
ambiguous wire paths unresolved."""


_INCOMPLETE_BOX = re.compile(r'((?<!\\)"box"\s*:\s*\[\s*\d+(?:\s*,\s*\d+){3})\s*,\s*("box_space"\s*:)')
_MATCH_ARRAY_START = re.compile(r'^\s*(?:```(?:json)?\s*)?\{\s*"matches"\s*:\s*\[', re.I)


def _complete_match_rows(text):
    """Recover independently parseable rows from a damaged top-level matches array."""
    if not (array := _MATCH_ARRAY_START.match(text)):
        return []
    rows, depth, start, quoted, escaped = [], 0, None, False, False
    for index in range(array.end(), len(text)):
        char = text[index]
        if quoted:
            if escaped:
                escaped = False
            elif char == '\\':
                escaped = True
            elif char == '"':
                quoted = False
        elif char == '"':
            quoted = True
        elif char == '{':
            if depth == 0:
                start = index
            depth += 1
        elif char == '}':
            if depth == 0:
                break
            depth -= 1
            if depth == 0:
                try:
                    rows.append(decode_model_reply(text[start:index + 1]))
                except ValueError:
                    continue
        elif depth == 0 and not (char.isspace() or char == ','):
            break
    return rows


def decode_matching_reply(raw):
    """Repair a missing box bracket or salvage independent rows without inventing coordinates."""
    try:
        return decode_model_reply(raw), None, None
    except ValueError as error:
        text = raw.decode('utf-8', errors='replace') if isinstance(raw, bytes) else raw
        if not isinstance(text, str):
            raise
        adjusted = _INCOMPLETE_BOX.sub(r'\1], \2', text)
        if adjusted != text:
            try:
                return decode_model_reply(adjusted), str(error), 'box_bracket'
            except ValueError:
                pass
        return {'matches': _complete_match_rows(adjusted)}, str(error), 'complete_rows_only'


def _normalized_box(value, frame):
    x0, y0, x1, y1 = frame['rect_native']
    left, top, right, bottom = value
    return [x0 + left * (x1 - x0) / 1000, y0 + top * (y1 - y0) / 1000,
            x0 + right * (x1 - x0) / 1000, y0 + bottom * (y1 - y0) / 1000]


def _center_in(box, window):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return window[0] <= x <= window[2] and window[1] <= y <= window[3]


def _box(value, frame, *, space=None, window=None):
    if (not isinstance(value, list) or len(value) != 4 or any(type(n) is not int for n in value)
            or not (0 <= value[0] < value[2] and 0 <= value[1] < value[3])):
        raise OpeningSchemaError('box must contain four ordered nonnegative integers')
    if space not in (None, 'normalized', 'native'):
        raise OpeningSchemaError('box_space must be normalized or native')
    x0, y0, x1, y1 = frame['rect_native']
    native = x0 <= value[0] < value[2] <= x1 and y0 <= value[1] < value[3] <= y1
    scaled = value[2] <= 1000 and value[3] <= 1000
    if space == 'native':
        if not native:
            raise OpeningSchemaError('native box is outside the original image')
        return value, 'native'
    if not scaled:
        if space is None and native:
            return value, 'native_outside_normalized_range'
        raise OpeningSchemaError('box is outside the declared coordinate range')
    normalized = _normalized_box(value, frame)
    if space is None and native and window:
        guide = _normalized_box(window, frame)
        if _center_in(value, guide) and not _center_in(normalized, guide):
            return value, 'native_in_registered_search_window'
    return normalized, 'normalized'


def _region_key(region):
    return region['image_id'], tuple(region['rect_native'])


def _overlap_ratio(first, second):
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    overlap = (max(0, min(first[2], second[2]) - max(first[0], second[0]))
               * max(0, min(first[3], second[3]) - max(first[1], second[1])))
    return overlap / (first_area + second_area - overlap)


class InstanceOpening:
    def __init__(self, state, originals, records, config):
        self.state = state
        self.originals = originals
        self.records = records
        self.config = config
        self.frames = {item.frame['observation']: item.frame for item in originals}
        self.instances = {}
        self.anchors = {}
        self.matches = {}
        self.windows = {}
        self.aliases = {}
        self.surface_candidates = {}
        self.surfaces = {}
        self.automatic_surfaces = {}
        self.entry_choices = {}
        self.entry_paths = []
        self.recheck_frames = {}
        self.rechecked_ids = []
        self.recovery = config.get('recovery_policy') == 'evidence_v2'
        self.discovery_issues = []
        self.discovery_normalizations = []
        self.identity_merges = []
        self.initial_contact_disputes = set()
        self._surface_menu_ready = False
        self._surface_witness_seen = False
        self.surface_generation = 0
        self.surface_menu_history = []
        self.identity_repair_history = []
        self.identity_alerts = {}
        self.assignments = {}
        self.coordinate_batches = []
        self.physical_inventory = []
        self.association_candidates = []
        self.identity_repair_changed = False
        self._identity_repair_requests = 0
        self._identity_repair_targets = set()
        self._surface_regeneration_targets = set()
        self.given = acquisition_objects(state.images.known)
        self.leads = {ident: fixed['1'] for ident, (kind, fixed) in self.given.items()
                      if kind == 'wire' and '1' in fixed}

    def discovery_request(self, index, *, error=None, overview_only=False):
        if getattr(self.state.images, 'single_photo', False):
            prompt = ('Inventory the physical components and each jumper wire visible in the single photograph '
                      'obs_01. Report one tight box per body or insulated wire. Exclude metal pins from body boxes. '
                      'Coordinates are integers [left,top,right,bottom], normalized to 0..1000 on the photo '
                      'inside the rulers. Do not infer an expected circuit or report holes yet. Return only '
                      '{"objects":[{"id":"R1","category":"resistor","image_id":"obs_01","box":[100,300,190,340]}]}. '
                      'Use distinct IDs and the categories from the catalog.')
            if error:
                prompt += f' Return a corrected full inventory. Previous error: {error}'
            return self._request(index, 'discover', prompt, self.records,
                                 catalog={k:v for k,v in CATALOG.items() if k not in INSTRUMENTS})
        prompt = DISCOVER
        if not (self.recovery and self.config.get('opening_contacts')):
            prompt += '\n' + DISCOVER_CONTACTS
        prompt += '\nAllowed categories: ' + ', '.join(sorted(CATALOG)) + '.'
        records = self.records
        context = {}
        if overview_only:
            overview = FocusPlanner(self.state.images).top
            records = tuple(record for record in records if record['frame']['view_id'] == overview)
            image_id = records[0]['frame']['observation']
            context['discovery_scope'] = 'overhead_only'
            prompt = (
                f'List the components, probes and wires clearly visible in the single overhead image {image_id}. '
                'Use one ID per object and one coarse box around its body or visible insulation. Coordinates are '
                'integers from 0 to 1000 relative to the picture inside the rulers. Use a category from catalog. '
                'For an external wire, give its public terminal as external only when you can follow its line '
                'from the named frame entry. The next stage handles other views. Answer only with this JSON shape: '
                f'{{"objects":[{{"id":"R1","category":"resistor","image_id":"{image_id}",'
                '"box":[400,520,470,570]}]}. Do not include pin holes, alternatives or an explanation.'
            )
        elif self.recovery:
            prompt += ('\nUse the overhead image to establish the object list. The other two images show the SAME board, '
                       'not additional copies of its components. Reuse the same ID across cameras. '
                       'Do not report contacts during discovery; this step only identifies physical bodies. '
                       'For public wires, give external separately from the box, for example '
                       '{"id":"input","category":"wire","external":"FG1.out","image_id":"obs_01",'
                       '"box":[100,200,300,220]}. Never count the same wire again in another camera.')
            if error:
                context['retained_inventory'] = [{'id': ident, 'category': obj['category'],
                                                   'anchor': self.anchors[ident]}
                                                  for ident, obj in self.instances.items()]
                prompt += ('\nValid observations are already retained. Return only corrected or missing observations '
                           'for the listed errors. Do not repeat the full inventory.')
        if error:
            prompt += f'\nCorrect the previous inventory error: {error}.'
            if not self.recovery and not overview_only:
                prompt += ' Return the full inventory.'
        return self._request(index, 'discover', prompt, records, catalog=CATALOG,
                             given_external=self.state.images.known, **context)

    def _coordinate_batch(self, value, field):
        """Infer the convention of ONE reply. Never propagate it to crops or another call."""
        if (not self.config.get('evidence_graph') or self.config.get('mode') == 'fixed'
                or not isinstance(value, dict)):
            return value
        rows = value.get(field)
        if not isinstance(rows, list):
            return value
        eligible, votes, reordered = [], set(), []
        rows = list(rows)
        for i, row in enumerate(rows):
            if not isinstance(row, dict):
                continue
            image, box = row.get('image_id'), row.get('box')
            if not isinstance(image, str) or image not in self.frames or image in self.recheck_frames:
                continue
            frame = self.frames[image]
            if tuple(frame['rect_native'][:2]) != (0, 0):
                continue
            # Diagonal wires are sometimes returned as two opposite corners in tracing order.
            if (field == 'objects' and row.get('category') == 'wire' and isinstance(box, list)
                    and len(box) == 4 and all(type(n) is int for n in box)
                    and box[0] != box[2] and box[1] != box[3] and (box[0] > box[2] or box[1] > box[3])):
                x, y, r, b = box
                box = [min(x, r), min(y, b), max(x, r), max(y, b)]
                rows[i] = {**row, 'box': box}
                reordered.append(i)
            if 'box_space' in row:
                continue
            try:
                _box(box, frame, space='native')
            except OpeningSchemaError:
                continue
            eligible.append(i)
            if max(box) > 1000:
                votes.add((image, tuple(box)))
        # A single outlier may be an ordinary bad coordinate.
        if reordered:
            value = {**value, field: rows}
            self.coordinate_batches.append(dict(field=field, reordered_corners=reordered))
        if len(votes) < 2:
            return value
        changed = list(rows)
        for i in eligible:
            changed[i] = {**rows[i], 'box_space': 'native'}
        self.coordinate_batches.append(dict(field=field, space='native', votes=len(votes), rows=eligible))
        return {**value, field: changed}

    def discover_recoverable(self, value, *, retain=False, allowed_images=None):
        value = self._coordinate_batch(value, 'objects')
        return register_observations(self, value, retain=retain, allowed_images=allowed_images)

    def missing_body_views(self):
        views = defaultdict(set)
        for ident, region in self.observed():
            views[ident].add(region['image_id'])
        return [ident for ident, obj in self.instances.items()
                if ident not in self.given and len(views[ident]) < 2]

    def identity_readiness(self):
        if getattr(self.state.images, 'single_photo', False):
            return [dict(object_id=ident, observed_views=['obs_01'], status='single_view_only',
                         physical_identity_verified=False) for ident in self.anchors]
        checks = {row['object_id']: row for row in self.identity_consistency()['objects']} if self.recovery else {}
        return [{'object_id': ident,
                 'observed_views': sorted({region['image_id'] for owner, region in self.observed() if owner == ident}),
                 'surface_views': sorted(image for owner, image in self.surfaces if owner == ident),
                 'status': 'two_view_surfaces_recorded' if sum(owner == ident for owner, _ in self.surfaces) >= 2
                           else 'insufficient_surface_views',
                 **({'registration_basis': self.assignments[ident]['basis']} if ident in self.assignments else {}),
                 **({'consistency_status': checks[ident]['status'], 'needs_repair': checks[ident]['needs_repair'],
                     'physical_identity_verified': False} if ident in checks else {})}
                for ident in self.instances if ident not in self.given]

    def identity_consistency(self):
        return assess_inventory(self)

    def note_identity_competition(self):
        current = identity_competitions(self)
        for row in current:
            key = tuple(row['objects'])
            history = self.identity_alerts.setdefault(key, {'objects': row['objects'], 'history': []})
            if row not in history['history']:
                history['history'].append(row)
            history.update(views=sorted({view for old in history['history'] for view in old['views']}),
                           corroborated=any(old['eligible_for_model_confirmed_merge'] for old in history['history']))
        return current

    def identity_repair_request(self, index, *, max_attempts=1):
        """Offer a bounded visual relocalization, without rejecting or deleting evidence."""
        if type(max_attempts) is not int or not 0 <= max_attempts <= 2:
            raise ValueError('identity repair allows at most two bounded requests')
        if not self.recovery or self._identity_repair_requests >= max_attempts:
            return None
        checks = self.identity_consistency()
        competing = self.note_identity_competition() if self.config.get('global_review') else []
        targets = [row for row in checks['objects'] if row['needs_repair']]
        if not targets:
            return None
        self._identity_repair_requests += 1
        self._identity_repair_targets = {row['object_id'] for row in targets}
        regions = [{'id': ident, **region} for ident, region in self.observed()
                   if ident in self._identity_repair_targets]
        prompt = (
            'Recheck the SAME physical objects in the original images. The reported geometry and overlapping '
            'regions are warnings, not proof that a view is wrong. Height, parallax and occlusion can change the '
            'visible surface; wire segments need not be the same segment in every camera. Inspect appearance, '
            'orientation and nearby competing objects. Keep existing IDs and categories. Do not merge objects, '
            'delete views or report contacts. If an existing box names a different body, explicitly relocate it '
            'to the target body only when you can see that target. You may also locate that target in a missing '
            'original view. Return replace_regions with id, image_id and box in 0-1000 original picture '
            'coordinates, or box_space="native" with native pixel integers. Replacements are recorded with '
            'their previous regions. If a box is correct but its old surface menu had no usable pair, list its '
            'ID in regenerate_surfaces to request a wider newly segmented local menu. Never select a wrong '
            'body just to supply two views. Use uncertain with id and reason when occluded or ambiguous; '
            'that retains the evidence and unresolved status. Return only '
            '{"replace_regions":[],"regenerate_surfaces":[],"uncertain":[{"id":"R1","reason":"..."}]}.'
        )
        if self.config.get('global_review'):
            prompt = prompt.replace('Keep existing IDs and categories. Do not merge objects, '
                                    'delete views or report contacts.', 'Keep existing categories and do not '
                                    'delete views or report contacts.')
            prompt += (' If two IDs visibly denote the same physical body in at least two images, '
                       'you may include merge_ids mapping the duplicate ID to the retained ID. Confirm '
                       'matching surface marks, shape and orientation. Overlap alone can be occlusion.')
        return self._request(index, 'identity_repair', prompt,
                             self.decorate(f'identity_repair_{self._identity_repair_requests}'),
                             identity_consistency=targets, registered_regions=regions,
                             repair_attempt=self._identity_repair_requests,
                             **({'identity_competition': competing} if self.config.get('global_review') else {}))

    def repair_identity(self, value):
        """Accept only explicit model region changes; preserve old evidence in history."""
        value = self._coordinate_batch(value, 'replace_regions')
        fields = {'replace_regions', 'regenerate_surfaces', 'uncertain'}
        global_review = self.config.get('global_review')
        if (not isinstance(value, dict) or value.keys() - fields
                or any(not isinstance(value.get(key, []), list) for key in fields)):
            if not (global_review and isinstance(value, dict) and 'merge_ids' in value):
                raise OpeningSchemaError('identity repair needs replace_regions, regenerate_surfaces and uncertain arrays')
            edits = {key: item for key, item in value.items() if key != 'merge_ids'}
            if edits.keys() - fields or any(not isinstance(edits.get(key, []), list) for key in fields):
                raise OpeningSchemaError('identity repair needs replace_regions, regenerate_surfaces and uncertain arrays')
        if not self.recovery or not self._identity_repair_targets:
            raise OpeningSchemaError('identity repair requires a pending evidence_v2 repair request')
        if self.state.current is not None:
            raise OpeningSchemaError('identity repair is only allowed before S0')
        self.identity_repair_changed = False
        errors, seen = [], set()
        if global_review:
            self.note_identity_competition()
        limit = len(self._identity_repair_targets) * len(self.frames)
        replacements = value.get('replace_regions', [])
        if len(replacements) > limit:
            raise OpeningSchemaError('identity repair exceeds one replacement per target and original view')
        for row in replacements:
            try:
                if (not isinstance(row, dict) or not {'id', 'image_id', 'box'} <= row.keys()
                        or row.keys() - {'id', 'image_id', 'box', 'box_space'}):
                    raise OpeningSchemaError('replacement needs id, image_id and box')
                ident, image = row['id'], row['image_id']
                if not isinstance(ident, str) or ident not in self._identity_repair_targets:
                    raise OpeningSchemaError('replacement must name a requested repair object')
                if not isinstance(image, str) or image not in self.frames or (ident, image) in seen:
                    raise OpeningSchemaError('replacement must name one distinct original view per object')
                seen.add((ident, image))
                region = self._region({**row, 'box_space': row.get('box_space', 'normalized')}, ident)
                if any(owner != ident and _region_key(other) == _region_key(region)
                       for owner, other in self.observed()):
                    raise OpeningSchemaError('replacement repeats another registered body; keep identity uncertain')
                anchor = self.anchors[ident]
                prior = anchor if image == anchor['image_id'] else self.matches.get((ident, image))
                if prior and _region_key(prior) == _region_key(region):
                    continue
                if image == anchor['image_id']:
                    self.anchors[ident] = region
                else:
                    self.matches[ident, image] = region
                # A model explicitly moved this region. Its old surface marks no longer
                # witness the replacement; keep both in the repair receipt, not the scene.
                old_surface = self.surfaces.pop((ident, image), None)
                self.automatic_surfaces.pop((ident, image), None)
                self.identity_repair_history.append({'object_id': ident, 'image_id': image,
                    'action': 'replace_region', 'previous_region': prior, 'replacement_region': region,
                    'previous_surface': old_surface, 'basis': 'model_explicit_relocalization'})
                self._surface_regeneration_targets.add(ident)
                self.identity_repair_changed = True
            except (OpeningSchemaError, KeyError, TypeError) as exc:
                errors.append(str(exc))
        for ident in value.get('regenerate_surfaces', []):
            if not isinstance(ident, str) or ident not in self._identity_repair_targets:
                errors.append('surface regeneration must name a requested repair object')
                continue
            self._surface_regeneration_targets.add(ident)
            self.identity_repair_changed = True
            self.identity_repair_history.append({'object_id': ident, 'action': 'regenerate_surfaces',
                                                 'basis': 'model_requested_new_local_candidates'})
        for row in value.get('uncertain', []):
            if (not isinstance(row, dict) or row.keys() != {'id', 'reason'}
                    or not isinstance(row['id'], str) or row['id'] not in self._identity_repair_targets
                    or not isinstance(row['reason'], str) or not row['reason'].strip()):
                errors.append('uncertain needs a requested object id and nonempty reason')
                continue
            self.identity_repair_history.append({'object_id': row['id'], 'action': 'uncertain',
                                                 'reason': row['reason']})
        if global_review:
            pairs = {frozenset(row['objects']) for row in self.note_identity_competition()
                     if row['eligible_for_model_confirmed_merge']
                     and set(row['objects']) <= self._identity_repair_targets}
            errors += merge_observations(self, value.get('merge_ids', {}), corroborated=pairs)
        self._identity_repair_targets.clear()
        return errors

    def _request(self, index, task, prompt, records, **context):
        return {'index': index, 'stage': 'opening', 'agent_architecture': 'tool_loop_v1',
                'instance_opening_task': task, 'prompt': prompt, 'images': list(records),
                'model_config': self.config.get('model_config'), **context}

    def discover(self, value, *, supplement=False):
        if isinstance(value, dict) and value.get('contacts') == {}:
            value = {key: row for key, row in value.items() if key != 'contacts'}
        if not isinstance(value, dict) or set(value) != {'objects'} or not isinstance(value['objects'], list):
            raise OpeningSchemaError('expected an objects array')
        instances = dict(self.instances) if supplement else {}
        anchors = dict(self.anchors) if supplement else {}
        aliases = dict(self.aliases) if supplement else {}
        labels = set(instances) | aliases.keys() | (self.given.keys() if supplement else set())
        for row in value['objects']:
            if (not isinstance(row, dict) or not {'id', 'category', 'image_id', 'box'} <= row.keys()
                    or row.keys() - {'id', 'category', 'image_id', 'box', 'box_space', 'appearance', 'contacts', 'external'}):
                raise OpeningSchemaError('each object needs id, category, image_id and box')
            ident, category = row['id'], row['category']
            if (not isinstance(ident, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,31}', ident)
                    or ident in labels):
                raise OpeningSchemaError('object IDs must be distinct simple labels')
            labels.add(ident)
            if not isinstance(category, str) or category not in CATALOG or category in INSTRUMENTS:
                raise OpeningSchemaError(f'{ident}: use a catalog category for an object visible on the board')
            if supplement and ('external' in row or 'contacts' in row):
                raise OpeningSchemaError(f'{ident}: density recheck adds visible objects without connections')
            if 'external' in row:
                canonical = self.lead_owner(ident, category, row['external'])
                if canonical != ident:
                    aliases[ident] = canonical
                    ident = canonical
            if ident in instances:
                raise OpeningSchemaError(f'{ident}: multiple objects claim the same acquisition identity')
            if ident in self.given and self.given[ident][0] != category:
                raise OpeningSchemaError(f'{ident}: category conflicts with the given acquisition identity')
            contacts = row.get('contacts', {})
            roles = ('2',) if ident in self.given else CATALOG[category]
            if (not isinstance(contacts, dict) or contacts.keys() - set(roles)
                    or any(not isinstance(hole, str) or hole not in self.state.images.board for hole in contacts.values())):
                raise OpeningSchemaError(f'{ident}: contacts need valid pin labels and calibrated hole names')
            display = self._region(row)
            if any(_region_key(display) == _region_key(region) for region in anchors.values()):
                raise OpeningSchemaError('distinct objects cannot claim the same anchor box in one image')
            if supplement and any(self.instances[owner]['category'] == category
                                  and region['image_id'] == display['image_id']
                                  and _overlap_ratio(region['rect_native'], display['rect_native']) > .62
                                  for owner, region in self.observed() if owner in self.instances):
                raise OpeningSchemaError(f'{ident}: overlaps a registered object in the same view')
            obj = {'id': ident, 'category': category, 'pins': [
                {'label': pin, 'hole': contacts[pin], 'connection_state': 'board_contact'}
                if pin in contacts else unknown_pin(pin) for pin in roles]}
            if category == 'ic':
                obj['package'] = 'DIP8'
            if appearance := row.get('appearance'):
                if not isinstance(appearance, str) or len(appearance) > 140:
                    raise OpeningSchemaError(f'{ident}: appearance must be a short string')
                obj['description'] = appearance
            instances[ident] = obj
            anchors[ident] = display
        self.instances, self.anchors, self.aliases = instances, anchors, aliases

    def lead_owner(self, ident, category, external):
        owners = [lead for lead, terminal in self.leads.items() if terminal == external]
        if (category != 'wire' or len(owners) != 1 or not isinstance(external, str)
                or (ident in self.given and ident != owners[0])):
            raise OpeningSchemaError(f'{ident}: external must be a unique public wire terminal, got {external!r}')
        return owners[0]

    def _region(self, row, ident=None):
        image = row['image_id']
        if not isinstance(image, str):
            raise OpeningSchemaError('image_id must name a delivered original')
        if image in self.recheck_frames:
            frame, original = self.recheck_frames[image]
            if row.get('box_space') == 'native':
                raise OpeningSchemaError('use normalized coordinates for a recheck crop')
            box, _ = _box(row['box'], frame, space='normalized')
            return {'image_id': original, 'box': row['box'], 'rect_native': box, 'box_basis': 'normalized_recheck_crop'}
        if image not in self.frames:
            raise OpeningSchemaError('image_id must name a delivered original')
        box, basis = _box(row['box'], self.frames[image], space=row.get('box_space'), window=self.windows.get(ident, {}).get(image))
        return {'image_id': image, 'box': row['box'], 'rect_native': box, 'box_basis': basis}

    def dense_recheck_request(self, index):
        if len(self.anchors) < 12 or self.config.get('dense_recheck', True) is False:
            return None
        images = self.state.images
        planner = FocusPlanner(images)
        top = next(item.frame for item in self.originals if item.frame['view_id'] == planner.top)
        original = top['observation']
        pitch = planner.pitches[planner.top]
        overhead = [(self.instances[ident]['category'], row['rect_native']) for ident, row in self.observed()
                    if row['image_id'] == original and ident in self.instances]
        projected = [hole['xy'] for hole in images.projected[planner.top]]
        with Image.open(images.sources[planner.top][0]) as photo:
            marks, _ = foreground_regions(np.asarray(photo.convert('RGB')), images.projected[planner.top])
        candidates = []
        for mark in marks:
            left, upper, right, lower = mark['rect_native']
            width, height = right - left, lower - upper
            if min(width, height) < .65 * pitch or max(width, height) > 3.8 * pitch:
                continue
            center = ((left + right) / 2, (upper + lower) / 2)
            if min(dist(center, xy) for xy in projected) > 1.5 * pitch:
                continue
            if any(category not in ('wire', 'scope_probe') and _center_in(mark['rect_native'], box)
                   for category, box in overhead):
                continue
            neighbors = sum(dist(center, ((a + c) / 2, (b + d) / 2)) <= 5 * pitch
                            for _, (a, b, c, d) in overhead)
            if neighbors:
                candidates.append((min(width, height) / pitch + .18 * min(neighbors, 8), center))
        centers = []
        for _, center in sorted(candidates, reverse=True):
            if all(dist(center, other) > 4 * pitch for other in centers):
                centers.append(center)
            if len(centers) == 4:
                break
        if not centers:
            return None
        records = list(self.decorate('instance_density_context'))
        for number, (x, y) in enumerate(centers, 1):
            radius = 3.8 * pitch
            rect = [max(0, floor(x - radius)), max(0, floor(y - radius)),
                    min(top['rect_native'][2], ceil(x + radius)), min(top['rect_native'][3], ceil(y + radius))]
            name = f'dense_{index:03}_{number}'
            crop = images.render(name, planner.top, rect, 2, compact=True)
            self.recheck_frames[name] = crop.frame, original
            records.append(crop.record())
        prompt = ('Recheck the marked inventory against the original images and the dense close-ups. Add only '
                  'distinct physical bodies the inventory missed, especially flat-faced black packages between '
                  'crossing wires. A highlighted crop is a search area, not a component proposal. Never turn '
                  'part of a wire into a component. Use one newly assigned ID per object and add a match in a '
                  'different original camera if clearly visible. Use 0–1000 boxes relative to the named image, '
                  'which can be an original or a dense crop. Use catalog categories. Return '
                  '{"objects":[{"id":"extra1","category":"npn","image_id":"obs_01","box":[100,200,150,250]}],'
                  '"matches":[{"id":"extra1","image_id":"obs_02","box":[100,200,150,250]}]}. '
                  'If nothing is missing return empty arrays. Do not report contacts or edit existing IDs.')
        return self._request(index, 'dense_recheck', prompt, records, catalog=CATALOG)

    def add_dense_recheck(self, value):
        if (not isinstance(value, dict) or set(value) != {'objects', 'matches'}
                or not all(isinstance(value[key], list) for key in value)):
            raise OpeningSchemaError('dense recheck requires an objects and matches array')
        errors = []
        before = set(self.anchors)
        for row in value['objects'][:6]:
            try:
                if isinstance(row, dict) and row.get('pins') == []:
                    row = {key: item for key, item in row.items() if key != 'pins'}
                self.discover({'objects': [row]}, supplement=True)
            except OpeningSchemaError as error:
                errors.append(str(error))
        added = [ident for ident in self.anchors if ident not in before]
        self.rechecked_ids.extend(added)
        matches = [row for row in value['matches'] if isinstance(row, dict) and row.get('id') in added]
        return errors + self.match({'matches': matches}, retain=True)

    def overhead_image_id(self):
        view = FocusPlanner(self.state.images).top
        return next(image for image, frame in self.frames.items() if frame['view_id'] == view)

    def matching_request(self, index, *, error=None, target_image=None):
        planner = FocusPlanner(self.state.images)
        reference_image = self.overhead_image_id() if target_image is not None else None
        if target_image is not None and (target_image not in self.frames or target_image == reference_image):
            raise ValueError('target_image must name an original side view')
        targets = []
        for ident, anchor in self.anchors.items():
            image = anchor['image_id']
            if reference_image is not None and image != reference_image:
                continue
            left, top, right, bottom = anchor['rect_native']
            points = [[x, y] for x in (left, (left + right) / 2, right)
                      for y in (top, (top + bottom) / 2, bottom)]
            windows = {}
            for other, frame in self.frames.items():
                if other == image or (target_image is not None and other != target_image):
                    continue
                view = frame['view_id']
                bands = planner.bands(self.frames[image]['view_id'], view, points)
                if visible := [xy for band in bands for xy in band]:
                    width, height = self.state.images.views[view]['width'], self.state.images.views[view]['height']
                    xs, ys = zip(*visible)
                    pad = 1.25 * planner.pitches[view]
                    windows[other] = [max(0, floor((min(xs) - pad) * 1000 / width)),
                                      max(0, floor((min(ys) - pad) * 1000 / height)),
                                      min(1000, ceil((max(xs) + pad) * 1000 / width)),
                                      min(1000, ceil((max(ys) + pad) * 1000 / height))]
            if target_image is None:
                self.windows[ident] = windows
            else:
                self.windows.setdefault(ident, {}).update(windows)
            obj = self.instances[ident]
            pending = {view: box for view, box in windows.items() if (ident, view) not in self.matches} if error else windows
            if not error or pending:
                targets.append({'id': ident, 'category': obj['category'], 'appearance': obj.get('description'),
                                'anchor_image': image, 'search_windows': pending})
        if target_image is not None:
            prompt = (
                f'Match the marked objects in {reference_image} with the same objects in {target_image}. '
                f'Return boxes only in {target_image} and keep the listed IDs. Use the projected search windows '
                'to find each body or wire, then check the visible appearance and other objects nearby. '
                'If a body is hidden or cannot be matched, omit it. Use four integers from 0 to 1000 relative '
                'to the picture inside the rulers. Include lead_bindings only for a wire visibly traced from '
                'a labeled frame entry. Do not report contacts or merge IDs. Return only JSON in this shape: '
                f'{{"matches":[{{"id":"R1","image_id":"{target_image}","box":[500,360,570,415]}}]}}.'
            )
            records = self.decorate(f'instance_match_side_{target_image}')
            records = [record for record in records if record['frame']['observation'] in (reference_image, target_image)]
            return self._request(index, 'match', prompt, records, targets=targets, acquisition_leads=self.leads,
                                 match_scope='single_side', match_reference_image=reference_image,
                                 match_target_image=target_image)
        prompt = MATCH
        if self.recovery:
            prompt += ('\nIDs are physical instances, not per-camera detections. If two existing IDs are '
                       'certainly the same physical object seen in different cameras, include '
                       '"merge_ids":{"duplicate_id":"retained_id"}. Different bodies visible together '
                       'must remain separate. Never merge based only on matching color or category. '
                       'Complete a second visible body view for every target under identity_needs_views.')
        if error:
            prompt += ('\nRepair the preceding format error. Previously accepted boxes are retained. Return only '
                       'remaining visible matches and any verified lead bindings. Every box has four integers '
                       'and closes with ] before the next field. Return an empty matches array if none are supported.')
        return self._request(index, 'match', prompt, self.decorate('instance_match_repair' if error else 'instance_anchors'),
                             targets=targets, acquisition_leads=self.leads,
                             **({'identity_needs_views': self.missing_body_views()} if self.recovery else {}),
                             **({'match_repair_error': error} if error else {}))

    def match(self, value, *, retain=False, target_image=None):
        value = self._coordinate_batch(value, 'matches')
        fields = {'matches', 'lead_bindings'} | ({'merge_ids'} if self.recovery and target_image is None else set())
        if (not isinstance(value, dict) or set(value) - fields
                or not isinstance(value.get('matches'), list)
                or not isinstance(value.get('lead_bindings', []), list)):
            raise OpeningSchemaError('expected a matches array')
        errors = merge_observations(self, value.get('merge_ids', {}),
                                    corroborated=set() if self.config.get('global_review') else None) if self.recovery else []
        errors += self.bind_leads(value.get('lead_bindings', []))
        retain = retain or self.recovery
        matches = {}
        for index, row in enumerate(value['matches']):
            try:
                if (not isinstance(row, dict) or not {'id', 'image_id', 'box'} <= row.keys()
                        or row.keys() - {'id', 'image_id', 'box', 'box_space'}):
                    raise OpeningSchemaError('each match needs id, image_id and box')
                if target_image is not None and row['image_id'] != target_image:
                    raise OpeningSchemaError(f'match.image_id must name the requested side view {target_image}')
                ident = row['id']
                if not isinstance(ident, str):
                    raise OpeningSchemaError('match.id must be a string')
                ident = self.aliases.get(ident, ident)
                if ident not in self.anchors and ident not in self.leads:
                    raise OpeningSchemaError('match.id must refer to a discovered instance or a public lead')
                region = self._region(row, ident)
                image = region['image_id']
                if self.config.get('evidence_graph'):
                    association = {'object_id': ident, **region}
                    if association not in self.association_candidates:
                        self.association_candidates.append(association)
                if image == self.anchors.get(ident, {}).get('image_id'):
                    if self.recovery and _region_key(region) == _region_key(self.anchors[ident]):
                        continue
                    raise OpeningSchemaError(f'{ident}/{image} is the source anchor')
                if any(_region_key(region) == _region_key(anchor) for anchor in self.anchors.values()):
                    raise OpeningSchemaError(f'{ident}/{image} repeats another source anchor')
                matches.setdefault((ident, image), []).append(region)
            except OpeningSchemaError as exc:
                errors.append(f'matches[{index}]: {exc}')
        self.matches = dict(self.matches) if retain else {}
        retained_keys = {_region_key(region): pair for pair, region in self.matches.items()}
        for (ident, image), regions in matches.items():
            region = regions[0]
            native_key = _region_key(region)
            pair = (ident, image)
            if pair in self.matches and _region_key(self.matches[pair]) != native_key:
                errors.append(f'{ident}/{image}: retained earlier accepted box')
                continue
            if native_key in retained_keys and retained_keys[native_key] != pair:
                errors.append(f'{ident}/{image}: repeats a retained box for another object')
                continue
            if any(_region_key(candidate) != native_key for candidate in regions[1:]) or any(
                    native_key == _region_key(candidate) for key, other in matches.items() if key != (ident, image)
                    for candidate in other):
                errors.append(f'{ident}/{image}: conflicting instance boxes, view left unresolved')
                continue
            self.matches[ident, image] = region
        return errors

    def bind_leads(self, rows):
        proposals, errors = set(), []
        for index, row in enumerate(rows):
            try:
                if not isinstance(row, dict) or set(row) != {'id', 'external'} or not isinstance(row['id'], str):
                    raise OpeningSchemaError('each binding needs id and external')
                ident = row['id']
                if (lead := self.aliases.get(ident, ident)) in self.leads:
                    self.lead_owner(lead, 'wire', row['external'])
                    continue
                if ident not in self.anchors or ident in self.given:
                    raise OpeningSchemaError(f'{ident}: binding requires an unnamed acquisition wire')
                canonical = self.lead_owner(ident, self.instances[ident]['category'], row['external'])
                if canonical in self.anchors:
                    raise OpeningSchemaError(f'{canonical}: already has a distinct observation')
                proposals.add((ident, canonical))
            except OpeningSchemaError as exc:
                errors.append(f'lead_bindings[{index}]: {exc}')
        for ident, canonical in sorted(proposals):
            if sum(src == ident or dst == canonical for src, dst in proposals) > 1:
                errors.append(f'{ident}/{canonical}: competing wire identities, binding withheld')
                continue
            obj = self.instances.pop(ident)
            holes = {pin['hole'] for pin in obj['pins'] if pin['hole'] is not None}
            pin = unknown_pin('2')
            if len(holes) == 1:
                pin.update(hole=holes.pop(), connection_state='board_contact')
            self.instances[canonical] = {**obj, 'id': canonical, 'pins': [pin]}
            self.anchors[canonical] = self.anchors.pop(ident)
            self.windows[canonical] = self.windows.pop(ident, {})
            for table in (self.matches, self.surfaces):
                for owner, image in list(table):
                    if owner == ident:
                        table[canonical, image] = table.pop((owner, image))
            self.aliases[ident] = canonical
        return errors

    def witness_request(self, index, *, regenerate=False):
        observations = list(self.observed())
        if regenerate:
            if not self.recovery or not self._surface_regeneration_targets:
                return None
            self.surface_generation += 1
            self.surface_menu_history.append({'generation': self.surface_generation - 1,
                'candidates': {key: {'object_id': ident, 'image_id': image, **mark}
                               for key, (ident, image, mark) in self.surface_candidates.items()},
                'selected_surfaces': [{'object_id': ident, 'image_id': image, **mark}
                                      for (ident, image), mark in self.surfaces.items()]})
            targets = set(self._surface_regeneration_targets)
            observations = [(ident, region) for ident, region in observations if ident in targets]
        known_observed = {ident for ident, _ in observations if ident in self.leads}
        unnamed_wires = defaultdict(dict)
        for ident, region in observations:
            if ident in self.instances and ident not in self.given and self.instances[ident]['category'] == 'wire':
                unnamed_wires[region['image_id']][ident] = region['rect_native']
        if regenerate:
            # Rechecking body surfaces does not reopen unrelated public lead bindings.
            entries = []
        else:
            entries, self.entry_choices = entry_sheet(self.state.images, self.originals, unnamed_wires, {
                ident: terminal for ident, terminal in self.leads.items() if ident not in known_observed})
        compact = {ident for ident, obj in self.instances.items() if obj['category'] not in {'wire', 'scope_probe'}}
        prior_automatic = dict(self.automatic_surfaces)
        records, self.surface_candidates, self.automatic_surfaces = surface_sheets(
            self.state.images, self.originals, observations, compact=compact, direct_labels=self.recovery,
            **({'generation': self.surface_generation, 'expand_search': True, 'automatic': False} if regenerate else {}))
        self._surface_menu_ready = True
        if not regenerate:
            self.surfaces = dict(self.automatic_surfaces)
        else:
            self.automatic_surfaces = prior_automatic
            self._surface_regeneration_targets.clear()
        if records or entries:
            menu = defaultdict(lambda: defaultdict(list))
            for key, (ident, image, _) in self.surface_candidates.items():
                menu[ident][image].append(key)
            prompt = WITNESS + ('\nEach surface image groups views of ONE object. Read the S ID beside its '
                               'two linked circles directly; do not infer IDs only from the color legend. '
                               'A circle on a crossing wire does not support the component behind it.'
                               if self.recovery else '')
            if regenerate:
                prompt += ('\nThese are newly generated local candidates after the identity recheck. '
                           'Old S IDs are invalid for this request. The wider crop may include neighboring objects; '
                           'select only pairs on the named target, or [] if none fit. Retained surface selections '
                           'outside explicitly relocated views remain evidence, not a proof of identity.')
            return self._request(index, 'witness', prompt, [*entries, *records],
                                 surface_views=menu, lead_entries={} if regenerate else self.entry_choices,
                                 **({'surface_generation': self.surface_generation} if regenerate else {}))

    def witness(self, value, *, retain=False):
        if not isinstance(value, dict) or set(value) - {'supports', 'lead_matches'} or 'supports' not in value:
            raise OpeningSchemaError('expected supports and optional lead_matches')
        raw_supports = value['supports']
        self._surface_witness_seen = True
        generation = getattr(self, 'surface_generation', 0)
        groups = raw_supports.items() if isinstance(raw_supports, dict) else [(None, raw_supports)]
        supported, errors = set(), []
        for ident, codes in groups:
            if not isinstance(codes, list) or any(not isinstance(key, str) for key in codes):
                errors.append('supports must map object IDs to arrays of printed surface IDs')
                continue
            for key in codes:
                candidate = self.surface_candidates.get(key)
                if candidate is None or (ident is not None and ident != candidate[0]):
                    message = f'{key}: unobserved surface candidate' if ident is None else f'{ident}/{key}: candidate not offered for this object'
                    errors.append(message)
                else:
                    supported.add(key)
        selections = {}
        for key, (owner, image, mark) in self.surface_candidates.items():
            if key in supported:
                selections.setdefault((owner, image), []).append(mark)
        self.surfaces = {**self.automatic_surfaces, **(self.surfaces if retain or generation else {})}
        for pair, marks in selections.items():
            # The menu orders pairs by proximity to the registered body. Only use a
            # model-supported pair that no other object claimed in the same camera.
            unique = next((mark for mark in marks if all(
                other == pair or other[1] != pair[1] or mark not in rivals for other, rivals in selections.items())
                and all(other == pair or other[1] != pair[1] or mark != measured
                        for other, measured in self.automatic_surfaces.items())), None)
            if unique is None:
                errors.append(f'{pair[0]}/{pair[1]}: selected points also claimed by a different object')
                continue
            self.surfaces[pair] = unique
        if 'lead_matches' in value:
            if generation and value['lead_matches']:
                errors.append('lead matches were not offered in the regenerated surface request')
            elif not generation:
                errors.extend(self.confirm_entries(value['lead_matches']))
        if self.entry_choices and not generation:
            errors.extend(self.recover_visible_entries())
        return errors

    def confirm_entries(self, value):
        if not isinstance(value, dict):
            return ['lead_matches must map named entries to delivered wire IDs or unknown']
        accepted, errors = [], []
        for ident, wire in value.items():
            allowed = {key for row in self.entry_choices.get(ident, []) for key in row['wire_ids']}
            if wire in ('unknown', None):
                continue
            if not isinstance(wire, str) or wire not in allowed:
                errors.append(f'{ident}/{wire}: wire was not offered in the entry view')
                continue
            accepted.append({'id': wire, 'external': self.leads[ident]})
        return errors + self.bind_leads(accepted)

    def recover_visible_entries(self):
        # Keep explicit matches and contact assertions intact. This fallback
        # only attaches an as-yet unlocated wire to an already-known terminal.
        offers = {ident: rows for ident, rows in self.entry_choices.items() if ident not in self.anchors}
        unresolved = {ident for ident, obj in self.instances.items()
                      if ident not in self.given and obj['category'] == 'wire'
                      and all(pin['connection_state'] == 'unknown' for pin in obj['pins'])}
        paths = entry_path_proposals(self.state.images, self.originals, offers, self.surfaces, unresolved)
        errors = self.bind_leads([{'id': path['wire_id'], 'external': path['external']} for path in paths])
        self.entry_paths = [{**path, 'accepted': self.aliases.get(path['wire_id']) == path['object_id']}
                            for path in paths]
        return errors

    def register_body(self, ident, observations, basis, evidence):
        """Replace an object's views together. Unverified old views remain audit-only."""
        if ident in self.given or ident not in self.anchors or len(observations) < 2:
            raise ValueError('registration requires a discovered body and multiple views')
        original = self.anchors[ident]
        prior = [dict(region=region, surface=self.surfaces.get((owner, region['image_id'])))
                 for owner, region in self.observed() if owner == ident]
        anchor = original['image_id'] if original['image_id'] in observations else next(iter(observations))
        for table in (self.matches, self.surfaces, self.automatic_surfaces):
            for key in [k for k in table if k[0] == ident]:
                del table[key]
        for image, (box, points) in observations.items():
            region = self._region({'image_id': image, 'box': box, 'box_space': 'native'})
            if image == anchor:
                self.anchors[ident] = region
            else:
                self.matches[ident, image] = region
            self.surfaces[ident, image] = {'rect_native': box, 'body_points_native': points}
        self.assignments[ident] = {'basis': basis, 'evidence': evidence, 'previous': prior}

    def opening(self):
        sources = []
        for ident, region in self.observed():
            box, image = region['rect_native'], region['image_id']
            frame = self.frames[image]
            source = {'object_id': ident, 'image_id': image}
            if mark := self.surfaces.get((ident, image)):
                left, top, right, bottom = mark['rect_native']
                box = [min(box[0], left), min(box[1], top), max(box[2], right), max(box[3], bottom)]
                source['body_points_display'] = [to_display(frame, point) for point in mark['body_points_native']]
            source['rect_display'] = to_display(frame, box[:2]) + to_display(frame, box[2:])
            sources.append(source)
        submission = {'scene': {'instances': list(self.instances.values())}, 'body_sources': sources,
                      'inventory_review': {}}
        opening = validate_opening(submission, self.state, self.originals, require_surface_witnesses=False)
        if self.aliases:
            opening['acquisition_aliases'] = dict(self.aliases)
        return opening

    def observed(self):
        yield from self.anchors.items()
        yield from ((ident, region) for (ident, _), region in self.matches.items())

    def decorate(self, prefix):
        records = []
        for delivery, original in zip(self.originals, self.records, strict=True):
            record = dict(original)
            frame = delivery.frame
            regions = [(ident, region) for ident, region in self.observed()
                       if region['image_id'] == frame['observation']]
            if regions:
                source = delivery.path.with_name(record.get('marked_image', delivery.path.name))
                with Image.open(source) as opened:
                    image = opened.convert('RGB')
                draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=14)
                for ident, region in regions:
                    box = region['rect_native']
                    x0, y0 = to_display(frame, box[:2])
                    x1, y1 = to_display(frame, box[2:])
                    length = min(12, (x1 - x0) / 3, (y1 - y0) / 3)
                    for x, dx in ((x0, length), (x1, -length)):
                        for y, dy in ((y0, length), (y1, -length)):
                            draw.line([(x + dx, y), (x, y), (x, y + dy)], fill='#25D8CA', width=2)
                    if ident in self.assignments:
                        pair = self.surfaces[ident, frame['observation']]['body_points_native']
                        cx, cy = to_display(frame, np.mean(pair, axis=0))
                        draw.ellipse((cx - 6, cy - 6, cx + 6, cy + 6), outline='#25D8CA', width=2)
                        # Keep the ID next to a visible jacket, away from the two landings.
                        if self.instances[ident]['category'] == 'wire':
                            x0, y0 = cx + 6, cy - 3
                    width = ceil(font.getlength(ident)) + 6
                    sx, sy = min(x0, image.width - width), max(y0 - 21, 0)
                    draw.rectangle((sx, sy, sx + width, sy + 17), fill='#123239')
                    draw.text((sx + 3, sy + 1), ident, fill='white', font=font)
                output = delivery.path.with_name(f'{prefix}_{frame["observation"]}.png')
                image.save(output)
                record.update(marked_image=output.name, marked_sha256=sha256(output),
                              instance_ids=[ident for ident, _ in regions])
            records.append(record)
        return tuple(records)

    def audit(self):
        return {'aliases': self.aliases, 'lead_entry_candidates': self.entry_choices,
                **({'coordinate_batches': self.coordinate_batches} if self.coordinate_batches else {}),
                **({'physical_inventory': self.physical_inventory} if self.physical_inventory else {}),
                **({'body_assignments': self.assignments} if self.assignments else {}),
                **({'association_candidates': self.association_candidates} if self.config.get('evidence_graph') else {}),
                **({'discovery_issues': self.discovery_issues, 'discovery_normalizations': self.discovery_normalizations,
                    'identity_merges': self.identity_merges, 'identity_readiness': self.identity_readiness(),
                    'identity_consistency': self.identity_consistency(),
                    'identity_repair_history': self.identity_repair_history,
                    **({'identity_competition_history': list(self.identity_alerts.values())}
                       if self.config.get('global_review') else {}),
                    'surface_generation': self.surface_generation, 'surface_menu_history': self.surface_menu_history}
                   if self.recovery else {}),
                'lead_entry_paths': self.entry_paths,
                'dense_recheck_added': self.rechecked_ids,
                'objects': [{'id': ident, 'anchor': self.anchors.get(ident),
                             'search_windows': self.windows.get(ident, {}),
                             'matches': [region for (key, _), region in self.matches.items() if key == ident]}
                            for ident in dict.fromkeys(ident for ident, _ in self.observed())],
                'surface_candidates': {key: {'object_id': ident, 'image_id': image, **mark}
                                       for key, (ident, image, mark) in self.surface_candidates.items()},
                'confirmed_surfaces': [{'object_id': ident, 'image_id': image, **mark,
                                        'basis': self.assignments[ident]['basis'] if ident in self.assignments
                                        else 'matched_compact_foreground' if (ident, image) in self.automatic_surfaces
                                        else 'model_confirmed_surface'}
                                       for (ident, image), mark in self.surfaces.items()]}
