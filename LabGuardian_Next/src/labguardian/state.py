"""Keep accepted scenes while validating each dependent group as one write."""
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from math import dist

from .chip_pose import derive_chip_scene
from .compiler import adapt_for_compiler, compile_unoriented_scene, prepare_unoriented_scene
from .electrical import CATALOG, LEGACY_DIP8, normalize, _pin_errors
from .files import save
from .rulers import geometry_frame, require_content
from .geometry import point, to_native, to_native_rect


INPUT_ERRORS = (ValueError, TypeError, KeyError, IndexError)


def contacts(scene, board):
    prepared, _ = prepare_unoriented_scene(scene, board)
    occupied = defaultdict(list)
    unresolved = []
    for obj in prepared['instances']:
        for pin in obj['pins']:
            endpoint = (obj['id'], pin['label'])
            if pin.get('hole') is not None:
                occupied[pin['hole']].append(endpoint)
            elif not pin.get('external') and pin.get('connection_state') != 'open':
                unresolved.append(endpoint)
    conflicts = {hole: tuple(sorted(pins)) for hole, pins in occupied.items() if len(pins) > 1}
    return conflicts, unresolved


def compile_report(scene, images):
    conflicts, unresolved = contacts(scene, images.board)
    rows = [{'hole': hole, 'endpoints': pins} for hole, pins in sorted(conflicts.items())]
    if rows:
        return {'status': 'conflict', 'conflicts': rows, 'unresolved': unresolved, 'graph': None}
    compiled = compile_unoriented_scene(scene, images.known, images.board)
    return {'status': 'compilable', 'conflicts': rows, 'unresolved': unresolved, 'graph': compiled['graph'],
            'electrical_representatives': compiled['electrical_representatives'], 'issues': compiled['issues']}


def compilable_copy(scene, board, withheld=()):
    """Mask disputed physical contacts on a copy so sound links can still be compiled."""
    conflicts, _ = contacts(scene, board)
    masked = set(withheld)
    masked.update(key for pins in conflicts.values() for key in pins)
    partial = deepcopy(scene)
    for obj in partial['instances']:
        pins = [pin for pin in obj['pins'] if (obj['id'], pin['label']) in masked and not pin.get('external')]
        if pins and (obj.get('alternatives') or {}).get('physical_hole_pair'):
            obj['alternatives'].pop('physical_hole_pair')
        for pin in pins:
            pin.update(hole=None, connection_state='unknown')
            pin.pop('hole_candidates', None)
    return partial


@dataclass
class Edit:
    number: int
    operation: str
    ident: str
    label: str = None
    value: dict = None
    holes: set = field(default_factory=set)
    measurements: list = field(default_factory=list)
    errors: list = field(default_factory=list)
    withheld: bool = False

    def dependent(self, other):
        return bool((self.ident and self.ident == other.ident) or (self.holes & other.holes))

    def atomic_dependent(self, other):
        if self.holes & other.holes:
            return True
        return self.ident and self.ident == other.ident and (
            self.operation != 'set_contact' or other.operation != 'set_contact'
            or self.label == other.label)


def connected_groups(edits, *, atomic=False):
    related = Edit.atomic_dependent if atomic else Edit.dependent
    groups = []
    for edit in edits:
        linked = [group for group in groups if any(related(edit, member) for member in group)]
        merged = [member for group in linked for member in group] + [edit]
        groups = [group for group in groups if group not in linked] + [merged]
    return [sorted(group, key=lambda edit: edit.number)
            for group in sorted(groups, key=lambda group: min(e.number for e in group))]


def pin_holes(obj):
    return {p['label']: p['hole'] for p in obj.get('pins', []) if p.get('hole') is not None}


def _entry_hole(entry, frames, images):
    if not isinstance(entry, dict) or entry.get('status') != 'supported' or frames is None or images is None:
        return None
    image_id = entry.get('image_id')
    if not isinstance(image_id, str) or image_id not in frames:
        return None
    xy = entry.get('entry_px')
    if xy is None:
        return None
    try:
        return images.locate(frames[image_id], xy).get('hole')
    except INPUT_ERRORS:
        return None


def _frame_area(frame):
    rect = frame.get('rect_native') if isinstance(frame, dict) else None
    if isinstance(rect, (list, tuple)) and len(rect) == 4:
        return max(0.0, (float(rect[2]) - float(rect[0])) * (float(rect[3]) - float(rect[1])))
    return float('inf')


def indexed_entries(evidence, *, frames=None, images=None):
    observations = evidence.get('observations') if isinstance(evidence, dict) else None
    grouped = defaultdict(list)
    if isinstance(observations, list):
        for observation in observations:
            if not isinstance(observation, dict):
                continue
            ident, pin = observation.get('object_id'), observation.get('pin')
            if isinstance(ident, str) and isinstance(pin, str):
                grouped[ident, pin].append(observation)
    entries = {}
    for key, rows in grouped.items():
        if len(rows) == 1:
            entries[key] = rows[0]
            continue
        supported = [row for row in rows if row.get('status') == 'supported']
        pool = supported or rows
        if frames is not None:
            in_frame = [row for row in pool if isinstance(row.get('image_id'), str) and row['image_id'] in frames]
            if in_frame:
                min_area = min(_frame_area(frames[row['image_id']]) for row in in_frame)
                pool = [row for row in in_frame if _frame_area(frames[row['image_id']]) == min_area]
        if len(pool) == 1:
            entries[key] = pool[0]
            continue
        holes = [_entry_hole(row, frames, images) for row in pool]
        if holes[0] is not None and len(set(holes)) == 1:
            entries[key] = pool[0]
        else:
            entries[key] = None
    return entries


class SceneState:
    def __init__(self, images, output):
        self.images = images
        self.output = output
        output.mkdir()
        self.recorded = self.current = None
        self.frames = {}
        self.sources = []
        self.version = -1
        self.next_id = 1
        self.used_ids = set()
        self.externals = {entry['external'] for entry in images.known['terminals']}

    def delivered(self, deliveries):
        self.frames.update({item.frame['observation']: item.frame for item in deliveries})

    def derive(self, recorded):
        if not isinstance(recorded['instances'], list):
            raise ValueError('scene must contain an instances array')
        identifiers = set()
        for obj in recorded['instances']:
            ident = obj['id']
            if not isinstance(ident, str) or not ident.strip() or ident in identifiers:
                raise ValueError('object IDs must be distinct and nonempty')
            identifiers.add(ident)
            kind = obj['category']
            pins = obj['pins']
            labels = [pin['label'] for pin in pins]
            if len(labels) != len(set(labels)) or any(not isinstance(label, str) or not label.strip() for label in labels):
                raise ValueError(f'{ident} has duplicate or missing pin labels')
            if kind == 'ic' or kind in LEGACY_DIP8:
                if pins:
                    raise ValueError(f'{ident} requires a DIP8 pose and an empty pins array')
            elif kind in CATALOG and set(labels) != set(CATALOG[kind]):
                raise ValueError(f'{ident} has unexpected pin labels for {kind}')
            for pin in pins:
                adapted = deepcopy(pin)
                adapted.setdefault('connection_state', 'board_contact' if pin.get('hole') else
                                   'external' if pin.get('external') else 'unknown')
                errors = _pin_errors(adapted, ident, self.images.board, self.externals)
                if errors:
                    raise ValueError(errors[0])
        context = {'holes': self.images.holes, 'views': self.images.views, 'observations': self.frames}
        derived, package = derive_chip_scene(recorded, context)
        compile_unoriented_scene(derived, self.images.known, self.images.board)
        return derived, package

    def commit(self, recorded, current, package):
        version = self.version + 1
        save(self.output / f'S{version}.json', current)
        save(self.output / f'S{version}.recorded.json', recorded)
        save(self.output / f'S{version}.package.json', package)
        self.recorded, self.current, self.version = recorded, current, version
        self.used_ids.update(obj['id'] for obj in recorded['instances'])

    def open(self, reply):
        if reply['action']['kind'] != 'finish' or not isinstance(reply['inventory_review'], dict):
            raise ValueError('opening requires a complete finish submission and inventory review')
        scene = reply['scene']
        derived, package = self.derive(scene)
        if not set(reply['inventory_review'].get('added_ids', [])) <= {o['id'] for o in scene['instances']}:
            raise ValueError('inventory review names an absent object')
        self.commit(scene, derived, package)

    def position(self, item, label, position, *, allow_group_candidates=False):
        kind = position['type']
        hole = external = None
        if kind == 'hole':
            hole = position['hole_id']
            if hole not in self.images.board:
                raise ValueError('unknown board hole')
        elif kind == 'hole_candidates':
            raw_holes = position.get('holes')
            if not isinstance(raw_holes, list) or not raw_holes or any(
                    not isinstance(h, str) or h not in self.images.board for h in raw_holes):
                raise ValueError('hole_candidates must name valid board holes')
            candidates = sorted(set(raw_holes))
            if len({self.images.board[h] for h in candidates}) != 1:
                raise ValueError('hole_candidates must belong to one conductive group')
            return dict(label=label, hole=None, external=None, connection_state='unknown',
                        hole_candidates=candidates)
        elif kind == 'pixel':
            frame = self.frames[position['image_id']]
            result = self.images.locate(frame, position['xy'])
            item.measurements.append({'label': label, 'position': position, 'result': result})
            hole = result['hole']
            if hole is None:
                if allow_group_candidates and result.get('local_pitch') and result.get('candidates'):
                    pitch = result['local_pitch']
                    close = [c['hole_id'] for c in result['candidates'] if c['distance_px'] <= .62 * pitch]
                    near = [c['hole_id'] for c in result['candidates'] if c['distance_px'] <= .52 * pitch]
                    if near and len({self.images.board[h] for h in close if h in self.images.board}) == 1:
                        occupied_now = {p.get('hole') for o in self.current['instances']
                                        for p in o['pins'] if p.get('hole') and (o['id'], p['label']) != (item.ident, label)}
                        free = sorted(set(close) - occupied_now)
                        if free:
                            return dict(label=label, hole=None, external=None, connection_state='unknown',
                                        hole_candidates=free)
                raise ValueError(f'no unique calibrated hole for {item.ident}.{label}')
        elif kind == 'external':
            external = position['terminal']
            if external not in self.externals:
                raise ValueError('unknown external terminal')
        elif kind not in {'open', 'unknown'}:
            raise ValueError('unsupported contact position')
        state = 'board_contact' if hole is not None else 'external' if external is not None else kind
        return dict(label=label, hole=hole, external=external, connection_state=state)

    def _hole_visible_in_frame(self, frame, hole_id):
        rect = frame.get('rect_native')
        view = frame.get('view_id')
        if not rect or not view:
            return None
        xy = next((row['xy'] for row in self.images.projected.get(view, ()) if row['hole_id'] == hole_id), None)
        if xy is None:
            return None
        if rect[0] <= xy[0] < rect[2] and rect[1] <= xy[1] < rect[3]:
            return xy
        return None

    def evidence_position(self, item, label, position, entries, image_ids, source_id, *, retained_hole=None,
                          allow_group_candidates=False, allow_hole_projection=False):
        if entries is None or position['type'] not in {'hole', 'pixel', 'hole_candidates'}:
            return self.position(item, label, position, allow_group_candidates=allow_group_candidates)
        key = (source_id, label)
        if (retained_hole is not None and position['type'] == 'hole'
                and position.get('hole_id') == retained_hole and key not in entries):
            return self.position(item, label, position, allow_group_candidates=allow_group_candidates)
        entry = entries.get(key)
        try:
            if entry is None or entry.get('status') != 'supported':
                raise ValueError(f'{item.ident}.{label} requires one supported entry observation')
            image_id = entry.get('image_id')
            if not isinstance(image_id, str) or image_id not in image_ids:
                raise ValueError(f'{item.ident}.{label} entry image was not delivered for this review')
            if allow_hole_projection and position['type'] == 'hole':
                hole_id = position['hole_id']
                if hole_id not in self.images.board:
                    raise ValueError('unknown board hole')
                frame = self.frames[image_id]
                proj_xy = self._hole_visible_in_frame(frame, hole_id)
                if proj_xy is None:
                    raise ValueError(f'{item.ident}.{label} named hole {hole_id} is not visible in {image_id}')
                if entry.get('entry_px') is None:
                    return self.position(item, label, position, allow_group_candidates=allow_group_candidates)
                try:
                    measured = self.position(item, label, {'type': 'pixel', 'image_id': image_id, 'xy': entry.get('entry_px')},
                                             allow_group_candidates=allow_group_candidates)
                except INPUT_ERRORS:
                    xy_disp = point(entry.get('entry_px'), *frame['display_size'])
                    require_content(frame, xy_disp)
                    native_xy = to_native(geometry_frame(frame), xy_disp)
                    pitch = frame.get('local_pitch')
                    if pitch is None:
                        pitch = self.images.locate(frame, xy_disp).get('local_pitch')
                    if pitch and dist(native_xy, proj_xy) <= 0.90 * pitch:
                        return self.position(item, label, position, allow_group_candidates=allow_group_candidates)
                    raise
                if measured.get('hole') is not None and measured['hole'] != hole_id:
                    raise ValueError(f'{item.ident}.{label} entry_px resolved to {measured["hole"]}, contradicting {hole_id}')
                return measured
            measured = self.position(item, label, {'type': 'pixel', 'image_id': image_id, 'xy': entry.get('entry_px')},
                                     allow_group_candidates=allow_group_candidates)
            if position['type'] == 'hole_candidates':
                requested = self.position(item, label, position, allow_group_candidates=allow_group_candidates)
                allowed = set(requested['hole_candidates'])
                if measured.get('hole') is not None:
                    if measured['hole'] not in allowed:
                        raise ValueError(f'{item.ident}.{label} entry does not fall in hole_candidates')
                elif not set(measured.get('hole_candidates') or ()).intersection(allowed):
                    raise ValueError(f'{item.ident}.{label} entry lacks support for hole_candidates')
                return requested
            return measured
        except INPUT_ERRORS:
            item.withheld = True
            raise

    def prepare(self, edits, entries=None, image_ids=None, *, allow_group_candidates=False,
                allow_hole_projection=False):
        before = {obj['id']: obj for obj in self.recorded['instances']}
        prepared = []
        for index, raw in enumerate(edits, 1):
            value = raw if isinstance(raw, dict) else {}
            ident = value.get('object_id')
            label = value.get('label')
            item = Edit(index, value.get('op'), ident if isinstance(ident, str) else '',
                        label if isinstance(label, str) else None)
            prepared.append(item)
            old = pin_holes(before.get(item.ident, {}))
            try:
                if item.operation in ('add_object', 'replace_object', 'remove_object') and (
                        not isinstance(value.get('reason'), str) or not value['reason'].strip()):
                    raise ValueError('an object edit requires a reason')
                if item.operation == 'set_contact':
                    old = {k: v for k, v in old.items() if k == label}
                    item.value = self.evidence_position(item, value['label'], value['position'],
                                                        entries, image_ids, ident,
                                                        allow_group_candidates=allow_group_candidates,
                                                        allow_hole_projection=allow_hole_projection)
                    new = pin_holes({'pins': [item.value]})
                    item.holes.update(item.value.get('hole_candidates') or ())
                elif item.operation in {'add_object', 'replace_object'}:
                    if item.operation == 'add_object':
                        if entries is not None:
                            old = {}
                        while f'new_{self.next_id:03}' in self.used_ids:
                            self.next_id += 1
                        item.ident = f'new_{self.next_id:03}'
                        self.next_id += 1
                    obj = value['object']
                    retained = old if before.get(item.ident, {}).get('category') == obj.get('category') else {}
                    pins = []
                    for pin in obj['pins']:
                        try:
                            label = pin['label']
                            pins.append(self.evidence_position(item, label, pin['position'], entries, image_ids,
                                                               ident, retained_hole=retained.get(label)))
                        except INPUT_ERRORS as error:
                            item.errors.append(str(error))
                    item.value = dict(deepcopy(obj), id=item.ident, pins=pins)
                    new = pin_holes(item.value)
                    pose = obj.get('chip_pose') or {}
                    item.holes.update(h for h in pose.get('contacts', {}).values()
                                      if isinstance(h, str) and h in self.images.board)
                elif item.operation == 'remove_object':
                    new = {}
                else:
                    raise ValueError('unsupported edit operation')
                for key in old.keys() | new.keys():
                    if old.get(key) != new.get(key):
                        item.holes.update(h for h in (old.get(key), new.get(key)) if h is not None)
                if item.errors:
                    item.holes.update(old.values())
                if item.withheld:
                    item.holes.update(new.values())
            except INPUT_ERRORS as error:
                item.errors.append(str(error))
                item.holes.update(old.values())
        return prepared

    def apply(self, group):
        candidate = deepcopy(self.recorded)
        objects = {obj['id']: obj for obj in candidate['instances']}
        touched = defaultdict(set)
        for item in group:
            ident, operation = item.ident, item.operation
            key = item.label if operation == 'set_contact' else None
            if None in touched[ident] or key in touched[ident] or (key is None and touched[ident]):
                raise ValueError(f'overlapping edits for {ident}')
            touched[ident].add(key)
            if operation == 'add_object':
                objects[ident] = item.value
                continue
            if ident not in objects:
                raise ValueError(f'unknown object {ident}')
            if operation == 'remove_object':
                del objects[ident]
            elif operation == 'replace_object':
                objects[ident] = item.value
            else:
                pin = next((p for p in objects[ident]['pins'] if p['label'] == key), None)
                if pin is None or objects[ident].get('chip_pose') is not None:
                    raise ValueError(f'unknown writable pin {ident}.{key}')
                pin.update(item.value)
                if 'hole_candidates' not in item.value:
                    pin.pop('hole_candidates', None)
        candidate['instances'] = list(objects.values())
        derived, package = self.derive(candidate)
        before, _ = contacts(self.current, self.images.board)
        after, _ = contacts(derived, self.images.board)
        if after.items() - before.items():
            raise ValueError('edit group introduces a physical hole conflict')
        if candidate == self.recorded:
            return 'unchanged'
        self.commit(candidate, derived, package)
        return 'applied'

    def revision_receipt(self, group, status, errors):
        return {'edits': [item.number for item in group], 'status': status,
                'errors': errors, 'version': self.version,
                'measurements': [m for item in group for m in item.measurements]}

    def revise(self, edits, *, evidence=None, evidence_image_ids=None, require_atomic=False,
               allow_group_candidates=False, allow_hole_projection=False):
        """Check visual measurements before grouping, while retaining atomic dependencies."""
        if not isinstance(edits, list) or len(edits) > 64:
            raise ValueError('edits must be an array of at most 64 entries')
        entries = indexed_entries(evidence, frames=self.frames, images=self.images) if evidence is not None else None
        image_ids = self.frames if evidence_image_ids is None else self.frames.keys() & set(evidence_image_ids)
        prepared = self.prepare(edits, entries, image_ids, allow_group_candidates=allow_group_candidates,
                                allow_hole_projection=allow_hole_projection)
        receipts = []
        if not require_atomic and any(item.withheld for item in prepared):
            remaining = []
            for group in connected_groups(prepared, atomic=True):
                if any(item.withheld for item in group):
                    errors = [error for item in group for error in item.errors]
                    receipts.append(self.revision_receipt(group, 'withheld', errors))
                else:
                    remaining.extend(group)
            prepared = sorted(remaining, key=lambda item: item.number)
        groups = [prepared] if require_atomic and prepared else connected_groups(prepared)
        for group in groups:
            errors = [error for item in group for error in item.errors]
            status = 'withheld' if any(item.withheld for item in group) else 'rejected'
            if not errors and status != 'withheld':
                try:
                    status = self.apply(group)
                except INPUT_ERRORS as error:
                    errors.append(str(error))
            receipts.append(self.revision_receipt(group, status, errors))
        return sorted(receipts, key=lambda receipt: receipt['edits'][0])

    def note_sources(self, claims, *, delivered_ids=None, allow_content_edges=False):
        current = {obj['id']: obj for obj in self.current['instances']}
        if not isinstance(claims, list):
            return
        for claim in claims:
            source = None
            try:
                ident, observation = claim['object_id'], claim['image_id']
                if ident not in current or (delivered_ids is not None and observation not in delivered_ids):
                    continue
                frame = self.frames[observation]
                rect = claim['rect_display']
                start, end = rect[:2], rect[2:]
                transform = geometry_frame(frame)
                if allow_content_edges:
                    native_rect = to_native_rect(frame, rect)
                else:
                    for xy in (start, end):
                        point(xy, *frame['display_size'])
                        require_content(frame, xy)
                    if not (start[0] < end[0] and start[1] < end[1]):
                        continue
                    native_rect = to_native(transform, start) + to_native(transform, end)
                source = {'id': f'body_{len(self.sources) + 1:03}', 'object': ident, 'view_id': frame['view_id'],
                          'rect_native': native_rect}
                marks = claim.get('body_points_display')
                minimum = 2 if (current[ident]['category'] == 'wire' and delivered_ids is None) else 1
                if isinstance(marks, list) and minimum <= len(marks) <= 5:
                    native = []
                    for xy in marks:
                        point(xy, *frame['display_size'])
                        require_content(frame, xy)
                        if not (start[0] <= xy[0] <= end[0] and start[1] <= xy[1] <= end[1]):
                            raise ValueError('body point falls outside its registered rectangle')
                        native.append(to_native(transform, xy))
                    if len(set(map(tuple, native))) >= minimum:
                        source.update(body_points_native=native, observation=observation)
                if delivered_ids is not None:
                    source['observation'] = observation
                    source['kind'] = 'reported_body_mark'
                    labels = {p['label'] for p in current[ident]['pins']}
                    leads = claim.get('lead_points_display')
                    if isinstance(leads, dict):
                        native_leads = {}
                        for label, xy in leads.items():
                            if label in labels:
                                point(xy, *frame['display_size'])
                                require_content(frame, xy)
                                native_leads[label] = to_native(transform, xy)
                        if native_leads:
                            source['lead_points_native'] = native_leads
                self.sources.append(source)
            except INPUT_ERRORS:
                # Legacy replay kept a valid box even if the optional marks were malformed.
                if delivered_ids is None and source is not None:
                    self.sources.append(source)
                continue
