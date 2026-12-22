"""Validate and commit the tool loop's explicit visual contact claims."""

from copy import deepcopy
import json

from .compiler import compile_unoriented_scene
from .electrical import CATALOG
from .geometry import point
from .rulers import require_content
from .state import SceneState, contacts


def _agreed(first, second, field):
    if first is not None and second is not None and first != second:
        raise ValueError(f'conflicting {field} references')
    return first if first is not None else second


def _contact_key(row, location):
    if not isinstance(row, dict):
        raise ValueError(f'{location} must be an object')
    ident = row.get('object_id')
    label = _agreed(row.get('pin'), row.get('label'), 'pin')
    if not (isinstance(ident, str) and ident and isinstance(label, str) and label):
        raise ValueError(f'{location} needs object_id and pin')
    return ident, label


def _edit_position(edit):
    fields = {'choice_id': 'choice', 'hole_id': 'hole', 'entry_px': 'pixel', 'state': 'state'}
    selected = [key for key in fields if edit.get(key) is not None]
    nested = edit.get('position')
    if nested is not None:
        if (selected == ['choice_id'] and isinstance(nested, dict) and set(nested) == {'type', 'hole_id'}
                and nested['type'] == 'hole' and isinstance(nested['hole_id'], str) and edit.get('terminal') is None):
            # A redundant named hole is checked against the delivered mark in _confirmed_position.
            return {**nested, 'choice_id': edit['choice_id'], 'image_id': edit.get('image_id')}
        if selected or not isinstance(nested, dict):
            raise ValueError('supply one contact position')
        position = dict(nested)
        kind = position.get('type')
        if not isinstance(kind, str):
            raise ValueError('position.type must name a contact position')
        key = {'choice': 'choice_id', 'hole': 'hole_id', 'pixel': 'xy', 'external': 'terminal'}.get(
            kind)
        if any(position.get(field) is not None and field != key for field in ('choice_id', 'hole_id', 'xy', 'terminal')):
            raise ValueError('position fields conflict with its type')
        if edit.get('terminal') is not None:
            if kind != 'external':
                raise ValueError('terminal requires an external position')
            position['terminal'] = _agreed(edit['terminal'], position.get('terminal'), 'terminal')
        position['image_id'] = _agreed(edit.get('image_id'), position.get('image_id'), 'image_id')
        return position
    if len(selected) != 1:
        raise ValueError('supply exactly one of choice_id, hole_id, entry_px, or state')
    key = selected[0]
    value = edit[key]
    if edit.get('terminal') is not None and (key, value) != ('state', 'external'):
        raise ValueError('terminal requires state external')
    if key == 'state':
        if value not in ('unknown', 'open', 'external'):
            raise ValueError('state must be unknown, open, or external')
        return {'type': value, 'terminal': edit.get('terminal'), 'image_id': edit.get('image_id')}
    return {'type': fields[key], 'xy' if key == 'entry_px' else key: value,
            'image_id': edit.get('image_id')}


class ToolLoopState(SceneState):
    """Keep the solver state limited to claims submitted at the write boundary."""

    def derive(self, recorded):
        for obj in recorded['instances']:
            ident = obj['id']
            if obj['category'] not in CATALOG:
                raise ValueError(f'{ident} has an unsupported category')
            if 'chip_pose' in obj or 'physical_hole_pair' in (obj.get('alternatives') or {}):
                raise ValueError(f'{ident} requires explicit pins for the tool loop')
            for pin in obj['pins']:
                if 'hole_candidates' in pin:
                    raise ValueError(f"{ident}.{pin['label']} must name one hole or remain unknown")
                if 'connection_state' not in pin:
                    raise ValueError(f"{ident}.{pin['label']} requires connection_state")
        compile_unoriented_scene(recorded, self.images.known, self.images.board)
        return deepcopy(recorded), []

    def apply_action(self, action_type, arguments, *, choices=(), allowed_frames=None,
                     require_choice_lead=False, allow_hole_projection=True):
        if action_type == 'opening':
            if self.version != -1:
                raise ValueError('opening was already committed')
            scene = arguments['scene']
            current, package = self.derive(scene)
            self.commit(deepcopy(scene), current, package)
            self.note_sources(arguments['body_sources'], delivered_ids=set(self.frames), allow_content_edges=True)
            return {'status': 'accepted', 'version': self.version}
        if action_type != 'commit_contacts':
            raise ValueError('unsupported state action')
        if self.current is None:
            raise ValueError('commit_contacts requires a valid opening')
        frames = self.frames if allowed_frames is None else {
            ident: frame for ident, frame in self.frames.items() if ident in allowed_frames}
        return self._commit_contacts(arguments, frames, choices, require_choice_lead, allow_hole_projection)

    def _commit_contacts(self, arguments, frames, choices, require_choice_lead, allow_hole_projection):
        edits = arguments.get('edits')
        if not isinstance(edits, list) or not 1 <= len(edits) <= 64:
            raise ValueError('edits must contain 1 to 64 contact edits')
        observations = arguments.get('observations', [])
        if not isinstance(observations, list) or len(observations) > 64:
            raise ValueError('observations must be an array of at most 64 contact observations')
        indexed = {}
        for number, row in enumerate(observations, 1):
            key = _contact_key(row, f'observations[{number}]')
            if key in indexed:
                raise ValueError(f'{key[0]}.{key[1]} needs at most one supporting observation per action')
            self._check_frame(frames, row.get('image_id'))
            self._check_frame(frames, row.get('lead_image_id'))
            if row.get('lead_image_id') is not None and row.get('lead_px') is None:
                raise ValueError(f'{key[0]}.{key[1]} supplies lead_image_id without lead_px')
            indexed[key] = row

        normalized = []
        confirmed = []
        for number, edit in enumerate(edits, 1):
            ident, label = _contact_key(edit, f'edits[{number}]')
            if edit.get('op', 'set_contact') != 'set_contact':
                raise ValueError('commit_contacts accepts contact edits only')
            try:
                position, visual = self._confirmed_position(
                    ident, label, _edit_position(edit), indexed.get((ident, label), {}),
                    frames, choices, require_choice_lead, allow_hole_projection)
            except ValueError as error:
                raise ValueError(f'{ident}.{label}: {error}') from error
            normalized.append({'op': 'set_contact', 'object_id': ident, 'label': label, 'position': position})
            confirmed.append({'object_id': ident, 'pin': label, 'position': position, **visual})

        revisions = self.revise(normalized, require_atomic=True)
        revision = revisions[0]
        result = {'status': revision['status'], 'revisions': revisions, 'confirmed': confirmed}
        if 'edit group introduces a physical hole conflict' in revision['errors']:
            result['rejected_hole_conflicts'] = self._proposed_hole_conflicts(normalized)
        return result

    def _proposed_hole_conflicts(self, edits):
        candidate = deepcopy(self.current)
        replacement = {(edit['object_id'], edit['label']): edit['position'].get('hole_id') for edit in edits}
        for obj in candidate['instances']:
            for pin in obj['pins']:
                key = (obj['id'], pin['label'])
                if key in replacement:
                    pin['hole'] = replacement[key]
        before, _ = contacts(self.current, self.images.board)
        after, _ = contacts(candidate, self.images.board)
        return [{'hole': hole, 'endpoints': endpoints} for hole, endpoints in sorted(after.items() - before.items())]

    @staticmethod
    def _check_frame(frames, image):
        if image is not None and (not isinstance(image, str) or image not in frames):
            raise ValueError(f'image {image!r} is not available for this action')

    def _confirmed_position(self, ident, label, position, observation, frames, choices,
                            require_choice_lead, allow_hole_projection):
        kind = position.get('type')
        image = _agreed(position.get('image_id'), observation.get('image_id'), 'image_id')
        self._check_frame(frames, image)
        if kind in ('unknown', 'open', 'external'):
            if observation.get('choice_id') is not None or observation.get('entry_px') is not None:
                raise ValueError('a location observation conflicts with this contact state')
            return position, {'image_id': image} if image else {}
        if kind not in ('choice', 'hole', 'pixel'):
            raise ValueError('unsupported contact position')
        status = observation.get('status', 'supported')
        if status != 'supported':
            raise ValueError(f'observation.status must be "supported", got {json.dumps(status, ensure_ascii=False)}')

        choice_id = _agreed(position.get('choice_id'), observation.get('choice_id'), 'choice_id')
        if kind == 'choice' and not isinstance(position.get('choice_id'), str):
            raise ValueError('choice_id must name a delivered candidate')
        requested_hole = position.get('hole_id')
        if kind == 'hole' and (not isinstance(requested_hole, str) or requested_hole not in self.images.board):
            raise ValueError('unknown board hole')
        xy = _agreed(position.get('xy'), observation.get('entry_px'), 'entry_px')
        if kind == 'pixel' and position.get('xy') is None:
            raise ValueError('pixel edit needs entry_px')
        if choice_id is not None:
            choice = self._delivered_choice(choices, frames, ident, label, choice_id, image)
            image = choice['image_id']
            requested_hole = _agreed(requested_hole, choice['hole_id'], 'hole')
        if image is None:
            raise ValueError('contact needs a delivered image_id')
        frame = frames[image]
        lead = observation.get('lead_px')
        if choice_id is not None and require_choice_lead and lead is None:
            raise ValueError('choice requires lead_px in the marked image')
        if lead is not None:
            _agreed(image, observation.get('lead_image_id'), 'lead_image_id')
            require_content(frame, point(lead, *frame['display_size']))

        visual = {'image_id': image}
        if choice_id is not None:
            visual.update(choice_id=choice_id, mark_px=choice.get('point_display'))
        if lead is not None:
            visual['lead_px'] = lead
        if xy is not None:
            measurement = self.images.locate(frame, xy)
            measured_hole = measurement['hole']
            if measured_hole is None:
                raise ValueError('entry_px does not uniquely locate a calibrated hole')
            requested_hole = _agreed(requested_hole, measured_hole, 'hole and measured entry')
            visual['measurement'] = measurement
        elif choice_id is None and not allow_hole_projection:
            raise ValueError('named hole requires a matching entry_px')
        if self._hole_visible_in_frame(frame, requested_hole) is None:
            raise ValueError(f'hole {requested_hole} is outside the cited image')
        return {'type': 'hole', 'hole_id': requested_hole}, visual

    @staticmethod
    def _delivered_choice(choices, frames, ident, label, choice_id, image):
        matching = [choice for choice in choices
                    if choice['choice_id'] == choice_id and choice['object_id'] == ident
                    and label in (choice.get('eligible_roles') or [choice.get('role')])
                    and choice['image_id'] in frames and (image is None or choice['image_id'] == image)]
        if len(matching) != 1:
            raise ValueError('choice_id must uniquely match a delivered mark for this object and pin; cite its image_id')
        return matching[0]
