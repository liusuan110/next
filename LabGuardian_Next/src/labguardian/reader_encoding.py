"""Decode unambiguous local reader spellings before the normal evidence checks."""
import json
import re


_FENCED_JSON = re.compile(r'^```(?:json)?\s*\n([\s\S]*?)\n?```$', re.IGNORECASE)
_RESERVED_EVIDENCE_FIELDS = ('som_choice_verified', 'som_hole', 'evidence_basis')


def strip_internal_evidence_fields(value):
    """Remove internal provenance flags before any model reply enters verification."""
    if not isinstance(value, dict):
        return value
    for key in _RESERVED_EVIDENCE_FIELDS:
        value.pop(key, None)
    edits = value.get('edits')
    if isinstance(edits, list):
        for edit in edits:
            if isinstance(edit, dict):
                for key in _RESERVED_EVIDENCE_FIELDS:
                    edit.pop(key, None)
    evidence = value.get('evidence')
    if isinstance(evidence, dict):
        for key in _RESERVED_EVIDENCE_FIELDS:
            evidence.pop(key, None)
        observations = evidence.get('observations')
        if isinstance(observations, list):
            for entry in observations:
                if isinstance(entry, dict):
                    for key in _RESERVED_EVIDENCE_FIELDS:
                        entry.pop(key, None)
    return value


def _reject_duplicate_keys(pairs):
    result = {}
    for key, val in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON object key: {key}')
        result[key] = val
    return result


def _reject_nonfinite(token):
    raise ValueError(f'non-finite JSON constant: {token}')


def decode_model_reply(raw):
    """Strictly parse a single JSON object reply, allowing at most one outer Markdown JSON fence."""
    text = raw.decode('utf-8') if isinstance(raw, (bytes, bytearray)) else raw
    if not isinstance(text, str):
        raise ValueError('model reply must be text or UTF-8 bytes')
    stripped = text.strip()
    match = _FENCED_JSON.match(stripped)
    if match:
        stripped = match.group(1).strip()
    value = json.loads(
        stripped,
        object_pairs_hook=_reject_duplicate_keys,
        parse_constant=_reject_nonfinite,
    )
    if not isinstance(value, dict):
        raise ValueError('model reply must be a JSON object')
    return value


def _coerce_points_list(points):
    """Normalize flat [x1, y1, ...] or single [x, y] coordinate lists into [[x, y], ...]."""
    if not isinstance(points, list) or not points:
        return points
    if all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in points) and len(points) % 2 == 0:
        return [[points[i], points[i + 1]] for i in range(0, len(points), 2)]
    return points


def _normalize_body_source_entry(entry, *, default_object_id=None):
    """Coerce unambiguous coordinate and field-name aliases on one body_sources record."""
    if not isinstance(entry, dict):
        return []
    changes = []
    if default_object_id is not None and not isinstance(entry.get('object_id'), str):
        entry['object_id'] = default_object_id
        changes.append('filled_nested_object_id')
    if 'body_points_display' not in entry and 'fresh_body_points_display' in entry:
        entry['body_points_display'] = entry.pop('fresh_body_points_display')
        changes.append('fresh_body_points_display_to_body_points_display')
    raw_pts = entry.get('body_points_display')
    coerced = _coerce_points_list(raw_pts)
    if coerced is not raw_pts:
        entry['body_points_display'] = coerced
        changes.append('coerced_flat_body_points_display')
    return changes


def normalize_unambiguous_opening_fields(value):
    """Normalize benign opening schema variations across models without altering circuit claims."""
    if not isinstance(value, dict):
        return []
    changes = []
    if 'inventory_review' not in value or value['inventory_review'] is None:
        value['inventory_review'] = {}
        changes.append({'field': 'inventory_review', 'conversion': 'missing_or_null_to_empty_object'})
    elif isinstance(value['inventory_review'], str):
        value['inventory_review'] = {'summary': value['inventory_review'].strip()}
        changes.append({'field': 'inventory_review', 'conversion': 'string_to_summary_object'})

    top_sources = value.get('body_sources')
    if top_sources is None:
        top_sources = []
    if isinstance(top_sources, list):
        for idx, entry in enumerate(top_sources, 1):
            for conv in _normalize_body_source_entry(entry):
                changes.append({'body_source': idx, 'conversion': conv})

    scene = value.get('scene')
    instances = scene.get('instances') if isinstance(scene, dict) else None
    if isinstance(instances, list):
        for obj in instances:
            if not isinstance(obj, dict):
                continue
            ident = obj.get('id')
            nested = obj.pop('body_sources', None)
            if isinstance(nested, list) and isinstance(top_sources, list):
                for entry in nested:
                    if isinstance(entry, dict):
                        _normalize_body_source_entry(entry, default_object_id=ident)
                        top_sources.append(entry)
                changes.append({'object': ident, 'conversion': 'hoisted_instance_body_sources'})
            pins = obj.get('pins')
            if isinstance(pins, list):
                for pin in pins:
                    if not isinstance(pin, dict):
                        continue
                    for name in ('hole', 'external'):
                        if pin.get(name) == '':
                            pin[name] = None
                            changes.append({'object': ident, 'pin': pin.get('label'),
                                            'field': name, 'conversion': 'empty_string_to_null'})
                    state = pin.get('connection_state')
                    if state == 'board_contact' and isinstance(pin.get('hole'), str) and pin.get('external') is not None:
                        pin['external'] = None
                        changes.append({'object': ident, 'pin': pin.get('label'),
                                        'field': 'external', 'conversion': 'cleared_redundant_external_on_board_contact'})
                    elif state == 'external' and isinstance(pin.get('external'), str) and pin.get('hole') is not None:
                        pin['hole'] = None
                        changes.append({'object': ident, 'pin': pin.get('label'),
                                        'field': 'hole', 'conversion': 'cleared_redundant_hole_on_external'})
    if top_sources and not isinstance(value.get('body_sources'), list):
        value['body_sources'] = top_sources
    return changes


def normalize_unambiguous_review_fields(value, *, single_target=None):
    """Hoist nested measurement/body_source keys and bind unambiguous single-target replies."""
    if not isinstance(value, dict):
        return []
    changes = []
    edits = value.get('edits')
    if isinstance(edits, list):
        for index, edit in enumerate(edits, 1):
            if not isinstance(edit, dict) or edit.get('op') != 'set_contact':
                continue
            position = edit.get('position')
            if not isinstance(position, dict):
                continue
            if position.get('type') == 'hole_id' and isinstance(position.get('hole_id'), str):
                position['type'] = 'hole'
                changes.append({'edit': index, 'conversion': 'hole_id_type_to_hole'})
            elif (position.get('type') == 'pixel' and 'xy' not in position
                  and 'entry_px' in position and isinstance(position.get('image_id'), str)):
                position['xy'] = position.pop('entry_px')
                changes.append({'edit': index, 'conversion': 'pixel_entry_px_to_xy'})
    evidence = value.get('evidence')
    observations = evidence.get('observations') if isinstance(evidence, dict) else None
    if isinstance(observations, list):
        for index, entry in enumerate(observations, 1):
            if not isinstance(entry, dict):
                continue
            meas = entry.get('measurement')
            if not isinstance(meas, dict):
                continue
            for key in ('entry_px', 'lead_px', 'lead_image_id', 'choice_id', 'holes'):
                if key not in entry and key in meas:
                    entry[key] = meas[key]
                    changes.append({'observation': index, 'conversion': f'hoisted_measurement_{key}'})
    for container_name, container in (('top', value), ('evidence', evidence)):
        sources = container.get('body_sources') if isinstance(container, dict) else None
        if isinstance(sources, list):
            for idx, entry in enumerate(sources, 1):
                for conv in _normalize_body_source_entry(entry):
                    changes.append({'container': container_name, 'body_source': idx, 'conversion': conv})
    if single_target is not None and value.get('target_id') is None:
        mentioned = []
        for rows in (edits, observations, value.get('body_sources'),
                     evidence.get('body_sources') if isinstance(evidence, dict) else None):
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict) and isinstance(row.get('object_id'), str):
                        mentioned.append(row['object_id'])
        if mentioned and set(mentioned) == {single_target}:
            value['target_id'] = single_target
            changes.append({'field': 'target_id', 'conversion': 'inferred_unambiguous_single_target'})
    return changes


def normalize_reader_encoding(value, stage):
    changes = []
    if stage == 'opening':
        scene = value.get('scene')
        instances = scene.get('instances', []) if isinstance(scene, dict) else []
        if not isinstance(instances, list):
            return changes
        for obj in instances:
            pins = obj.get('pins') if isinstance(obj, dict) else None
            if not isinstance(pins, list):
                continue
            for pin in pins:
                if not isinstance(pin, dict):
                    continue
                for name in ('hole', 'external'):
                    if pin.get(name) == '':
                        pin[name] = None
                        changes.append({'object': obj.get('id'), 'pin': pin.get('label'),
                                        'field': name, 'conversion': 'empty_string_to_null'})
    elif stage == 'review':
        edits = value.get('edits')
        if not isinstance(edits, list):
            return changes
        for index, edit in enumerate(edits, 1):
            if not isinstance(edit, dict) or edit.get('op') != 'set_contact':
                continue
            position = edit.get('position')
            if isinstance(position, dict) and position.keys() == {'hole'} and isinstance(position['hole'], str):
                edit['position'] = {'type': 'hole', 'hole_id': position['hole']}
                changes.append({'edit': index, 'conversion': 'hole_alias_to_typed_position'})
    return changes
