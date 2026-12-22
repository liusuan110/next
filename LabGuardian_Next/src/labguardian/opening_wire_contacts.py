"""Bind a wire's local body and its observed hole entry before accepting a contact."""

from collections import defaultdict
from copy import deepcopy
from math import dist

from .geometry import point, to_native
from .rulers import geometry_frame, require_content


PROMPT = (
    '\nFor each wire, inspect its two ends separately. In scene, leave its board-side pins unknown '
    'with hole and external null. Keep any given external pin and any clearly open end as usual. '
    'Keep the same scene ID and pin label when looking across views, especially for wires of the '
    'same color or wires that cross. Add a top-level opening_wire_contacts array. For a visible '
    'seated end write {"object_id":"W1","pin":"1","status":"supported","image_id":"obs_02",'
    '"body_points_display":[[x1,y1],[x2,y2]],"entry_px":[x3,y3],"reason":"brief visual evidence"}. '
    'Use your actual wire ID and catalog pin label. Use two distinct points on the local insulated '
    'body near this end and a third point at the actual hole mouth where this end enters the board, '
    'all in the same delivered view. Follow that end from the insulated body onto its own metal. '
    'A wire crossing over a hole or continuing toward another end is insufficient. The other end may '
    'use a different view. Use exact full displayed pixels, including margins. The program will '
    'map entry_px to a hole. If the body-to-entry link or the mouth is unclear, give object_id, pin, '
    'status "uncertain" and reason without entry_px. Include visible wire inventory and body_sources '
    'even when neither end can be located. Other categories keep the regular scene format.'
)

SOURCE_KIND = 'opening_wire_end_body'


def without_wire_holes(reply):
    scene = deepcopy(reply['scene'])
    for obj in scene['instances']:
        if not isinstance(obj, dict) or obj.get('category') != 'wire' or not isinstance(obj.get('pins'), list):
            continue
        for pin in obj['pins']:
            if isinstance(pin, dict) and pin.get('external') is None and (
                pin.get('hole') is not None or pin.get('connection_state') == 'board_contact'
            ):
                pin.update(hole=None, connection_state='unknown')
    return {**reply, 'scene': scene}


def commit_wire_contacts(state, claims, delivered_ids):
    if not isinstance(claims, list):
        return [{'status': 'withheld', 'reason': 'missing_or_invalid_opening_wire_contacts'}]
    wires = {(obj['id'], pin['label']): pin for obj in state.current['instances']
             if obj['category'] == 'wire' for pin in obj['pins']}
    accepted = defaultdict(list)
    receipts = []
    for index, claim in enumerate(claims, 1):
        row = {'claim': index, 'status': 'withheld'}
        receipts.append(row)
        try:
            ident, label = claim['object_id'], claim['pin']
            key = ident, label
            row.update(object_id=ident, pin=label)
            pin = wires[key]
            if pin.get('external') is not None or pin.get('connection_state') == 'open':
                raise ValueError('not_a_board_side_contact')
            if claim.get('status') != 'supported':
                raise ValueError('reader_left_end_uncertain')
            observation = claim['image_id']
            if observation not in delivered_ids:
                raise ValueError('image_not_delivered')
            frame = state.frames[observation]
            entry = claim['entry_px']
            body = claim['body_points_display']
            if not isinstance(body, list) or len(body) != 2:
                raise ValueError('two_distinct_local_body_points_required')
            for xy in body:
                point(xy, *frame['display_size'])
                require_content(frame, xy)
            native = [to_native(geometry_frame(frame), xy) for xy in body]
            hit = state.images.locate(frame, entry)
            row.update(image_id=observation, view_id=frame['view_id'], body_points_native=native,
                       entry_native=hit['native'], hole=hit['hole'], candidates=hit['candidates'])
            if not hit['hole']:
                raise ValueError('no_unique_calibrated_hole')
            pitch = hit['local_pitch']
            if dist(*native) < .15 * pitch or min(dist(xy, hit['native']) for xy in native) > 3 * pitch:
                raise ValueError('body_marks_not_distinct_and_local_to_entry')
            accepted[key].append(row)
        except (KeyError, TypeError, ValueError) as error:
            row['reason'] = str(error)

    occupied = {pin['hole'] for obj in state.current['instances'] for pin in obj['pins'] if pin.get('hole')}
    by_hole = defaultdict(list)
    for key, rows in accepted.items():
        if len({row['hole'] for row in rows}) != 1:
            for row in rows:
                row['reason'] = 'views_disagree_on_hole'
            continue
        by_hole[rows[0]['hole']].append((key, rows))

    edits, selected = [], []
    for hole, owners in by_hole.items():
        if hole in occupied or len(owners) != 1:
            for _, rows in owners:
                for row in rows:
                    row['reason'] = 'occupied_or_competing_contact'
            continue
        (ident, label), rows = owners[0]
        row = rows[0]
        claim = claims[row['claim'] - 1]
        edits.append({'op': 'set_contact', 'object_id': ident, 'label': label,
                      'position': {'type': 'pixel', 'image_id': row['image_id'], 'xy': claim['entry_px']}})
        selected.append(rows)
    for result in state.revise(edits) if edits else []:
        for index in result['edits']:
            for row in selected[index - 1]:
                row.update(status=result['status'], writer_version=result['version'])
                if result['errors']:
                    row['writer_errors'] = result['errors']
                if result['status'] in {'applied', 'unchanged'}:
                    state.verified_contacts.setdefault(row['object_id'], {})[row['pin']] = row['hole']
                    state.sources.append({'id': f'opening_wire_{row["claim"]:03}', 'object': row['object_id'],
                                          'view_id': row['view_id'], 'observation': row['image_id'],
                                          'kind': SOURCE_KIND, 'body_points_native': row['body_points_native'],
                                          'lead_points_native': {row['pin']: row['body_points_native'][0]}})
    return receipts
