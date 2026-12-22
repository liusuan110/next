"""Conservative conductive-group inference from visible TO-92 distal lead segments."""

from collections import Counter, defaultdict
from copy import deepcopy
from math import dist, hypot

import numpy as np

from .geometry import project, to_native
from .rulers import geometry_frame, require_content
from .state import INPUT_ERRORS


def segment_holes(images, pose, role, view, tail):
    """Return every hole inside the calibrated distal continuation corridor."""
    start, stop = tail
    length = dist(start, stop)
    pitch = pose['by_view'][view]['pitch_native']
    if length < .12 * pitch:
        return set()
    ux, uy = (stop[0] - start[0]) / length, (stop[1] - start[1]) / length
    x, _, z = pose['root_world'][role]
    possible = {h['hole_id'] for h in images.holes if hypot(h['center']['x']-x, h['center']['z']-z) <= 2.4}
    valid = set()
    for hole in images.projected[view]:
        if hole['hole_id'] not in possible:
            continue
        dx, dy = hole['xy'][0] - stop[0], hole['xy'][1] - stop[1]
        along, across = dx * ux + dy * uy, abs(dx * uy - dy * ux)
        if -.18 * pitch <= along <= .90 * pitch and across <= .22 * pitch + .28 * max(along, 0):
            valid.add(hole['hole_id'])
    return valid


def group_consensus(by_view, board):
    """Keep all common physical candidates, and require agreement on an electrical group."""
    if not by_view:
        return 'no_usable_distal_segment', set()
    candidates = set.intersection(*by_view.values())
    if not candidates:
        return 'no_common_hole_candidate', candidates
    if len({board[hole] for hole in candidates}) != 1:
        return 'across_conductive_groups', candidates
    return 'same_conductive_group', candidates


def observe_segment(images, pose, frames, claim):
    frame = frames[claim['image_id']]
    view = frame['view_id']
    local = pose['by_view'][view]
    role = claim['pin']
    if not isinstance(claim['tail_px'], list) or len(claim['tail_px']) != 2:
        raise ValueError('two_ordered_tail_points_required')
    coordinates = [claim['root_px'], *claim['tail_px']]
    for xy in coordinates:
        require_content(frame, xy)
    root, *tail = [to_native(geometry_frame(frame), xy) for xy in coordinates]
    distances = {name: dist(root, predicted) for name, predicted in local['proximal_native'].items()}
    nearest = sorted(distances, key=distances.get)
    separation = local['separation_native']
    if (nearest[0] != role or distances[role] > .80 * separation
            or distances[nearest[1]] - distances[role] < .10 * separation):
        raise ValueError('visible_root_not_uniquely_owned_by_the_stated_role')
    pitch = local['pitch_native']
    x0, y0, x1, y1 = local['seat_search_rect_native']
    if any(not (x0 <= x <= x1 and y0 <= y <= y1) for x,y in tail):
        raise ValueError('distal_segment_outside_package_vicinity')
    if dist(*tail) < .12 * pitch or dist(root, tail[-1]) < .35 * pitch:
        raise ValueError('no_distinct_distal_segment')
    holes = segment_holes(images, pose, role, view, tail)
    return {'image_id': claim['image_id'], 'view_id': view, 'role': role, 'root_native': root,
            'tail_native': tail, 'hole_candidates': sorted(holes)}


def rgb_shaft_candidates(images, pose, frame, role):
    """Test a lower shaft above each hole, without sampling the hole mouth itself."""
    root = np.array(pose['root_world'][role])
    base = np.array(pose['root_world']['base'])
    outward = np.array(pose['flat_face_outward_world'])
    across = np.cross([0,1,0],outward)
    pitch = pose['by_view'][frame.metadata['view_id']]['pitch_native']
    heights = np.linspace(.20, min(.84, .67 * pose['body_gap_pitches']), 13)
    view = frame.view['camera']
    accepted = {}
    for hole in images.holes:
        foot = np.array([hole['center'][axis] for axis in 'xyz'])
        side = (foot - base) @ across
        lane = {'emitter':side < -.42,'base':abs(side) <= .48,'collector':side > .42}
        if (not lane[role] or abs((foot-root) @ outward) > 1.10
                or np.linalg.norm((foot-root)[[0,2]]) > 1.65):
            continue
        # The exposed lower part may be close to vertical or lean toward the package.
        for lean in (0., .30, .60):
            drift = (root-foot)*[1,0,1] / pose['body_gap_pitches'] * lean
            path = np.array([project(dict(zip('xyz',foot+h*([0,1,0]+drift))),view) for h in heights])
            vector = path[-1]-path[0]
            length = np.linalg.norm(vector)
            if length < .22*pitch or not all(frame.contains(xy) for xy in path):
                continue
            cross = np.array([-vector[1],vector[0]])/length
            offsets = np.array([-.14,-.095,0.,.095,.14])*pitch
            rgb = frame.sample((path[:,None,:]+offsets[None,:,None]*cross).reshape(-1,2)).reshape(len(path),5,3)
            shade = rgb.mean(axis=2)
            center = shade[:,2]
            flank_difference = center[:,None] - np.column_stack((shade[:,:2].mean(axis=1),shade[:,3:].mean(axis=1)))
            contrast = np.abs(flank_difference)
            ridge = ((np.sign(flank_difference[:,0]) == np.sign(flank_difference[:,1]))
                     & (contrast.min(axis=1) >= .023) & (contrast.max(axis=1) >= .055)
                     & (center >= .34) & (np.ptp(rgb[:,2],axis=1) <= .12))
            visible = np.flatnonzero(ridge)
            if len(visible) < 6 or visible[0] > 3 or np.diff(visible).max() > 3:
                continue
            strength = float(np.sum(contrast[visible].min(axis=1)))
            if strength > accepted.get(hole['hole_id'],{}).get('strength',0):
                accepted[hole['hole_id']] = {'strength':strength,'visible_shaft_native':path[visible].tolist()}
    return accepted


def infer_groups(state, ident, pose, frames, claims, allowed_roles, rgb_frames, *, propose_only=False):
    receipts = {'status': 'evaluated', 'segments': [], 'roles': {}}
    if pose.get('status') != 'roles_assigned':
        return {**receipts, 'status': 'housing_pose_unresolved'}
    obj = next(obj for obj in state.current['instances'] if obj['id'] == ident)
    sites = defaultdict(lambda: defaultdict(list))
    for claim in claims:
        if not isinstance(claim, dict) or claim.get('object_id') != ident:
            continue
        try:
            observation = observe_segment(state.images, pose, frames, claim)
        except INPUT_ERRORS as error:
            receipts['segments'].append({'claim':claim,'status':'withheld','reason':str(error)})
            continue
        sites[observation['role']][observation['view_id']].append(set(observation['hole_candidates']))
        receipts['segments'].append({**observation,'status':'located'})
    occupied = {pin['hole'] for obj in state.current['instances'] for pin in obj['pins'] if pin.get('hole')}
    occupied.update(hole for item in state.current['instances'] for pin in item['pins']
                    for hole in pin.get('hole_candidates') or [])
    options = {}
    for pin in obj['pins']:
        role = pin['label']
        if role not in allowed_roles:
            continue
        row = receipts['roles'][role] = {}
        if (pin.get('connection_state') in ('open','external') or pin.get('hole') or pin.get('hole_candidates')):
            row['status'] = 'retained_existing_contact'
            continue
        by_view = {name:set.intersection(*claims) for name,claims in sites[role].items()}
        if not by_view:
            evidence = {frame.metadata['view_id']:rgb_shaft_candidates(state.images,pose,frame,role)
                        for frame in rgb_frames.values() if frame.metadata['view_id'] in pose['by_view']}
            row['rgb_shaft_evidence'] = evidence
            by_view = {name:set(support) for name,support in evidence.items() if support}
        status, candidates = group_consensus(by_view, state.images.board)
        row.update(status=status, candidate_holes=sorted(candidates),
                   candidate_groups=sorted({state.images.board[hole] for hole in candidates}),
                   views={key:sorted(value) for key,value in by_view.items()})
        if status == 'same_conductive_group':
            free = candidates - occupied
            if free:
                options[role] = free
            else:
                row['status'] = 'candidate_holes_already_occupied'

    counts = Counter(hole for holes in options.values() for hole in holes)
    edits = []
    proposed_holes = {}
    for pin in obj['pins']:
        role = pin['label']
        if role not in options:
            continue
        row = receipts['roles'][role]
        if any(counts[hole] > 1 for hole in options[role]):
            row['status'] = 'competing_to92_roles'
            continue
        chosen = sorted(options[role])
        proposed_holes[role] = chosen
        if propose_only:
            row.update(status='proposed', candidate_holes=chosen, physical_hole=None)
        else:
            row.update(status='group_confirmed', accepted_holes=chosen, physical_hole=None)
            edits.append({'op': 'set_contact', 'object_id': ident, 'label': role,
                          'position': {'type': 'hole_candidates', 'holes': chosen}})
    if proposed_holes:
        receipts['proposed_holes'] = proposed_holes
    if edits and not propose_only:
        if hasattr(state, 'revise'):
            receipts['revisions'] = state.revise(edits, require_atomic=True)
        else:
            recorded = deepcopy(state.recorded)
            target = next(item for item in recorded['instances'] if item['id'] == ident)
            for pin in target['pins']:
                if pin['label'] in proposed_holes:
                    pin['hole_candidates'] = proposed_holes[pin['label']]
            derived, package = state.derive(recorded)
            state.commit(recorded, derived, package)
    return receipts
