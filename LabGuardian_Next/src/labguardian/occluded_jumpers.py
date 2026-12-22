"""Match independently observed jumper ends across a bounded occlusion."""

from collections import Counter, defaultdict
from itertools import permutations
import re

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .contact_verifier import observed_frames, readers
from .spatial_jumpers import _world_to_pixels


SOURCE_KIND = 'occluded_jumper_path'
COLOR_NAMES = {'red': '红', 'orange': '橙', 'yellow': '黄', 'green': '绿', 'blue': '蓝'}


def _color(obj, *, include_neutral=False):
    description = ' '.join(obj.get(key, '') for key in ('description', 'notes') if isinstance(obj.get(key), str))
    palette = {**COLOR_NAMES, 'black': '黑'} if include_neutral else COLOR_NAMES
    matched = [color for color, label in palette.items()
               if label in description or re.search(rf'\b{color}\b', description, re.IGNORECASE)]
    return matched[0] if len(matched) == 1 else None


def _photo_data(frames, kernels, *, include_neutral=False):
    images = {}
    for obs, frame in frames.items():
        masks = {color: kernels['trace_evidence'].wire_color(frame.rgb, color) for color in COLOR_NAMES}
        if include_neutral:
            masks['black'] = kernels['trace_evidence'].wire_color(frame.rgb, 'black')
        images[obs] = (frame.view['camera'], masks, np.max(frame.rgb, axis=2) < .50)
    return images


def _rival_geometry(color, photos, cores):
    supported = [points for hue, points in cores if hue == color and len(points)]
    if not supported:
        return None, {}
    world = np.concatenate(supported)
    by_view = {}
    for obs, (camera, _, _) in photos.items():
        positions = _world_to_pixels(camera, world)
        valid = np.isfinite(positions).all(axis=1)
        if valid.any():
            ranges = np.linalg.norm(world[valid] - np.asarray(camera['position']), axis=1)
            by_view[obs] = (cKDTree(positions[valid]), ranges)
    return cKDTree(world), by_view


def _evidence(points, color, photos, rival_views, unit):
    seen, blocked, pixels = {}, {}, {}
    depth_occluded = np.zeros(len(points), dtype=bool)
    for obs, (camera, masks, dark) in photos.items():
        xy = _world_to_pixels(camera, points)
        valid = (np.isfinite(xy).all(axis=1) & (xy >= 0).all(axis=1)
                 & (xy <= (camera['width'] - 1, camera['height'] - 1)).all(axis=1))
        x, y = np.rint(xy[valid]).astype(int).T
        on_color = np.zeros(len(xy), dtype=bool)
        occluder = np.zeros(len(xy), dtype=bool)
        on_color[valid] = masks[color][y, x]
        other = np.logical_or.reduce([mask[y, x] for hue, mask in masks.items() if hue not in (color, 'black')])
        occluder[valid] = dark[y, x] | (other & ~on_color[valid])
        if obs in rival_views:
            tree, ranges = rival_views[obs]
            distance, index = tree.query(xy[valid])
            current = np.linalg.norm(points[valid] - np.asarray(camera['position']), axis=1)
            behind_rival = (distance <= 2.5) & (current > ranges[index] + .22 * unit)
            on_color[valid] &= ~behind_rival
            occluder[valid] |= behind_rival
            depth_occluded[valid] |= behind_rival
        seen[obs], blocked[obs], pixels[obs] = on_color, occluder, xy
    return seen, blocked, pixels, depth_occluded


def _measured_landings(holes, color, photos, unit):
    side = np.linspace(-.33, .33, 7)
    heights = np.arange(.12, 1.45, .11) if color == 'black' else [.15, .26, .36, .47]
    offsets = np.stack(np.meshgrid(side, heights, side, indexing='ij'), axis=-1).reshape(-1, 3)
    offsets = offsets[np.linalg.norm(offsets[:, ::2], axis=1) <= .35] * unit
    world = np.asarray(list(holes.values()))[:, None, :] + offsets
    seen, blocked, _, _ = _evidence(world.reshape(-1, 3), color, photos, {}, unit)
    votes = np.count_nonzero(list(seen.values()), axis=0)
    supported = (votes >= 2) & np.logical_and.reduce([seen[obs] | blocked[obs] for obs in seen])
    rows = {}
    for name, hits in zip(holes, supported.reshape(world.shape[:2]), strict=True):
        levels = offsets[hits, 1]
        if color == 'black' and (len(levels) < 14 or max(levels) < .72 * unit):
            continue
        if len(levels) >= 8 and len(np.unique(levels)) >= 3 and min(levels) <= .27 * unit:
            rows[name] = {'samples': int(len(levels)), 'height_levels': int(len(np.unique(levels)))}
    return rows


def _shortest_path(cost, start, finish):
    total = np.full(cost.shape, np.inf)
    total[0] = np.where(start[0], cost[0], np.inf)
    for index in range(1, len(cost)):
        preceding = ndimage.minimum_filter(total[index - 1], size=(3, 5), mode='constant', cval=np.inf)
        total[index] = cost[index] + np.where(start[index], 0., preceding)
    options = np.where(finish, total, np.inf)
    if not np.isfinite(options).any():
        return None
    index, x, y = np.unravel_index(np.argmin(options), options.shape)
    reverse = [(index, x, y)]
    while not start[index, x, y]:
        low_x, low_y = max(x - 1, 0), max(y - 2, 0)
        window = total[index - 1, low_x:x + 2, low_y:y + 3]
        dx, dy = np.unravel_index(np.argmin(window), window.shape)
        index, x, y = index - 1, low_x + dx, low_y + dy
        reverse.append((index, x, y))
    return tuple(np.asarray(reverse[::-1]).T)


def _bounded_path(first, last, color, photos, rival_tree, rival_views, unit):
    horizontal = last - first
    horizontal[1] = 0
    length = np.linalg.norm(horizontal)
    # A chord corridor protects the rule from switching to a different nearby wire.
    along = horizontal / length
    side = np.array([-along[2], 0., along[0]])
    axis = np.linspace(0, length, round(length / (.12 * unit)) + 1)
    width = np.arange(-9, 10) * (.12 * unit)
    height = np.arange(.15, 4.51, .12) * unit
    grid = (first + axis[:, None, None, None] * along + width[None, :, None, None] * side
            + height[None, None, :, None] * [0., 1., 0.])
    points = grid.reshape(-1, 3)
    observed, blocked, projected, depth_occluded = _evidence(points, color, photos, rival_views, unit)
    votes = np.count_nonzero(list(observed.values()), axis=0).reshape(grid.shape[:-1])
    viable = np.logical_and.reduce([observed[obs] | blocked[obs] for obs in photos]).reshape(votes.shape)
    if rival_tree is not None:
        viable &= rival_tree.query(points)[0].reshape(votes.shape) >= .26 * unit
    if color == 'black':
        # A dark socket or shadow is common. Neutral traces must be visible
        # in two cameras along their entire path and rise clear of the board.
        viable &= votes >= 2
    cost = np.take([np.inf, 3., 1.4, 1.], votes)
    cost[(votes == 0) & depth_occluded.reshape(votes.shape)] = 9.
    cost[~viable] = np.inf
    cost += .25 * np.abs(width[None, :, None] / unit) + .07 * height[None, None, :] / unit
    near_seat = (np.abs(width[None, :, None]) <= .34 * unit) & (height[None, None, :] <= .61 * unit)
    start = ((axis[:, None, None] ** 2 + width[None, :, None] ** 2) <= (.39 * unit) ** 2) & near_seat
    finish = (((length - axis[:, None, None]) ** 2 + width[None, :, None] ** 2) <= (.39 * unit) ** 2) & near_seat
    path = _shortest_path(cost, start & (votes >= 2), finish & (votes >= 2))
    if path is None:
        return None, 'no_evidence_supported_route'

    counts = votes[path]
    height_above_board = grid[path][:, 1] - first[1]
    if color == 'black' and np.mean(height_above_board >= .7 * unit) < .35:
        return None, 'neutral_path_does_not_rise_clear_of_board'
    labels, runs = ndimage.label(counts < 2)
    gap = 0. if runs == 0 else np.bincount(labels)[1:].max() * (axis[1] - axis[0])
    hidden, hidden_runs = ndimage.label(counts == 0)
    hidden_gap = 0. if hidden_runs == 0 else np.bincount(hidden)[1:].max() * (axis[1] - axis[0])
    multiview = np.mean(counts >= 2)
    if multiview < .60 or gap > min(2.8 * unit, .26 * length) or hidden_gap > .75 * unit:
        return None, 'insufficient_multiview_continuity'

    pix = {obs: projected[obs].reshape((*votes.shape, 2))[path] for obs in photos}
    seen = {obs: observed[obs].reshape(votes.shape)[path] for obs in photos}
    return {'path': grid[path], 'views_per_point': counts, 'pixels': pix, 'seen': seen,
            'multiview_fraction': round(float(multiview), 3), 'longest_occluded_span': round(float(gap / unit), 3),
            'fully_occluded_span': round(float(hidden_gap / unit), 3)}, None


def _path_owners(sources, candidates, planner, path):
    tracks = {obs: cKDTree(points[path['seen'][obs] & (path['views_per_point'] >= 2)])
              for obs, points in path['pixels'].items() if np.any(path['seen'][obs] & (path['views_per_point'] >= 2))}
    supported = defaultdict(set)
    for source in sources:
        obs = source.get('observation')
        marks = np.asarray(source.get('body_points_native', []))
        if source['object'] not in candidates or obs not in tracks or len(marks) < 2:
            continue
        pitch = planner.pitches[source['view_id']]
        hits = marks[tracks[obs].query(marks)[0] <= .49 * pitch]
        if len(hits) >= 2 and np.linalg.norm(np.ptp(hits, axis=0)) >= .8 * pitch:
            supported[source['object']].add(obs)
    return {owner: sorted(views) for owner, views in supported.items() if len(views) >= 2}


def _possible_pairs(ident, color, known, measured, holes, occupancy, unit):
    if color == 'black':
        origins = sorted(known & measured.keys())
    elif known <= measured.keys() and not any(occupancy[hole] - {ident} for hole in known):
        origins = [min(known)]
    else:
        origins = []
    used = set()
    for origin in origins:
        if occupancy[origin] - {ident}:
            continue
        for mate in sorted(measured.keys() - {origin}):
            span = np.linalg.norm(holes[origin][::2] - holes[mate][::2]) / unit
            maximum = 7.5 if color == 'black' else 24
            pair = tuple(sorted((origin, mate)))
            if not occupancy[mate] - {ident} and 1.4 <= span <= maximum and pair not in used:
                used.add(pair)
                yield origin, mate


def _assign_roles(pins, pair, board, verified, *, refine):
    labels = [pin['label'] for pin in pins]
    old = {pin['label']: pin['hole'] for pin in pins if pin.get('hole')}
    for values in permutations(pair):
        proposed = dict(zip(labels, values, strict=True))
        if all(proposed[label] == hole for label, hole in old.items()):
            return proposed
        unchanged = [label for label, hole in old.items() if proposed[label] == hole]
        if not refine or len(old) != 2 or len(unchanged) != 1:
            continue
        label = next(role for role in old if role not in unchanged)
        if label not in verified and board[old[label]] == board[proposed[label]]:
            return proposed
    return None


def verify_occluded_jumpers(state, deliveries, planner, accepted_cores, *, include_neutral=False, propose_only=False):
    """Test all independently observed mates for a jumper with an initial anchor."""
    occupancy = defaultdict(set)
    inventory_colors = defaultdict(set)
    wires = []
    for obj in state.current['instances']:
        ident, pins = obj['id'], obj['pins']
        known = [pin['hole'] for pin in pins if pin.get('hole')]
        for hole in known:
            occupancy[hole].add(ident)
        color = _color(obj, include_neutral=include_neutral) if obj['category'] == 'wire' else None
        if color:
            inventory_colors[color].add(ident)
        if (obj['category'] != 'wire' or len(pins) != 2 or not known or len(set(known)) != len(known)
                or any(pin.get('external') or pin.get('connection_state') == 'open' for pin in pins)
                or len(state.verified_contacts.get(ident, {})) == 2):
            continue
        if color:
            wires.append((ident, pins, color, set(known)))
    if not wires:
        return {}

    kernels, _ = readers()
    frames = observed_frames(state.images, deliveries, kernels['trace_evidence'].Frame)
    if len(frames) != 3:
        return {}
    photos = _photo_data(frames, kernels, include_neutral=any(row[2] == 'black' for row in wires))
    unit = planner.world_pitch
    holes = {row['hole_id']: np.asarray([row['center'][key] for key in 'xyz']) for row in state.images.holes}
    landings = {color: _measured_landings(holes, color, photos, unit) for color in {row[2] for row in wires}}
    winner, audit = {}, {}
    for ident, pins, color, known in wires:
        measured = landings[color]
        receipt = audit.setdefault(ident, {'color': color, 'status': 'unresolved', 'eligible_ends': sorted(known & measured.keys()),
                                          'excluded_owned_holes': sorted(hole for hole in measured if occupancy[hole] - {ident}),
                                          'candidates': []})
        rivals = [core for owner, core in accepted_cores.items() if owner != ident]
        rival_tree, rival_views = _rival_geometry(color, photos, rivals)
        matches = []
        for origin, mate in _possible_pairs(ident, color, known, measured, holes, occupancy, unit):
            path, reason = _bounded_path(holes[origin], holes[mate], color, photos, rival_tree, rival_views, unit)
            match = {'holes': [origin, mate], 'status': reason, 'landings': {name: measured[name] for name in (origin, mate)}}
            receipt['candidates'].append(match)
            if path is None:
                continue
            owners = _path_owners(state.sources, inventory_colors[color], planner, path)
            accepted = set(owners) == {ident}
            match.update(status='candidate' if accepted else 'body_identity_unresolved',
                         multiview_fraction=path['multiview_fraction'], longest_occluded_span=path['longest_occluded_span'],
                         fully_occluded_span=path['fully_occluded_span'], source_observations=owners.get(ident, []),
                         competing_sources=sorted(owners.keys() - {ident}))
            if accepted:
                matches.append((origin, mate, path, match))
        if len(matches) != 1:
            continue
        origin, mate, path, match = matches[0]
        positions = _assign_roles(pins, (origin, mate), state.images.board, state.verified_contacts.get(ident, {}),
                                  refine=color == 'black')
        if positions is not None:
            winner[ident] = (pins, positions, path, match)

    claimed = Counter(hole for _, positions, _, _ in winner.values() for hole in positions.values())
    for ident, (pins, positions, path, match) in winner.items():
        if any(claimed[hole] != 1 for hole in positions.values()):
            audit[ident]['status'] = 'unresolved_competing_wire'
            continue
        if propose_only:
            audit[ident].update(status='proposed', proof=match, candidate_holes=sorted(positions.values()),
                                proposed_positions=positions)
            continue
        changed = [pin for pin in pins if pin.get('hole') != positions[pin['label']]]
        edits = [{'op': 'set_contact', 'object_id': ident, 'label': pin['label'],
                  'position': {'type': 'hole', 'hole_id': positions[pin['label']]}} for pin in changed]
        revisions = state.revise(edits, require_atomic=True) if edits else []
        if any(row['status'] != 'applied' for row in revisions):
            audit[ident].update(status='withheld', revisions=revisions)
            continue
        body = {}
        for obs, pixels in path['pixels'].items():
            points = pixels[path['seen'][obs] & (path['views_per_point'] >= 2)]
            if len(points) < 10:
                continue
            marks = points[np.linspace(.15 * len(points), .83 * len(points), num=5, dtype=int)].round(2).tolist()
            body[obs] = marks
            state.sources.append({'id': f'occlusion_{ident}_{obs}', 'object': ident, 'observation': obs,
                                  'view_id': frames[obs].metadata['view_id'], 'kind': SOURCE_KIND,
                                  'body_points_native': marks})
        state.verified_contacts.setdefault(ident, {}).update(positions)
        status = ('refined_same_group_contact' if any(pin.get('hole') for pin in changed)
                  else 'applied' if edits else 'reconfirmed')
        audit[ident].update(status=status, revisions=revisions, proof=match,
                            body=body, world_path=path['path'].round(3).tolist(),
                            views_per_point=path['views_per_point'].tolist())
    return audit
