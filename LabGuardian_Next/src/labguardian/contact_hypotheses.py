"""Select compatible component layouts from registered visual evidence."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

from .contact_review import mirror_visible, supports_hole


@dataclass
class LayoutHypothesis:
    object_id: str
    pins: dict
    weight: int
    basis: str

    def public(self):
        return {'object_id': self.object_id, 'contacts': self.pins, 'basis': self.basis, 'support': self.weight}


def _problem(layouts, exclusive, required_contact=None):
    """One shared feasible region for planning, contact decisions and diagnostics."""
    by_owner = defaultdict(list)
    for pair in exclusive:
        for ident in pair:
            by_owner[ident].append(tuple(pair))
    groups = defaultdict(list)
    for i, candidate in enumerate(layouts):
        groups['body', candidate.object_id].append(i)
        for claim in candidate.pins.values():
            groups['hole', claim['hole']].append(i)
        for pair in by_owner[candidate.object_id]:
            groups['identity', pair].append(i)
    if required_contact is not None:
        owner, pin, hole = required_contact
        required = [i for i, layout in enumerate(layouts) if layout.object_id == owner
                    and layout.pins.get(pin, {}).get('hole') == hole]
        if not required:
            return None
        groups['required', required_contact] = required
    positions = [(r, col) for r, cols in enumerate(groups.values()) for col in cols]
    rows, cols = zip(*positions, strict=True)
    matrix = csc_matrix((np.ones(len(positions)), (rows, cols)), shape=(len(groups), len(layouts)))
    weights = np.array([candidate.weight for candidate in layouts])
    lower = np.zeros(len(groups))
    if required_contact is not None:
        lower[-1] = 1
    constraints = LinearConstraint(matrix, lower, 1)

    def solve(upper, excluded=()):
        return milp(-weights, integrality=np.ones(len(layouts)), bounds=Bounds(0, upper),
                    constraints=[constraints, *excluded], options={'mip_rel_gap': 0.0})

    return groups, solve


def optimal_layouts(layouts, exclusive, *, limit=64):
    """Enumerate global maxima. An incomplete sample cannot certify agreement."""
    if limit < 1:
        raise ValueError('The optimal assignment audit needs at least one solution')
    if not layouts:
        return [[]], True
    _, solve = _problem(layouts, exclusive)
    upper = np.ones(len(layouts))
    solutions, excluded = [], []
    best = None
    while True:
        result = solve(upper, excluded)
        if solutions and result.status == 2:  # infeasible after excluding previous optima
            return solutions, True
        if not result.success:
            raise RuntimeError(f'Cannot audit optimal assignments: {result.message}')
        # Every layout has integer support. Exclude exactly the current binary vector.
        score = round(-result.fun)
        if best is not None and score != best:
            return solutions, True
        if len(solutions) >= limit:
            return solutions, False
        best = score
        active = result.x > .5
        solutions.append([layouts[i] for i in np.flatnonzero(active)])
        excluded.append(LinearConstraint(np.where(active, 1., -1.), -np.inf, active.sum() - 1))


def choose_layouts(layouts, exclusive, *, audit_ties=True, required_contact=None):
    """Select at most one layout per body, identity slot and physical hole."""
    problem = _problem(layouts, exclusive, required_contact) if layouts else None
    if problem is None:
        return [], []
    groups, solve = problem

    upper = np.ones(len(layouts))
    optimum = solve(upper)
    if not optimum.success:
        raise RuntimeError(f'Unable to resolve board-contact alternatives: {optimum.message}')
    if not audit_ties:
        return [layouts[i] for i in np.flatnonzero(optimum.x > .5)], []
    overlapping = {i for group in groups.values() if len(group) > 1 for i in group}
    accepted, tied = [], []
    for i in np.flatnonzero(optimum.x > .5):
        if i in overlapping:
            upper[i] = 0
            alternate = solve(upper)
            upper[i] = 1
            if not alternate.success:
                raise RuntimeError(f'Unable to assess ambiguity in board contacts: {alternate.message}')
            if round(alternate.fun) == round(optimum.fun):
                ties = [j for j in np.flatnonzero(alternate.x > .5) if optimum.x[j] < .5]
                tied.append((layouts[i], [layouts[j] for j in ties]))
                if layouts[i].basis in ('registered_body', 'partial_package'):
                    # Keep only terminals present at this same location in every
                    # optimal solution. Complete wire and pose claims stay atomic.
                    certain = {}
                    for pin, row in layouts[i].pins.items():
                        same = [j for j in groups['body', layouts[i].object_id]
                                if layouts[j].pins.get(pin, {}).get('hole') == row['hole']]
                        upper[same] = 0
                        alternative = solve(upper)
                        upper[same] = 1
                        if not alternative.success:
                            raise RuntimeError(f'Unable to assess terminal ambiguity: {alternative.message}')
                        if round(alternative.fun) != round(optimum.fun):
                            certain[pin] = row
                    if certain:
                        accepted.append(LayoutHypothesis(layouts[i].object_id, certain, layouts[i].weight,
                                                         layouts[i].basis))
                continue
        accepted.append(layouts[i])
    return accepted, tied


def close_alternatives(layouts, exclusive, best, board):
    """Best feasible node change per body within one support point, for planning only."""
    if not layouts:
        return
    groups, solve = _problem(layouts, exclusive)
    cost = sum(row.weight for row in best)
    for winner in best:
        indices = groups['body', winner.object_id]
        competitors = [i for i in indices if any(
            pin in winner.pins and board[row['hole']] != board[winner.pins[pin]['hole']]
            and row.get('evidence_origin') != 'S0' for pin, row in layouts[i].pins.items())]
        if not competitors:
            continue
        require = np.zeros(len(layouts))
        require[competitors] = 1
        result = solve(np.ones(len(layouts)), [LinearConstraint(require, 1, 1)])
        if result.success and 0 < (gap := cost + round(result.fun)) <= 1:
            yield gap, [layouts[i] for i in np.flatnonzero(result.x > .5)]


def confidence(evidence, key, hole, decision):
    if not hole:
        return 'unknown'
    if decision.get('hole') != hole:
        return 'provisional'
    views = {row['view'] for row in evidence.history.get(key, ()) if row['hole'] == hole and supports_hole(row)}
    if getattr(evidence, 'terminal_review', False):
        if decision.get('evidence_origin') == 'probe_axis_projection' and len(set(decision['views'])) >= 2:
            return 'confirmed'
        if decision.get('wire_support', {}).get('kind') == 'metal_endpoint':
            views.update(hit['view'] for hit in decision['wire_support']['observations']
                         if hit['kind'] == 'metal_endpoint')
            return 'confirmed' if len(views) >= 2 else 'provisional'
    if (len(views) >= 2 or decision.get('whole_package_pose')
            or decision.get('wire_support', {}).get('kind') in ('metal_endpoint', 'multiview_track_pair',
                                                                 'multiview_aligned_jacket')):
        return 'confirmed'
    return 'provisional'


def _usable(evidence, key, hole, claim):
    return (mirror_visible(evidence.run.state, claim.get('image_id'), hole)
            and (claim.get('standalone') or (claim.get('visual') and supports_hole(claim))))


def _lead_measurements(board, key):
    """Pool qualified shaft observations by camera, never by crop or insertion order."""
    measured = defaultdict(set)
    descent = set()
    for row in board.evidence.book.passive.get(key[0], {}).get(key[1], ()):
        if not row.get('qualified'):
            continue
        for view, path in row.get('per_view', {}).items():
            if (path.get('visibility') == 'shaft_visible' and not path.get('metal_past_hole')
                    and max(path.get('descent', 0), path.get('distal', 0)) >= .5
                    and _original_support(board, row['hole'], {view})):
                measured[row['hole']].add(view)
                if path.get('descent', 0) >= .5:
                    descent.add(row['hole'])
    supported = {hole: views for hole, views in measured.items() if len(views) >= 2}
    for hole, views in sorted(supported.items()):
        # Two independent views are weaker than one explicit visual claim (4).
        # Unique three-view agreement has the same weight as a multiview wire
        # track (5), still below one corroborated visual judgment (6).
        weight = 5 if len(views) >= 3 and len(supported) == 1 else 3
        if getattr(board, 'terminal_review', False) and len(supported) == 1:
            # One clear two-camera path outranks one uncorroborated answer.
            # A second independent visual observation can still reverse it.
            weight = 5 if len(views) == 2 else 6
        yield hole, weight, {'hole': hole, 'image_id': _original_support(board, hole, views),
                             'visible_descent': hole in descent,
                             'standalone': True, 'evidence_origin': 'lead_path_geometry', 'views': sorted(views)}


def _prior_has_descent(board, key, current):
    # A single view cannot establish a new hole, but can corroborate S0.
    paths = [path for row in board.evidence.book.passive.get(key[0], {}).get(key[1], ())
             if row.get('hole') == current for view, path in row.get('per_view', {}).items()
             if path.get('visibility') == 'shaft_visible' and _original_support(board, current, {view})]
    return (any(path.get('descent', 0) >= .65 for path in paths)
            and not any(path.get('metal_past_hole') for path in paths))


def _endpoint_options(board, key, occupied, *, keep_initial):
    evidence = board.evidence
    options = {hole: (weight, dict(claim)) for hole, (weight, claim) in evidence.candidates(key).items()
               if _usable(evidence, key, hole, claim)}
    current = occupied.get(key)
    decision = evidence.final.get(key, {})
    if current and decision.get('hole') == current and _usable(evidence, key, current, decision):
        # Persist measurements accepted earlier, even if a joint-only evidence scope has expired.
        options.setdefault(current, (4, dict(decision)))
    if (current and keep_initial and current == board.initial.get(key)
            and (evidence.book is not None or not any(row['hole'] is None for row in evidence.history.get(key, ())))):
        options.setdefault(current, (1, {'hole': current, 'image_id': None, 'evidence_origin': 'S0'}))
    if evidence.book is not None:
        for hole, weight, claim in _lead_measurements(board, key):
            # Looking at the opposite lead does not review this one. Keep the
            # alternative feasible for collisions. Two shaft sightings alone
            # do not locate the bend if neither shows the lead entering.
            if (getattr(board, 'terminal_review', False) and current and current != hole
                    and options.get(current, (0, {}))[1].get('evidence_origin') == 'S0'
                    and not evidence.history.get(key) and len(claim['views']) == 2
                    and not claim['visible_descent'] and _prior_has_descent(board, key, current)
                    and not any(other != key and h == current for other, h in occupied.items())):
                options[current] = (2, options[current][1])
                weight = 1
            # A prior S0 entry must not shadow a stronger measurement. Taking
            # the maximum also avoids double-counting shared optical evidence.
            if weight > options.get(hole, (0,))[0]:
                options[hole] = (weight, claim)
    return options


def _original_support(board, hole, views):
    state = board.run.state
    return next((image for image in sorted(board.run.original_ids & state.frames.keys())
                 if state.frames[image]['view_id'] in views and mirror_visible(state, image, hole)), None)


def _anchored_lead_alternative(board, key, options):
    """Offer a measured location for a one-ended instrument lead in a disputed strip."""
    evidence = board.evidence
    wire = evidence.wires.get(key[0], {})
    if evidence.book is None or tuple(wire.get('roles', ())) != (key[1],):
        return {}
    # Require a distinct, independently localized cable endpoint. An unanchored
    # color tail, or a choice of several tips, cannot release an occupied hole.
    anchors = defaultdict(set)
    for site in wire.get('terminals', ()):
        for hit in site['observations']:
            if hit['kind'] == 'aligned_jacket' and hit.get('direct_public_anchor'):
                anchors[site['hole']].add(hit['view'])
    if len(anchors) != 1:
        return {}
    hole, views = next(iter(anchors.items()))
    if hole in options:
        return {}
    groups = board.run.images.board
    claims = [row for row in evidence.history.get(key, ()) if supports_hole(row) and row['hole'] in options]
    if not claims or {groups[row['hole']] for row in claims} != {groups[hole]}:
        return {}
    sites = {row['hole'] for row in claims}
    if not any(other[0] != key[0] and any(hit['hole'] in sites and supports_hole(hit) for hit in history)
               for other, history in evidence.history.items()):
        return {}
    image = _original_support(board, hole, views - {row['view'] for row in claims})
    if not image:
        return {}
    # Same weight as a single aligned jacket measurement. It cannot supersede
    # a free visual claim; it only competes inside the global assignment.
    return {hole: (2, {'hole': hole, 'image_id': image, 'evidence_origin': 'anchored_strip_alternative',
                       'competing_holes': sorted(sites), 'views': sorted(views)})}


def _geometry_relocation(board, key, current):
    """Offer an independent, same-node alternative to an unreviewed S0 location."""
    if not current or board.initial.get(key) != current or board.evidence.history.get(key):
        return {}
    if not any(other != key and any(row['hole'] == current and supports_hole(row) for row in rows)
               for other, rows in board.evidence.history.items()):
        return {}
    proof = board.run.observation_tools._geometry_proofs.get(key[0], {})
    if proof.get('kind') != 'probe_tip_geometry' or proof.get('status') != 'probe_axis_projected':
        return {}
    frames = board.run.state.frames
    measured = {}
    for item in proof['pair']:
        observed = sorted(set(item.get('path_observations', ())) & board.run.original_ids & frames.keys())
        if len({frames[image]['view_id'] for image in observed}) >= 2:
            measured[item['hole']] = observed
    if len(measured) != 1:
        return {}
    hole, observed = next(iter(measured.items()))
    if hole == current or board.run.images.board[hole] != board.run.images.board[current]:
        return {}
    image = next((item for item in observed if mirror_visible(board.run.state, item, hole)), None)
    if image is None:
        return {}
    # Match the unreviewed S0 weight so geometry alone never moves a sound
    # prediction. Favor retaining the current hole when there is no competitor.
    return {hole: (1, {'hole': hole, 'image_id': image, 'evidence_origin': 'probe_axis_projection',
                      'path_observations': observed})}


def _wire_layouts(board, ident, endpoints, options, occupied):
    evidence = board.evidence
    roles = tuple(endpoints)
    paths = evidence.wires.get(ident, {}).get('pairs', ())
    pairs = []
    if evidence.book is not None and evidence.wires.get(ident, {}).get('external_overlap'):
        # Remove only unsupported priors. Independent contact claims remain
        # available even if the opening points duplicated an instrument lead.
        options = {pin: {h: item for h, item in choices.items() if item[1].get('evidence_origin') != 'S0'}
                   for pin, choices in options.items()}
    # A spatial trace is atomic. Its two tips never enter the independent
    # contact pool, and no extra votes are awarded for crops of these views.
    if evidence.book is not None:
        for path in evidence.wires.get(ident, {}).get('spatial_pairs', ()):
            holes = path['holes']
            if len(set(holes)) != 2 or len(holes) != 2:
                continue
            images = {h: _original_support(board, h, {path['view']}) for h in holes}
            if not all(images.values()):
                continue
            # Preserve a known pin order when possible. The two roles of an
            # ordinary jumper are electrically interchangeable.
            order = max((holes, holes[::-1]), key=lambda seq: sum(
                options[pin].get(hole, (0,))[0] for pin, hole in zip(roles, seq, strict=True)))
            rows = {pin: {'hole': h, 'image_id': images[h], 'evidence_origin': 'spatial_jumper',
                          'identity_views': path['identity_views'], 'side_views': sorted(path['side_coverage'])}
                    for pin, h in zip(roles, order, strict=True)}
            # A single mark across an otherwise fully reconstructed path
            # ranks above a raw 2D track but below a complete visual claim.
            if not path['identity_views']:
                if board.unconfirmed_track(ident):
                    continue
                pairs.append((rows, 3, 'isolated_color_only'))
            else:
                weight = 5 if len(path['identity_views']) == 1 else 10 if len(path['side_coverage']) >= 2 else 8
                pairs.append((rows, weight, 'spatial_jumper'))
    for observed in evidence.component_claims.get(ident, ()):
        if observed.keys() != endpoints.keys():
            continue
        rows, weights = {}, []
        for pin, claim in observed.items():
            key = ident, pin
            hole = claim['hole']
            if hole in options[pin] and claim['visual'] != 'coverage_only':
                weight, row = options[pin][hole]
                rows[pin] = row
                weights.append(weight)
                continue
            # Repairing the image citation only establishes coverage. A complete
            # answer with a supported mate can carry this end at low confidence.
            if (claim['visual'] == 'coverage_only' and mirror_visible(board.run.state, claim['image_id'], hole)
                    and not any(supports_hole(hit) for hit in evidence.history.get(key, ()))):
                rows[pin] = {**claim, 'evidence_origin': 'repaired_frame_coverage'}
                weights.append(1)
        if len(rows) != 2 or max(weights, default=0) < 4:
            continue
        holes = {row['hole'] for row in rows.values()}
        aligned = any(set(row['holes']) == holes for row in paths)
        weak = any(row.get('evidence_origin') == 'repaired_frame_coverage' for row in rows.values())
        if weak and not any((occupied.get((ident, pin)) == row['hole'] or evidence.book is not None)
                            and supports_hole(row)
                            for pin, row in rows.items() if 'visual' in row):
            continue
        # Two locations visually claimed together remain a whole proposal.
        # In a collision they need supporting wire geometry or independent views.
        collides = any(key[0] != ident and hole in holes for key, hole in occupied.items())
        corroborated = all(weight >= 8 for weight in weights)
        if collides and not (aligned or corroborated):
            continue
        pairs.append((rows, sum(weights) + (2 if aligned else 1),
                      'wire_trajectory' if aligned else 'complete_wire_observation'))
    for path in paths:
        for order in (path['holes'], path['holes'][::-1]):
            mapped = dict(zip(roles, order, strict=True))
            if not all(hole in options[pin] for pin, hole in mapped.items()):
                continue
            selected = {pin: options[pin][hole] for pin, hole in mapped.items()}
            if all(weight >= 4 for weight, _ in selected.values()):
                pairs.append(({pin: row for pin, (_, row) in selected.items()},
                              sum(weight for weight, _ in selected.values()) + 2, 'wire_trajectory'))
        if evidence.book is not None and path.get('path_native') and path['view'] in path.get('identity_views', ()):
            for order in (path['holes'], path['holes'][::-1]):
                rows, weight = {}, 1
                for pin, hole in zip(roles, order, strict=True):
                    item = options[pin].get(hole)
                    image = _original_support(board, hole, {path['view']})
                    if not image:
                        break
                    rows[pin] = item[1] if item and item[1].get('image_id') else {
                        'hole': hole, 'image_id': image, 'evidence_origin': 'single_view_wire_trajectory',
                        'path_view': path['view']}
                    weight += item[0] if item else 1
                if len(rows) == len(roles):
                    pairs.append((rows, weight, 'wire_trajectory'))
    previous = {pin: occupied.get((ident, pin)) for pin in roles}
    if all(previous.values()) and len(set(previous.values())) == len(roles):
        # Earlier adjacent-end commits are still eligible if they represent S0
        # or a full observed path. Never combine previously unrelated RGB tips.
        if (all(board.initial.get((ident, pin)) == hole for pin, hole in previous.items())
                or any(set(path['holes']) == set(previous.values()) for path in paths)):
            if all(hole in options[pin] for pin, hole in previous.items()):
                selected = {pin: options[pin][hole] for pin, hole in previous.items()}
                pairs.append(({pin: row for pin, (_, row) in selected.items()},
                              sum(weight for weight, _ in selected.values()), 'previous_wire_hypothesis'))
    if pairs:
        return pairs
    return [({pin: row}, weight, 'single_wire_end') for pin, choices in options.items()
            for weight, row in choices.values()]


def _component_layouts(board, ident, endpoints, options):
    guide = board.controller.package_guides.get(ident, {})
    if guide:
        orientation = [row['holes'] for row in guide.get('orientation_groups', ())]
        if guide.get('nominal_holes'):
            orientation.append(guide['nominal_holes'])
        complete = []
        for claims in board.evidence.component_claims.get(ident, ()):
            mapping = {pin: claim['hole'] for pin, claim in claims.items() if supports_hole(claim)}
            if mapping.keys() != endpoints.keys() or len(set(mapping.values())) != len(endpoints):
                continue
            if not all(hole in options[pin] for pin, hole in mapping.items()):
                continue
            compatible = bool(orientation and any(layout == mapping for layout in orientation))
            selected = {pin: options[pin][hole] for pin, hole in mapping.items()}
            complete.append(({pin: {**row, **({'whole_package_pose': True} if compatible else {})}
                              for pin, (_, row) in selected.items()},
                             sum(weight for weight, _ in selected.values()) + (2 if compatible else 1),
                             'whole_package_pose' if compatible else 'complete_package_observation'))
        if board.evidence.book is not None:
            for measurement in board.evidence.book.poses.get(ident, ()):
                proposal = measurement['proposal']
                mappings = [row['holes'] for row in proposal.get('orientation_groups', ())]
                if proposal.get('nominal_holes'):
                    mappings.append(proposal['nominal_holes'])
                seeding = (proposal.get('status') == 'body_projection_supported'
                           or (proposal.get('housing_seating') or {}).get('status') == 'seated_geometry_supported')
                if not seeding:
                    continue
                for mapping in mappings:
                    if (mapping.keys() != endpoints.keys() or len(set(mapping.values())) != len(endpoints)
                            or not any(options[pin].get(hole, (0,))[0] >= 4 for pin, hole in mapping.items())
                            or any(max((item[0] for flag, item in options[pin].items() if flag != hole), default=0)
                                   > options[pin].get(hole, (0,))[0] and
                                   max(item[0] for item in options[pin].values()) >= 4
                                   for pin, hole in mapping.items() if options[pin])):
                        continue
                    rows, weight = {}, 1
                    for pin, hole in mapping.items():
                        support, row = options[pin].get(hole, (0, {}))
                        views = {binding['view_id'] for binding in measurement['bindings']
                                 if binding.get('hole_id') == hole and pin in binding.get('eligible_roles', ())}
                        image = row.get('image_id') or _original_support(board, hole, views)
                        if not image:
                            break
                        rows[pin] = {**row, 'hole': hole, 'image_id': image,
                                     'evidence_origin': row.get('evidence_origin', 'anchored_package_pose')}
                        weight += max(support, 1)
                    if len(rows) == len(endpoints):
                        complete.append((rows, weight, 'anchored_package_pose'))
        if complete:
            return complete
    if len(endpoints) <= 3:
        # Endpoints remain tied to the active body registration. Separate lead
        # inspections can support a single layout without requiring a second view.
        menus = []
        for choices in options.values():
            ranked = sorted(choices.values(), key=lambda pair: -pair[0])
            if board.evidence.book is not None:
                groups = set()
                diverse = []
                for item in ranked:
                    group = board.run.images.board[item[1]['hole']]
                    if group not in groups:
                        groups.add(group)
                        diverse.append(item)
                ranked = list({row['hole']: (weight, row) for weight, row in
                               (*ranked[:3], *diverse[:4], *ranked)}.values())
            menus.append([(0, None), *ranked[:7 if board.evidence.book is not None else 5]])
        layouts = []
        for selection in product(*menus):
            rows = {pin: row for pin, (_, row) in zip(options, selection, strict=True) if row}
            if not rows or len({row['hole'] for row in rows.values()}) != len(rows):
                continue
            layouts.append((rows, sum(weight for weight, _ in selection), 'registered_body'))
        return layouts
    # A larger package may have only partly visible leads. Keep the validated
    # role binding, and leave unresolved roles open until a full pose exists.
    layouts = []
    for pin, choices in options.items():
        for weight, row in choices.values():
            layouts.append(({pin: row}, weight, 'partial_package'))
    preferred = {pin: max(choices.values(), key=lambda pair: pair[0]) for pin, choices in options.items() if choices}
    if preferred and len({row['hole'] for _, row in preferred.values()}) == len(preferred):
        layouts.append(({pin: row for pin, (_, row) in preferred.items()},
                        sum(weight for weight, _ in preferred.values()), 'partial_package'))
    return layouts


def _numbered_footprint(board, ident, endpoints, options):
    """Provisional whole DIP8 under the inserted-board assumption, below observed contacts."""
    pose = board.opening_poses.get(ident)
    if not pose:
        return []
    mapping = pose['nominal_holes']
    if mapping.keys() != endpoints.keys():
        return []
    rows = {}
    for pin, hole in mapping.items():
        # A contradictory measured pin needs review. Never force a shape through it.
        if not getattr(board, 'terminal_review', False) and any(
                other != hole and weight >= 4 for other, (weight, _) in options[pin].items()):
            return []
        image = _original_support(board, hole, set(pose['views']))
        if not image:
            return []
        rows[pin] = {'hole': hole, 'image_id': image, 'evidence_origin': 'numbered_footprint'}
    # A single coherent alternative beats an unsupported opening (one point per pin).
    # The solver deduplicates equivalent layouts. These are not eight confirmations.
    # A marked-end fit is one correlated proposal. Scale to the per-pin objective,
    # between a single complete reading and independently corroborated readings.
    strength = 5 * len(rows) if getattr(board, 'terminal_review', False) else len(rows) + 1
    return [(rows, strength, 'numbered_footprint')]


def _check_jumper_collision(board, ident, endpoints, candidates):
    """A seed on a wire does not establish the position of a rigid body."""
    if board.evidence.book is None or set(endpoints) != {'ccw', 'cw', 'wiper'}:
        return candidates
    positions = {row['hole'] for pins, _, _ in candidates for row in pins.values()}
    disputed = {h for wire in board.evidence.wires.values() for path in wire.get('spatial_pairs', ()) if path['identity_views']
                for h in path['holes'] if h in positions}
    registered = getattr(board.run, 'opening_registry', {}).get('body_assignments', {}).get(ident, {})
    if not disputed and registered.get('basis') != 'seated_trimmer':
        return candidates
    observation = board.run.observation_tools.jumper_housing_conflict(ident)
    if not observation:
        return candidates
    fit = observation['fit']
    holes = fit['holes']
    board.evidence.book.add('jumper_housing_conflict' if disputed else 'seated_housing', ident,
                            {**observation, 'disputed_holes': sorted(disputed)})
    if not disputed.isdisjoint(holes.values()):
        return candidates
    # Keep the independent measurement for review even if none of the
    # registered boxes overlap it. Do not relabel the newly found housing.
    if not any(hit for _, hit in observation['regions']):
        return [item for item in candidates if all(holes[pin] == row['hole'] for pin, row in item[0].items())]
    rows = {}
    for pin, hole in holes.items():
        image = _original_support(board, hole, set(fit['body_views']))
        if not image:
            return candidates
        rows[pin] = {'hole': hole, 'image_id': image, 'evidence_origin': 'seated_housing',
                     'whole_package_pose': True}
    return [*candidates, (rows, 4 * len(rows), 'whole_package_pose')]


def component_hypotheses(board, exclusive):
    """Build registry-scoped alternatives without giving an occupied hole priority."""
    occupied = board.evidence.occupied()
    by_owner = defaultdict(dict)
    for (ident, pin), terminal in board.endpoints().items():
        by_owner[ident][pin] = terminal
    contested = {ident for pair in exclusive for ident in pair}
    reserved = {hole for (ident, pin), hole in occupied.items() if pin not in by_owner.get(ident, {})}
    out = []
    for ident, endpoints in by_owner.items():
        category = board.controller.categories[ident]
        evidence_options = {pin: _endpoint_options(board, (ident, pin), occupied,
                                                   keep_initial=ident not in contested) for pin in endpoints}
        for pin, options in evidence_options.items():
            key = ident, pin
            old = occupied.get(key)
            if category == 'wire' and ident not in contested and len(endpoints) == 1:
                options.update(_anchored_lead_alternative(board, key, options))
            if old and ident not in contested and not getattr(board, 'terminal_review', False):
                options.update(_geometry_relocation(board, key, old))
        wire = category == 'wire' and len(endpoints) == 2
        if wire:
            candidates = _wire_layouts(board, ident, endpoints, evidence_options, occupied)
        else:
            candidates = _component_layouts(board, ident, endpoints, evidence_options)
            if category == 'ic' and board.evidence.book is not None and ident not in contested:
                candidates.extend(_numbered_footprint(board, ident, endpoints, evidence_options))
            if category == 'potentiometer' and ident not in contested:
                candidates = _check_jumper_collision(board, ident, endpoints, candidates)
        unique = {}
        for pins, weight, basis in candidates:
            if any(row['hole'] in reserved for row in pins.values()):
                continue
            assignment = tuple(sorted((pin, row['hole']) for pin, row in pins.items()))
            signature = tuple(sorted(hole for _, hole in assignment)) if wire and len(assignment) == 2 else assignment
            if ident in contested:
                # The two hypotheses compete for a body. Extra pins on the same
                # claimed track cannot count as extra votes for physical identity.
                weight = max((evidence_options[pin].get(row['hole'], (1,))[0] for pin, row in pins.items()), default=0)
                if basis == 'whole_package_pose':
                    weight += 2
            if weight <= 0:
                continue
            if signature not in unique or weight > unique[signature].weight:
                unique[signature] = LayoutHypothesis(ident, pins, weight, basis)
        if ident in contested:
            ranked = sorted(unique.values(), key=lambda row: (-row.weight, -len(row.pins)))
            maximal = []
            for candidate in ranked:
                if any(all(other.pins.get(pin, {}).get('hole') == row['hole']
                           for pin, row in candidate.pins.items()) for other in maximal):
                    continue
                maximal.append(candidate)
            out.extend(maximal)
        else:
            out.extend(unique.values())
    return out
