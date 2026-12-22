"""Validate local wire ends, group them by visible evidence and bind complete pairs."""

from collections import Counter, defaultdict
from itertools import permutations
from math import dist

from .geometry import point, to_native
from .rulers import geometry_frame, require_content


SOURCE_KIND = 'paired_wire_body_mark'
INPUT_ERRORS = (KeyError, TypeError, ValueError)
PAIR_ROUTE = 'resolve_wire_pair'
PAIR_PROMPT = ('\nIf you can see a wire actually entering a hole, you may preserve an unassigned end in '
               'evidence.wire_ends as {"image_id":"obs_02","body_px":[x,y],"entry_px":[x,y],'
               '"reason":"visible metal entering the board"}. Use a point on the nearby insulation and a separate '
               'point on the metal at the actual hole. Omit ends hidden by a neighboring wire or only passing over a hole.')
PAIR_QUESTION = ('Identify which of the retained end IDs belong to the same jumper. Follow the same insulation, and '
                 'use a second view to exclude a competing wire when the path is occluded. Return edits:[] and '
                 'evidence.wire_pairs as [{"ends":["E01","E02"],"status":"supported","witnesses":'
                 '[{"image_id":"obs_02","basis":"continuous","points_px":[[x1,y1],[x2,y2]]}]}]. '
                 'Use basis continuous only for a continuous path between both actual holes in that image. For an '
                 'occluded path cite two views with basis excludes_rival and positions_only as applicable. '
                 'The points are on the same visible insulation. Omit uncertain pairs.')


def native(frame, xy):
    point(xy, *frame['display_size'])
    require_content(frame, xy)
    return to_native(geometry_frame(frame), xy)


def register_ends(board, frames, observations):
    """Keep individually visible mouths even when their pairing is unknown."""
    ends, ledger = {}, []
    for index, claim in enumerate(observations, 1):
        row = {'claim': index, 'status': 'withheld'}
        ledger.append(row)
        try:
            image = claim['image_id']
            frame = frames[image]
            jacket = native(frame, claim['body_px'])
            hit = board.locate(frame, claim['entry_px'])
            row.update(image_id=image, view_id=frame['view_id'], body_native=jacket, entry_native=hit['native'],
                       hole=hit['hole'], candidates=hit['candidates'], reason=claim.get('reason'))
            if not hit['hole']:
                raise ValueError('no_unique_calibrated_hole')
            pitch = hit['local_pitch']
            if not .10 * pitch <= dist(jacket, hit['native']) <= 3 * pitch:
                raise ValueError('jacket_point_not_local_or_distinct')
            end = ends.setdefault(hit['hole'], {'id': f'E{len(ends)+1:02}', 'hole': hit['hole'], 'observations': []})
            row.update(status='retained', end_id=end['id'])
            end['observations'].append(row)
        except INPUT_ERRORS as error:
            row['why_withheld'] = str(error)
    return list(ends.values()), ledger


def pairing_basis(first, second, witnesses):
    same_view_ends = {row['image_id'] for row in first['observations']} & {
        row['image_id'] for row in second['observations']}
    if any(row['basis'] == 'continuous' and row['image_id'] in same_view_ends for row in witnesses):
        return 'continuous_between_both_observed_mouths_in_one_view'
    if (len({row['view_id'] for row in witnesses}) >= 2
            and any(row['basis'] == 'excludes_rival' for row in witnesses)):
        return 'cross_view_evidence_excludes_competing_wire'
    raise ValueError('neither_single_view_continuity_nor_cross_view_rival_exclusion')


def pair_ends(ends, frames, claims):
    by_id = {row['id']: row for row in ends}
    ledger = []
    for claim in claims:
        row = {'claim': claim, 'status': 'withheld'}
        ledger.append(row)
        try:
            pair = claim['ends']
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError('pair_missing_two_frozen_ends_or_support')
            a, b = pair
            if a == b or not {a, b} <= by_id.keys() or claim.get('status') != 'supported':
                raise ValueError('pair_missing_two_frozen_ends_or_support')
            witnesses = []
            for evidence in claim['witnesses']:
                frame = frames[evidence['image_id']]
                if evidence['basis'] not in ('continuous', 'excludes_rival', 'positions_only'):
                    continue
                px, py = [native(frame, xy) for xy in evidence['points_px']]
                if dist(px, py) >= 8:
                    witnesses.append({**evidence, 'view_id': frame['view_id'], 'points_native': [px, py]})
            row.update(ends=sorted((a, b)), witnesses=witnesses)
            row['accepted_basis'] = pairing_basis(by_id[a], by_id[b], witnesses)
            row['status'] = 'candidate'
        except INPUT_ERRORS as error:
            row['why_withheld'] = str(error)
    owners = Counter(end for row in ledger if row['status'] == 'candidate' for end in row['ends'])
    for row in ledger:
        if row['status'] != 'candidate':
            continue
        if any(owners[end] != 1 for end in row['ends']):
            row.update(status='withheld', why_withheld='end_is_claimed_by_competing_pairs')
        else:
            row['status'] = 'paired'
            row['holes'] = [by_id[end]['hole'] for end in row['ends']]
    return ledger


def distance_to_segment(xy, a, b):
    vector = [end - start for start, end in zip(a, b, strict=True)]
    size = sum(v * v for v in vector)
    if not size:
        return dist(xy, a)
    along = sum((p - start) * v for p, start, v in zip(xy, a, vector, strict=True)) / size
    return dist(xy, [start + min(1, max(0, along)) * v for start, v in zip(a, vector, strict=True)])


def consistent_body_source(source, witness, pitch):
    if source.get('observation') != witness['image_id'] or not source.get('rect_native'):
        return False
    marks = source.get('body_points_native', [])
    if len(marks) < 2:
        return False
    left, top, right, bottom = source['rect_native']
    points = witness['points_native']
    if not all(left <= x <= right and top <= y <= bottom for x, y in points):
        return False
    distances = [dist(point, mark) for point in points for mark in marks]
    if witness['basis'] == 'continuous':
        # The chord estimates proximity between body marks. It does not establish continuity.
        distances.extend(distance_to_segment(mark, *points) for mark in marks)
    return min(distances) <= .45 * pitch


def _measured_precision_order(state, ident, pins, ends, row):
    """Keep one exact anchor and allow one independently measured same-node move."""
    if row['accepted_basis'] != 'continuous_between_both_observed_mouths_in_one_view':
        return None
    if any(len({mark['view_id'] for mark in end['observations']}) < 2 for end in ends):
        return None
    for order in permutations([end['hole'] for end in ends]):
        anchors = [pin.get('hole') == hole for pin, hole in zip(pins, order, strict=True)]
        if sum(anchors) != 1:
            continue
        pin, hole = next((pin, hole) for pin, hole, anchor in zip(pins, order, anchors, strict=True) if not anchor)
        old = pin.get('hole')
        if (old in state.images.board and state.images.board[old] == state.images.board[hole]
                and pin['label'] not in state.verified_contacts.get(ident, {})):
            return order
    return None


def bind_pairs(state, ledger, by_id, *, refine_precision=False):
    wires = {obj['id']: obj['pins'] for obj in state.current['instances'] if obj['category'] == 'wire'
             and len(obj['pins']) == 2 and all(not pin.get('external') and pin.get('connection_state') != 'open'
                                              for pin in obj['pins'])}
    sources = defaultdict(list)
    for source in state.sources:
        if source['object'] in wires:
            sources[source['object']].append(source)

    matches = []
    for row in ledger:
        if row['status'] != 'paired':
            continue
        ends = [by_id[key] for key in row['ends']]
        pitches = []
        for end in ends:
            first = end['observations'][0]
            frame = state.frames[first['image_id']]
            edge = state.images.projected[frame['view_id']]
            center = next(site['xy'] for site in edge if site['hole_id'] == end['hole'])
            pitches.append(min(dist(center, site['xy']) for site in edge if site['hole_id'] != end['hole']))
        support = {ident: [w for w in row['witnesses'] if any(
            consistent_body_source(source, w, min(pitches)) for source in regions)]
                   for ident, regions in sources.items()}
        candidates = [ident for ident, witnesses in support.items() if witnesses]
        row['object_candidates'] = sorted(candidates)
        if len(candidates) != 1:
            row['binding'] = 'unresolved_existing_wire_identity'
            continue
        ident, = candidates
        matches.append((row, ident, support[ident]))

    owners = Counter(ident for _, ident, _ in matches)
    for row, ident, witnesses in matches:
        if owners[ident] != 1:
            row['binding'] = 'competing_pairs_for_inventory_wire'
            continue
        pins = wires[ident]
        holes = row['holes']
        compatible = [order for order in permutations(holes) if all(
            pin.get('hole') in (None, hole) for pin, hole in zip(pins, order, strict=True))]
        row['object_id'] = ident
        row['old_holes'] = [pin.get('hole') for pin in pins]
        precision = None if compatible or not refine_precision else _measured_precision_order(
            state, ident, pins, [by_id[key] for key in row['ends']], row)
        if not compatible and precision is None:
            row['binding'] = 'conflict_with_recorded_hole'
            continue
        order = compatible[0] if compatible else precision
        by_role = {pin['label']: hole for pin, hole in zip(pins, order, strict=True)}
        edits = [{'op': 'set_contact', 'object_id': ident, 'label': pin['label'],
                  'position': {'type': 'hole', 'hole_id': by_role[pin['label']]}}
                 for pin in pins if pin.get('hole') != by_role[pin['label']]]
        revisions = state.revise(edits, require_atomic=True) if edits else []
        if revisions and revisions[0]['status'] != 'applied':
            row.update(binding='conflict_in_writeback', revisions=revisions)
            continue
        state.verified_contacts.setdefault(ident, {}).update(by_role)
        for number, witness in enumerate(witnesses, 1):
            state.sources.append({'id': f'paired_{ident}_{number:02}', 'object': ident, 'kind': SOURCE_KIND,
                                  'view_id': witness['view_id'], 'observation': witness['image_id'],
                                  'body_points_native': witness['points_native']})
        binding = 'refined_same_group_contact' if precision else 'filled_missing_contacts' if edits else 'reconfirmed'
        row.update(binding=binding, by_role=by_role,
                   source_views=sorted({witness['view_id'] for witness in witnesses}))


def apply_opening_wire_pairing(state, bundle, originals, *, refine_precision=False):
    if bundle is None:
        return {'status': 'no_matching_wire_pair_evidence', 'ends': [], 'pairing': []}
    if not isinstance(bundle, dict) or bundle.get('images') != [image.record() for image in originals]:
        return {'status': 'images_do_not_match', 'ends': [], 'pairing': []}
    if not all(isinstance(bundle.get(field), list) for field in ('ends', 'pairs')):
        return {'status': 'invalid_pair_evidence', 'ends': [], 'pairing': []}
    frames = {item.frame['observation']: item.frame for item in originals}
    ends, observations = register_ends(state.images, frames, bundle['ends'])
    pairs = pair_ends(ends, frames, bundle['pairs'])
    bind_pairs(state, pairs, {row['id']: row for row in ends}, refine_precision=refine_precision)
    return {'status': 'evaluated', 'ends': ends, 'observations': observations, 'pairing': pairs}


class WirePairingReview:
    """Keep measured ends across deliveries and revisit their ownership separately."""

    def __init__(self, state, planner):
        self.state, self.planner = state, planner
        self.frames = {}
        self.claims = []
        self.ends = []
        self.bound = set()

    def remember(self, evidence, deliveries, route):
        frames = {image.frame['observation']: image.frame for image in deliveries}
        self.frames.update(frames)
        evidence = evidence if isinstance(evidence, dict) else {}
        observations = evidence.get('wire_ends')
        if isinstance(observations, list):
            for claim in observations[:64]:
                if (isinstance(claim, dict) and isinstance(claim.get('image_id'), str)
                        and claim['image_id'] in frames and claim not in self.claims):
                    self.claims.append(claim)
        self.ends, observed = register_ends(self.state.images, self.frames, self.claims)
        pairs = evidence.get('wire_pairs')
        receipts = []
        if route and route['route'] == PAIR_ROUTE and isinstance(pairs, list):
            eligible = set(route['action']['wire_end_ids']) - self.bound
            claims = [claim for claim in pairs[:32] if isinstance(claim, dict)
                      and isinstance(claim.get('ends'), list) and all(isinstance(end, str) and end in eligible
                                                                       for end in claim['ends'])]
            receipts = pair_ends(self.ends, frames, claims)
            bind_pairs(self.state, receipts, {row['id']: row for row in self.ends})
            self.bound.update(end for row in receipts if row.get('binding') in ('filled_missing_contacts', 'reconfirmed')
                              for end in row['ends'])
        return {'ends': self.ends, 'observations': observed, 'pairing': receipts}

    def context(self, route):
        selected = set(route['action']['wire_end_ids'])
        return [row for row in self.ends if row['id'] in selected]

    def observation_routes(self, history, crop):
        pending = [row for row in self.ends if row['id'] not in self.bound]
        if len(pending) < 2:
            return []
        ids = [row['id'] for row in pending]
        attempted = {item['view'] for item in history if item.get('wire_end_ids') == ids}
        options = []
        for view, pins in self.state.images.projected.items():
            if view in attempted:
                continue
            projected = {pin['hole_id']: pin['xy'] for pin in pins}
            local = [projected[row['hole']] for row in pending if row['hole'] in projected]
            if len(local) < 2:
                continue
            body_marks = [mark['body_native'] for row in pending for mark in row['observations']
                          if mark['view_id'] == view]
            local.extend(body_marks)
            rect = crop(view, local)
            if rect is None:
                continue
            score = (len(local), view != self.planner.top, -(rect[2]-rect[0])*(rect[3]-rect[1]))
            action = {'view':view, 'rect':rect, 'wire_end_ids':ids, 'question':PAIR_QUESTION}
            options.append((score, {'route':PAIR_ROUTE, 'action':action, 'reason':'match_retained_wire_ends',
                                    'target_roles':[], 'requires_shared_fallback':False,
                                    'body_marks_in_view': len(body_marks)}))
        return [route for _, route in sorted(options, key=lambda item: item[0], reverse=True)]

    def plan(self, history, crop):
        return next(iter(self.observation_routes(history, crop)), None)
