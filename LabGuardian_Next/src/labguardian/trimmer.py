"""Read a single blue trimmer's visible housing in calibrated development RGB."""
import itertools
import json
import math
import re

import numpy as np
from PIL import Image
from scipy import ndimage

from copy import deepcopy

from .geometry import project
from .package_seating import evaluate_seating


# Generic package dimensions of the rendered blue trimmer, in units of board pitch.
WIDTH,DEPTH,HEIGHT,BASE,BEVEL=3.75,1.78,3.45,.12,.09
SCREW=(-WIDTH/2+.78,BASE+HEIGHT+.08,-DEPTH/2+.78)
CORNERS=tuple((a*(WIDTH/2-inset),y,b*(DEPTH/2-inset))
              for y,inset in ((BASE,BEVEL),(BASE+HEIGHT,BEVEL),(BASE+BEVEL,0),(BASE+HEIGHT-BEVEL,0))
              for a,b in itertools.product((-1,1),repeat=2))

def read(path):
    return json.loads(path.read_bytes())

def housing(path, region=None):
    data=np.asarray(Image.open(path).convert('RGB'),dtype=np.int16)
    offset_x = offset_y = 0
    if region is not None:
        left, top, right, bottom = region
        padding = max(8, round(.12 * max(right - left, bottom - top)))
        offset_x, offset_y = max(0, int(left) - padding), max(0, int(top) - padding)
        data = data[offset_y:int(bottom) + padding + 1, offset_x:int(right) + padding + 1]
    red,green,blue=data.transpose(2,0,1)
    body=(blue-red>=37)&(blue-green>=17)&(green-red>=9)
    # Remove the thin rail stripe before joining small vertical occlusion gaps.
    body=ndimage.binary_opening(body,structure=np.ones((8,1),dtype=bool))
    body=ndimage.binary_closing(body,structure=np.ones((15,1),dtype=bool))
    if region is not None:
        # A dense housing has wide vertical and horizontal cross-sections.
        # Ignore narrow colored wire tails which touch it in the image.
        rows = body.sum(axis=1) >= .23 * (right - left)
        columns = body.sum(axis=0) >= .23 * (bottom - top)
        body &= rows[:, None] & columns[None, :]
    labels,n=ndimage.label(body)
    if not n:
        return None, 0
    counts=np.bincount(labels.ravel())
    candidates=[]
    for ident,region in enumerate(ndimage.find_objects(labels),1):
        ys,xs=region
        w,h=xs.stop-xs.start,ys.stop-ys.start
        if 65<=w<=240 and 36<=h<=190 and counts[ident] >= .44*w*h:
            candidates.append((xs,ys))
    if len(candidates)!=1:
        return None, len(candidates)
    xs,ys=candidates[0]
    r,g,b=data[ys,xs,:].transpose(2,0,1)
    gold=(r>=106)&(g>=75)&(r-b>=34)&(g-b>=20)&(r>=g-2)
    holes,n=ndimage.label(gold)
    possible=[]
    for ident,region in enumerate(ndimage.find_objects(holes),1):
        sy,sx=region
        pw,ph=sx.stop-sx.start,sy.stop-sy.start
        area=int((holes[sy,sx]==ident).sum())
        # A screw is a compact patch fully inside the housing box. Its shaded oblique
        # appearance is optional; the overhead observation carries orientation.
        if 8<=pw<=46 and 7<=ph<=46 and area>=55 and sx.start>1 and sy.start>1 and sx.stop<r.shape[1]-1 and sy.stop<r.shape[0]-1:
            cy,cx=ndimage.center_of_mass(holes==ident)
            possible.append((float(cx+xs.start),float(cy+ys.start)))
    screw = ((possible[0][0] + offset_x, possible[0][1] + offset_y) if len(possible) == 1 else None)
    return dict(box=[xs.start + offset_x, ys.start + offset_y, xs.stop - 1 + offset_x, ys.stop - 1 + offset_y],
                screw=screw), 1

def package_signature(x, z, direction, camera, *, lift=(0., 0., 0.)):
    def xy(p):
        height = lift[0] + lift[1] * (2 * p[0] / WIDTH) + lift[2] * (2 * p[2] / DEPTH)
        return project(dict(x=x + direction * p[0], y=p[1] + height, z=z + direction * p[2]), camera)

    points = [xy(p) for p in CORNERS]
    if any(point is None for point in points):
        return None
    a, b = zip(*points)
    screw = xy(SCREW)
    if screw is None:
        return None
    return [min(a), min(b), max(a), max(b)], screw


def estimate(public_dir, *, observed_views=None, body_regions=None, check_seating=False, anchored_only=False):
    """Fit known geometry, optionally restricting reads to registered housing regions."""
    views=read(public_dir/'views.json')['views']
    legacy = observed_views is None and not anchored_only
    body_regions = body_regions or {}
    selected = {row['view_id'] for row in views} if observed_views is None else set(observed_views)
    if anchored_only:
        selected &= body_regions.keys()
    detections = {}
    for i, view in enumerate(views, 1):
        name = view['view_id']
        if name in selected:
            path = public_dir / f'obs_{i:02d}_raw.png'
            detections[name] = housing(path, body_regions[name]) if anchored_only else housing(path)
    if check_seating and not anchored_only:
        for i, view in enumerate(views, 1):
            name = view['view_id']
            if name in selected and detections[name][0] is None and name in body_regions:
                detections[name] = housing(public_dir / f'obs_{i:02d}_raw.png', body_regions[name])
    reads = {view: reading for view, (reading, _) in detections.items()}
    result=dict(visual=reads)
    if legacy and (not all(reads.values()) or not (reads.get('v01') or {}).get('screw')):
        return dict(**result,status='unresolved_housing_or_orientation')
    supported = [v for v in views if reads.get(v['view_id']) is not None]
    screw_seen = (reads.get('v01') or {}).get('screw') is not None
    if not legacy:
        result['observed_views'] = sorted(reads)
        result['body_views'] = [v['view_id'] for v in supported]
        multiple = sorted(view for view, (_, count) in detections.items() if count > 1)
        if multiple:
            return dict(**result, status='ambiguous_housing_views', ambiguous_views=multiple)
    if not supported:
        return dict(**result,status='unresolved_housing_or_orientation')
    lookup={(h['center']['x'],h['center']['z']):h['hole_id'] for h in read(public_dir/'geometry.json')['holes']
            if re.fullmatch(r'[a-j][0-9]+',h['hole_id'])}
    options=[]
    for x,z in lookup:
        if not all((x+t,z) in lookup for t in (-1,1)):
            continue
        for direction in (-1,1):
            residuals=[]
            residuals_by_view = {}
            for v in supported:
                obs=reads[v['view_id']]
                projected = package_signature(x,z,direction,v['camera'])
                if projected is None:
                    break
                box,screw=projected
                differences = [a - b for a, b in zip(box, obs['box'], strict=True)]
                if v['view_id']=='v01' and screw_seen:
                    differences.extend(a - b for a, b in zip(screw, obs['screw'], strict=True))
                residuals_by_view[v['view_id']] = math.sqrt(sum(r*r for r in differences) / len(differences))
                residuals.extend(differences)
            else:
                rmse=math.sqrt(sum(r*r for r in residuals)/len(residuals))
                ordered=[lookup[x+direction*t,z] for t in (-1,0,1)]
                options.append((rmse, ordered, residuals_by_view, (x, z, direction)))
    if len(options) < 2:
        return dict(**result,status='unresolved_housing_or_orientation')
    options.sort(key=lambda item: (item[0], item[1]))
    (err, ordered, best_residuals, placement), (runner_up, alt, _, _) = options[:2]
    if not legacy:
        # A symmetric body can locate the three nominal positions without
        # deciding which outer terminal is clockwise.
        next_location = next((cost for cost, pins, _, _ in options if set(pins) != set(ordered)), math.inf)
        if err <= 11 and next_location - err >= 3:
            result['nominal_footprint'] = ordered if screw_seen else sorted(ordered)
        if len(supported) < 2:
            return dict(**result,status='needs_second_body_view')
        if not screw_seen:
            return dict(**result,status='needs_screw_orientation')
    pose=dict(rmse=round(err,3),margin=round(runner_up-err,3),runner_up=alt)
    if not legacy:
        pose['view_rmse'] = {view: round(error, 3) for view, error in best_residuals.items()}
    if err>11 or runner_up-err<3:
        return dict(**result,**pose,status='ambiguous_fit')
    if check_seating:
        def projection(camera, lift):
            pair = package_signature(*placement, camera, lift=lift)
            return pair[0] if pair else None

        pose['seating'] = evaluate_seating({view: reading['box'] for view, reading in reads.items() if reading},
                                            {view['view_id']: view for view in views}, projection)
    return dict(**result,**pose,status='estimated',holes=dict(zip(('ccw','wiper','cw'),ordered)))


TERMINALS = frozenset(('ccw', 'wiper', 'cw'))


def unique_geometry_association(estimate):
    residuals = estimate.get('view_rmse', {})
    return (estimate.get('status') == 'estimated' and len(residuals) >= 2
            and (estimate['visual'].get('v01') or {}).get('screw') is not None
            and max(residuals.values()) <= 11)


def uncovered_nominal_contacts(values, centers, views):
    """Find rays not already blocked by the inner underside of the fitted housing."""
    center = centers[values['wiper']]
    plane = center['y'] + BASE + BEVEL
    visible = {}
    for name, view in views.items():
        eye_x, eye_y, eye_z = view['camera']['worldFromCamera'][12:15]
        visible[name] = []
        for role, hole in values.items():
            point = centers[hole]
            height = eye_y - point['y']
            fraction = (plane - point['y']) / height if height > 0 else 2.
            x = point['x'] + fraction * (eye_x - point['x'])
            z = point['z'] + fraction * (eye_z - point['z'])
            blocked = (0 < fraction < 1 and abs(x - center['x']) < WIDTH / 2 - BEVEL
                       and abs(z - center['z']) < DEPTH / 2 - BEVEL)
            if not blocked:
                visible[name].append(role)
    return visible


def matching_regions(estimate, ident, sources):
    side = []
    for source in sources:
        if source.get('object') != ident:
            continue
        view = estimate['visual'].get(source['view_id'])
        if view is None:
            continue
        x1, y1, x2, y2 = source['rect_native']
        a, b, c, d = view['box']
        overlap = max(0,min(x2,c)-max(x1,a))*max(0,min(y2,d)-max(y1,b))
        smaller = min((x2-x1)*(y2-y1),(c-a)*(d-b))
        side.append((source['id'], bool(smaller and overlap >= smaller*.25)))
    return side


def trimmer_review_hint(estimate, obj, holes, views, sources=(), *, whole_package=False):
    """Provide shape and screw landmarks for the single associated package."""
    centers = {h['hole_id']: h['center'] for h in holes}
    values = estimate.get('holes', {})
    footprint = list(values.values()) or estimate.get('nominal_footprint', [])
    side = matching_regions(estimate, obj['id'], sources)
    pins = {pin['label']: pin for pin in obj.get('pins', [])}
    contrary = {role: pin.get('hole') for role, pin in pins.items() if role in values and
                (pin.get('connection_state') in ('open', 'free', 'visibly_free', 'external') or
                 (pin.get('hole') is not None and pin['hole'] != values[role]))}
    unresolved = sorted(role for role in TERMINALS if role in contrary or
                        pins.get(role, {}).get('connection_state') not in ('open', 'board_contact'))
    region_conflict = any(not hit for _, hit in side)
    basis = ('observed_body_region' if any(hit for _, hit in side) else
             'retained_contact' if any(pins.get(role, {}).get('hole') == hole for role, hole in values.items()) else
             'unique_multiview_housing' if not side and unique_geometry_association(estimate) else None)
    status = 'unresolved'
    reason = estimate.get('status', 'unresolved')
    if region_conflict or contrary:
        status = 'conflicting'
        reason = 'conflicting_body_region' if region_conflict else 'conflicting_terminal_state'
    elif reason == 'estimated':
        if basis:
            status = 'supported'
        else:
            reason = 'unconfirmed_target_association'
    seating = (uncovered_nominal_contacts(values, centers, views)
               if status == 'supported' and unresolved and unique_geometry_association(estimate)
               and all(hole in centers for hole in values.values()) else None)
    if seating is not None and not any(set(roles).intersection(unresolved) for roles in seating.values()):
        reason = 'nominal_mouths_under_housing_in_available_views'
    by_view = {}
    package = [centers[h] for h in footprint if h in centers]
    ordered = sorted(package, key=lambda p: p['x'])
    regular = len(ordered) == 3 and len({p['z'] for p in ordered}) == 1 and all(
        math.isclose(b['x'] - a['x'], 1) for a, b in zip(ordered, ordered[1:]))
    for name, view in views.items():
        if seating is not None and not whole_package and not set(seating[name]).intersection(unresolved):
            continue
        visible = estimate['visual'].get(name)
        points = []
        native_landmarks = []
        if regular:
            center = ordered[1]
            directions = [1 if centers[values['ccw']]['x'] < centers[values['cw']]['x'] else -1] if values else [1, -1]
            for direction in directions:
                projected = package_signature(center['x'], center['z'], direction, view['camera'])
                if projected:
                    (x1, y1, x2, y2), screw = projected
                    points.extend([[x1, y1], [x2, y2], screw])
            points.extend(project(point, view['camera']) for point in ordered)
        if visible and not region_conflict:
            x1, y1, x2, y2 = visible['box']
            native_landmarks.append('housing')
            points.extend([[x1, y1], [x2, y2]])
            if visible.get('screw') is not None:
                native_landmarks.append('screw')
                points.append(visible['screw'])
        for source in sources:
            if source.get('object') == obj['id'] and source.get('view_id') == name:
                box = source['rect_native']
                points.extend([box[:2], box[2:]])
        points = sorted({tuple(round(v, 2) for v in xy) for xy in points if xy is not None})
        if points:
            purpose = 'contact_seating' if seating is not None else 'screw_and_footprint'
            if whole_package and status == 'supported':
                purpose = 'package_seating'
            by_view[name] = {'points': [list(xy) for xy in points], 'purpose': purpose,
                             'native_landmarks': native_landmarks}
            if seating is not None:
                by_view[name]['visible_roles'] = seating[name]
    return {'status': status, 'reason': reason, 'by_view': by_view, 'holes': values,
            'observed_views': sorted(name for name, value in estimate['visual'].items() if value),
            'unresolved_roles': unresolved, 'contrary_contacts': contrary, 'regions': side,
            'association_basis': basis if status == 'supported' else None,
            'nominal_contacts_with_unblocked_underside_ray': seating,
            'actual_contacts_established': False}


def complete_trimmer(scene, estimate, board, sources=(), *, preserve_contacts=False, require_seated=False):
    """Apply an associated package while retaining explicit contrary evidence in the new route."""
    if estimate.get('status') != 'estimated':
        return scene, {'status': 'no_confident_visual_estimate'}
    if require_seated and estimate.get('seating', {}).get('status') != 'seated_geometry_supported':
        return scene, {'status': 'no_confident_package_seating', 'seating': estimate.get('seating')}

    objects = scene['instances']
    candidates = [obj for obj in objects if obj['category'] == 'potentiometer']
    if len(candidates) != 1:
        return scene, {'status': 'no_unique_model_object', 'model_candidates': len(candidates)}

    target = candidates[0]
    pins = {pin['label']: pin for pin in target['pins']}
    values = estimate['holes']
    if (set(pins) != TERMINALS or set(values) != TERMINALS or len(set(values.values())) != 3
            or any(hole not in board for hole in values.values())
            or any(p.get('external') or p.get('connection_state') in ('open', 'free', 'visibly_free') for p in pins.values())):
        return scene, {'status': 'unsupported_terminal_state', 'object': target['id']}

    side = matching_regions(estimate, target['id'], sources)
    if side and (not any(hit for _, hit in side) or (preserve_contacts and any(not hit for _, hit in side))):
        return scene, {'status': 'conflicting_model_body_region', 'object': target['id'], 'regions': side}

    previous = {name: pin.get('hole') for name, pin in pins.items()}
    if previous == values:
        return scene, {'status': 'already_equal', 'object': target['id'], 'holes': values, 'regions': side}

    if preserve_contacts:
        contrary = {name: hole for name, hole in previous.items() if hole is not None and hole != values[name]}
        if contrary:
            return scene, {'status': 'conflicting_recorded_contact', 'object': target['id'],
                           'previous': previous, 'contrary_contacts': contrary, 'geometry_holes': values, 'regions': side}
        unique_seated_housing = require_seated and unique_geometry_association(estimate)
        if not side and not any(previous[name] == hole for name, hole in values.items()) and not unique_seated_housing:
            return scene, {'status': 'unconfirmed_target_association', 'object': target['id'],
                           'previous': previous, 'geometry_holes': values}

    conflicts = [{'object': obj['id'], 'pin': p['label'], 'hole': p['hole']}
                 for obj in objects if obj is not target for p in obj['pins']
                 if p.get('hole') in values.values()]
    if conflicts:
        return scene, {'status': 'occupied_by_other_record', 'object': target['id'],
                       'conflicts': conflicts, 'geometry_holes': values, 'regions': side}

    completed = deepcopy(scene)
    repaired = next(obj for obj in completed['instances'] if obj['id'] == target['id'])
    for pin in repaired['pins']:
        if preserve_contacts and pin.get('hole') is not None:
            continue
        pin['hole'] = values[pin['label']]
        pin['external'] = None
        pin['connection_state'] = 'board_contact'
        pin.pop('hole_candidates', None)
    report = {'status': 'applied', 'object': target['id'], 'previous': previous,
              'holes': values, 'regions': side, 'method': 'calibrated_blue_trimmer_body_pose'}
    if preserve_contacts:
        report['geometry_inferred_holes'] = {label: hole for label, hole in values.items() if previous[label] is None}
        report['visual_contacts_verified_by_geometry'] = False
    if require_seated:
        report['seating'] = estimate['seating']
        report['association_basis'] = ('observed_body_region' if side else 'retained_contact'
                                       if any(previous.values()) else 'unique_multiview_housing')
    return completed, report
