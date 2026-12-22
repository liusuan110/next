"""Write inferred contacts from calibrated whole-package evidence."""

from copy import deepcopy
import re

from .chip_contact_review import previous_contacts
from .chip_pose import chip_review_hint, observed_end, package_projection, templates
from .dip8_notch import detect_marked_end
from .geometry import to_native
from .package_seating import evaluate_seating, full_view_boxes
from .rulers import geometry_frame, require_content
from .state import Edit, INPUT_ERRORS, pin_holes


def landmark_points(row):
    for field in ('notch_px', 'marked_end_px', 'pin1_mark_px', 'pin_1_mark_px'):
        if isinstance(row.get(field), list):
            yield row[field]
    label = str(row.get('kind') or row.get('type') or row.get('mark') or '').lower()
    if 'notch' in label or ('pin' in label and '1' in label):
        point = row.get('point_display') or row.get('xy')
        if isinstance(point, list):
            yield point
    # Older sealed replies sometimes reported the notch coordinates in a sentence.
    reason = row.get('reason')
    if isinstance(reason, str):
        pair = re.search(r'\bnotch[^.\[\]]*\[(\d+),\s*(\d+)\]', reason, re.I)
        if pair:
            yield [int(value) for value in pair.groups()]


def chip_marks(chip, pose, landmarks, frames, image_ids, project_box):
    marks = deepcopy(pose.get('marks', []))
    if not isinstance(marks, list):
        marks = []
    for row in landmarks:
        if not isinstance(row, dict) or row.get('object_id') != chip or row.get('status') == 'uncertain':
            continue
        image = row.get('image_id')
        if not isinstance(image, str) or image not in image_ids or image not in frames:
            continue
        frame = frames[image]
        projection = project_box(frame['view_id'])
        if projection is None:
            continue
        for point in landmark_points(row):
            try:
                require_content(frame, point)
                native = to_native(geometry_frame(frame), point)
                observed_end(native, projection)
            except INPUT_ERRORS:
                continue
            mark = {'observation': image, 'point_display': point}
            if mark not in marks:
                marks.append(mark)
    return marks


def submit_package(state, obj, *, numbered_holes):
    locked = state.verified_contacts.get(obj['id'], {})
    if any(numbered_holes.get(role) != hole for role, hole in locked.items()):
        return {'status': 'withheld', 'reason': 'conflicts_with_verified_contact'}
    try:
        status = state.apply([Edit(1, 'replace_object', obj['id'], value=obj)])
    except INPUT_ERRORS as error:
        return {'status': 'withheld', 'reason': str(error)}
    return {'status': status, 'version': state.version}


def resolve_chip(state, recorded, landmarks, image_ids, *, visible_contradiction=False, originals=(),
                 propose_only=False):
    ident = recorded['id']
    images = state.images
    if str(recorded.get('package') or 'DIP8').upper() != 'DIP8':
        return {'object': ident, 'status': 'unsupported_package'}
    boxes = full_view_boxes(state.sources, ident, state.frames, images.views)
    sources = [{'object': ident, 'view_id': view, 'rect_native': box} for view, box in boxes.items()]
    hint = chip_review_hint(recorded, images.holes, images.views, state.frames, sources)
    sites = hint['nominal_sites']
    if not sites or hint['status'] == 'conflicting':
        return {'object': ident, 'status': 'withheld', 'reason': hint['reason']}
    centers = {row['hole_id']: row['center'] for row in images.holes}

    def projection(view):
        return package_projection(sites, centers, images.views[view]['camera'])

    old_pose = recorded.get('chip_pose')
    old_pose = old_pose if isinstance(old_pose, dict) else {}
    marks = chip_marks(ident, old_pose, landmarks, state.frames, image_ids, projection)
    prior = previous_contacts(recorded, templates(images.holes), images.board)
    if any(value is not None for value in prior.values()) and set(sites) != prior.keys():
        return {'object': ident, 'status': 'withheld', 'reason': 'footprint_conflicts_with_recorded_contacts'}

    rgb_evidence = {}
    if not marks and originals and len(boxes) >= 2 and hint['reason'] == 'missing_marked_end' and not propose_only:
        marks, audit = detect_marked_end(images, originals, sites, centers, boxes)
        rgb_evidence['orientation_rgb'] = audit
    pose = {**old_pose, 'contacts': {site: prior.get(site) for site in sites}, 'marks': marks}
    candidate = {**recorded, 'pins': [], 'chip_pose': pose}
    numbered = chip_review_hint(candidate, images.holes, images.views, state.frames, sources)
    mapping = numbered['holes']
    if not mapping:
        return {'object': ident, 'status': 'withheld', 'reason': numbered['reason'], **rgb_evidence}
    report = {'object': ident, 'nominal_holes': mapping, 'orientation_marks': marks, **rgb_evidence}

    def footprint(camera, lift):
        projected = package_projection(sites, centers, camera, lift=lift)
        return projected['bbox_native'] if projected else None

    seat = evaluate_seating(boxes, images.views, footprint)
    report['seating'] = seat
    missing = {site for site, value in pose['contacts'].items() if value is None}
    contrary = {site: value for site, value in prior.items() if value is not None and value != site}
    if propose_only or not missing or contrary or visible_contradiction or seat['status'] != 'seated_geometry_supported':
        numbered_holes = {role: pose['contacts'][site] for role, site in mapping.items()}
        receipt = submit_package(state, candidate, numbered_holes=numbered_holes)
        reason = ('proposed_from_vlm_landmark' if propose_only and missing else
                  'visible_package_or_lead_conflict' if visible_contradiction else
                  'recorded_contact_conflicts_with_footprint' if contrary else
                  'already_complete' if not missing else seat['status'])
        return {**report, **receipt, 'contact_status': reason, 'geometry_inferred_holes': {}}

    completed = {**candidate, 'chip_pose': {**pose, 'contacts': {
        site: site if site in missing else value for site, value in pose['contacts'].items()}}}
    receipt = submit_package(state, completed, numbered_holes=mapping)
    if receipt['status'] != 'applied':
        # Keep a usable orientation even if another recorded component occupies a proposed hole.
        submit_package(state, candidate, numbered_holes={role: pose['contacts'][site] for role, site in mapping.items()})
    inferred = {role: site for role, site in mapping.items() if site in missing} if receipt['status'] == 'applied' else {}
    return {**report, **receipt, 'geometry_inferred_holes': inferred,
            'contact_basis': 'calibrated_rigid_package_seating', 'individual_entries_observed': False}


def commit_trimmer(state, completed, report):
    if report['status'] != 'applied':
        return report
    target = next(obj for obj in completed['instances'] if obj['id'] == report['object'])
    receipt = submit_package(state, target, numbered_holes=pin_holes(target))
    if receipt['status'] != 'applied':
        return {**report, **receipt, 'geometry_inferred_holes': {}}
    return {**report, **receipt, 'contact_basis': 'calibrated_rigid_package_seating'}


def retract_geometry(state, ident, inferred):
    """Later visible contradictions can withdraw only this routine's inferred contacts."""
    current = next((obj for obj in state.current['instances'] if obj['id'] == ident), None)
    recorded = next((obj for obj in state.recorded['instances'] if obj['id'] == ident), None)
    if current is None or recorded is None:
        return {}
    existing = pin_holes(current)
    protected = state.verified_contacts.get(ident, {})
    retract = {role: hole for role, hole in inferred.items()
               if existing.get(role) == hole and role not in protected}
    if not retract:
        return {}
    replacement = deepcopy(recorded)
    if replacement['category'] == 'potentiometer':
        for pin in replacement['pins']:
            if pin['label'] in retract:
                pin.update(hole=None, connection_state='unknown')
    else:
        for hole in retract.values():
            replacement['chip_pose']['contacts'][hole] = None
    receipt = submit_package(state, replacement, numbered_holes={
        role: hole for role, hole in existing.items() if role not in retract})
    return {**receipt, 'retracted_geometry_holes': retract if receipt['status'] == 'applied' else {}}
