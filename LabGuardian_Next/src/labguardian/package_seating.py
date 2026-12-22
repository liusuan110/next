"""Evaluate whole-housing placement against visibly lifted or tilted alternatives."""

from math import isfinite, sqrt


LEVEL = (0., 0., 0.)
UNSEATED = ((.45, 0., 0.), (.30, .30, 0.), (.30, -.30, 0.),
            (.30, 0., .30), (.30, 0., -.30))


def full_view_boxes(sources, ident, frames, views):
    """Use a complete measured housing per camera, preferring the original view."""
    full = {obs for obs, frame in frames.items() if frame['rect_native'] ==
            [0, 0, views[frame['view_id']]['width'], views[frame['view_id']]['height']]}
    result = {}
    for row in sorted(sources, key=lambda row: row.get('observation') not in full):
        box, view = row.get('rect_native'), row.get('view_id')
        frame = frames.get(row.get('observation'))
        if row.get('object') != ident or view not in views or not frame or frame['view_id'] != view:
            continue
        if (isinstance(box, (tuple, list)) and len(box) == 4 and all(isfinite(v) for v in box)
                and 0 <= box[0] < box[2] <= views[view]['width']
                and 0 <= box[1] < box[3] <= views[view]['height']):
            rect = frame['rect_native']
            if row['observation'] in full or all(delta >= 2 for delta in (
                    box[0]-rect[0], box[1]-rect[1], rect[2]-box[2], rect[3]-box[3])):
                result.setdefault(view, box)
    return result


def evaluate_seating(boxes, views, project_box):
    """Compare observed vertical silhouette bounds using the calibrated camera scale.

    A fitted housing supports normal seating under the rigid profile. Lift
    and one-sided tilt are counter-hypotheses, not inferred individual pin states.
    """
    oblique = [view for view in boxes if abs(views[view]['camera']['worldFromCamera'][9]) < .90]
    if len(boxes) < 2 or not oblique:
        return {'status': 'needs_complementary_housing_view', 'views': sorted(boxes)}

    def residuals(lift):
        errors = {}
        for view, measured in boxes.items():
            row = views[view]
            expected = project_box(row['camera'], lift)
            if expected is None:
                return {}
            scale = row['width'] / 1600
            edges = [(measured[i] - expected[i]) / scale for i in (1, 3)]
            errors[view] = sqrt(sum(value * value for value in edges) / len(edges))
        return errors

    def rms(errors):
        return sqrt(sum(value * value for value in errors.values()) / len(errors)) if errors else float('inf')

    level = residuals(LEVEL)
    alternatives = [rms(residuals(lift)) for lift in UNSEATED]
    fit, next_fit = rms(level), min(alternatives)
    if not level or not isfinite(next_fit):
        return {'status': 'seating_projection_unavailable', 'views': sorted(boxes)}
    report = {'views': sorted(boxes), 'oblique_views': sorted(oblique),
              'vertical_rmse_by_view': {v: round(e, 3) for v, e in level.items()},
              'leveled_rmse': round(fit, 3), 'unseated_rmse': round(next_fit, 3)}
    if max(level.values()) > 5 or next_fit - fit < 1.25:
        return {**report, 'status': 'seating_ambiguous_or_conflicting'}
    return {**report, 'status': 'seated_geometry_supported'}
