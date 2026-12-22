"""Read the marked end from a calibrated view of a fitted DIP8 body."""

import numpy as np

from .chip_pose import PROFILE
from .contact_verifier import observed_frames, readers
from .geometry import project, to_display


def notch_contrast(center, flank_a, flank_b, interior):
    """A notch is a neutral dark interruption at the edge of the top face."""
    regions = (center, flank_a, flank_b, interior)
    if any(np.quantile(np.ptp(rgb, axis=1), .8) > .12 for rgb in regions):
        return None
    tones = [float(np.median(rgb.mean(axis=1))) for rgb in regions]
    return min(tones[1:]) - tones[0]


def sample_region(frame, end, inward, midline, distance, lateral):
    height = PROFILE['base_y'] + PROFILE['height']
    camera = frame.view['camera']
    points = [project({'x': end + inward * dx, 'y': height, 'z': midline + dz}, camera)
              for dx in np.linspace(*distance, 5) for dz in np.linspace(*lateral, 7)]
    if any(point is None for point in points):
        return None
    x, y = np.rint(points).astype(int).T
    height_px, width_px = frame.rgb.shape[:2]
    if (x < 0).any() or (x >= width_px).any() or (y < 0).any() or (y >= height_px).any():
        return None
    return frame.rgb[y, x]


def consistent_end(view_scores):
    supports = {end: [] for end in ('board_left', 'board_right')}
    for obs, scores in view_scores.items():
        for end, score in scores.items():
            alternative = next(value for name, value in scores.items() if name != end)
            if score is not None and score >= .09 and (alternative is None or score - alternative >= .055):
                supports[end].append(obs)
    supported = [(end, observations) for end, observations in supports.items() if observations]
    if len(supported) == 1 and len(supported[0][1]) >= 2:
        return supported[0]
    return None, []


def detect_marked_end(images, originals, sites, centers, fitted_views):
    kernels, _ = readers()
    frames = observed_frames(images, originals, kernels['trace_evidence'].Frame)
    xs = [centers[site]['x'] for site in sites]
    zs = [centers[site]['z'] for site in sites]
    midline = (min(zs) + max(zs)) / 2
    extra = PROFILE['length_extra'] / 2
    ends = {'board_left': (min(xs) - extra, 1), 'board_right': (max(xs) + extra, -1)}
    scores, measurements = {}, {}
    for obs, frame in frames.items():
        if frame.metadata['view_id'] not in fitted_views:
            continue
        scores[obs], measurements[obs] = {}, {}
        for label, (end, inward) in ends.items():
            regions = [sample_region(frame, end, inward, midline, distance, lateral)
                       for distance, lateral in (((.05, .19), (-.15, .15)), ((.05, .19), (-.64, -.44)),
                                                ((.05, .19), (.44, .64)), ((.46, .61), (-.15, .15)))]
            scores[obs][label] = None if any(rgb is None for rgb in regions) else notch_contrast(*regions)
            measurements[obs][label] = project(
                {'x': end + .12 * inward, 'y': PROFILE['base_y'] + PROFILE['height'], 'z': midline},
                frame.view['camera'])

    end, supporting = consistent_end(scores)
    marks = [{'observation': obs, 'point_display': to_display(frames[obs].metadata, measurements[obs][end])}
             for obs in supporting]
    return marks, {'status': 'supported' if marks else 'unresolved', 'board_end': end,
                   'contrast_by_observation': scores,
                   'mark_native_by_observation': {obs: measurements[obs][end] for obs in supporting}}
