"""Reuse a recorded wire observation where its local RGB and geometry are identical."""

from collections import defaultdict
from hashlib import sha256
from math import ceil, floor

from PIL import Image

from .focus import FocusPlanner
from .geometry import to_native
from .rulers import geometry_frame, require_content
from .wire_pairing import register_ends


def _native_points(frame, points):
    for point in points:
        require_content(frame, point)
        yield to_native(geometry_frame(frame), point)


def _region(frame, points, margin):
    native = list(_native_points(frame, points))
    width, height = frame['content_size']
    xs, ys = zip(*native, strict=True)
    return (max(0, floor(min(xs) - margin)), max(0, floor(min(ys) - margin)),
            min(width, ceil(max(xs) + margin) + 1), min(height, ceil(max(ys) + margin) + 1))


def _region_digest(images, view, rect):
    with Image.open(images.sources[view][0]) as source:
        return sha256(source.convert('RGB').crop(rect).tobytes()).hexdigest()


def _same_pixels_to_native(left, right):
    aliases = ('rect_native', 'display_size', 'display_scale', 'content_rect_display', 'content_size')
    return all(left.get(key) == right.get(key) for key in aliases)


def match_wire_pairing_scope(source, target, bundle, target_frames):
    """Keep only observations with exact pixels and a common two-view support set.

    Input is an independently sealed pairing bundle already verified by the caller.
    No layout name, predicted holes, grading data or similarity threshold enters this match.
    """
    source_frames = {row['frame']['observation']: row['frame'] for row in bundle['images']}
    target_records = {row['frame']['observation']: row for row in target_frames}
    mapped_frames = {obs: row['frame'] for obs, row in target_records.items()}
    photo_points = defaultdict(list)
    for mark in bundle['ends']:
        photo_points[mark['image_id']].extend((mark['body_px'], mark['entry_px']))
    for pair in bundle['pairs']:
        for mark in pair['witnesses']:
            photo_points[mark['image_id']].extend(mark['points_px'])

    ledger = {}
    if source.board != target.board or source.holes != target.holes:
        return None, {'status': 'different_board_geometry', 'views': ledger}
    planner = FocusPlanner(source)
    for obs, points in sorted(photo_points.items()):
        frame = source_frames[obs]
        view = frame['view_id']
        peer = mapped_frames.get(obs)
        if (peer is None or source.views[view] != target.views.get(view)
                or not _same_pixels_to_native(frame, peer) or peer['view_id'] != view):
            ledger[obs] = {'status': 'different_geometry'}
            continue
        if (source.sources[view][1] != frame['source_sha256']
                or target.sources[view][1] != peer['source_sha256']):
            ledger[obs] = {'status': 'unmatched_sealed_original'}
            continue
        rect = _region(frame, points, 2 * planner.pitches[view])
        before, after = (_region_digest(images, view, rect) for images in (source, target))
        ledger[obs] = {'status': 'matched' if before == after else 'different_pixels', 'view': view,
                       'rect_native': list(rect), 'archived_rgb_sha256': before, 'current_rgb_sha256': after}

    matches = {obs for obs, row in ledger.items() if row['status'] == 'matched'}
    ends, _ = register_ends(source, source_frames, bundle['ends'])
    retained = [mark for mark in bundle['ends'] if mark['image_id'] in matches]
    current_ends, _ = register_ends(target, mapped_frames, retained)
    old_holes = {item['id']: item['hole'] for item in ends}
    current = {item['hole']: item for item in current_ends}
    pairs = []
    exact_full_set = matches == set(photo_points) and all(
        source_frames[obs]['source_sha256'] == mapped_frames[obs]['source_sha256'] for obs in matches)
    for pair in bundle['pairs']:
        remapped = [current.get(old_holes.get(end)) for end in pair['ends']]
        if len(remapped) != 2 or any(item is None for item in remapped):
            continue
        first, second = ({mark['image_id'] for mark in item['observations']} for item in remapped)
        witnesses = [mark for mark in pair['witnesses'] if mark['image_id'] in matches]
        # A cross-scene match must include a full, visible path, with both mouths
        # supported independently in another camera. A cropped occlusion argument is insufficient.
        if not exact_full_set and (len(first & second) < 2 or not any(
                mark['basis'] == 'continuous' and mark['image_id'] in first & second for mark in witnesses)):
            continue
        pairs.append({**pair, 'ends': [item['id'] for item in remapped], 'witnesses': witnesses})
    receipt = {'status': 'matched' if pairs else 'no_pair_with_matching_context', 'views': ledger}
    if not pairs:
        return None, receipt
    return {'images': target_frames, 'ends': retained, 'pairs': pairs}, receipt
