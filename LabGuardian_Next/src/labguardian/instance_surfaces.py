"""Offer local surface evidence for instances already located in the original views."""

from collections import Counter, defaultdict
from itertools import combinations
from math import ceil, floor, hypot

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .files import sha256
from .focus import FocusPlanner
from .som_grounding import _regions, foreground_regions
from .visual_prompting import _badge_position


WITNESS = """Resolve lead identities and check body surfaces using the delivered close-ups.
For each listed lead_entries name, follow the wire from the orange circle in its entry
panel to a colored corner bracket. Match the bracket color to its wire ID above the
photo. Return that ID only if the same insulation is visibly continuous from the circle.
Return "unknown" if the route is ambiguous.

For each object in surface_views, inspect all of its labeled camera tiles before moving on.
Each printed S ID labels two circles of the same color on one tile. Look at their centers.
Select one ID per camera if both centers touch the target's own body, probe shaft or
insulation. Check at least two different cameras whenever the object is clearly visible
in them. Skip a camera if uncertain. Use [] if none are supported. Keep the original wire
IDs under supports, even when you identified them in lead_matches. No contacts are asked.
Return only JSON shaped like:
{"supports":{"R1":["S5","S8"],"C1":[]},"lead_matches":{"input":"W1","ground":"unknown"}}"""

COLORS = ('#00ddff', '#fa9b29', '#ec87ff', '#d7f16b')
TILE = 280, 226
SHEET_ROWS = 4


def local_candidates(rect, marks, *, pitch=24):
    """Pick a small, ordered menu around an observed box using only image distance."""
    left, top, right, bottom = rect
    center = (left + right) / 2, (top + bottom) / 2
    half_width, half_height = (right - left) / 2, (bottom - top) / 2
    pad = 1.5 * pitch
    options = []
    for mark in marks:
        points = mark['body_points_native']
        if not all(left - pad <= x <= right + pad and top - pad <= y <= bottom + pad for x, y in points):
            continue
        outside = sum(hypot(max(left - x, 0, x - right), max(top - y, 0, y - bottom)) for x, y in points)
        offset = sum(hypot((x - center[0]) / max(half_width, pitch),
                           (y - center[1]) / max(half_height, pitch)) for x, y in points)
        options.append((outside / pad + offset, mark))
    selected, used = [], set()
    for _, mark in sorted(options, key=lambda option: option[0]):
        points = tuple(sorted(map(tuple, mark['body_points_native'])))
        if points not in used:
            selected.append(mark)
            used.add(points)
        if len(selected) == len(COLORS):
            break
    return selected


def _box_distance(point, box):
    x, y = point
    left, top, right, bottom = box
    return hypot(max(left - x, 0, x - right), max(top - y, 0, y - bottom))


def _compact_mark(mark, rect, pitch, rgb):
    points = np.asarray(mark['body_points_native'])
    distance = max(_box_distance(point, rect) for point in points) / pitch
    pixels = rgb[points[:, 1], points[:, 0]].astype(float)
    peak = pixels.max(axis=1)
    if distance > .85 or (peak < 105).any() or (np.ptp(pixels, axis=1) < .16 * peak).any():
        return None
    # Normalizing each RGB sample reduces the effect of exposure and shading.
    color = (pixels / pixels.sum(axis=1, keepdims=True)).mean(axis=0)
    return points.mean(axis=0), color, distance


def _paired_surfaces(planner, options):
    proposals = []
    for (view, first), (other, second) in combinations(options.items(), 2):
        for name, (center, color, distance) in first.items():
            forward, = planner.bands(view, other, [center])
            if not len(forward):
                continue
            for rival, (position, hue, gap) in second.items():
                color_error = np.linalg.norm(color - hue)
                if color_error > .08:
                    continue
                backward, = planner.bands(other, view, [position])
                if not len(backward):
                    continue
                a = min(np.linalg.norm(forward - position, axis=1)) / planner.pitches[other]
                b = min(np.linalg.norm(backward - center, axis=1)) / planner.pitches[view]
                if max(a, b) <= .9:
                    score = a + b + color_error * 4 + (distance + gap) * .6
                    proposals.append((score, {view: (name, center), other: (rival, position)}))
    if not proposals:
        return ()
    score, best = min(proposals, key=lambda row: row[0])
    # Similar scores at different locations in the same camera mean identity is
    # still ambiguous. Never choose between competing spatial hypotheses here.
    for alternative_score, alternative in proposals:
        if alternative_score > score + .35:
            continue
        for view in best.keys() & alternative.keys():
            if np.linalg.norm(best[view][1] - alternative[view][1]) > planner.pitches[view]:
                return ()
    return tuple(name for name, _ in best.values())


def _compact_surfaces(images, tiles, eligible):
    if not eligible:
        return set()
    planner = FocusPlanner(images)
    options = defaultdict(lambda: defaultdict(dict))
    for rgb, ident, _, view, rect, menu in tiles:
        if ident not in eligible:
            continue
        pitch = planner.pitches[view]
        width, height = rect[2] - rect[0], rect[3] - rect[1]
        if max(width, height) > 4.5 * pitch or width * height > 9 * pitch**2:
            continue
        for name, mark in menu.items():
            if candidate := _compact_mark(mark, rect, pitch, rgb):
                options[ident][view][name] = candidate
    selected = [_paired_surfaces(planner, group) for group in options.values()]
    # The same local foreground candidate cannot witness two different objects.
    pairs = {name: (view, tuple(sorted(map(tuple, mark['body_points_native']))))
             for _, _, _, view, _, menu in tiles for name, mark in menu.items()}
    owners = Counter(pairs[name] for pair in selected for name in pair)
    return {name for pair in selected if all(owners[pairs[name]] == 1 for name in pair) for name in pair}


def _tile(rgb, ident, image, box, candidates, *, direct_labels=False):
    size_spec = (420, 300) if direct_labels else TILE
    width, height = size_spec
    points = [point for mark in candidates.values() for point in mark['body_points_native']]
    xs, ys = zip(*points)
    x0, y0 = max(0, floor(min(box[0], *xs) - 28)), max(0, floor(min(box[1], *ys) - 28))
    x1 = min(rgb.width, ceil(max(box[2], *xs) + 28))
    y1 = min(rgb.height, ceil(max(box[3], *ys) + 28))
    scale = min((width - 12) / (x1 - x0), (height - 58) / (y1 - y0), 2.5)
    size = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    zoom = rgb.crop((x0, y0, x1, y1)).resize(size, Image.Resampling.LANCZOS)
    tile = Image.new('RGB', size_spec, '#17262d')
    origin = (width - size[0]) // 2, 25 + (height - 58 - size[1]) // 2
    tile.paste(zoom, origin)
    draw, font = ImageDraw.Draw(tile), ImageFont.load_default(size=18 if direct_labels else 15)
    draw.text((8, 3), f'{ident}  {image}', fill='white', font=font)
    display_pairs = []
    for slot, ((key, mark), color) in enumerate(zip(candidates.items(), COLORS)):
        draw.text((12 + slot * (100 if direct_labels else 64), height - 28), key, fill=color, font=font)
        pair = []
        for x, y in mark['body_points_native']:
            px = origin[0] + (x - x0 + .5) * size[0] / (x1 - x0)
            py = origin[1] + (y - y0 + .5) * size[1] / (y1 - y0)
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline=color, width=1)
            pair.append((px, py))
        display_pairs.append((key, color, pair))
    if direct_labels:
        excluded = [point for _, _, pair in display_pairs for point in pair]
        for key, color, pair in display_pairs:
            x, y = np.mean(pair, axis=0)
            l, t, r, b = draw.textbbox((0, 0), key, font=font)
            tw, th = r - l + 6, b - t + 4
            bx, by = _badge_position(x, y, tw, th, excluded, [6, 26, width - 6, height - 34])
            center = bx + tw / 2, by + th / 2
            for px, py in pair:
                dx, dy = center[0] - px, center[1] - py
                length = max(1e-6, hypot(dx, dy))
                draw.line((px + 6 * dx / length, py + 6 * dy / length, *center), fill=color, width=1)
            draw.rectangle((bx, by, bx + tw, by + th), fill='#11161d', outline=color)
            draw.text((bx + 3 - l, by + 2 - t), key, fill='white', font=font)
            excluded.append(center)
    return tile


def _split_local_foreground(rect, neighbors, masks, pitch):
    """Keep foreground core pixels inside the assigned visible box in crowded views."""
    left, top, right, bottom = rect
    x0, y0, x1, y1 = ceil(left), ceil(top), ceil(right), ceil(bottom)
    y, x = np.ogrid[y0:y1, x0:x1]
    def distance(box):
        a, b, c, d = box
        return ((x - (a + c) / 2) / max(c - a, pitch))**2 + ((y - (b + d) / 2) / max(d - b, pitch))**2
    own = distance(rect)
    visible = np.ones((y1 - y0, x1 - x0), dtype=bool)
    for box in neighbors:
        a, b, c, d = box
        overlap = (a <= x) & (x < c) & (b <= y) & (y < d)
        visible &= ~overlap | (own + .025 < distance(box))
    for mask in masks:
        for mark in _regions(mask[y0:y1, x0:x1] & visible, pitch):
            box = [n + (x0 if i % 2 == 0 else y0) for i, n in enumerate(mark['rect_native'])]
            points = [[px + x0, py + y0] for px, py in mark['body_points_native']]
            yield {'rect_native': box, 'body_points_native': points}


def surface_sheets(images, originals, observed, *, compact=(), direct_labels=False,
                   generation=0, expand_search=False, automatic=True):
    """Render up to four candidate pairs per located object and camera on contact sheets."""
    frames = {delivery.frame['observation']: delivery for delivery in originals}
    by_view, candidates, tiles = {}, {}, []
    compact_by_image = defaultdict(dict)
    for ident, region in observed:
        if ident in compact:
            compact_by_image[region['image_id']][ident] = region['rect_native']
    planner = FocusPlanner(images) if expand_search or any(len(boxes) > 1 for boxes in compact_by_image.values()) else None
    for ident, region in sorted(observed, key=lambda item: (item[0], item[1]['image_id'])):
        image, rect = region['image_id'], region['rect_native']
        delivery = frames[image]
        view = delivery.frame['view_id']
        if view not in by_view:
            source = images.sources[view][0]
            with Image.open(source) as raw:
                rgb = raw.convert('RGB')
            array = np.asarray(rgb)
            marks, _, masks = foreground_regions(array, images.projected[view], include_core=True)
            by_view[view] = rgb, array, marks, masks
        _, array, marks, masks = by_view[view]
        search_rect = rect
        if expand_search:
            # This is a new foreground search, not a re-labeling of the old menu.
            # Include additional local pixels without assigning them to the object.
            pad = 1.5 * planner.pitches[view]
            height, width = array.shape[:2]
            search_rect = [max(0, floor(rect[0] - pad)), max(0, floor(rect[1] - pad)),
                           min(width, ceil(rect[2] + pad)), min(height, ceil(rect[3] + pad))]
            neighbors = [box for other, box in compact_by_image[image].items() if other != ident]
            local = list(_split_local_foreground(search_rect, neighbors, masks, planner.pitches[view]))
            marks = [*local, *marks]
        if planner and ident in compact:
            neighbors = [box for other, box in compact_by_image[image].items() if other != ident
                         and max(rect[0], box[0]) < min(rect[2], box[2])
                         and max(rect[1], box[1]) < min(rect[3], box[3])]
            if neighbors and not expand_search:
                marks = _split_local_foreground(rect, neighbors, masks, planner.pitches[view])
        menu = {}
        for mark in local_candidates(search_rect, marks):
            key = f'S{generation}_{len(candidates) + 1}' if generation else f'S{len(candidates) + 1}'
            candidates[key] = ident, image, mark
            menu[key] = mark
        if menu:
            tiles.append((array, ident, image, view, rect, menu))

    confirmed = _compact_surfaces(images, tiles, compact) if automatic else set()
    complete = {candidates[key][0] for key in confirmed}
    local_tiles = [(ident, _tile(by_view[view][0], ident, image, rect, menu, direct_labels=direct_labels))
                   for _, ident, image, view, rect, menu in tiles if ident not in complete]
    choices = {key: row for key, row in candidates.items() if row[0] not in complete}

    columns = 3
    page_size = columns * SHEET_ROWS
    records = []
    if direct_labels:
        grouped = defaultdict(list)
        for ident, tile in local_tiles:
            grouped[ident].append(tile)
        pages = list(grouped.values())
    else:
        pages = [[tile for _, tile in local_tiles[start:start + page_size]]
                 for start in range(0, len(local_tiles), page_size)]
    for page in pages:
        tile_width, tile_height = page[0].size
        sheet = Image.new('RGB', (min(columns, len(page)) * tile_width,
                                 ceil(len(page) / columns) * tile_height), '#0d171c')
        for index, tile in enumerate(page):
            sheet.paste(tile, (index % columns * tile_width, index // columns * tile_height))
        prefix = f'instance_surfaces_r{generation}' if generation else 'instance_surfaces'
        path = next(iter(frames.values())).path.with_name(f'{prefix}_{len(records) + 1:02d}.png')
        sheet.save(path)
        records.append({'image': path.name, 'sha256': sha256(path)})
    auto = {(candidates[key][0], candidates[key][1]): candidates[key][2] for key in sorted(confirmed)}
    return records, choices, auto
