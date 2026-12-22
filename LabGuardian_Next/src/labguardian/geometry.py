"""Projection and crop preparation using only public calibration."""
import math
from dataclasses import dataclass
from hashlib import sha256 as hash_bytes
from pathlib import Path

from PIL import Image

from .files import read_json, sha256
from .rulers import geometry_frame, render_compact_rulers, render_rulers, require_content, require_content_rect


def point(value, width, height):
    if not isinstance(value, list) or len(value) != 2 or any(type(x) not in (int, float) or not math.isfinite(x) for x in value):
        raise ValueError('point must contain two finite pixel numbers')
    if not (0 <= value[0] < width and 0 <= value[1] < height):
        raise ValueError(f'point {value} is outside {width}x{height}')
    return value


def to_native(observation, xy):
    point(xy, *observation['display_size'])
    x0, y0, x1, y1 = observation['rect_native']
    w, h = observation['display_size']
    return [x0 + xy[0] * (x1 - x0) / w, y0 + xy[1] * (y1 - y0) / h]


def to_display(frame, xy):
    x0, y0, x1, y1 = frame['rect_native']
    left, top, right, bottom = frame.get('content_rect_display', [0, 0, *frame['display_size']])
    return [left + (xy[0] - x0) * (right - left) / (x1 - x0),
            top + (xy[1] - y0) * (bottom - top) / (y1 - y0)]


def to_native_rect(frame, rect):
    require_content_rect(frame, rect)
    x0, y0, x1, y1 = frame['rect_native']
    left, top, right, bottom = frame.get('content_rect_display', [0, 0, *frame['display_size']])
    return [x0 + (rect[0] - left) / (right - left) * (x1 - x0),
            y0 + (rect[1] - top) / (bottom - top) * (y1 - y0),
            x0 + (rect[2] - left) / (right - left) * (x1 - x0),
            y0 + (rect[3] - top) / (bottom - top) * (y1 - y0)]


def project(center, camera):
    def multiply(matrix, vector):
        return [sum(matrix[col * 4 + row] * v for col, v in enumerate(vector)) for row in range(4)]
    world = [center[k] for k in ('x', 'y', 'z')] + [1]
    clip = multiply(camera['projection'], multiply(camera['cameraFromWorld'], world))
    if clip[3] <= 0:
        return None
    return [(1 + clip[0] / clip[3]) * camera['width'] / 2,
            (1 - clip[1] / clip[3]) * camera['height'] / 2]


@dataclass
class Delivery:
    path: Path
    digest: str
    content_digest: str
    frame: dict

    def record(self):
        return {'image': self.path.name, 'sha256': self.digest, 'content_rgb_sha256': self.content_digest,
                'frame': self.frame}


class BoardImages:
    def __init__(self, public, output, *, input_profile=None):
        self.views = {}
        self.holes = read_json(public / 'geometry.json')['holes']
        self.known = read_json(public / 'known_external.json')
        groups = read_json(public / 'postprocess_board.json')['static_conductive_groups']
        self.board = {hole: node for node, holes in groups.items() for hole in holes}
        if len(self.board) != sum(map(len, groups.values())) or set(self.board) != {h['hole_id'] for h in self.holes}:
            raise ValueError('public conductive groups must partition the calibrated holes')
        self.output = output
        output.mkdir()
        self.sources = {}
        self.projected = {}
        meta = read_json(public / 'views.json')
        self.single_photo = input_profile is not None
        if self.single_photo or meta.get('input_profile') is not None:
            from .physical import PROFILE, grid_nodes, validate_grid
            if input_profile != PROFILE or meta.get('input_profile') != PROFILE or len(meta['views']) != 1:
                raise ValueError('single-photo input requires matching explicit policy and calibration')
            view = meta['views'][0]
            path = public / 'obs_01_raw.png'
            if (view['view_id'] != 'v01' or sha256(path) != view['sha256']
                    or self.board != grid_nodes(meta.get('window')) or self.known != {'terminals': [], 'identified_objects': []}):
                raise ValueError('single-photo input does not match the registered board')
            with Image.open(path) as image:
                if image.size != (view['width'], view['height']):
                    raise ValueError('single-photo dimensions differ from registration')
            validate_grid(self.holes, view['width'], view['height'], meta.get('window'))
            self.views['v01'] = view
            self.sources['v01'] = (path, view['sha256'])
            self.projected['v01'] = self.holes
            return
        for index, view in enumerate(meta['views'], 1):
            name = view['view_id']
            self.views[name] = view
            path = public / f'obs_{index:02d}_raw.png'
            self.sources[name] = (path, sha256(path))
            points = [(h['hole_id'], project(h['center'], view['camera'])) for h in self.holes]
            self.projected[name] = [{'hole_id': hole, 'xy': xy} for hole, xy in points
                                    if xy is not None and 0 <= xy[0] < view['width'] and 0 <= xy[1] < view['height']]
        if len(self.views) != 3:
            raise ValueError('A board must provide three distinct calibrated views')

    def render(self, ident, view, rect, scale, *, compact=False, anchors=()):
        path, digest = self.sources[view]
        left, top, right, bottom = rect
        size = (self.views[view]['width'], self.views[view]['height'])
        if not (all(type(v) is int for v in rect) and 0 <= left < right <= size[0]
                and 0 <= top < bottom <= size[1]):
            raise ValueError('native rectangle is outside the source view')
        if type(compact) is not bool or not isinstance(anchors, (list, tuple)):
            raise ValueError('invalid compact crop or target anchors')
        if anchors and not compact:
            raise ValueError('target anchors require compact crop presentation')
        normalized = []
        for anchor in anchors:
            if not isinstance(anchor, (list, tuple)):
                raise ValueError('target anchor must be a native pixel pair')
            x, y = point(list(anchor), *size)
            if not (left <= x < right and top <= y < bottom):
                raise ValueError('target anchor is outside the native rectangle')
            if (x, y) not in normalized:
                normalized.append((x, y))
        with Image.open(path) as image:
            if image.size != size or (image.mode == 'RGBA' and image.getextrema()[3] != (255, 255)):
                raise ValueError('image dimensions or opacity differ from the public view')
            raw = image.convert('RGB').crop(rect)
        if self.single_photo and scale == .5:
            raw = raw.resize((raw.width // 2, raw.height // 2), Image.Resampling.LANCZOS)
        elif scale != 1:
            raw = raw.resize((raw.width * scale, raw.height * scale), Image.Resampling.NEAREST)
        if compact:
            grid, frame = render_compact_rulers(raw, self.projected[view], rect, scale, normalized)
        else:
            grid, frame = render_rulers(raw, self.projected[view], rect, scale)
            frame.pop('landmarks')
            frame.pop('ruler_labels')
        frame.update(observation=ident, view_id=view, source_sha256=digest,
                     rect_native=list(rect), display_size=list(grid.size), display_scale=scale)
        file = self.output / f'{ident}.png'
        grid.save(file)
        return Delivery(file, sha256(file), hash_bytes(raw.tobytes()).hexdigest(), frame)

    def originals(self):
        if self.single_photo:
            # Remove desk background at overview only. All inspection crops still
            # sample the original photo, and every frame retains its native ROI.
            width, height = self.views['v01']['width'], self.views['v01']['height']
            ys = [hole['xy'][1] for hole in self.holes]
            pad = width / 25
            top = max(0, math.floor((min(ys) - pad) / 2) * 2)
            bottom = min(height, math.ceil((max(ys) + pad) / 2) * 2)
            scale = .5 if width > 3000 and width % 2 == bottom % 2 == 0 else 1
            return [self.render('obs_01', 'v01', [0, top, width, bottom], scale)]
        return [self.render(f'obs_{i:02d}', key, [0, 0, view['width'], view['height']], 1)
                for i, (key, view) in enumerate(self.views.items(), 1)]

    def locate(self, frame, xy):
        point(xy, *frame['display_size'])
        require_content(frame, xy)
        native = to_native(geometry_frame(frame), xy)
        projected = self.projected[frame['view_id']]
        distances = sorted((math.dist(native, h['xy']), h['hole_id'], h['xy']) for h in projected)
        if len(distances) < 2:
            return {'hole': None, 'native': native, 'candidates': []}
        first, hole, nearest = distances[0]
        pitch = min(math.dist(nearest, h['xy']) for h in projected if h['hole_id'] != hole)
        unique = first <= .42 * pitch and distances[1][0] - first >= .18 * pitch
        return {'hole': hole if unique else None, 'native': native, 'local_pitch': pitch,
                'candidates': [{'hole_id': name, 'distance_px': round(distance, 3)}
                               for distance, name, _ in distances[:3]]}
