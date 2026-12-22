"""Plan fixed, calibrated local observations from the first visual inventory."""

from dataclasses import dataclass
import re

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree

from .geometry import project
from .visual_prompting import single_wire_color


@dataclass
class Track:
    tree: cKDTree
    samples: np.ndarray
    bounds: tuple


def _marks(item, views):
    result = {name: [] for name in views}
    for anchor in item.get('anchors', []):
        view = anchor['view']
        if view not in views:
            continue
        width, height = views[view]['width'], views[view]['height']
        for x, y in anchor['body_points']:
            if 0 <= x < width and 0 <= y < height and [x, y] not in result[view]:
                result[view].append([x, y])
    return {name: np.asarray(points, dtype=float).reshape(-1, 2) for name, points in result.items()}


def _wire_color(item):
    if item['kind'] not in {'jumper', 'instrument_lead'}:
        return None
    return single_wire_color(item, include_id=False, allowed={'red', 'orange', 'yellow', 'green', 'blue'})


def _inside(points, width, height):
    return points[(points[:, 0] >= 0) & (points[:, 0] < width) & (points[:, 1] >= 0) & (points[:, 1] < height)]


def _sample(points, limit=24):
    if len(points) <= limit:
        return points
    return points[np.linspace(0, len(points) - 1, limit).round().astype(int)]


def _rect(points, width, height, pitch, *, wire, ordered):
    # Extra reach near the ends preserves the visible approach to the holes.
    hpad, vpad = pitch * np.asarray((1.9, 1.65) if wire else (3.8, 2.35))
    if not ordered:
        hpad += pitch * .65
        vpad += pitch * .65
    lo = np.floor(points.min(axis=0) - [hpad, vpad]).astype(int)
    hi = np.ceil(points.max(axis=0) + [hpad, vpad]).astype(int)
    center = (lo + hi) / 2
    lo = np.minimum(lo, np.floor(center - [55, 42]).astype(int))
    hi = np.maximum(hi, np.ceil(center + [55, 42]).astype(int))
    return [int(v) for v in [*np.maximum(lo, 0), *np.minimum(hi, [width, height])]]


class FocusPlanner:
    """Reuse calibrated projection and compare the first-pass marks in all views."""

    def __init__(self, images):
        self.images = images
        self.cameras = {view: row['camera'] for view, row in images.views.items()}
        self.top = max(self.cameras, key=lambda view: self.cameras[view]['worldFromCamera'][13])
        worlds = np.array([[h['center'][key] for key in ('x', 'y', 'z')] for h in images.holes])
        self.board_y = float(np.median(worlds[:, 1]))
        self.world_pitch = float(np.median(cKDTree(worlds).query(worlds, k=2)[0][:, 1]))
        self.poses = {view: np.asarray(camera['worldFromCamera']).reshape(4, 4, order='F')
                      for view, camera in self.cameras.items()}
        self.intrinsics = {view: np.linalg.inv(camera['K']) for view, camera in self.cameras.items()}
        self.pitches = {}
        for view, projected in images.projected.items():
            positions = np.array([row['xy'] for row in projected])
            self.pitches[view] = float(np.clip(np.median(cKDTree(positions).query(positions, k=2)[0][:, 1]), 12, 34))
        self.hsv = {}
        self.components = {}

    def bands(self, source, target, points, *, height_steps=None):
        pose, intrinsics = self.poses[source], self.intrinsics[source]
        camera = self.cameras[target]
        steps_in_pitch = np.linspace(0, 4.5, 10) if height_steps is None else np.asarray(height_steps)
        heights = self.board_y + self.world_pitch * steps_in_pitch
        bands = []
        for xy in points:
            direction = pose[:3, :3] @ ((intrinsics @ [*xy, 1]) * [1, -1, -1])
            origin = pose[:3, 3]
            steps = (heights - origin[1]) / direction[1] if abs(direction[1]) > 1e-8 else []
            visible = [project(dict(zip(('x', 'y', 'z'), origin + step * direction)), camera)
                       for step in steps if step > 0]
            array = np.asarray([xy for xy in visible if xy is not None], dtype=float).reshape(-1, 2)
            bands.append(_inside(array, camera['width'], camera['height']))
        return bands

    def tracks(self, view, color):
        key = (view, color)
        if key in self.components:
            return self.components[key]
        if view not in self.hsv:
            with Image.open(self.images.sources[view][0]) as image:
                self.hsv[view] = np.asarray(image.convert('HSV'))
        hue, sat, value = np.moveaxis(self.hsv[view], -1, 0)
        ranges = {'red': (0, 10), 'orange': (10, 26), 'yellow': (26, 44), 'green': (56, 116), 'blue': (130, 181)}
        low, high = ranges[color]
        color_mask = ((low <= hue) & (hue < high)) | ((hue >= 244) & (color == 'red'))
        labels, _ = ndimage.label(color_mask & (sat >= 56) & (value >= 68), structure=np.ones((3, 3)))
        rows = []
        for index, section in enumerate(ndimage.find_objects(labels), 1):
            ry, rx = section
            if max(ry.stop - ry.start, rx.stop - rx.start) < 14:
                continue
            y, x = np.nonzero(labels[section] == index)
            if not 24 <= len(x) <= labels.size * .03:
                continue
            xy = np.column_stack((x + rx.start, y + ry.start)).astype(float)
            axis = int(np.argmax(np.ptp(xy, axis=0)))
            ordered = xy[np.argsort(xy[:, axis], kind='stable')]
            rows.append(Track(cKDTree(xy), _sample(ordered), (rx.start, ry.start, rx.stop - 1, ry.stop - 1)))
        self.components[key] = rows
        return rows

    def _match_tracks(self, color, marks):
        proposals = {}
        for view, points in marks.items():
            if not len(points):
                continue
            pitch = self.pitches[view]
            candidates = []
            for track in self.tracks(view, color):
                distances = track.tree.query(points)[0] / pitch
                support = np.mean(distances <= .75)
                if support >= .5 and len(distances[distances <= .75]) >= min(2, len(points)):
                    candidates.append((float(support - .2 * np.mean(np.minimum(distances, 2))), track))
            ranked = sorted(candidates, key=lambda item: item[0], reverse=True)
            if ranked and (len(ranked) == 1 or ranked[0][0] - ranked[1][0] >= .12):
                proposals[view] = ranked[0]
        return proposals

    def _target_track(self, view, color, bands, prior):
        if not color:
            return None
        usable = [band for band in bands if len(band)]
        if len(usable) < 3:
            return None
        radius = self.pitches[view] * .55
        scores = []
        region = cKDTree(np.concatenate(usable))
        for track in self.tracks(view, color):
            forward = np.mean([min(track.tree.query(band)[0]) <= radius for band in usable])
            reverse = np.mean(region.query(track.samples)[0] <= radius)
            if min(forward, reverse) >= .48:
                scores.append(((forward + reverse) / 2 + (.06 if prior is track else 0), track))
        scores.sort(key=lambda entry: entry[0], reverse=True)
        if scores and (len(scores) == 1 or scores[0][0] - scores[1][0] >= .10):
            return scores[0][1]
        return None

    def plan(self, item):
        marks = _marks(item, self.images.views)
        eligible = [view for view, points in marks.items() if len(points)]
        if not eligible:
            return {view: {'status': 'no_anchor', 'marks_native': []} for view in marks}
        color = _wire_color(item)
        proposals = self._match_tracks(color, marks) if color else {}
        matches = {}
        for source in proposals:
            track = proposals[source][1]
            matches[source] = {target: self._target_track(target, color, self.bands(source, target, track.samples),
                                                         proposals.get(target, (None, None))[1])
                               for target in self.cameras if target != source}
        source = max(eligible, key=lambda view: (sum(track is not None for track in matches.get(view, {}).values()),
                                                 view == self.top, proposals.get(view, (0,))[0]))
        source_track = proposals[source][1] if source in proposals else None
        source_points = marks[source]
        if source_track is not None:
            # An occluder can split the visible jacket into components. Keep a
            # nearby first-pass mark for crop coverage when it has RGB support,
            # while reserving the drawn arrows for the selected component.
            radius = self.pitches[source]
            nearby_body = source_track.tree.query(source_points)[0] <= 4.3 * radius
            has_color = np.any([track.tree.query(source_points)[0] <= .8 * radius
                                for track in self.tracks(source, color)], axis=0)
            source_points = np.concatenate((source_track.samples, source_points[nearby_body & has_color]))
        views = {}
        for view, reported in marks.items():
            camera = self.cameras[view]
            pitch = self.pitches[view]
            bands = [] if view == source else self.bands(source, view, source_points)
            region = np.concatenate(bands) if bands else np.empty((0, 2))
            distances = cKDTree(region).query(reported)[0] if len(region) and len(reported) else np.array([])
            nearby = reported[distances <= .85 * pitch] if len(distances) else np.empty((0, 2))
            track = source_track if view == source else matches.get(source, {}).get(view)
            cue, local = np.empty((0, 2)), np.empty((0, 2))
            if track is not None:
                x0, y0, x1, y1 = track.bounds
                context = source_points if view == source else region
                local = np.concatenate(([[x0, y0], [x1, y1]], context))
                cue = _sample(track.samples[3:-3], 3)
                status = 'source_rgb' if view == source else 'rgb_supported'
            elif view == source:
                cue, local, status = reported, reported, 'source_seed'
            elif len(region):
                local = np.concatenate((region, nearby))
                cue = _sample(nearby, 3)
                status = 'geometry_supported' if len(nearby) > len(reported) / 2 else 'projection_only'
            elif len(reported):
                local, status = reported, 'unverified_local_seed'
            else:
                views[view] = {'status': 'out_of_frame', 'marks_native': []}
                continue
            wire = item['kind'] in {'jumper', 'instrument_lead'}
            rect = _rect(local, camera['width'], camera['height'], pitch, wire=wire, ordered=track is not None)
            width, height = rect[2] - rect[0], rect[3] - rect[1]
            views[view] = {'status': status, 'reference_view': source, 'marks_native': np.round(cue, 2).tolist(),
                           'reported_native': reported.tolist(), 'matches_projection': len(nearby),
                           'rect': rect, 'scale': 2 if width <= 570 and height <= 460 else 1}
        return views
