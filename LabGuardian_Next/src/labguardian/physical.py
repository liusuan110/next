"""Assisted single-photo registration. Inputs contain no circuit or contact labels."""
from collections import defaultdict

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from .files import save, sha256

PROFILE = 'physical_single_v1'
# Top to bottom, looking at the printed letters A through J on the left.
BANDS = (('top-', 'top+'), tuple('abcde'), tuple('fghij'), ('bot-', 'bot+'))


def node_map():
    nodes = {}
    for band in BANDS:
        for row in band:
            for index in range(63 if len(row) == 1 else 50):
                if len(row) == 1:
                    node = f"ROW_{index}_{'L' if row <= 'e' else 'R'}"
                else:
                    track = ('L' if row.startswith('top') else 'R') + ('P' if row.endswith('+') else 'N')
                    node = f'TRACK_{track}_SEG{1 + index // 25}'
                nodes[f'{row}{index}'] = node
    return nodes


WINDOW = 'central_10_45_rails_10_34_v1'


def indices(row, window=None):
    if window is None:
        return np.arange(63 if len(row) == 1 else 50)
    if window != WINDOW:
        raise ValueError('unsupported photo window')
    return np.arange(10, 46 if len(row) == 1 else 35)


def grid_nodes(window=None):
    nodes = node_map()
    return {r+str(i): nodes[r+str(i)] for band in BANDS for r in band for i in indices(r, window)}


def _fit_row(gray, row, bounds, window=None):
    # 63 consecutive contacts, or ten blocks of five separated by one vacant pitch.
    main = len(row) == 1
    idx = indices(row, window)
    n = len(idx)
    ticks = idx if main else idx + idx // 5
    ticks = ticks - ticks[0]
    t = ticks / ticks[-1]
    design = np.column_stack((np.ones(n), t, t*t))
    # Numbered empty sockets at ordinal 0, 31, 62 (rail 0, 24, 49).
    anchors = [0, 31 if main else 24, n - 1] if window is None else [0, 20 if main else 15, n - 1]
    seeds = design @ np.linalg.solve(design[anchors], bounds)
    pitch = float((bounds[-1, 0] - bounds[0, 0]) / ticks[-1])
    if not 12 < pitch < 160 or not np.isfinite(seeds).all():
        raise ValueError(f'{row}: invalid anchor geometry')
    radius = round(.40 * pitch)
    centers, valid = [], []
    for x, y in np.rint(seeds).astype(int):
        if x < radius or y < radius or x + radius >= gray.shape[1] or y + radius >= gray.shape[0]:
            raise ValueError(f'{row}: socket outside frame')
        patch = gray[y-radius:y+radius+1, x-radius:x+radius+1].astype(float)
        smooth = gaussian_filter(patch, max(1, pitch * .042))
        contrast = np.percentile(smooth, 85) - np.percentile(smooth, 5)
        mask = smooth < np.percentile(smooth, 85) - .48 * contrast
        iy, ix = np.nonzero(mask)
        ok = contrast > 22 and .035 < mask.mean() < .44
        centers.append((x + ix.mean() - radius, y + iy.mean() - radius) if ok else (x,y))
        valid.append(ok)
    # Fit each physical row separately. Omit obscured outliers, reserve every fifth
    # non-anchor position for the independent-of-fit RGB consistency diagnostic.
    measured = np.asarray(centers)
    valid = np.asarray(valid)
    check = (idx % 5 == 2) & valid
    fit = ~check & valid
    for _ in range(3):
        if fit.sum() < n * .42:
            raise ValueError(f'{row}: insufficient RGB support')
        points = design @ np.linalg.lstsq(design[fit], measured[fit], rcond=None)[0]
        errors = np.linalg.norm(points - measured, axis=1) / pitch
        fit &= errors < .16
    if (check.sum() < 4 or np.median(errors[check]) > .14
            or np.linalg.norm(points - seeds, axis=1).max() > .42*pitch):
        raise ValueError(f'{row}: unreliable registration')
    diag = dict(row=row, pitch_px=round(pitch, 2), fit=int(fit.sum()), check=int(check.sum()),
                check_median_pitch=round(float(np.median(errors[check])), 4))
    return [{'hole_id':f'{row}{i}', 'xy':np.round(xy, 3).tolist()} for i, xy in zip(idx, points)], diag


def register(image, bands):
    gray = np.asarray(image.convert('L'))
    holes, audit = [], []
    for names, anchors in zip(BANDS, bands, strict=True):
        top, bottom = np.asarray(anchors, dtype=float).reshape(2, 3, 2)
        for row, bounds in zip(names, np.linspace(top, bottom, len(names)), strict=True):
            projected, diagnostics = _fit_row(gray, row, bounds)
            holes.extend(projected)
            audit.append(diagnostics)
    validate_grid(holes, *image.size)
    return holes, audit


def validate_grid(holes, width, height, window=None):
    xy = {h['hole_id']: h['xy'] for h in holes}
    if len(xy) != len(holes) or xy.keys() != grid_nodes(window).keys():
        raise ValueError('invalid photo hole inventory')
    last = None
    for band in BANDS:
        for row in band:
            idx = indices(row, window)
            n = len(idx)
            pts = np.array([xy[f'{row}{i}'] for i in idx], dtype=float)
            if (pts.shape != (n,2) or not np.isfinite(pts).all() or (pts < 0).any()
                    or (pts >= [width,height]).any()):
                raise ValueError('invalid image coordinates')
            dx = np.diff(pts[:,0])
            if len(row) != 1:
                dx[4::5] /= 2
            pitch = np.median(dx)
            if pitch <= 0 or np.max(abs(dx/pitch - 1)) > .28:
                raise ValueError('inconsistent pitch')
            y = np.interp(np.linspace(0,1,63), np.linspace(0,1,n), pts[:,1])
            if last is not None and np.min(y - last) < .5*pitch:
                raise ValueError('inconsistent row order')
            last = y


def prepare(source, spec, public):
    if sha256(source) != spec['sha256']:
        raise ValueError('source photo differs from anchor registration')
    with Image.open(source) as raw:
        if raw.getexif().get(274, 1) != 1:
            raise ValueError('anchors require upright native pixels')
        # Only copy RGB samples. No original filename, EXIF, XMP or JPEG metadata.
        image = Image.frombytes('RGB', raw.size, raw.convert('RGB').tobytes())
    holes, audit = register(image, spec['bands'])
    groups = defaultdict(list)
    for name, node in node_map().items():
        groups[node].append(name)
    public.mkdir()
    target = public / 'obs_01_raw.png'
    image.save(target, compress_level=2)
    save(public / 'geometry.json', {'holes': holes})
    save(public / 'postprocess_board.json', {'static_conductive_groups': groups})
    save(public / 'known_external.json', {'terminals': [], 'identified_objects': []})
    save(public / 'views.json', {'input_profile': PROFILE, 'views': [
        dict(view_id='v01', width=image.width, height=image.height, sha256=sha256(target))]})
    return audit
