"""Registered DIP8 placement and marked-end numbering."""
from copy import deepcopy
import math
from math import isfinite

from .electrical import LEGACY_DIP8
from .geometry import project, to_native
from .rulers import geometry_frame, require_content


PROFILE = {'version': 'legacy-rendered-dip8', 'length_extra': 1.5,
           'width': 2.45, 'height': .62, 'base_y': .32, 'draft_inset': .09,'row_spacing':2.0}


def templates(holes):
    rows = {}
    for h in holes:
        if h['hole_id'][0] in 'abcdefghij' and h['hole_id'][1:].isdigit():
            c = h['center']
            rows.setdefault(float(c['z']), {})[float(c['x'])] = h
    zs = sorted(rows)
    if len(zs) < 2:
        return []
    gaps = [(b-a, a, b) for a, b in zip(zs, zs[1:])]
    maximum = max(g[0] for g in gaps)
    gap = [g for g in gaps if math.isclose(g[0], maximum)]
    if len(gap) != 1:
        return []  # No uniquely registered central slot.
    _, lo, hi = gap[0]
    xs = sorted(set(rows[lo]) & set(rows[hi]))
    if len(xs) < 4:
        return []
    pitch = min(b-a for a, b in zip(xs, xs[1:]))
    result = []
    for start in range(len(xs)-3):
        columns = xs[start:start+4]
        if not all(math.isclose(b-a, pitch) for a, b in zip(columns, columns[1:])):
            continue
        # Top-view counterclockwise numbering gives two 180-degree orientations.
        for first, second, cols in [(hi, lo, columns), (lo, hi, columns[::-1])]:
            coords = [rows[first][x] for x in cols] + [rows[second][x] for x in cols[::-1]]
            result.append({str(i+1): h['hole_id'] for i, h in enumerate(coords)})
    return result


def package_projection(holes, centers, camera, *, lift=(0., 0., 0.)):
    xs = sorted({centers[h]['x'] for h in holes})
    zs = sorted({centers[h]['z'] for h in holes})
    cx, zc = (xs[0]+xs[-1])/2, sum(zs)/len(zs)
    half_length = (xs[-1]-xs[0]+PROFILE['length_extra'])/2
    levels = [(PROFILE['base_y'], PROFILE['width']/2-PROFILE['draft_inset']),
              (PROFILE['base_y']+PROFILE['height']/2, PROFILE['width']/2),
              (PROFILE['base_y']+PROFILE['height'], PROFILE['width']/2-PROFILE['draft_inset'])]
    height, end_tilt, side_tilt = lift
    corners = [project({'x':cx+sx*half_length,'y':y+height+sx*end_tilt+sz*side_tilt,
                        'z':zc+sz*half_width},camera)
               for sx in (-1,1) for y,half_width in levels for sz in (-1,1)]
    if any(p is None for p in corners): return None
    box = [min(p[0] for p in corners),min(p[1] for p in corners),
           max(p[0] for p in corners),max(p[1] for p in corners)]
    top = PROFILE['base_y']+PROFILE['height']
    ends = [project({'x':cx+sx*half_length,'y':top,'z':zc},camera) for sx in (-1,1)]
    half_width = PROFILE['width'] / 2 - PROFILE['draft_inset']
    top_face = [project({'x': cx + sx * half_length, 'y': top, 'z': zc + sz * half_width}, camera)
                for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    a,b = [project({'x':cx+dx,'y':top,'z':zc},camera) for dx in (0,1)]
    return {'bbox_native':box,'ends':ends,'pitch_px':max(math.dist(a,b),1),
            'columns':xs,'rows':zs,'center':[cx,zc],'top_face_native':top_face}


def footprint_choices(contacts, possible, centers):
    """Resolve unordered physical sites without trusting their role labels."""
    choices = [mapping for mapping in possible if set(mapping.values()) == set(contacts)]
    if len(choices) == 2:
        return contacts, choices, 'explicit_nominal_board_sites'
    actual = list(contacts.values())
    if len(actual) == 8 and all(isinstance(h, str) and h in centers for h in actual) and len(set(actual)) == 8:
        choices = [mapping for mapping in possible if set(mapping.values()) == set(actual)]
        if len(choices) == 2:
            return {h: h for h in actual}, choices, 'eight_observed_holes_regular_footprint'
    return contacts, [], None


def observed_end(native, projected):
    """Compare a real marked-end point in the common board orientation."""
    a, b = projected['ends']
    dx, dy = b[0] - a[0], b[1] - a[1]
    length2 = dx * dx + dy * dy
    if length2 < 1:
        raise ValueError('package long axis not observable')
    fraction = ((native[0] - a[0]) * dx + (native[1] - a[1]) * dy) / length2
    distance = abs((native[0] - a[0]) * dy - (native[1] - a[1]) * dx) / length2 ** .5
    if not (isfinite(fraction) and -.25 <= fraction <= 1.25) or .30 < fraction < .70 or distance > .75 * projected['pitch_px']:
        raise ValueError('marked-end point does not identify a package end')
    return fraction, 'board_left' if fraction <= .30 else 'board_right'


def fit_body_footprint(footprints, centers, views, boxes):
    """Fit the existing rendered package profile to observed body boxes only."""
    candidates = []
    for sites in footprints:
        residuals = []
        for view, box in boxes.items():
            projection = package_projection(sites, centers, views[view]['camera'])
            if projection is None:
                break
            distances = [(seen - expected) / projection['pitch_px']
                         for seen, expected in zip(box, projection['bbox_native'], strict=True)]
            residuals.append(math.sqrt(sum(value * value for value in distances) / 4))
        if len(residuals) == len(boxes):
            error = math.sqrt(sum(value * value for value in residuals) / len(residuals))
            candidates.append((error, sites, max(residuals)))
    candidates.sort()
    if not candidates:
        return None, 'body_projection_unavailable'
    error, sites, worst = candidates[0]
    if error > .40 or worst > .60:
        return None, 'inconsistent_body_projection'
    if len(candidates) > 1 and candidates[1][0] - error < .20:
        return None, 'ambiguous_body_projection'
    return sites, 'body_projection_supported'


def chip_review_hint(obj, holes, views, observations, sources=()):
    """Locate the DIP8 body and missing evidence without writing board contacts."""
    centers = {hole['hole_id']: hole['center'] for hole in holes}
    possible = templates(holes)
    footprints = sorted({tuple(sorted(mapping.values())) for mapping in possible})
    pose = obj.get('chip_pose')
    pose = pose if isinstance(pose, dict) else {}
    contacts = pose.get('contacts')
    contacts = contacts if isinstance(contacts, dict) else {}
    _, choices, nominal_basis = footprint_choices(contacts, possible, centers)
    recorded = tuple(sorted(choices[0].values())) if choices else None
    delivered = {frame['view_id'] for frame in observations.values()}
    boxes = {}
    for source in sources:
        view, box = source.get('view_id'), source.get('rect_native')
        if source.get('object') != obj['id'] or view not in views or view not in delivered:
            continue
        if (isinstance(box, (list, tuple)) and len(box) == 4
                and all(isinstance(value, (float, int)) and isfinite(value) for value in box)
                and 0 <= box[0] < box[2] <= views[view]['width'] and 0 <= box[1] < box[3] <= views[view]['height']):
            boxes[view] = box
    fitted, fit_status = fit_body_footprint(footprints, centers, views, boxes) if boxes else (None, 'no_body_measurement')
    conflicting = fitted is not None and recorded is not None and fitted != recorded
    sites = fitted or recorded
    verified_views = set(boxes)
    marks = pose.get('marks')
    mark_ends = set()
    mark_error = False
    for mark in marks if isinstance(marks, list) else ():
        try:
            frame = geometry_frame(observations[mark['observation']])
            native_display = mark['point_display']
            require_content(frame, native_display)
            projection = package_projection(sites, centers, views[frame['view_id']]['camera']) if sites else None
            if projection is None:
                raise ValueError('package projection not visible')
            _, end = observed_end(to_native(frame, native_display), projection)
            mark_ends.add(end)
            verified_views.add(frame['view_id'])
        except (KeyError, ValueError, TypeError, IndexError):
            mark_error = True
    orientation = next(iter(mark_ends)) if len(mark_ends) == 1 and not mark_error and not conflicting else None
    numbering = {}
    if sites and orientation:
        left = min(centers[h]['x'] for h in sites)
        numbering = next(mapping for mapping in possible if tuple(sorted(mapping.values())) == sites
                         and ((centers[mapping['1']]['x'] == left) == (orientation == 'board_left')))

    actual = {pin['label']: pin for pin in obj.get('pins', [])} if obj.get('numbering_derived') else {}
    unresolved = [str(i) for i in range(1, 9)
                  if actual.get(str(i), {}).get('connection_state') not in ('board_contact', 'open')]
    status = 'conflicting' if conflicting or len(mark_ends) > 1 else 'supported' if numbering else 'unresolved'
    purpose = 'package_footprint' if conflicting or sites is None else 'marked_end' if not numbering else 'contact_seating'
    reason = ('conflicting_footprint' if conflicting else 'conflicting_marked_ends' if len(mark_ends) > 1
              else 'invalid_marked_end' if mark_error else 'missing_marked_end' if sites and not numbering
              else 'numbered_footprint' if numbering else fit_status)
    by_view = {}
    for name, view in views.items():
        points = []
        marked_end_detail = 0.
        marked_end_frontality = 0.
        for footprint in {candidate for candidate in (sites, recorded) if candidate is not None}:
            projected = package_projection(footprint, centers, view['camera'])
            if projected is None:
                continue
            face = projected['top_face_native']
            if purpose == 'marked_end' and all(0 <= x < view['width'] and 0 <= y < view['height'] for x, y in face):
                points.extend(face)
                marked_end_detail = abs(sum(x * b - y * a for (x, y), (a, b)
                                            in zip(face, [*face[1:], face[0]]))) / 2
                cx, cz = projected['center']
                surface = [cx, PROFILE['base_y'] + PROFILE['height'], cz]
                eye = view['camera']['worldFromCamera'][12:15]
                distance = math.dist(eye, surface)
                marked_end_frontality = max(0., (eye[1] - surface[1]) / distance) if distance else 0.
            else:
                x1, y1, x2, y2 = projected['bbox_native']
                points.extend([[x1, y1], [x2, y2], *projected['ends']])
        if numbering:
            points.extend(project(centers[numbering[role]], view['camera']) for role in unresolved)
        if not points and name in boxes:
            points.extend([boxes[name][:2], boxes[name][2:]])
        points = sorted({tuple(round(v, 2) for v in xy) for xy in points if xy is not None})
        if points:
            by_view[name] = {'points': [list(xy) for xy in points], 'purpose': purpose}
            if marked_end_detail:
                by_view[name].update(marked_end_detail_pixels=round(marked_end_detail, 2),
                                     marked_end_frontality=round(marked_end_frontality, 4))
    return {'status': status, 'reason': reason, 'by_view': by_view, 'holes': numbering,
            'nominal_sites': list(sites or ()), 'observed_views': sorted(verified_views), 'unresolved_roles': unresolved,
            'footprint_basis': fit_status if fitted else nominal_basis, 'body_fit_status': fit_status,
            'actual_contacts_established': False}


def placement_evidence(obj, sites, pose, context, calculations, single_chip):
    """Report position support separately; no topology changes or visual certification."""
    marks={m.get('observation') for m in pose.get('marks',[]) if isinstance(m,dict)}
    status='model_hypothesis';history=[]
    for number,calc in enumerate(calculations,1):
        if calc.get('operation')!='dip8_projection':continue
        request=calc['request'];named=request.get('object')
        measurements=request.get('observations',[])
        if named is None:
            names={m.get('object') for m in measurements if m.get('object')}
            named=next(iter(names)) if len(names)==1 else None
        if named is not None and named!=obj['id']:continue
        if named is None and (not single_chip or not marks.intersection(m.get('observation') for m in measurements)):
            continue
        fit=calc.get('fit_status');nominal=calc.get('nominal_pin_holes')
        if fit=='resolved' and isinstance(nominal,dict):
            status='geometry_supported' if set(nominal.values())==set(sites) else 'conflicting_geometry'
        else:
            status='ambiguous_geometry'
        history.append({'calculation':number,'fit_status':fit,'placement_status':status})
    direct=pose.get('position_source');source=context.get('object_sources',{}).get(direct) if isinstance(direct,str) else None
    support={'status':status,'geometry_history':history,'visual_confirmation_by_program':False}
    if direct is not None:
        if source and source['object']==obj['id']:
            support['model_visual_source']=direct
            if not history:support['status']='model_visual_claim'
        else:support['source_error']='position_source must name an accepted region for this object'
    return support


def derive_chip_scene(scene, context, calculations=(), orientation_choices=()):
    value=deepcopy(scene);reports=[]
    centers={h['hole_id']:h['center'] for h in context['holes']}
    possible=templates(context['holes'])
    single_chip=sum(o['category']=='ic' or o['category'] in LEGACY_DIP8 for o in scene['instances'])==1
    for obj in value['instances']:
        kind=obj['category']
        if kind!='ic' and kind not in LEGACY_DIP8:
            continue
        pose=deepcopy(obj.get('chip_pose'));origin='model.chip_pose'
        if pose is None:
            # Historical adaptation: use only the unordered actual holes and an explicitly
            # selected, already measured marked end. Never infer an end from pin labels.
            choice=next((c for c in orientation_choices if c.get('object')==obj['id']),None)
            holes=[p.get('hole') for p in obj.get('pins',[])]
            if choice and len(holes)==8 and all(isinstance(h,str) for h in holes) and len(set(holes))==8:
                for calc in reversed(calculations):
                    if calc['operation']!='dip8_projection':continue
                    if calc['request'].get('object',obj['id'])!=obj['id']:continue
                    marked=next((m for m in calc['request']['observations']
                                 if m['observation']==choice.get('source_observation')),None)
                    if marked and marked.get('notch_point_display') is not None:
                        pose={'contacts':{h:h for h in holes},'marks':[{'observation':marked['observation'],
                              'point_display':marked['notch_point_display']}]}
                        origin='legacy_unordered_holes_and_explicit_measured_source'
                    break
        report={'object':obj['id'],'status':'unresolved','numbering_status':'unresolved',
                'placement_status':'unresolved','model_numbered_pins_used':False,
                'source_pose':pose,'pose_origin':origin, 'profile':PROFILE['version']}
        obj.update(category='ic',package='DIP8',pin_identity_verified=False)
        if kind in LEGACY_DIP8:obj.setdefault('model_id',kind)
        obj['pins']=[{'label':str(n),'hole':None,'connection_state':'unknown'} for n in range(1,9)]
        try:
            pose=report['source_pose']
            if not isinstance(pose,dict):raise ValueError('missing chip_pose; numbered pin claims are not pose evidence')
            contacts=pose.get('contacts')
            if not isinstance(contacts,dict):raise ValueError('contacts must map eight physical package sites to actual holes, null, or open')
            contacts, choices, site_source = footprint_choices(contacts, possible, centers)
            if len(choices)!=2:raise ValueError('physical sites do not specify one calibrated DIP8 footprint')
            report['site_source']=site_source
            if any(h is not None and h!='open' and (not isinstance(h,str) or h not in centers) for h in contacts.values()):
                raise ValueError('illegal actual contact; chip retained as unresolved')
            marks=pose.get('marks')
            if not isinstance(marks,list) or not marks:raise ValueError('marked-end observation is missing')
            mark_results=[]
            for mark in marks:
                if not isinstance(mark,dict):raise ValueError('invalid marked-end measurement')
                meta=context['observations'].get(mark.get('observation'))
                if meta is None:raise ValueError('marked end must reference an already delivered source observation')
                xy=mark.get('point_display')
                frame=geometry_frame(meta);require_content(frame,xy)
                native=to_native(frame,xy)
                projected=package_projection(list(contacts),centers,context['views'][meta['view_id']]['camera'])
                if not projected:raise ValueError('package projection not visible')
                fraction, end = observed_end(native, projected)
                mark_results.append({'observation':mark['observation'],'view':meta['view_id'],
                    'point_display':xy,'point_native':native,'axis_fraction':fraction,
                    'end':end})
            report['marks']=mark_results
            ends={m['end'] for m in mark_results}
            if len(ends)!=1:raise ValueError('conflicting marked ends; this chip alone remains unnumbered')
            left=next(iter(ends))=='board_left'
            low_x=min(centers[h]['x'] for h in contacts)
            mapping=next(m for m in choices if (centers[m['1']]['x']==low_x)==left)
            pins=[]
            for label,site in mapping.items():
                actual=contacts[site]
                pins.append({'label':label,'hole':None if actual in (None,'open') else actual,
                    'connection_state':'unknown' if actual is None else 'open' if actual=='open' else 'board_contact'})
            support=placement_evidence(obj,contacts,pose,context,calculations,single_chip)
            # Numbered slots are a derivation, not a certificate of physical placement.
            obj.pop('pin_identity_verified',None)
            obj.update(pins=pins,numbering_derived=True,placement_status=support['status'])
            report.update(status='numbered',numbering_status='derived',placement_status=support['status'],
                          placement_evidence=support,numbered_sites=mapping,actual_numbered_contacts=deepcopy(pins))
        except (ValueError,TypeError,KeyError,StopIteration,IndexError) as exc:
            report['reason']=str(exc)
        reports.append(report)
    return value,reports
