"""Keep the legacy plans alongside the component-aware observation mode."""


def observation_key(action):
    return action.get('object_id'), action['view'], tuple(action['rect'])


def fixed_view_action(action, view, planner):
    """Retarget the same crop about its calibrated board-plane center."""
    if action['view'] == view:
        return action
    x0, y0, x1, y1 = action['rect']
    width, height = x1 - x0, y1 - y0
    camera = planner.cameras[view]
    center = [(x0 + x1) / 2, (y0 + y1) / 2]
    (projection,) = planner.bands(action['view'], view, [center], height_steps=[0])
    if not len(projection):
        raise ValueError('crop center does not project into the fixed camera')
    if width > camera['width'] or height > camera['height']:
        raise ValueError('matched crop does not fit the fixed camera')
    x, y = projection[0]
    left = min(max(0, round(x - width / 2)), camera['width'] - width)
    top = min(max(0, round(y - height / 2)), camera['height'] - height)
    return {**action, 'view': view, 'rect': [left, top, left + width, top + height]}


class Strategy:
    def __init__(self, mode, plan):
        if mode not in {'direct', 'fixed', 'adaptive', 'component_aware'} or not isinstance(plan, list):
            raise ValueError('unsupported mode or observation plan')
        if mode in {'fixed', 'adaptive'} and not plan:
            raise ValueError('review modes require a shared first observation')
        self.mode = mode
        self.plan = plan

    def next(self, delivered, proposal=None):
        if self.mode == 'direct':
            return None
        if delivered and self.mode == 'adaptive':
            return proposal
        return self.plan[delivered] if delivered < len(self.plan) else None
