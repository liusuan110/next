"""Offline checks for the shared contact proposal and write boundary."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from labguardian.electrical import CATALOG
from labguardian.geometry import BoardImages, to_display
from labguardian.tool_loop_state import ToolLoopState


def _object(ident, category, **metadata):
    return {'id': ident, 'category': category, **metadata,
            'pins': [{'label': pin, 'hole': None, 'connection_state': 'unknown'}
                     for pin in CATALOG[category]]}


def _frame(ident, view, rect):
    x0, y0, x1, y1 = rect
    return {'observation': ident, 'view_id': view, 'rect_native': rect,
            'display_size': [x1 - x0 + 10, y1 - y0 + 10],
            'content_rect_display': [5, 5, x1 - x0 + 5, y1 - y0 + 5]}


class ToolLoopStateTests(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        images = BoardImages.__new__(BoardImages)
        images.board = {name: name for name in ('a1', 'a2', 'a3')}
        images.known = {'terminals': [], 'identified_objects': []}
        projected = [{'hole_id': hole, 'xy': [x, 10]}
                     for hole, x in [('a1', 10), ('a2', 20), ('a3', 30)]]
        images.projected = {'v04': projected, 'v05': projected}
        self.state = ToolLoopState(images, Path(work.name) / 'states')
        self.state.frames = {key: _frame(key, view, rect) for key, view, rect in (
            ('obs_02', 'v04', [0, 0, 40, 20]), ('obs_03', 'v05', [0, 0, 40, 20]),
            ('crop_01', 'v05', [5, 5, 25, 16]), ('crop_02', 'v05', [15, 5, 35, 16]),
        )}
        self.state.apply_action('opening', {'scene': {'instances': [
            _object('Q1', 'npn'), _object('R1', 'resistor'), _object('U1', 'ic', package='DIP8'),
        ]}, 'body_sources': []})

    def _pin(self, ident, label):
        obj = next(obj for obj in self.state.current['instances'] if obj['id'] == ident)
        return next(pin for pin in obj['pins'] if pin['label'] == label)

    def _commit(self, edits, observations=(), **kwargs):
        return self.state.apply_action('commit_contacts', {'edits': edits, 'observations': list(observations)}, **kwargs)

    def test_to92_candidate_confirms_without_legacy_proximal_lead(self):
        edit = {'object_id': 'Q1', 'pin': 'emitter', 'choice_id': 'A'}
        obs = dict(edit, image_id='crop_01', status='supported')
        choices = [{'choice_id': 'A', 'object_id': 'Q1', 'role': 'emitter',
                    'hole_id': 'a1', 'image_id': 'crop_01', 'point_display': [10, 10]}]
        with self.assertRaisesRegex(ValueError, 'requires lead_px'):
            self._commit([edit], [obs], choices=choices, require_choice_lead=True)
        self.assertEqual(self.state.version, 0)

        result = self._commit([edit], [obs], choices=choices, require_choice_lead=False,
                              allow_hole_projection=False)
        self.assertEqual((result['status'], self.state.version), ('applied', 1))
        self.assertEqual(result['confirmed'][0]['choice_id'], 'A')
        self.assertEqual(self._pin('Q1', 'emitter')['hole'], 'a1')
        self.assertIsNone(self._pin('Q1', 'base')['hole'])

    def test_choice_letters_are_scoped_by_image_object_and_role(self):
        edit = {'object_id': 'Q1', 'pin': 'collector', 'choice_id': 'A'}
        choices = [dict(edit, role='collector', image_id='crop_01', hole_id='a2'),
                   dict(edit, role='collector', image_id='crop_02', hole_id='a3')]
        with self.assertRaisesRegex(ValueError, 'must uniquely match'):
            self._commit([edit], choices=choices)
        with self.assertRaisesRegex(ValueError, 'must uniquely match'):
            self._commit([dict(edit, pin='base', image_id='crop_01')], choices=choices)
        with self.assertRaisesRegex(ValueError, 'must uniquely match'):
            self._commit([dict(edit, object_id='R1', pin='p1', image_id='crop_01')], choices=choices)
        with self.assertRaisesRegex(ValueError, 'conflicting image_id'):
            self._commit([dict(edit, image_id='crop_01')], [dict(edit, image_id='crop_02')], choices=choices)
        for status in ('uncertain', 'seated'):
            with self.subTest(status=status), self.assertRaisesRegex(
                    ValueError, rf'observation\.status must be "supported", got "{status}"'):
                self._commit([dict(edit, image_id='crop_01')], [dict(edit, status=status)], choices=choices)
        self.assertEqual(self.state.version, 0)
        self._commit([dict(edit, image_id='crop_02')], choices=choices)
        self.assertEqual(self._pin('Q1', 'collector')['hole'], 'a3')

    def test_named_hole_confirmation_and_retraction_use_same_gate_for_ic_and_to92(self):
        edits = [{'object_id': 'U1', 'pin': '1', 'hole_id': 'a1', 'image_id': 'crop_01'},
                 {'object_id': 'Q1', 'pin': 'base', 'hole_id': 'a2', 'image_id': 'crop_01'}]
        with self.assertRaisesRegex(ValueError, 'requires a matching entry_px'):
            self._commit(edits, allow_hole_projection=False)
        self.assertEqual(self.state.version, 0)

        self.assertEqual(self._commit(edits, allow_hole_projection=True)['status'], 'applied')
        self.assertEqual((self._pin('U1', '1')['hole'], self._pin('Q1', 'base')['hole']), ('a1', 'a2'))
        self.assertIsNone(self._pin('U1', '2')['hole'])
        self._commit([{'object_id': 'U1', 'pin': '1', 'state': 'unknown'},
                      {'object_id': 'Q1', 'pin': 'base', 'state': 'open'}])
        self.assertEqual((self._pin('U1', '1')['connection_state'], self._pin('Q1', 'base')['connection_state']),
                         ('unknown', 'open'))
        self.assertIsNone(self._pin('U1', '1')['hole'])
        self.assertIsNone(self._pin('Q1', 'base')['hole'])

    def test_pixel_and_named_claims_cannot_disagree_or_cite_disallowed_frames(self):
        edit = {'object_id': 'Q1', 'pin': 'emitter', 'hole_id': 'a1', 'image_id': 'obs_02'}
        with self.assertRaisesRegex(ValueError, 'not available'):
            self._commit([edit], allowed_frames={'obs_03', 'crop_01'})
        edit['image_id'] = 'crop_01'
        frame = self.state.frames['crop_01']
        obs = {'object_id': 'Q1', 'pin': 'emitter', 'entry_px': to_display(frame, [20, 10])}
        with self.assertRaisesRegex(ValueError, 'conflicting hole and measured entry'):
            self._commit([edit], [obs])
        with self.assertRaisesRegex(ValueError, 'outside the cited image'):
            self._commit([dict(edit, hole_id='a3')])
        with self.assertRaisesRegex(ValueError, 'annotation margin'):
            self._commit([{'object_id': 'Q1', 'pin': 'emitter', 'image_id': 'crop_01', 'entry_px': [0, 0]}])
        self.assertEqual(self.state.version, 0)
        result = self._commit([{'object_id': 'Q1', 'pin': 'emitter',
                               'image_id': 'crop_01', 'entry_px': to_display(frame, [20, 10])}])
        self.assertEqual(result['confirmed'][0]['measurement']['hole'], 'a2')
        self.assertEqual(self._pin('Q1', 'emitter')['hole'], 'a2')

    def test_contact_action_is_atomic_across_validation_failures_and_hole_swaps(self):
        edit = {'object_id': 'R1', 'pin': 'p1', 'hole_id': 'a1', 'image_id': 'crop_01'}
        second = {'object_id': 'Q1', 'pin': 'emitter', 'hole_id': 'a1', 'image_id': 'crop_01'}
        original = deepcopy(self.state.current)
        receipt = self._commit([edit, second])
        self.assertEqual(receipt['status'], 'rejected')
        self.assertEqual(self.state.current, original)
        self.assertEqual(self.state.version, 0)
        self._commit([edit, dict(second, hole_id='a2')])
        swap = self._commit([dict(edit, hole_id='a2'), second])
        self.assertEqual(swap['status'], 'applied')
        self.assertEqual(self.state.version, 2)
        self.assertEqual((self._pin('R1', 'p1')['hole'], self._pin('Q1', 'emitter')['hole']), ('a2', 'a1'))

    def test_legacy_pose_and_group_hypotheses_cannot_create_opening_contacts(self):
        opening = deepcopy(self.state.recorded)
        opening['instances'][2]['chip_pose'] = {'contacts': {'1': 'a1'}}
        with self.assertRaisesRegex(ValueError, 'requires explicit pins'):
            self.state.derive(opening)
        del opening['instances'][2]['chip_pose']
        opening['instances'][0]['pins'][0]['hole_candidates'] = ['a1']
        with self.assertRaisesRegex(ValueError, 'must name one hole or remain unknown'):
            self.state.derive(opening)
        self.assertEqual(self.state.version, 0)
        self.assertIsNone(self._pin('Q1', 'emitter')['hole'])

    def test_conflicting_payload_cannot_disguise_a_contact_as_a_retraction(self):
        target = {'object_id': 'Q1', 'pin': 'emitter'}
        with self.assertRaisesRegex(ValueError, 'position fields conflict'):
            self._commit([dict(target, position={'type': 'unknown', 'hole_id': 'a1'})])
        with self.assertRaisesRegex(ValueError, 'terminal requires state external'):
            self._commit([dict(target, hole_id='a1', image_id='crop_01', terminal='FG1.out')])
        with self.assertRaisesRegex(ValueError, 'at most one supporting observation'):
            self._commit([dict(target, hole_id='a1')], [dict(target, image_id='crop_01'),
                                                       dict(target, image_id='crop_02')])
        self.assertEqual(self.state.version, 0)
