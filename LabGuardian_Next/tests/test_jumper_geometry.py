"""Regression tests for calibrated jumper paths and atomic layout selection."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from labguardian.cli import ROOT
from labguardian.contact_hypotheses import _check_jumper_collision, component_hypotheses
from labguardian.geometry import BoardImages
from labguardian.jumper_geometry import JumperGeometry, _chains, _profile
from scipy.spatial import cKDTree
from labguardian.tool_loop_observations import ToolObservations
from labguardian.visual_evidence import EvidenceBook
import test_global_review


def segment(start, stop, y=0):
    return np.column_stack((np.linspace(start, stop, 10), np.full(10, y)))


class PathTests(TestCase):
    def test_two_gaps_and_reversed_center(self):
        parts = [segment(36, 24), segment(0, 16), segment(44, 60)]
        for order in (parts, parts[::-1]):
            (path, gaps), = _chains(order, 20)
            self.assertEqual(len(gaps), 2)
            self.assertEqual(set(path[[0, -1], 0]), {0, 60})
            delta = np.diff(path[:, 0])
            self.assertTrue(np.all(delta > 0) or np.all(delta < 0))

    def test_fork_or_crossing_is_not_a_join(self):
        fork = [segment(0, 20), segment(26, 46, 2), segment(26, 46, -2)]
        self.assertTrue(all(not gaps for _, gaps in _chains(fork, 20)))
        crossing = [segment(0, 20), segment(0, 20)[:, ::-1] + [25, 0]]
        self.assertEqual(len(list(_chains(crossing, 20))), 2)

    def test_distant_collinear_sections_are_not_joined(self):
        self.assertEqual(len(list(_chains([segment(0, 20), segment(90, 110)], 20))), 2)

    def test_profile_does_not_switch_to_high_isolated_color_hit(self):
        heights = np.arange(0, 4, .25)
        cost = np.ones((15, len(heights)))
        cost[:, 4] = 0
        cost[7] = 1
        cost[7, -1] = 0
        fit = heights[_profile(cost, heights)]
        self.assertTrue(np.allclose(fit, 1))


    def test_external_requires_same_track_and_no_other_marked_view(self):
        x, y = np.meshgrid(np.arange(121), np.arange(7))
        track = SimpleNamespace(tree=cKDTree(np.c_[x.ravel(), y.ravel()]))
        geometry = JumperGeometry.__new__(JumperGeometry)
        geometry.planner = SimpleNamespace(hsv={'top': True, 'side': True}, pitches={'top': 20},
                                           tracks=lambda *_: [track])
        source = {'view_id': 'top', 'body_points_native': [[64, 2], [72, 2]]}
        entry = {'view_id': 'top', 'recorded_insulation_color': 'black',
                 'object_id': 'meter', 'anchor_native': [8, 3]}
        self.assertEqual(geometry.external_overlap('black', [source], [entry])['external_object'], 'meter')
        self.assertIsNone(geometry.external_overlap('black', [source, dict(source, view_id='side')], [entry]))
        self.assertIsNone(geometry.external_overlap('black', [source], [dict(entry, anchor_native=[8, 40])]))

    def test_color_only_needs_isolated_unbroken_jacket(self):
        geometry = JumperGeometry.__new__(JumperGeometry)
        counts = {'top': 1, 'side': 1}
        geometry.planner = SimpleNamespace(hsv=counts, pitches={'top': 20, 'side': 20}, top='top',
                                           poses={'top': np.ones((4, 4))}, tracks=lambda v, c: range(counts[v]))
        audit = {'color': 'green', 'bridged_gaps': 0, 'end_offsets_pitches': [.15, .1],
                 'side_coverage': {'side': .99}, 'landing_support': {'side': [1, 1]}}
        geometry.cache = {('green', ('side', 'top')): [(audit, {v: segment(20, 40) for v in counts})]}
        marks = [{'view_id': v, 'body_points_native': [[200, 10], [210, 10]]} for v in counts]
        self.assertFalse(geometry.match('green', marks))
        proposal, = geometry.match('green', marks, unique_color=True)
        self.assertEqual(proposal['identity_views'], [])
        self.assertEqual(proposal['identity_basis'], 'isolated_color_only')
        self.assertFalse(geometry.match('green', marks[:1], unique_color=True))
        counts['side'] = 2
        self.assertFalse(geometry.match('green', marks, unique_color=True))


class DeliveredGeometryTests(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        public = ROOT.parent / 'local_assets/agent_data/replay/s_38d61b0cbff989'
        if not (public / 'obs_01_raw.png').is_file():
            self.skipTest('requires separately shared replay images')
        images = BoardImages(public, Path(work.name) / 'images')
        originals = images.originals()
        obj = {'id': 'test', 'category': 'wire', 'description': 'red jumper',
               'pins': [{'label': '1'}, {'label': '2'}]}
        marks = {'v01': [[490, 508], [490, 499]], 'v05': [[470, 509], [469, 515]],
                 'v04': [[1114, 470], [1119, 474]]}
        frames = {d.frame['observation']: d.frame for d in originals}
        sources = [{'view_id': f['view_id'], 'rect_native': f['rect_native'], 'observation': image,
                    'object': 'test', 'body_points_native': marks[f['view_id']]} for image, f in frames.items()]
        self.state = SimpleNamespace(images=images, sources=sources, frames=frames, current={'instances': [obj]})
        self.tools = ToolObservations(self.state, originals, public, global_review=True,
                                      assume_board_inserted=True, spatial_jumper_review=True)

    def test_real_path_survives_missing_top_marks_and_cache_rechecks_identity(self):
        self.state.sources[0]['body_points_native'] = []
        pair, = self.tools.wire_evidence('test')['spatial_pairs']
        self.assertEqual(set(pair['holes']), {'b21', 'f21'})
        self.assertEqual(pair['identity_views'], ['v04', 'v05'])
        self.assertEqual(set(pair['side_coverage']), {'v04', 'v05'})
        self.assertEqual(len(pair['height_pitches']), len(pair['path_native']))
        for source in self.state.sources:
            source['body_points_native'] = [[50, 20], [50, 30]]
        self.assertEqual(self.tools.wire_evidence('test')['spatial_pairs'], [])

    def test_repeated_marks_do_not_replace_cameras_or_override_a_rival(self):
        row = self.state.sources[0]
        self.state.sources[:] = [row, row]
        pair, = self.tools.wire_evidence('test')['spatial_pairs']
        self.assertEqual(pair['identity_views'], ['v01'])
        self.state.current['instances'].append({'category': 'wire', 'id': 'other', 'description': 'red wire'})
        self.state.sources.append({**row, 'object': 'other'})
        self.assertEqual(self.tools.wire_evidence('test')['spatial_pairs'], [])

    def test_one_frame_does_not_read_side_pixels(self):
        self.state.frames = {'obs_01': self.state.frames['obs_01']}
        self.assertNotIn('spatial_pairs', self.tools.wire_evidence('test'))
        self.assertEqual(set(self.tools._track_planner().hsv), {'v01'})

    def test_open_leads_or_unknown_seating_keep_legacy_policy(self):
        self.tools.assume_board_inserted = False
        self.assertNotIn('spatial_pairs', self.tools.wire_evidence('test'))
        self.tools.assume_board_inserted = True
        self.state.current['instances'][0]['pins'][1]['connection_state'] = 'open'
        self.assertNotIn('spatial_pairs', self.tools.wire_evidence('test'))

    def test_ambiguous_housing_does_not_suppress_pins(self):
        self.state.current['instances'].append({'id': 'P', 'category': 'potentiometer'})
        with patch('labguardian.trimmer.estimate', return_value={'status': 'ambiguous_housing_views'}) as fit:
            self.assertIsNone(self.tools.jumper_housing_conflict('P'))
            self.assertIsNone(self.tools.jumper_housing_conflict('P'))
            fit.assert_called_once()
            self.assertTrue(fit.call_args.kwargs['check_seating'])


class AssignmentTests(TestCase):
    def setUp(self):
        f = self.f = test_global_review.GlobalReviewTests()
        f.setUp()
        self.addCleanup(f.doCleanups)
        self.board = f.board(f.at('J', 'wire', 'a2', 'a3'))
        f.evidence.book = EvidenceBook()
        self.pair = {'view': 'top', 'holes': ['a1', 'a2'], 'identity_views': ['top', 'side'],
                     'side_coverage': {'side': 1.}}
        f.evidence.wires['J'] = {'roles': ['1', '2'], 'spatial_pairs': [self.pair]}

    def test_atomic_role_order_no_votes_for_duplicates(self):
        self.f.evidence.wires['J']['spatial_pairs'].append(self.pair)
        rows = [r for r in component_hypotheses(self.board, ()) if r.basis == 'spatial_jumper']
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].weight, 8)
        self.assertEqual([rows[0].pins[k]['hole'] for k in ('1', '2')], ['a2', 'a1'])
        self.assertEqual(self.f.evidence.candidates(('J', '2')), {})

    def test_no_assignment_when_original_frame_is_absent(self):
        del self.f.state.frames['top']
        self.assertFalse(any(r.basis == 'spatial_jumper' for r in component_hypotheses(self.board, ())))

    def test_conflicting_box_does_not_assign_new_housing_identity(self):
        holes = dict(ccw='b1', cw='a3', wiper='a4')
        observation = {'fit': {'holes': holes, 'body_views': ['top', 'side']}, 'regions': [('wrong', False)]}
        self.f.run.observation_tools.jumper_housing_conflict = lambda _: observation
        prior = [({'ccw': {'hole': 'a1'}}, 1, 'registered_body')]
        self.assertFalse(_check_jumper_collision(self.board, 'P', holes, prior))
        observation['regions'].append(('body', True))
        accepted = _check_jumper_collision(self.board, 'P', holes, prior)
        self.assertEqual(set(accepted[-1][0]), set(holes))
        self.assertEqual(accepted[-1][2], 'whole_package_pose')

    def test_external_overlap_removes_only_unverified_initial_pair(self):
        self.f.evidence.wires['J'] = {'roles': ['1', '2'], 'external_overlap': {'external_object': 'meter'}}
        self.assertEqual(component_hypotheses(self.board, ()), [])
        self.f.claim(('J', '1'), 'a2')
        candidate, = component_hypotheses(self.board, ())
        self.assertEqual(candidate.pins['1']['hole'], 'a2')
        self.assertNotIn('2', candidate.pins)
