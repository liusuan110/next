from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from labguardian.cli import ROOT, public_input
from labguardian.component_review import ComponentSceneState
from labguardian.files import read_json
from labguardian.geometry import BoardImages, to_display
from labguardian.wire_pairing import (PAIR_ROUTE, WirePairingReview, _measured_precision_order,
                                      apply_opening_wire_pairing, pairing_basis)


class WirePairingTests(TestCase):
    def test_precision_refinement_preserves_other_nodes_and_verified_contacts(self):
        state = SimpleNamespace(images=SimpleNamespace(board={'a1': 'a', 'b1': 'a', 'a2': 'b', 'a3': 'c'}),
                                verified_contacts={})
        pins = [{'label': '1', 'hole': 'a1'}, {'label': '2', 'hole': 'a2'}]
        observations = [{'view_id': 'v04'}, {'view_id': 'v05'}]
        row = {'accepted_basis': 'continuous_between_both_observed_mouths_in_one_view'}

        def order(hole, views):
            ends = [{'hole': 'a2', 'observations': observations}, {'hole': hole, 'observations': views}]
            return _measured_precision_order(state, 'wire', pins, ends, row)

        self.assertEqual(order('b1', observations), ('b1', 'a2'))
        self.assertIsNone(order('a3', observations))
        self.assertIsNone(order('b1', observations[:1]))
        state.verified_contacts['wire'] = {'1': 'a1'}
        self.assertIsNone(order('b1', observations))

    def test_continuity_requires_both_mouths_or_cross_view_rival_exclusion(self):
        first = {'observations': [{'image_id': 'obs_01'}]}
        other_view = {'observations': [{'image_id': 'obs_02'}]}
        continuous = {'image_id': 'obs_01', 'view_id': 'v01', 'basis': 'continuous'}
        self.assertEqual(pairing_basis(first, first, [continuous]),
                         'continuous_between_both_observed_mouths_in_one_view')
        with self.assertRaises(ValueError):
            pairing_basis(first, other_view, [continuous])
        excludes_rival = {**continuous, 'basis': 'excludes_rival'}
        positions = {'image_id': 'obs_02', 'view_id': 'v05', 'basis': 'positions_only'}
        self.assertEqual(pairing_basis(first, other_view, [excludes_rival, positions]),
                         'cross_view_evidence_excludes_competing_wire')
        with self.assertRaises(ValueError):
            pairing_basis(first, other_view, [excludes_rival])

    def test_pairing_uses_matching_images_to_fill_but_cannot_replace_an_existing_hole(self):
        manifest = ROOT.parent / 'local_assets/agent_data/manifest.json'
        if not manifest.is_file():
            self.skipTest('requires separately shared lab image fixture')
        public = public_input(read_json(manifest), 's_f4b07c780bf842')
        with TemporaryDirectory() as directory:
            path = Path(directory)
            images = BoardImages(public, path / 'images')
            originals = images.originals()
            state = ComponentSceneState(images, path / 'states')
            state.delivered(originals)
            wire = {'id': 'W1', 'category': 'wire', 'pins': [
                {'label': '1', 'hole': 'a20', 'external': None, 'connection_state': 'board_contact'},
                {'label': '2', 'hole': None, 'external': None, 'connection_state': 'unknown'}]}
            state.open({'action': {'kind': 'finish'}, 'inventory_review': {}, 'scene': {'instances': [wire]}})
            frame = originals[0].frame
            obs = frame['observation']
            sites = {row['hole_id']: row['xy'] for row in images.projected[frame['view_id']]}

            def claim(hole):
                x, y = sites[hole]
                return {'image_id': obs, 'entry_px': to_display(frame, [x, y]),
                        'body_px': to_display(frame, [x, y - 8])}

            first, second = claim('a20'), claim('a21')
            x, y = sites['a20']
            xx, yy = sites['a21']
            state.note_sources([{'object_id': 'W1', 'image_id': obs,
                                 'rect_display': to_display(frame, [x - 4, y - 12])
                                 + to_display(frame, [xx + 4, yy + 4]),
                                 'body_points_display': [first['body_px'], second['body_px']]}], delivered_ids={obs})
            bundle = {'images': [im.record() for im in originals], 'ends': [first, second], 'pairs': [
                {'ends': ['E01', 'E02'], 'status': 'supported', 'witnesses': [{'image_id': obs, 'basis': 'continuous',
                 'points_px': [first['body_px'], second['body_px']]}]}]}
            mismatched = {**bundle, 'images': bundle['images'][:2]}
            self.assertEqual(apply_opening_wire_pairing(state, mismatched, originals)['status'], 'images_do_not_match')
            result = apply_opening_wire_pairing(state, bundle, originals)['pairing'][0]
            self.assertEqual(result['binding'], 'filled_missing_contacts')
            self.assertEqual(state.verified_contacts['W1'], {'1': 'a20', '2': 'a21'})

            # The live loop carries end IDs forward, accepts pairing only in its own review,
            # and excludes the confirmed pair from the next observation.
            class Planner:
                top = 'v01'

            live = WirePairingReview(state, Planner())
            retained = live.remember({'wire_ends': [first, second]}, originals, None)
            self.assertEqual([end['id'] for end in retained['ends']], ['E01', 'E02'])
            route = live.plan([], lambda _view, _points: [0, 0, 100, 100])
            self.assertEqual(route['route'], PAIR_ROUTE)
            self.assertEqual([end['id'] for end in live.context(route)], ['E01', 'E02'])
            self.assertEqual(live.remember({'wire_pairs': bundle['pairs']}, originals, None)['pairing'], [])
            replay = live.remember({'wire_pairs': bundle['pairs']}, originals, route)
            self.assertEqual(replay['pairing'][0]['binding'], 'reconfirmed')
            self.assertIsNone(live.plan([], lambda _view, _points: [0, 0, 100, 100]))

            conflicting = deepcopy(bundle)
            conflicting['ends'][1] = claim('a22')
            result = apply_opening_wire_pairing(state, conflicting, originals)['pairing'][0]
            self.assertEqual(result['binding'], 'conflict_with_recorded_hole')
            self.assertEqual(state.verified_contacts['W1'], {'1': 'a20', '2': 'a21'})
