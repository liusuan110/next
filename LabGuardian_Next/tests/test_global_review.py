"""Regression checks for whole-board visual review and conservative compilation."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from labguardian.contact_review import ContactReview
from labguardian.global_review import BoardReview, repair_image_references
from labguardian.state import compilable_copy, compile_report
from labguardian.tool_loop_state import ToolLoopState
from test_tool_loop_state import _frame, _object


class GlobalReviewTests(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        holes = {'a1': 'x', 'b1': 'x', 'a2': 'y', 'a3': 'z', 'a4': 'w'}
        projections = [{'hole_id': hole, 'xy': [10 + i * 10, 10]} for i, hole in enumerate(holes)]
        self.images = SimpleNamespace(board=holes, known={'terminals': [], 'identified_objects': []},
                                      projected={view: projections for view in ('top', 'side')})
        self.state = ToolLoopState(self.images, Path(work.name) / 'states')
        self.state.frames = {ident: _frame(ident, view, rect) for ident, view, rect in (
            ('top_crop', 'top', [5, 5, 26, 18]), ('top', 'top', [0, 0, 60, 20]),
            ('side_crop', 'side', [19, 5, 36, 18]), ('side', 'side', [0, 0, 60, 20]),
        )}

    def board(self, *instances, alerts=()):
        self.state.apply_action('opening', {'scene': {'instances': list(instances)}, 'body_sources': []})
        def apply(_, action, arguments):
            return self.state.apply_action(action, arguments)
        self.run = SimpleNamespace(state=self.state, images=self.images, config={}, review_base_view='top',
                                   policy=SimpleNamespace(global_review=True), apply_tool=apply,
                                   observation_tools=SimpleNamespace(allowed_views={'top', 'side'}),
                                   original_ids={'top', 'side'}, identity_alerts=list(alerts),
                                   rejected_hole_conflicts={})
        self.evidence = ContactReview(self.run)
        return BoardReview(SimpleNamespace(run=self.run, contact_review=self.evidence,
                           categories={obj['id']: obj['category'] for obj in instances},
                           initial_passive_holes={obj['id']: {} for obj in instances if obj['category'] == 'resistor'},
                           passive_sessions={}, package_guides={}, passive_relocations=set()))

    def claim(self, key, hole, image='top'):
        answer = {'hole': hole, 'image_id': image, 'visual': 'endpoint_visible', 'passed_hole': None}
        self.evidence.record(key, answer)
        return answer

    @staticmethod
    def at(ident, category, *holes):
        result = _object(ident, category)
        for pin, hole in zip(result['pins'], holes):
            if hole:
                pin.update(hole=hole, connection_state='board_contact')
        return result

    def test_partial_scene_clears_only_contested_physical_ownership(self):
        review = self.board(self.at('A', 'resistor', 'a1', 'a2'), self.at('B', 'resistor', 'a1', 'a3'))
        copy = compilable_copy(self.state.current, self.images.board)
        self.assertEqual(compile_report(copy, self.images)['status'], 'compilable')
        self.assertEqual(compile_report(self.state.current, self.images)['status'], 'conflict')
        receipt = review.finalize(2)
        self.assertEqual(set(receipt['withdrawn']), {('A', 'p1'), ('B', 'p1')})
        self.assertEqual(self.evidence.occupied(), {('A', 'p2'): 'a2', ('B', 'p2'): 'a3'})
        self.assertEqual(review.report()['conflict_history'][0]['hole'], 'a1')

    def test_joint_participant_without_own_observation_and_withdrawal_stay_pending(self):
        review = self.board(self.at('A', 'resistor', 'a1'), self.at('B', 'resistor'))
        lead, rival = ('A', 'p1'), ('B', 'p1')
        body = self.claim(lead, 'a1')
        review.record_independent({lead: body})
        other = self.claim(rival, 'a2', 'side_crop')
        self.evidence.write(1, {lead: body, rival: other})
        self.assertEqual(review.ledger()[lead]['status'], 'trusted')
        self.assertIn('p1', review.pending()['B'])
        review.defer({'current_target': {'object_id': 'B', 'pins': ['p1']}}, 'rejected')
        self.assertEqual(review.ledger()[rival]['status'], 'deferred')
        self.evidence.write(2, {lead: {'hole': None, 'image_id': None}})
        self.assertIn('p1', review.pending()['A'])

    def test_collision_priority_and_exploration_without_hole_candidates(self):
        review = self.board(self.at('Early', 'resistor'), self.at('One', 'resistor', 'a1', 'a2'),
                            self.at('Two', 'resistor', 'a1', 'a3'), self.at('Anchor', 'resistor', 'b1'))
        first = review.select()
        self.assertIn(first.object_id, ('One', 'Two'))
        self.assertIn('hole_competition', first.reasons)
        review.charge({'images': [{'frame': self.state.frames['top_crop']}],
                       'current_target': {'object_id': first.object_id, 'pins': first.pins}})
        options = review._task_options()
        self.assertNotEqual(options[0].object_id, first.object_id)
        self.assertTrue(any(task.object_id == 'Early' and 'needs_exploration' in task.reasons for task in options))
        self.assertTrue(any(task.affected_links for task in options))

    def test_historical_overlap_survives_relocation_and_requires_corroboration_for_hold(self):
        review = self.board(self.at('A', 'resistor', 'a1'), self.at('B', 'resistor', 'a2'),
                            alerts=[{'objects': ['A', 'B'], 'views': ['side'], 'corroborated': False}])
        self.assertEqual(review.identity_holds(), {})
        self.claim(('A', 'p1'), 'a1')
        self.claim(('B', 'p1'), 'a1', 'side')
        self.assertIn(('A', 'B'), review.identity_holds())
        self.assertEqual(review.ledger()[('A', 'p1')]['status'], 'contested')
        self.assertEqual(len(self.evidence.history[('A', 'p1')]), 1)

    def test_missing_references_use_only_unambiguous_coverage(self):
        review = self.board(self.at('A', 'resistor'))
        value = {'action': 'commit_contacts', 'arguments': {'edits': [{'pin': 'p1', 'hole_id': 'a3'}]}}
        request = {'images': [{'frame': self.state.frames[ident]} for ident in ('top_crop', 'top')],
                   'current_target': {'object_id': 'A', 'default_image_id': 'top_crop'}}
        self.assertEqual(repair_image_references(value, request, self.state)[0]['image_id'], 'top')
        explicit = {'contacts': [{'pin': 'p1', 'hole': 'a3', 'image_id': 'top_crop'}]}
        self.assertFalse(repair_image_references(explicit, request, self.state))
        request['images'].append({'frame': self.state.frames['side']})
        ambiguous = {'contacts': [{'pin': 'p1', 'hole': 'a3'}]}
        self.assertFalse(repair_image_references(ambiguous, request, self.state))
        lead = ('A', 'p1')
        review.record_independent({lead: {'hole': 'a3', 'image_id': 'top', 'visual': 'coverage_only'}})
        self.assertNotIn(lead, review.independent)

    def test_rgb_candidates_cannot_join_ends_from_different_paths(self):
        self.board(self.at('J', 'wire'))
        self.evidence.record_wire('J', ('1', '2'), {'pairs': [
            {'holes': ['a1', 'a2'], 'view': 'top'}, {'holes': ['a3', 'a4'], 'view': 'side'},
        ]}, ['top', 'side'])
        a, b = ('J', '1'), ('J', '2')
        evidence = {'evidence_origin': 'rgb_geometry'}
        candidates = {a: {'a1': (5, evidence)}, b: {'a4': (5, evidence)}}
        chosen = {a: 'a1', b: 'a4'}
        self.assertEqual(self.evidence.enforce_wire_paths(chosen, candidates), {a, b})
        self.assertEqual(chosen, {a: None, b: None})
