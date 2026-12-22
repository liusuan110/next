from unittest import TestCase

from labguardian.contact_hypotheses import LayoutHypothesis, choose_layouts, confidence
import test_global_review


def layout(owner, weight, contacts, basis='registered_body'):
    return LayoutHypothesis(owner, {pin: {'hole': hole} for pin, hole in contacts.items()}, weight, basis)


class ContactHypothesesTests(TestCase):
    def test_complete_jumper_moves_with_its_competing_endpoint(self):
        original = layout('J', 2, {'1': 'a1', '2': 'a2'}, 'previous_wire_hypothesis')
        observed = layout('J', 10, {'1': 'a2', '2': 'a3'}, 'wire_trajectory')
        incumbent = layout('Lead', 1, {'end': 'a3'})
        alternate = layout('Lead', 1, {'end': 'a4'})
        selected, ties = choose_layouts([original, observed, incumbent, alternate], ())
        self.assertEqual(selected, [observed, alternate])
        self.assertEqual(ties, [])

    def test_evidence_strength_selects_at_most_one_physical_identity(self):
        first = layout('A', 8, {'1': 'a1', '2': 'a2'})
        second = layout('B', 8, {'1': 'a1', '2': 'a3'})
        selected, ties = choose_layouts([first, second], [('A', 'B')])
        self.assertEqual(selected, [])
        self.assertEqual({ties[0][0].object_id, ties[0][1][0].object_id}, {'A', 'B'})
        second.weight += 1
        selected, _ = choose_layouts([first, second], [('A', 'B')])
        self.assertEqual(selected, [second])

    def test_ambiguous_passive_end_keeps_other_end_but_complete_wire_stays_atomic(self):
        one = layout('A', 8, {'1': 'a1', '2': 'a2'})
        two = layout('A', 8, {'1': 'a1', '2': 'a3'})
        selected, _ = choose_layouts([one, two], ())
        self.assertEqual(selected[0].pins, {'1': {'hole': 'a1'}})
        one.basis = two.basis = 'complete_wire_observation'
        self.assertEqual(choose_layouts([one, two], ())[0], [])

    def test_one_view_confers_a_provisional_location(self):
        fixture = test_global_review.GlobalReviewTests()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        fixture.board(fixture.at('A', 'resistor', 'a1'))
        key = 'A', 'p1'
        first = fixture.claim(key, 'a1')
        fixture.claim(key, 'a1')
        self.assertEqual(confidence(fixture.evidence, key, 'a1', first), 'provisional')
        fixture.claim(key, 'a1', 'side')
        self.assertEqual(confidence(fixture.evidence, key, 'a1', first), 'confirmed')
        self.assertEqual(confidence(fixture.evidence, key, None, first), 'unknown')
