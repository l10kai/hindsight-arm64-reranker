import unittest

from runtime.demo import EXPECTED, validate


class DemoEvidence(unittest.TestCase):
    def setUp(self):
        self.originals = {'a': EXPECTED, 'b': '巡检记录'}
        self.rows = [{'id': key, 'text': text} for key, text in self.originals.items()]

    def test_exact_budget_preserves_order_but_overflow_is_rejected(self):
        self.assertEqual(validate(self.rows[::-1], self.originals, lambda text: 512), (['b', 'a'], 1024))
        with self.assertRaisesRegex(ValueError, 'budget'):
            validate(self.rows, self.originals, lambda text: 513)

    def test_rejects_missing_duplicate_or_reassigned_evidence(self):
        a, b = self.rows
        for rows in [[], [b], [a, a], [dict(b, text=EXPECTED)]]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate(rows, self.originals, len)
