import asyncio
import unittest
from concurrent.futures import Future
from threading import Event
from time import monotonic

from runtime.batching import batches, dispatch


class BatchScheduling(unittest.TestCase):
    def test_tail_and_full_panel_are_complete_and_bounded(self):
        for n in [2, 3, 4, 7, 8, 9, 17, 28, 31, 48, 200]:
            lengths = [(i * 31) % 227 + 18 for i in range(n)]
            lengths[-1] = 8192
            plan = batches(lengths)
            self.assertEqual(sorted(i for group in plan for i in group), list(range(n)))
            self.assertTrue(all(1 <= len(group) <= 8 for group in plan))
            self.assertIn([n-1], plan)
        self.assertEqual(sorted(map(len, batches([258] * 28))), [7]*4)
        self.assertEqual(batches([]), [])
        with self.assertRaises(ValueError):
            batches([15], 0)

    def test_completed_batches_assemble_by_input_position(self):
        def submit(group, active):
            out = Future()
            out.set_result([i / 2 for i in group])
            return out
        actual = dispatch([[5,3],[1,0],[2],[4]], 6, submit, None, monotonic()+2)
        self.assertEqual(actual, [0,.5,1,1.5,2,2.5])

    def test_cancel_during_preprocessing_does_not_launch_one_more_batch(self):
        stop = Event()
        def submit(group, active):
            stop.set()
            active()
            self.fail('started after cancellation')
        with self.assertRaises(asyncio.CancelledError):
            dispatch([[0]], 1, submit, stop, monotonic()+2)
        with self.assertRaises(TimeoutError):
            dispatch([[0]], 1, submit, None, monotonic()-1)

    def test_preprocess_failure_cancels_not_yet_started_work(self):
        queued = Future()
        def submit(group, active):
            if group == [1]:
                raise ArithmeticError('preprocessing failed')
            return queued
        with self.assertRaises(ArithmeticError):
            dispatch([[0], [1]], 2, submit, None, monotonic()+2)
        self.assertTrue(queued.cancelled())

    def test_short_scores_must_reach_full_fallback_not_silent_zeros(self):
        def submit(group, active):
            out = Future()
            out.set_result([1.0])
            return out
        with self.assertRaises(ArithmeticError):
            dispatch([[1,0]], 2, submit, None, monotonic()+2)
