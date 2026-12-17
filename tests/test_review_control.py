import asyncio
import unittest
from concurrent.futures import ThreadPoolExecutor
from math import exp
from threading import Event, Lock
from time import monotonic
from types import SimpleNamespace

from runtime.review_control import BudgetReview, admitted, request_budget, score_panel, verify_coverage


class Panel:
    def __init__(self, retired=()):
        self.retired = set(retired)

    def rank(self, scores):
        order = sorted(range(200), key=lambda i: -scores[i])
        # Two slots. The retired head and an oversized document must not
        # prevent a lower-ranked challenger from entering after exact scoring.
        remaining, visible = 1024, []
        for i in order:
            size = 1200 if i == 1 else 512
            if i not in self.retired and size <= remaining:
                visible.append(i)
                remaining -= size
        return order, visible, None

    def review(self, scores, checked, margin):
        order, visible, _ = self.rank(scores)
        return [i for i in dict.fromkeys(order[:16]+visible) if not checked[i]]


class SingleSlot(BudgetReview):
    """Equal-length facts, one budget slot, no recency or retrieval adjustments."""
    budget = 1024
    excluded = {0}
    indices = range(200)
    candidates = [SimpleNamespace(retrieval=SimpleNamespace(id=i)) for i in indices]
    texts = ['x' * budget] * 200
    length = staticmethod(len)

    def _weighted_rows(self, values, *, probabilities, margin=0.):
        for i, score in enumerate(values):
            value = score + margin
            yield SimpleNamespace(id=i, weight=value if probabilities else 1 / (1 + exp(-value)))

    def rank(self, scores):
        rows = self._weighted_rows(scores, probabilities=min(scores) >= 0 and max(scores) <= 1)
        weights = [row.weight for row in rows]
        order = sorted(self.indices, key=weights.__getitem__, reverse=True)
        return order, [next(i for i in order if i not in self.excluded)], weights


class Admission(unittest.TestCase):
    def test_queued_cancellation_finishes_before_active_owner_releases(self):
        gate, cancel, waiting = Lock(), Event(), Event()
        class NotifyingLock:
            def acquire(self, timeout):
                waiting.set()
                return gate.acquire(timeout=timeout)

            def release(self):
                gate.release()

        def queued():
            with admitted(NotifyingLock(), cancel, monotonic()+3):
                self.fail('cancelled request entered model')

        with ThreadPoolExecutor(max_workers=1) as pool:
            with gate:
                task = pool.submit(queued)
                self.assertTrue(waiting.wait(1))
                cancel.set()
                with self.assertRaises(asyncio.CancelledError):
                    task.result(timeout=1)
                self.assertTrue(gate.locked())
            with admitted(gate, None, monotonic()+1):
                self.assertTrue(gate.locked())
            self.assertFalse(gate.locked())

    def test_queue_timeout_and_failure_release_only_owned_slot(self):
        gate = Lock()
        with gate:
            with self.assertRaisesRegex(TimeoutError, 'CPU queue'):
                with admitted(gate, None, monotonic()+.01):
                    self.fail('queue timeout admitted a second model owner')
            self.assertTrue(gate.locked())
        with self.assertRaises(ArithmeticError):
            with admitted(gate, None, monotonic()+1):
                raise ArithmeticError('invalid scores')
        self.assertTrue(gate.acquire(blocking=False))
        gate.release()


class RequestClock(unittest.IsolatedAsyncioTestCase):
    async def test_timeout_cancels_active_work_without_extending_deadline(self):
        left = asyncio.Event()
        with self.assertRaises(TimeoutError):
            async with request_budget(monotonic()+.01):
                try:
                    await asyncio.Event().wait()
                finally:
                    left.set()
        self.assertTrue(left.is_set())
        with self.assertRaisesRegex(TimeoutError, 'before retrieval'):
            async with request_budget(monotonic()-1):
                self.fail('expired request reached retrieval')
        async with request_budget(monotonic()+1):
            self.assertEqual(await asyncio.sleep(0, result='recovered'), 'recovered')


class Control(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.stop = Event()
        self.calls = []
        self.plan = Panel([0, *range(3, 25)])

    def invoke(self, predict, **kw):
        def call(route, items):
            self.calls.append((route, len(items)))
            return predict(route, items)
        return score_panel(list(range(200)), self.plan, 'v3', call, deadline=60,
                           event=self.stop, clock=lambda: self.now, **kw)

    @staticmethod
    def scores(mode, items):
        return [-500 if mode == 'fp' and i == 25 else 200-i for i in items]

    def test_shifted_logits_in_unit_interval_keep_competitive_challenger(self):
        self.plan = SingleSlot()
        # After +0.30 the range is exactly [0, 1]. Only #16 can beat the
        # visible .005 logit: sigmoid(.01) wins, but treating .01 as a probability loses.
        fast = [.70] + [.005] * 15 + [-.29] + [-.30] * 183

        def predict(mode, items):
            return [.009 if mode == 'fp' and i == 16 else fast[i] for i in items]

        result = self.invoke(predict)
        order, visible, _ = self.plan.rank(result.scores)
        self.assertEqual(visible, [16])
        self.assertEqual(self.calls, [('v3', 200), ('fp', 17)])
        verify_coverage(result, order, visible)

    def test_ambiguous_scale_before_or_after_review_replays_full_panel(self):
        for first, rounds in [(1., 0), (1.01, 1)]:
            with self.subTest(first=first):
                self.calls.clear()
                fast = [first] + [1.] * 20 + [0.] * 179

                def predict(mode, items):
                    return fast if mode == 'v3' else [i / 200 for i in items]

                result = self.invoke(predict)
                self.assertEqual((result.reason, result.rounds), ('ambiguous_scale', rounds))
                self.assertEqual(self.calls[-1], ('fp', 200))
                self.assertEqual(result.scores, [i / 200 for i in range(200)])
                self.assertEqual(result.fast, fast)

    def test_final_refill_checked_not_just_the_pre_filter_prefix(self):
        result = self.invoke(self.scores)
        order, visible, _ = self.plan.rank(result.scores)
        self.assertEqual(visible, [2,26])
        self.assertIn(25, result.checks[0])
        self.assertEqual(result.checks[1], (26,))
        self.assertEqual(self.calls, [('v3',200),('fp',17),('fp',1)])
        verify_coverage(result, order, visible)
        with self.assertRaises(ArithmeticError):
            verify_coverage(result, order, [2,27])

    def test_partial_or_nonfinite_fast_or_review_output_never_reaches_delivery(self):
        for bad in ('fast','review'):
            for damage in (lambda a:a[:-1], lambda a:[float('nan'),*a[1:]]):
                def predict(mode, items):
                    values = self.scores(mode, items)
                    if (mode == 'v3' and bad == 'fast') or (len(items) < 200 and bad == 'review'):
                        return damage(values)
                    return values
                result = self.invoke(predict)
                self.assertEqual(result.reason, 'invalid_'+bad)
                self.assertEqual(self.calls[-1], ('fp',200))
                self.assertEqual(result.scores,self.scores('fp',range(200)))
        with self.assertRaises(ArithmeticError):
            self.invoke(lambda mode, items: [float('inf')]*len(items))

    def test_refill_headroom_is_shared_and_not_available_on_first_pass(self):
        # First pass needs 17 items, then the demoted fact admits one more.
        final = self.invoke(self.scores, limit=17, refill_allowance=1)
        self.assertFalse(final.fallback)
        self.assertEqual(final.reviewed, 18)
        self.assertEqual(self.plan.rank(final.scores)[1], [2, 26])
        broad = self.invoke(self.scores, limit=16, refill_allowance=2)
        self.assertEqual((broad.reason, broad.checks), ('item_limit', ()))

        def slide(mode, items):
            return [-500 if mode == 'fp' and i >= 25 else 200-i for i in items]

        overflow = self.invoke(slide, limit=17, refill_allowance=1)
        self.assertEqual((overflow.reason, overflow.rounds), ('item_limit', 2))
        self.assertEqual(overflow.scores, slide('fp', range(200)))

    def test_both_caps_trigger_full_fallback_and_keep_round_history(self):
        self.assertEqual(self.invoke(self.scores, limit=16).reason, 'item_limit')
        def demote(mode, items):
            return [(-500 if mode == 'fp' and i >= 25 else 200-i) for i in items]
        result = self.invoke(demote)
        self.assertEqual((result.rounds,result.reason,self.calls[-1]), (4,'round_limit',('fp',200)))

    def test_no_extra_time_or_work_after_cancel_or_deadline(self):
        def expire(mode, items):
            self.now = 60
            return []
        with self.assertRaises(TimeoutError):
            self.invoke(expire)
        self.now = 0
        def cancel(mode, items):
            self.stop.set()
            raise ArithmeticError('bad result')
        with self.assertRaises(asyncio.CancelledError):
            self.invoke(cancel)
        self.assertEqual(self.calls,[('v3',200),('v3',200)])
