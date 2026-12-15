"""Shared control flow for the opt228 scorer. No model or device dependencies."""
import asyncio
from contextlib import contextmanager, asynccontextmanager
from dataclasses import dataclass
from math import isfinite
from time import monotonic


@contextmanager
def admitted(slot, event, deadline):
    """One model owner. A queued cancelled request must not wait for that owner."""
    while True:
        if event is not None and event.is_set():
            raise asyncio.CancelledError()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError('expired in CPU queue')
        # A threading.Event cannot interrupt Lock.acquire. Only wake
        # periodically when an actual cancellation signal is attached.
        if slot.acquire(timeout=remaining if event is None else min(.025, remaining)):
            break
    try:
        if event is not None and event.is_set():
            raise asyncio.CancelledError()
        if monotonic() >= deadline:
            raise TimeoutError('expired at CPU admission')
        yield
    finally:
        slot.release()


@asynccontextmanager
async def request_budget(deadline):
    """Keep retrieval, executor queueing and delivery on the original clock."""
    remaining = deadline - monotonic()
    if remaining <= 0:
        raise TimeoutError('expired before retrieval')
    async with asyncio.timeout(remaining):
        yield
    # Synchronous result assembly can finish after the timer without yielding.
    if monotonic() >= deadline:
        raise TimeoutError('expired before delivery')


@dataclass
class Scoring:
    scores: object
    fast: object
    fast_s: float
    exact_s: float
    reviewed: int
    rounds: int
    fallback: bool
    reason: str | None
    checks: tuple


def score_panel(pairs, plan, route, predict, *, deadline, event=None, margin=.30,
                limit=48, refill_allowance=0, clock=monotonic):
    start = clock()
    checks = []

    def active():
        if event is not None and event.is_set():
            raise asyncio.CancelledError()
        if clock() >= deadline:
            raise TimeoutError('panel deadline')

    def run(mode, batch):
        active()
        output = predict(mode, batch)
        active()
        if len(output) != len(batch) or not all(map(isfinite, output)):
            raise ArithmeticError('incomplete or invalid scores')
        return output

    def exact(reason=None, fast=None, fast_s=0.):
        scores = run('fp', pairs)
        return Scoring(scores, fast, fast_s, clock()-start-fast_s, len(pairs), len(checks),
                       reason is not None, reason, tuple(checks))

    if route == 'fp':
        return exact()
    if plan is None or len(pairs) != 200:
        return exact('unsupported_panel')
    try:
        fast = run(route, pairs)
    except ArithmeticError:
        return exact('invalid_fast', fast_s=clock()-start)
    fast_s = clock()-start
    if min(fast) >= 0 and max(fast) <= 1:
        return exact('ambiguous_scale', fast, fast_s)
    checked = bytearray(len(pairs))
    scores = fast.copy()
    reviewed = 0
    while True:
        active()
        review = plan.review(scores, checked, margin)
        active()
        if not review:
            return Scoring(scores, fast, fast_s, clock()-start-fast_s, reviewed, len(checks),
                           False, None, tuple(checks))
        # A broad first frontier is expensive even before any scores move.
        # Reserve a single shared allowance for later entrants, not per round.
        if reviewed + len(review) > limit + (refill_allowance if checks else 0):
            return exact('item_limit', fast, fast_s)
        if len(checks) >= 4:
            return exact('round_limit', fast, fast_s)
        if len(set(review)) != len(review) or any(not 0 <= i < 200 or checked[i] for i in review):
            raise ValueError('invalid review set')
        try:
            refined = run('fp', [pairs[i] for i in review])
        except ArithmeticError:
            return exact('invalid_review', fast, fast_s)
        for i, value in zip(review, refined):
            scores[i] = value
            checked[i] = 1
        checks.append(tuple(review))
        reviewed += len(review)


def checked_indices(result, order):
    """Return actual FP32 work, not just the number of reviewed items."""
    if len(order) != 200 or set(order) != set(range(200)):
        raise ArithmeticError('incomplete final ranking')
    if result.fallback:
        if result.reviewed != 200 or not result.reason:
            raise ArithmeticError('partial fallback')
        return set(order)
    checked = {i for batch in result.checks for i in batch}
    if len(checked) != result.reviewed:
        raise ArithmeticError('invalid review ledger')
    return checked


def verify_coverage(result, order, visible):
    if not set(order[:16]).union(visible) <= checked_indices(result, order):
        raise ArithmeticError('unchecked entrant')
