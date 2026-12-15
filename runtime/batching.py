"""Four-worker opt228 scheduling. Cost units are padded tokens, not wall time."""
import asyncio
from concurrent.futures import FIRST_COMPLETED, wait
from time import monotonic


def batches(lengths, width=8):
    # Short exact passes often contain only 1-4 original batches. Minimizing
    # padding alone can leave one core on a full batch while three are idle.
    if not lengths:
        return []
    if width < 1:
        raise ValueError('positive batch width required')
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    cost = [lengths[i] * (3000 + lengths[i]) for i in order]
    overhead = 40 * 3000
    best = None
    n = len(order)
    for cap in range(1, min(width, n) + 1):
        # Minimize total padded work at this cap. Evaluate its actual 4-lane
        # critical path, including the tail, before accepting more launches.
        totals = [0]
        split = []
        for end, unit in enumerate(cost, 1):
            value, start = min((totals[i] + (end-i)*unit, i)
                               for i in range(max(0, end-cap), end))
            totals.append(value + overhead)
            split.append(start)
        work = []
        end = n
        while end:
            start = split[end-1]
            work.append(((end-start)*cost[end-1]+overhead, start, end))
            end = start
        work.sort(reverse=True)
        lanes = [0]*4
        for weight, _, _ in work:
            i = lanes.index(min(lanes))
            lanes[i] += weight
        score = max(lanes), totals[-1], len(work)
        if best is None or score < best:
            best, winner = score, work
    return [order[start:end] for _, start, end in winner]


def dispatch(groups, size, submit, cancelled, deadline):
    """Do not hand off a new request until every active batch has drained."""
    pending = {}
    scores = [None]*size

    def active():
        if cancelled is not None and cancelled.is_set():
            raise asyncio.CancelledError()
        if monotonic() >= deadline:
            raise TimeoutError('scoring deadline')

    def collect():
        done, _ = wait(pending, return_when=FIRST_COMPLETED)
        for future in done:
            indices = pending.pop(future)
            values = future.result()
            if len(values) != len(indices):
                raise ArithmeticError('incomplete batch')
            for i, value in zip(indices, values):
                scores[i] = value

    try:
        for group in groups:
            if len(pending) == 4:
                collect()
            active()
            pending[submit(group, active)] = group
        while pending:
            collect()
            active()
    finally:
        running = [future for future in pending if not future.cancel()]
        if running:
            wait(running)
    return scores
