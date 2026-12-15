"""CPU-only opt228 adapter. Install once on an initialized, private encoder."""
import asyncio
import ctypes as C
import os
import threading
from copy import copy
from review_control import admitted, score_panel
from time import monotonic

import numpy as np
import torch
from hindsight_api.engine.cross_encoder import LocalSTCrossEncoder, RerankTimeoutError
from hindsight_api.engine.memory_engine import (ScoredResult, apply_combined_scoring,
                                                count_tokens, select_facts_within_budget)
from hindsight_api.config import get_config


class Dot:
    def __init__(self, data):
        fd = os.memfd_create('a1-dot')
        try:
            with os.fdopen(fd, 'wb', closefd=False) as f:
                f.write(data)
            lib = C.CDLL('/proc/self/fd/%d' % fd)
        finally:
            os.close(fd)
        self.pack = lib.pack_w
        self.pack.argtypes = [C.c_void_p] * 2 + [C.c_int] * 2
        self.pack.restype = None
        self.run = lib.linear
        self.run.argtypes = [C.c_void_p] * 4 + [C.c_int] * 3
        self.run.restype = C.c_int


class Projection(torch.nn.Module):
    def __init__(self, base, dot, state):
        super().__init__()
        self.original = base
        self.state, self.dot = state, dot
        w = base.weight.detach()
        self.n, self.k = w.shape
        if base.bias is not None or w.dtype != torch.float32 or w.device.type != 'cpu':
            raise ValueError('unexpected projection')
        self.scale = w.abs().amax(1).clamp_min_(torch.finfo(w.dtype).eps).div_(127)
        if not self.scale.isfinite().all():
            raise ValueError('invalid weight')
        self.pack(torch.quantize_per_tensor(w / self.scale[:, None], 1., 0, torch.qint8))

    def pack(self, quantized):
        raw = quantized.int_repr().contiguous()
        self.packed = torch.empty_like(raw)
        self.dot.pack(raw.data_ptr(), self.packed.data_ptr(), self.k, self.n)

    def forward(self, x):
        route = getattr(self.state, 'route', 'fp')
        if route == 'fp':
            return self.original(x)
        if x.dtype != torch.float32 or x.device.type != 'cpu' or x.size(-1) != self.k:
            raise ValueError('invalid CPU activation')
        y = self.project(route, x.reshape(-1, self.k))
        return y.view(*x.shape[:-1], self.n)

    def project(self, route, flat):
        if route != 'v3':
            raise ValueError('unknown projection route')
        flat = flat.contiguous()
        y = flat.new_empty((len(flat), self.n))
        status = self.dot.run(flat.data_ptr(), self.packed.data_ptr(), self.scale.data_ptr(),
                              y.data_ptr(), len(flat), self.k, self.n)
        if status:
            raise ArithmeticError('native linear failed: %d' % status)
        return y


class RoutedPool:
    """The pool and model are shared. The route belongs to one submitted batch."""
    def __init__(self, pool, state, route):
        self.pool, self.state, self.route = pool, state, route

    def submit(self, fn, features):
        def run():
            self.state.route = self.route
            try:
                return fn(features)
            finally:
                del self.state.route
        return self.pool.submit(run)


class BudgetPlan:
    """Only for the default mid/1024 observation-preferred, no-threshold recall."""
    def __init__(self, candidates, now, sources, budget=1024):
        self.candidates = candidates
        self.now = now
        self.budget = budget
        self.indices = {c.retrieval.id: j for j, c in enumerate(candidates)}
        self.texts = {c.retrieval.id: c.retrieval.text for c in candidates}
        self.excluded = {c.retrieval.id for c in candidates
                         if c.retrieval.fact_type in ('world', 'experience') and str(c.retrieval.id) in sources}
        self.lengths = {}
        if len(self.indices) != len(candidates) or get_config().recall_strategy_boosts:
            raise ValueError('unsupported candidate set or boost')

    def length(self, text):
        if text not in self.lengths:
            self.lengths[text] = count_tokens(text)
        return self.lengths[text]

    def rank(self, logits):
        values = np.asarray(logits, dtype=np.float64)
        if values.shape != (len(self.candidates),) or not np.isfinite(values).all():
            raise ArithmeticError('incomplete scores')
        prob = values if values.min() >= 0 and values.max() <= 1 else np.exp(-np.logaddexp(0, -values))
        rows = [ScoredResult(candidate=c, cross_encoder_score=float(a),
                             cross_encoder_score_normalized=float(b), weight=float(b))
                for c, a, b in zip(self.candidates, values, prob, strict=True)]
        rows.sort(key=lambda x: x.weight, reverse=True)
        cfg = get_config()
        apply_combined_scoring(rows, now=self.now, is_passthrough_reranker=False,
                               recency_decay_function=cfg.recency_decay_function,
                               recency_decay_linear_window_days=cfg.recency_decay_linear_window_days,
                               recency_decay_halflife_days=cfg.recency_decay_halflife_days,
                               recency_alpha=cfg.recency_alpha)
        rows.sort(key=lambda x: x.weight, reverse=True)
        order = [self.indices[r.id] for r in rows]
        weights = np.empty_like(values)
        weights[order] = [r.weight for r in rows]
        selection = select_facts_within_budget(
            fact_ids_ordered=[r.id for r in rows if r.id not in self.excluded],
            text_by_id=self.texts, max_tokens=self.budget, count_tokens=self.length)
        return order, [self.indices[k] for k in selection.ids], weights

    def review(self, logits, checked, margin):
        order, visible, weights = self.rank(logits)
        proposed = dict.fromkeys(order[:16] + visible)
        # A currently skipped fact may fit *before* an earlier selected fact. Compare
        # each challenger's optimistic weight against those still-feasible positions.
        _, _, upper = self.rank(logits + margin)
        remaining = self.budget
        for accepted in visible:
            for j in order:
                if checked[j] or j in proposed or upper[j] < weights[accepted]:
                    continue
                cid = self.candidates[j].retrieval.id
                if cid not in self.excluded and self.length(self.texts[cid]) <= remaining:
                    proposed[j] = None
            cid = self.candidates[accepted].retrieval.id
            remaining -= self.length(self.texts[cid])
        return [i for i in proposed if not checked[i]]


class Precision:
    projection = Projection

    def __init__(self, encoder, dot, *, fp_only=False):
        if encoder.model_name != 'hindsight-ai/hs-rerank-1' or encoder._batch_pool._max_workers != 4:
            raise ValueError('requires opt228 CPU model')
        self.routes = {'fp': encoder}
        self.slot = threading.Lock()
        if fp_only:
            return
        state = threading.local()
        layers = encoder._model.model.model.layers
        if len(layers) != 8:
            raise ValueError('unexpected depth')
        for layer in list(layers)[:6]:
            for module, names in [(layer.mlp.mlp, ('Wi','Wo')), (layer.attn.attn, ('Wqkv','Wo'))]:
                for name in names:
                    setattr(module, name, self.projection(getattr(module, name), dot, state).eval())
        self.configure_routes(state, dot)

    def configure_routes(self, state, dot):
        if dot is not None:
            self.add_route('v3', state)

    def add_route(self, name, state):
        encoder = self.routes['fp']
        runner = copy(encoder)
        runner._batch_pool = RoutedPool(encoder._batch_pool, state, name)
        self.routes[name] = runner

    def _run(self, route, pairs, event, deadline):
        if event is not None and event.is_set():
            raise asyncio.CancelledError()
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError('A1 deadline')
        runner = copy(self.routes[route])
        runner.timeout = remaining
        try:
            if len(pairs) == 1 and route != 'fp':
                raise ValueError('single inputs require FP32')
            result = LocalSTCrossEncoder._predict_sync(runner, pairs, event)
        except RerankTimeoutError as e:
            raise TimeoutError('partial ranking rejected') from e
        if event is not None and event.is_set():
            raise asyncio.CancelledError()
        if monotonic() > deadline:
            raise TimeoutError('A1 deadline')
        out = np.asarray(result, dtype=np.float64)
        if out.shape != (len(pairs),):
            raise ArithmeticError('missing or invalid logits')
        return out

    def score(self, pairs, plan, route, *, event=None, deadline=None, margin=.30, limit=48,
              refill_allowance=0):
        if deadline is None:
            deadline = monotonic() + 60
        with admitted(self.slot, event, deadline):
            return score_panel(pairs, plan, route,
                               lambda mode, batch: self._run(mode, batch, event, deadline),
                               deadline=deadline, event=event, margin=margin, limit=limit,
                               refill_allowance=refill_allowance)
