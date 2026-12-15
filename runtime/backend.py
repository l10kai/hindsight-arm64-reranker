"""opt228 integration for isolated mid/1024 recall. Never install on a live engine."""
import contextvars
from time import monotonic, thread_time

import torch
from batching import batches, dispatch

from hindsight_api.engine.cross_encoder import LocalSTCrossEncoder, _run_batches_in_executor
from precision import BudgetPlan, Precision
from review_control import verify_coverage


# Each request owns its own pool of candidates and its original deadline. The
# executor thread receives the state explicitly, not via context propagation.
current = contextvars.ContextVar('recall_plan')
_work = contextvars.ContextVar('scoring_work', default=None)


class Captured(BaseException):
    """Stop a shadow comparison after assembling the original input pairs."""


class Encoder(LocalSTCrossEncoder):
    def __init__(self):
        super().__init__('hindsight-ai/hs-rerank-1', force_cpu=True, fp16=False,
                         max_concurrent=1, bucket_batching=True, batch_size=8, timeout=60)

    def _distributed_scores(self, pairs, cancelled):
        work = _work.get()
        # Keep the original shapes for quantization and the canonical full FP
        # fallback. Different padding can shift near-ties at INT8 boundaries.
        if work is None or len(pairs) == 200:
            return super()._distributed_scores(pairs, cancelled)
        ctx, sizes = work
        lengths = [sizes[id(pair)] for pair in pairs]
        groups = batches(lengths, self.batch_size)
        elapsed = []

        @torch.inference_mode()
        def run(features):
            start = thread_time()
            scores = self._model(features)['scores'].reshape(-1).tolist()
            elapsed.append(thread_time() - start)
            return scores

        def submit(indices, active):
            features = self._model.preprocess([pairs[i] for i in indices])
            active()
            return self._batch_pool.submit(run, features)

        start = monotonic()
        scores = dispatch(groups, len(pairs), submit, cancelled, ctx['deadline'])
        ctx['passes'].append((len(pairs), len(groups), sum(elapsed), monotonic()-start))
        return scores

    async def _predict(self, pairs):
        ctx = current.get()
        plan = ctx['plan']
        if len(pairs) != 200 or any(q != ctx['query'] or not d.endswith(c.retrieval.text)
                                    for (q, d), c in zip(pairs, plan.candidates, strict=True)):
            raise ValueError('incomplete or altered input')
        ctx['pairs'] = pairs
        if not ctx.get('route'):
            raise Captured()
        submitted = monotonic()
        if 'submitted' in ctx:
            ctx['submitted'].set()

        def compute(batch, cancelled):
            ctx['admitted'] = monotonic()
            ctx['queue_s'] = ctx['admitted'] - submitted
            started = ctx.get('started')
            if started is not None:
                started.set()
            try:
                # The tokenizer otherwise silently clips an oversized pair.
                lengths = self._model.tokenizer([q for q, _ in batch], [d for _, d in batch],
                                                padding=False, truncation=False, return_length=True,
                                                return_attention_mask=False)['length']
                ctx['max_pair_tokens'] = max(lengths)
                if ctx['max_pair_tokens'] > self._model.max_seq_length:
                    raise ValueError('pair exceeds encoder window')
                ctx['passes'] = []
                use_schedule = ctx['route'] == 'v3' and ctx.get('balanced', True)
                # score_panel selects the original pair objects for FP32 review.
                # Keep their untruncated lengths local to this worker and skip a
                # second tokenizer pass for scheduling each subset.
                token = _work.set((ctx, dict(zip(map(id, batch), lengths, strict=True))) if use_schedule else None)
                try:
                    result = self.scorer.score(batch, plan, ctx['route'], event=cancelled,
                                               deadline=ctx['deadline'], limit=ctx.get('limit', 48),
                                               refill_allowance=16)
                finally:
                    _work.reset(token)
                order, visible, _ = plan.rank(result.scores)
                if ctx['route'] == 'v3':
                    verify_coverage(result, order, visible)
                ctx.update(result=result, visible=visible)
                return result.scores.tolist()
            finally:
                ctx['cancelled'] = cancelled.is_set()
                ctx['drained'] = monotonic()

        return await _run_batches_in_executor(LocalSTCrossEncoder._executor, compute, pairs)


async def install(engine, encoder, dot, *, scope=None, scorer=Precision):
    rr = engine._cross_encoder_reranker
    if rr.cross_encoder is not encoder or rr.fallback is not None or encoder.max_tokens_per_candidate is not None:
        raise ValueError('expected single untruncated local encoder')
    await rr.ensure_initialized()
    encoder.scorer = scorer(encoder, dot, fp_only=scope is not None and dot is None)
    original = rr.rerank

    async def record(query, candidates, **kwargs):
        ctx = current.get()
        if scope is not None:
            scope.check_panel(candidates, ctx)
        if len(candidates) != 200 or query != ctx['query'] or 'plan' in ctx:
            raise ValueError('expected one complete rerank')
        ids = [c.retrieval.id for c in candidates if c.retrieval.fact_type == 'observation']
        sources = set()
        if ids:
            async with engine._pool.acquire() as conn:
                obs = await conn.fetch('select id,source_memory_ids from memory_units where id=any($1::uuid[])'
                                       ' and ($2::text is null or bank_id=$2)', ids, scope.bank if scope else None)
            if len(obs) != len(ids):
                raise ValueError('observation changed during recall')
            sources = {str(s) for row in obs for s in row['source_memory_ids'] or []}
        plan = ctx['plan'] = BudgetPlan(candidates, kwargs['now'], sources)
        if scope is not None:
            await scope.prepare(engine._pool, ctx)
        ranked = await original(query, candidates, **kwargs)
        if scope is not None:
            # Filtering logits before normalization changes the meaning of all
            # remaining scores. All 200 must be scored first, even on fallback.
            if len(ranked.results) != len(candidates):
                raise ArithmeticError('partial upstream rerank')
            if plan.excluded:
                ranked.results[:] = [r for r in ranked.results if r.id not in plan.excluded]
        return ranked

    rr.rerank = record


def verify_delivery(ctx, ids):
    actual = [ctx['plan'].indices[str(key)] for key in ids]
    if actual != ctx['visible']:
        raise ArithmeticError('engine delivery differs from reviewed budget')
    ctx['actual'] = actual
