"""Local-only recall candidate for one trusted, dedicated PostgreSQL bank.

The host owns the bank authorization callback. Request fields, tags and natural
language are never authority. Other Hindsight endpoints are not exposed here.
"""
import asyncio
import math
import json
from time import monotonic

from hindsight_api.api.http import create_app
from hindsight_api.engine.memory_engine import MemoryEngine
from hindsight_api.engine.response_models import Budget
from hindsight_api.models import RequestContext
from starlette.responses import JSONResponse

from backend import Encoder, current, install, verify_delivery
from review_control import request_budget


class BankScope:
    def __init__(self, bank, authorized):
        self.bank = bank
        self.authorized = authorized

    def check(self):
        if not self.authorized(self.bank):
            raise PermissionError('bank access unavailable')

    def check_panel(self, candidates, ctx):
        self.check()
        # Keep the engine's own selection and order. The fixed-load endpoint
        # refuses a short panel rather than retrieving less relevant fillers.
        if len(candidates) < 200:
            ctx['insufficient'] = True
            raise ValueError('insufficient authorized candidates')

    async def versions(self, pool, ids, *, compare=None):
        # xmin is a request-local change detector, not a durable version. Walk
        # provenance too: a surviving observation cannot make a deleted source live.
        self.check()
        rows = await pool.fetch('''
            WITH RECURSIVE live(id) AS (
                SELECT unnest($2::uuid[])
                UNION
                SELECT unnest(m.source_memory_ids) FROM memory_units m
                JOIN live l ON m.id=l.id WHERE m.bank_id=$1
            )
            SELECT l.id, m.xmin::text AS version, m.fact_type, m.source_memory_ids,
                   CASE WHEN $3 THEN m.text END AS body, CASE WHEN $3 THEN m.context END AS context
            FROM live l LEFT JOIN memory_units m ON m.bank_id=$1 AND m.id=l.id
            ''', self.bank, ids, compare is not None)
        self.check()
        versions = {}
        for row in rows:
            key = str(row['id'])
            if row['version'] is None or (row['fact_type'] == 'observation' and not row['source_memory_ids']):
                raise PermissionError('missing record or source')
            if compare is not None and key in compare:
                c = compare[key]
                if (row['body'] != c.text or (row['context'] or '') != (c.context or '')
                        or row['fact_type'] != c.fact_type):
                    raise PermissionError('retrieval changed before scoring')
            versions[key] = row['version']
        if not versions.keys() >= set(ids):
            raise PermissionError('incomplete snapshot')
        return versions

    async def prepare(self, pool, ctx):
        plan = ctx['plan']
        candidates = {str(c.retrieval.id): c.retrieval for c in plan.candidates}
        ctx['ids'] = list(candidates)
        ctx['snapshot'] = await self.versions(pool, ctx['ids'], compare=candidates)
        # The upstream packer can force one oversized fact into an empty
        # response. Enforce the token budget without rewriting any text.
        for key, text in plan.texts.items():
            if plan.length(text) > plan.budget:
                plan.excluded.add(key)

    async def revalidate(self, pool, ctx):
        if await self.versions(pool, ctx['ids']) != ctx['snapshot']:
            raise PermissionError('panel changed during recall')


class RecallEngine(MemoryEngine):
    async def recall_async(self, **kwargs):
        ctx = current.get()
        self.scope.check()
        if (kwargs['bank_id'] != self.scope.bank or kwargs['max_tokens'] != 1024
                or kwargs['budget'] != Budget.MID or kwargs['prefer_observations'] is not True
                or any(kwargs.get(k) for k in ('enable_trace', 'include_entities', 'include_chunks',
                                              'include_source_facts', 'min_scores', 'prune', 'dedup'))):
            raise ValueError('unsupported recall profile')
        ctx['query'] = kwargs['query']
        result = await super().recall_async(**kwargs)
        if 'result' not in ctx:
            if not result.results:
                ctx['insufficient'] = True
            raise ArithmeticError('no scored panel')
        verify_delivery(ctx, (item.id for item in result.results))
        return result


class RecallService:
    """ASGI gateway. The host binds this instance to a private loopback socket."""
    def __init__(self, scope, dot, *, migrate=False, route='v3'):
        if route not in ('fp', 'v3') or (route == 'v3') != (dot is not None):
            raise ValueError('unknown service route')
        self.encoder = Encoder()
        self.engine = RecallEngine(cross_encoder=self.encoder, run_migrations=migrate,
                                   skip_llm_verification=True, pool_min_size=1, pool_max_size=8)
        self.engine.scope = scope
        self.app = create_app(self.engine)
        self.path = f'/v1/default/banks/{scope.bank}/memories/recall'
        self.dot, self.route = dot, route
        self.active = 0
        self.ready = False

    async def __aenter__(self):
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        try:
            await install(self.engine, self.encoder, self.dot, scope=self.engine.scope)
            self.engine.scope.check()
            config = await self.engine._config_resolver.resolve_full_config(self.engine.scope.bank, RequestContext())
            if config.audit_log_enabled:
                raise RuntimeError('unexpected bank audit logging')
            # A real forward pass exercises every projection layout and routing
            # state; a broken native path must never come up as a V3 service.
            pairs = [('天气', '今日天气晴朗'), ('天气', '一本词典')]
            for route in ('fp', 'v3') if self.route == 'v3' else ('fp',):
                scores = await asyncio.to_thread(self.encoder.scorer._run, route, pairs, None, monotonic()+30)
                if not all(map(math.isfinite, scores)) or scores[0] <= scores[1]:
                    raise ArithmeticError('model startup check failed')
            self.ready = True
            return self
        finally:
            if not self.ready:
                await self.lifespan.__aexit__(None, None, None)

    async def __aexit__(self, *exc):
        self.ready = False
        try:
            return await self.lifespan.__aexit__(*exc)
        finally:
            self.encoder._batch_pool.shutdown(wait=True, cancel_futures=True)

    async def __call__(self, scope, receive, send):
        ctx = dict(route=self.route, deadline=monotonic()+60)
        return await self.handle(scope, receive, send, ctx)

    async def handle(self, scope, receive, send, ctx):
        if scope['type'] != 'http' or scope['path'] != self.path or scope['method'] != 'POST':
            return await JSONResponse({}, 404)(scope, receive, send)
        if not self.ready or self.active >= 2:
            return await JSONResponse({}, 503)(scope, receive, send)
        token = current.set(ctx)
        self.active += 1
        try:
            try:
                async with request_budget(ctx['deadline']):
                    self.engine.scope.check()
                    response = await self._checked(scope, receive, ctx)
            except PermissionError:
                response = JSONResponse({}, 403)
            except TimeoutError:
                response = JSONResponse({}, 504)
            except (ValueError, ArithmeticError):
                response = JSONResponse({}, 422)
            await response(scope, receive, send)
        finally:
            self.active -= 1
            current.reset(token)

    async def _checked(self, scope, receive, ctx):
        # Do not forward even the headers until the response and the versions
        # have both been checked. Never pass through traces or source sidecars.
        status = None
        body = bytearray()

        async def collect(message):
            nonlocal status
            if message['type'] == 'http.response.start':
                status = message['status']
            elif message['type'] == 'http.response.body' and status == 200:
                body.extend(message.get('body', b''))

        # httpx and other clients advertise gzip by default. The internal hop
        # ends in our JSON validator, not a client decoder.
        headers = [(k, v) for k, v in scope['headers'] if k != b'accept-encoding']
        await self.app(dict(scope, headers=headers), receive, collect)
        if status != 200:
            # Hindsight wraps a rerank refusal in a RuntimeError. A small
            # authorized set is not a server crash and must never be padded.
            return JSONResponse({}, 422 if ctx.get('insufficient') else status or 500)
        rows = json.loads(body)['results']
        plan = ctx['plan']
        verify_delivery(ctx, (row['id'] for row in rows))
        if any(row['text'] != plan.texts[row['id']] or row['id'] in plan.excluded for row in rows):
            raise ArithmeticError('unreviewed evidence')
        ctx['tokens'] = sum(plan.length(row['text']) for row in rows)
        if ctx['tokens'] > plan.budget:
            raise ArithmeticError('budget exceeded')
        result = [{'id': r['id'], 'text': r['text'], 'type': r['type']} for r in rows]
        response = JSONResponse({'results': result}, headers={
            'x-a1-scored': str(len(ctx['result'].scores)), 'x-a1-route': ctx['route'],
            'x-a1-fallback': ctx['result'].reason or 'none'})
        await self.engine.scope.revalidate(self.engine._pool, ctx)
        ctx['verified'] = True
        return response
