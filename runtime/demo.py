"""Exercise the real worker with a disposable database, never a supplied bank."""
import asyncio
import json
import logging
import os
from pathlib import Path
import signal
import socket
import sys

BANK = 'demo'
URL = 'postgresql://postgres@127.0.0.1:5432/demo'
QUERY = '白鹭气象站的雨量传感器使用哪种校准液？'
EXPECTED = '白鹭气象站的雨量传感器使用蓝色校准液，编号为 BL-72。'
NOTES = ('维护时请记录设备编号和读数，并在更换零件后核对采集器的时间。',
         '检查前须核对上次巡检记录；异常读数须由值班员复测并填写交接单。',
         '设备外壳应保持干燥，接线端口检查完毕后重新密封并登记维护日期。')


def documents():
    stations = ('青松', '白鹭', '云杉', '竹林', '杨柳', '紫藤', '枫叶')
    gauges = ('雨量', '风速', '温度', '湿度', '气压')
    short = [EXPECTED] + [f'{stations[i % 7]}气象站巡检记录 {i:04}：{gauges[i % 5]}传感器每隔{i+1}天检查一次。'
                          for i in range(219)]
    return {'world': short, 'experience': [text + NOTES[i % len(NOTES)] for i, text in enumerate(short)]}


def validate(rows, originals, count_tokens, expected=EXPECTED):
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids) or any(r['text'] != originals[r['id']] for r in rows):
        raise ValueError('duplicate or altered evidence')
    tokens = sum(count_tokens(r['text']) for r in rows)
    if tokens > 1024 or not any(r['text'] == expected for r in rows):
        raise ValueError('over budget or missing calibration record')
    return ids, tokens


async def seed():
    import asyncpg
    from candidate import check_settings
    from hindsight_api.config import get_config
    from hindsight_api.models import RequestContext
    from service import BankScope, RecallService

    cfg = get_config()
    check_settings(cfg)
    if cfg.database_url != URL:
        raise RuntimeError('demo database required')
    conn = await asyncpg.connect(URL)
    try:
        if await conn.fetchval("SELECT count(*) FROM pg_tables WHERE schemaname='public'"):
            raise RuntimeError('expected an empty database')
    finally:
        await conn.close()
    async with RecallService(BankScope(BANK, BANK.__eq__), None, route='fp', migrate=True) as app:
        for kind, docs in documents().items():
            records = [{'content': t, 'document_id': f'{kind}-{i}'} for i, t in enumerate(docs)]
            await app.engine.retain_batch_async(BANK, records, request_context=RequestContext(), fact_type_override=kind)


async def query(route, originals, documents_by_type):
    import httpx
    from hindsight_api.engine.memory_engine import count_tokens

    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        sock.listen()
        url = f'http://127.0.0.1:{sock.getsockname()[1]}/v1/default/banks/{BANK}/memories/recall'
        proc = await asyncio.create_subprocess_exec(
            sys.executable, '-B', str(Path(__file__).with_name('candidate.py')), '--bank', BANK,
            '--route', route, '--fd', str(sock.fileno()), pass_fds=(sock.fileno(),),
            env={**os.environ, 'HINDSIGHT_API_RUN_MIGRATIONS_ON_STARTUP': 'false'})
    try:
        results = []
        async with httpx.AsyncClient(trust_env=False, timeout=60) as client:
            for kind, docs in documents_by_type.items():
                async with asyncio.timeout(60):
                    response = await client.post(url, json={'query': QUERY, 'types': [kind], 'budget': 'mid', 'max_tokens': 1024,
                                                            'prefer_observations': True, 'include': {'entities': None},
                                                            'trace': False})
                    response.raise_for_status()
                    rows = response.json()['results']
                actual = response.headers['x-a1-route']
                scored = int(response.headers['x-a1-scored'])
                fallback = response.headers['x-a1-fallback']
                if actual != route or scored != 200 or (route == 'fp' and fallback != 'none'):
                    raise ArithmeticError(f'expected {route}, got {actual}: {scored} scores, fallback={fallback}')
                ids, tokens = validate(rows, originals[kind], count_tokens, docs[0])
                print(json.dumps(dict(query=QUERY, scope=kind, route=actual, scored=scored, fallback=fallback,
                                      visible=len(ids), tokens=tokens, evidence=docs[0]), ensure_ascii=False), flush=True)
                results.append((ids, fallback))
        return results
    finally:
        if proc.returncode is None:
            proc.terminate()
        try:
            status = await asyncio.wait_for(proc.wait(), 65)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            raise
        if status not in (0, -signal.SIGTERM):
            raise RuntimeError(f'{route} worker exited with status {status}')


async def main():
    import asyncpg
    if os.environ.get('HINDSIGHT_API_DATABASE_URL') != URL:
        raise RuntimeError('use demo.sh')
    # Release the seed encoder before booting either isolated worker.
    proc = await asyncio.create_subprocess_exec(sys.executable, '-B', __file__, 'seed')
    if await proc.wait():
        raise RuntimeError('seeding failed')
    conn = await asyncpg.connect(URL)
    try:
        docs = documents()
        originals = {kind: {} for kind in docs}
        for row in await conn.fetch('SELECT id, text, fact_type FROM memory_units WHERE bank_id=$1', BANK):
            originals[row['fact_type']][str(row['id'])] = row['text']
    finally:
        await conn.close()
    for kind, texts in docs.items():
        if len(originals[kind]) != len(texts) or set(originals[kind].values()) != set(texts):
            raise ValueError('incomplete demo bank')
    v3 = await query('v3', originals, docs)
    fp = await query('fp', originals, docs)
    print(json.dumps({'same_order': [a[0] == b[0] for a, b in zip(v3, fp, strict=True)]}))
    if all(reason != 'none' for _, reason in v3):
        raise ArithmeticError('all V3 requests fell back to FP32')


if __name__ == '__main__':
    logging.disable(logging.CRITICAL)
    asyncio.run(seed() if sys.argv[1:] == ['seed'] else main())
