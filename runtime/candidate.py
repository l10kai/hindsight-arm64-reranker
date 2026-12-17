"""Run one recall-only worker inside a dedicated, network-isolated namespace."""
import argparse
import asyncio
import ipaddress
import logging
import os
from pathlib import Path
import re
import socket
from urllib.parse import urlsplit


def check_settings(cfg):
    from hindsight_api.engine.maintenance import MaintenanceLoop

    # No shared host loopback: the namespace must have only its private lo.
    if (not __debug__ or {n for _, n in socket.if_nameindex()} != {'lo'}
            or not ipaddress.ip_address(urlsplit(cfg.database_url).hostname).is_loopback
            or cfg.read_database_url or cfg.migration_database_url or cfg.worker_enabled
            or cfg.llm_provider != 'none' or cfg.embeddings_provider != 'local'
            or cfg.llm_trace_enabled or MaintenanceLoop._any_job_enabled()
            or cfg.recall_strategy_boosts or cfg.reranker_max_candidates_mid != 200
            or os.environ.get('HF_HUB_OFFLINE') != '1' or os.environ.get('TRANSFORMERS_OFFLINE') != '1'):
        raise RuntimeError('requires isolated local-only recall configuration')


def check_threads():
    # Each of the four batch workers owns one core. Check before loading native libraries.
    if os.environ.get('OMP_NUM_THREADS') != '1' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
        raise SystemExit('requires OMP_NUM_THREADS=1 and OPENBLAS_NUM_THREADS=1')


async def start(bank, route, fd):
    check_threads()
    import uvicorn
    from hindsight_api.config import get_config
    from precision import Dot
    from service import BankScope, RecallService

    check_settings(get_config())
    if get_config().run_migrations_on_startup or not re.fullmatch('[a-zA-Z0-9_-]{1,64}', bank):
        raise ValueError('requires a provisioned dedicated bank without migrations')
    # Only the trusted supervisor and its client have access to this network.
    # The host can revoke the entire principal by stopping this process.
    with socket.socket(fileno=fd) as sock:
        if sock.family != socket.AF_INET or sock.getsockname()[0] != '127.0.0.1':
            raise ValueError('expected private IPv4 loopback')
        scope = BankScope(bank, bank.__eq__)
        dot = Dot(Path(__file__).with_name('dot.so').read_bytes()) if route == 'v3' else None
        async with RecallService(scope, dot, route=route) as app:
            rows = await app.engine._pool.fetchval('select count(*) from (select 1 from memory_units where bank_id=$1 limit 200) s', bank)
            if rows < 200:
                raise RuntimeError('insufficient bank')
            server = uvicorn.Server(uvicorn.Config(app, lifespan='off', access_log=False, log_config=None,
                                                   proxy_headers=False, ws='none', timeout_graceful_shutdown=60))
            await server.serve(sockets=[sock])
            if not server.started:
                raise RuntimeError('listener failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bank', required=True, help='one pre-provisioned bank in the isolated database')
    parser.add_argument('--route', choices=['v3', 'fp'], required=True, help='SDOT with FP32 review or full FP32')
    parser.add_argument('--fd', type=int, required=True, help='inherited listening socket on private 127.0.0.1')
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    try:
        asyncio.run(start(args.bank, args.route, args.fd))
    except Exception as exc:
        raise SystemExit(type(exc).__name__) from None
