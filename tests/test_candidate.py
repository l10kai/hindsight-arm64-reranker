import asyncio
import os
import unittest
from unittest.mock import patch

from runtime.candidate import start


class WorkerThreads(unittest.TestCase):
    def test_refuse_missing_or_parallel_settings_before_loading_model(self):
        for route in ('fp', 'v3'):
            for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
                for value in (None, '4'):
                    env = {'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'}
                    if value is None:
                        del env[key]
                    else:
                        env[key] = value
                    with self.subTest(route=route, key=key, value=value), patch.dict(os.environ, env, clear=True):
                        with self.assertRaisesRegex(SystemExit, key):
                            asyncio.run(start('demo', route, -1))
