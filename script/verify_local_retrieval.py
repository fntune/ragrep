#!/usr/bin/env python3
"""Optional CPU neural smoke test; downloads the MiniLM model on first use."""
import argparse
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument('--binary', type=Path, default=root / 'rust/target/release/ragrep')
    parser.add_argument('--cache', type=Path, default=root / '.fastembed_cache')
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='ragrep-neural-') as directory:
        env = dict(os.environ, RAGREP_NO_DOTENV='1', RAGREP_SERVICE_TOKEN='neural-fixture',
                   FASTEMBED_CACHE_DIR=str(args.cache.resolve()))
        with open(Path(directory) / 'service.log', 'w+') as log:
            process = subprocess.Popen([str(args.binary), 'service', '--data-dir', directory,
                                        '--ready-json', '--exit-on-stdin-eof'],
                                       stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env)
            try:
                address = json.loads(process.stdout.readline())['address']

                def request(method, path, body=None):
                    data = None if body is None else json.dumps(body).encode()
                    req = urllib.request.Request(address + path, data=data, method=method,
                          headers={'Authorization': 'Bearer neural-fixture', 'Content-Type': 'application/json'})
                    with urllib.request.urlopen(req, timeout=180) as response:
                        return json.load(response)

                request('PUT', '/v1/sources/fixture', {'name': 'CPU neural fixture', 'pluginId': 'records'})
                request('POST', '/v1/records', {'sourceId': 'fixture', 'idempotencyKey': 'seed', 'upsert': [
                    {'id': 'password', 'title': 'Account access', 'content': 'If you forgot your password, choose Reset password on the sign-in screen. We email a recovery link to restore access to your account.'},
                    {'id': 'plants', 'title': 'Botany', 'content': 'Photosynthesis converts sunlight into chemical energy. Green leaves absorb carbon dioxide and release oxygen.'},
                    {'id': 'calendar', 'title': 'Scheduling', 'content': 'The team planning meeting happens every Tuesday at ten in the morning.'}]})
                deadline = time.monotonic() + 120
                while request('GET', '/v1/readiness/fixture')['pending']:
                    if time.monotonic() > deadline:
                        raise RuntimeError('CPU model publication did not complete')
                    time.sleep(0.2)
                result = request('POST', '/v1/search', {'query': 'How can I recover a forgotten login password?', 'mode': 'semantic'})
                assert result['results'][0]['record']['externalId'] == 'password', result
                assert not result['warnings'], result['warnings']
                print('CPU MiniLM ingest + semantic retrieval passed (real model, no provider credentials).')
            except Exception:
                log.flush()
                log.seek(0)
                print(log.read()[-12000:])
                raise
            finally:
                process.stdin.close()
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


if __name__ == '__main__':
    main()
