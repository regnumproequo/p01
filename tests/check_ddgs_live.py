"""Explicit opt-in DDGS smoke check; never loads Jarvis, Ollama or audio.

Run with the project .venv Python and --live. At most two DDGS calls,
one text and one news, each using a public query and a single provider.
"""
import argparse
import importlib.metadata
import json
import sys
import time

from ddgs import DDGS
from ddgs.engines import ENGINES


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Allow public search requests')
    parser.add_argument('--kind', choices=('both', 'text', 'news'), default='both')
    args = parser.parse_args()
    print('Python:', sys.executable)
    print('ddgs:', importlib.metadata.version('ddgs'))
    if not args.live:
        print('Import verified. Pass --live to test network retrieval.')
        return 0
    failures = 0
    for method, query, limit, backend in (
        ('text', 'Python programming official documentation', None, 'yahoo'),
        ('news', 'quantum computing', 'm', 'bing'),
    ):
        if args.kind not in ('both', method):
            continue
        started = time.monotonic()
        try:
            if backend not in ENGINES[method]:
                raise RuntimeError('Configured DDGS provider unavailable')
            with DDGS(timeout=8, verify=True) as search:
                results = getattr(search, method)(query, max_results=5, page=1,
                                                  backend=backend, timelimit=limit)
            assert isinstance(results, list) and 0 < len(results) <= 5
            assert all(isinstance(r, dict) and r.get('title') and r.get('body')
                       and (r.get('href') or r.get('url')) for r in results)
            print(json.dumps({'method': method, 'backend': backend, 'ok': True, 'count': len(results),
                              'seconds': round(time.monotonic() - started, 2),
                              'fields': sorted(results[0]),
                              'dated_results': sum(bool(r.get('date')) for r in results)},
                             ensure_ascii=True), flush=True)
        except Exception as exc:
            failures += 1
            print(json.dumps({'method': method, 'ok': False,
                              'seconds': round(time.monotonic() - started, 2),
                              'error_type': type(exc).__name__, 'error': str(exc)[:400]},
                             ensure_ascii=True), flush=True)
    return bool(failures)


if __name__ == '__main__':
    raise SystemExit(main())
