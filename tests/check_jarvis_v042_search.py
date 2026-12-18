"""Opt-in live validation of notebook search definitions; no models/audio/cells.

Run with --live to permit two fixed public queries through the v0.4.2 adapter.
"""
import argparse
import json
import sys
import time

from ddgs import DDGS
from ddgs.engines import ENGINES
from test_jarvis_v042_notebook import load


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true')
    args = parser.parse_args()
    if not args.live:
        print('No requests made. Pass --live to run two public searches.')
        return
    sys.stdout.reconfigure(encoding='utf-8')
    ns = load()
    ns.update(DDGS=DDGS, DDGS_ENGINES=ENGINES)
    for query, kind, freshness in (('Python official documentation', 'web', ''),
                                    ('politics today', 'news', 'pd')):
        started = time.monotonic()
        result = ns['jarvis_web_search'](query, freshness, kind)
        ns['jarvis_print_search_sources'](result)
        print(json.dumps({'query': query, 'ok': result['ok'], 'count': len(result['results']),
                          'error': result.get('error'), 'coverage': result.get('coverage'),
                          'seconds': round(time.monotonic() - started, 2)}, ensure_ascii=True))


if __name__ == '__main__':
    main()
