#!/usr/bin/env python3
"""Compare Gufo's in-process reranker against the original TEI service."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(base, body, path='/rerank'):
    request = Request(base.rstrip('/') + path, json.dumps(body).encode(),
                      {'Content-Type': 'application/json'})
    start = time.perf_counter()
    with urlopen(request, timeout=180) as response:
        result = json.load(response)
    return result, (time.perf_counter() - start) * 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default='http://127.0.0.1:8094')
    parser.add_argument('--candidate', default='http://127.0.0.1:8097')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    cases = [
        ('capital', {'query': 'What is the capital of France?', 'texts': [
            'Paris is the capital of France.', 'Bananas are yellow.',
            'Berlin is the capital of Germany.', 'France is a European country.']}),
        ('unicode', {'query': '日本の首都は？', 'texts': [
            '日本の首都は東京です。', 'The capital of France is Paris.',
            '京都は歴史的な都市です。', '🙂 café naïve résumé\n\tМосква']}),
        ('ragged_batch', {'query': 'How do I prevent a Python dictionary KeyError?',
            'texts': [('Use dictionary.get(key, default) to handle missing keys. ' * (1 + i % 5))
                      if i % 3 == 0 else ('Sort a list with sorted(values). ' * (1 + i % 7))
                      for i in range(35)]}),
        ('truncation', {'query': 'Find the refund policy.', 'texts': [
            'Returns are accepted within thirty days. ' * 1200,
            'The weather forecast is sunny. ' * 1200], 'truncate': True}),
    ]
    evidence = []
    for name, body in cases:
        body.setdefault('truncate', True)
        # Warm both runtimes, then record their next call separately.
        post(args.reference, body)
        post(args.candidate, body)
        reference, reference_ms = post(args.reference, body)
        candidate, candidate_ms = post(args.candidate, body)
        a = {row['index']: row['score'] for row in reference}
        b = {row['index']: row['score'] for row in candidate}
        assert a.keys() == b.keys(), name
        maximum = max(abs(a[i] - b[i]) for i in a)
        assert maximum <= 1e-5, (name, maximum)
        # Tied repeated documents may differ in their final FP32 bit. Compare
        # ranks outside the score tolerance and preserve each returned index.
        order = [row['index'] for row in candidate]
        assert all(a[left] + 1e-5 >= a[right] for left, right in zip(order, order[1:])), name
        evidence.append({'case': name, 'documents': len(a), 'max_score_difference': maximum,
                         'reference_ms': reference_ms, 'candidate_ms': candidate_ms,
                         'reference': reference, 'candidate': candidate})
    single = cases[0][1]
    batch, _ = post(args.candidate, single)
    for row in batch:
        alone, _ = post(args.candidate, {**single, 'texts': [single['texts'][row['index']]]})
        assert abs(alone[0]['score'] - row['score']) <= 1e-5
    with ThreadPoolExecutor(max_workers=4) as pool:
        concurrent = list(pool.map(lambda _: post(args.candidate, single)[0], range(8)))
    assert all(result == batch for result in concurrent)
    jina, _ = post(args.candidate, {'query': single['query'], 'documents': single['texts'],
                                  'top_n': 2, 'model': 'hindsight-ai/hs-rerank-1'}, '/v1/rerank')
    assert len(jina['results']) == 2 and jina['usage']['prompt_tokens'] > 0
    for body, status in [
        ({'query': 'q', 'texts': ['token ' * 9000]}, 400),
        ({'query': 'q', 'documents': [{'image': 'data:image/png;base64,AAAA'}]}, 400),
    ]:
        try:
            post(args.candidate, body)
        except HTTPError as error:
            assert error.code == status
        else:
            raise AssertionError('expected a rejected input')
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'model': 'hindsight-ai/hs-rerank-1',
        'revision': '927f5be31280298a51cf29af8a29cb111ed812c5',
        'cases': evidence, 'packed_vs_alone': 'passed', 'concurrent_requests': 8,
        'jina_top_n_and_usage': 'passed', 'invalid_and_overlong_inputs': 'passed'}, indent=2) + '\n')
    for row in evidence:
        print(f"{row['case']}: max score delta {row['max_score_difference']:.3g}; "
              f"TEI {row['reference_ms']:.1f} ms, Gufo {row['candidate_ms']:.1f} ms")


if __name__ == '__main__':
    main()
