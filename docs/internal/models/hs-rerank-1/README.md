# hs-rerank-1 in-process reranking

The `hs_rerank` extension executes the checkpoint's ONNX graph on CPU inside
Gufo. The LLM server accepts `--rerank-model DIR`; its rerank routes, model
listing and metrics share the LLM listener. The separate `serve rerank`
command also uses this provider. No Python runtime or external inference
service participates in scoring.

## Numerical contract

The checkpoint directory contains `config.json`, `tokenizer.json` and
`onnx/model.onnx`. The tokenizer uses Hugging Face tokenizers 0.22.2, preserving
its pair template and longest-first truncation. A pair is at most 8,192 tokens;
without `truncate`, longer inputs fail. Only text parts and the checkpoint's
own instruction-free framing are accepted. ONNX returns one FP32 logit per
document; a stable sigmoid produces TEI-compatible relevance scores.

The CPU session has 16 intra-op threads, one inter-op thread and no idle
spinning. A request is serialized with other rerank requests; LLM execution
uses its existing scheduler independently. Pairs are grouped by length, with
at most 16 pairs and 8,192 padded tokens per batch. Results are returned in
input order to the HTTP layer, which sorts and applies `top_n`. Cancellation
is checked while waiting for the runner and between tokenization/inference
batches. A single ONNX call is not preempted.

## Qualification

As of November 29, 2026, the cached checkpoint revision is
`927f5be31280298a51cf29af8a29cb111ed812c5`. The production CPU library is the
checksum-pinned Microsoft ONNX Runtime 1.23.2 library in `orca-dev/Dockerfile`.
The distro library was functional but emitted duplicate ONNX schema messages.

`src/models/hs_rerank/functional/compare_tei.py` compares Gufo against the
original TEI CPU service, using synthetic capital, Unicode, 35-document ragged
batch and long/truncated fixtures. It also checks packed versus alone scores,
eight overlapping requests, Jina `top_n` and usage, unsupported media and
untruncated overlong rejection. All pass; the maximum absolute score
difference is below 1e-9. The original and intermediate tuning runs are retained
beside the final evidence under `artifacts/`.

| Fixture | TEI wall time | Gufo wall time |
| --- | --- | --- |
| Capital | 36.0 ms | 23.0 ms |
| Unicode | 23.6 ms | 14.1 ms |
| Ragged batch | 242.3 ms | 141.6 ms |
| Long/truncated | 7,190.0 ms | 6,908.8 ms |

These are individual warmed calls on the same host, not a throughput guarantee.
The recorded final run is
[the 16-thread comparison](artifacts/native-vs-tei-20261129-sixteen-threads.json).
The Rust bridge's tests cover pair framing, truncation, invalid UTF-8, length
limits and handle lifecycle. HTTP tests cover both model capabilities and
both metric families on one server.
