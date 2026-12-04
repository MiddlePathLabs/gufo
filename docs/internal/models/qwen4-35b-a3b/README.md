# Qwen4 35B-A3B implementation notes

Developer detail behind the [public model page](../../../models/qwen4-35b-a3b.md).
[Benchmarks](BENCHMARKS.md) · [Quality](QUALITY.md) · [Experiments](EXPERIMENTS.md)

Qwen4-35B-A3B ships as a `qwen4exp` GGUF, the architecture of
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/README.md). Its engine in
`src/models/qwen4_35b_a3b` started as a copy of Flash-Next's, generalized to
this model's shapes and formats; the two extensions share no code, and each
probe claims only its own width. Supported target:
`unsloth/Qwen4-35B-A3B-GGUF` **UD-Q4_K_XL** (two shards), revision
`85a51187d937`, with its shared Q8_0 MTP block and BF16 vision projector.
The shapes against Flash-Next's (`Config::Profile()`):

| | Flash-Next | Qwen4-35B-A3B |
| --- | ---: | ---: |
| Trunk layers | 48 | 40 |
| Hidden width | 2560 | 2048 |
| HC rank | 320 | 256 |
| Query heads (2 KV heads, 256 wide) | 24 | 16 |
| Gated DeltaNet value heads (16 key heads, 128 wide) | 48 | 32 |
| Experts, routed per token | 512, 10 | 256, 8 |
| Expert and shared-expert FF | 640 | 512 |
| PLE head width | 160 | 128 |

Attention, indexer, DeltaNet head and PLE n-gram shapes are the same.

## Loading

- The converter writes `hc_*_down_inject`, `attn_qkv_gate` and
  `ssm_beta_alpha` as one weight each, `[down | inject]`, `[qkv | gate]` and
  `[beta | alpha]` (llama.cpp `conversion/qwen4exp.py`). The binder slices
  their rows, so the uploader and kernels see the separate tensors.
- The Unsloth mix uses formats the HIP kernels do not decode. The upload
  re-encodes them on the host, in parallel:
  - IQ4_NL `token_embd` → Q8_0 (exact; same blocks and scale, int8 code book);
  - Q6_K `ffn_down_exps` of layers 16–39 → Q8_0;
  - F16 `ple_conv1d` → F32.
- The Q6_K output head is kept as stored: every head row runs
  `qfn_mmq_q6_K_dense_vec_preq` in launches of up to eight rows, so a row's
  logits do not depend on the batch width. A Q8_0 re-encoding of it feeds
  only the MTP draft-vocabulary tables.

## Chat protocol

Qwen4 is trained on `encoding_qwen4.py`, not the Qwen3.8 template.
`QwenChatDialect::kQwen4` follows the encoder:
- a reasoning-effort system turn (`low`, `high`, `xhigh`, `off`);
- system and `tool` turns in place, and tool results reordered by `tool_call_id`;
- tight `<think>…</think>` blocks;
- every data segment tokenized on its own, without NFC; a pre-token that is a vocabulary entry stays one token (tiktoken, `ignore_merges`).

The goldens in `tests/fixtures/chat_template_hf_goldens.json` (`qwen4`) come
from the official encoder and `tiktoken.model` through
`tools/qwen-flash/qwen4_chat_goldens.py`. They pin rendered bytes, and the
token ids too when `GUFO_QWEN4_GGUF` points at the GGUF.

## Runtime residual projection

Qwen4 carries Flash-Next's
[runtime residual projection](../qwen3.8-flash-next/README.md#runtime-residual-projection)
unchanged: the same `--projection-vector`, `--projection-layers` and
`--projection-default-on` serve options, the same per-request
`"projection": true` opt-in read from device control state, and the same
cache-identity rules (the request's projection state in every prompt-cache
identity; the vector's fingerprint and steered range in the disk-cache
compatibility identity). Each hyper-connection stream is updated as
`h <- h - s * (h . v) * v` at the FFN/MoE combine boundary of the steered
layers, between the residual write and the next mixer's grouped norm, in the
plain, Q8, batch and fused decode-mixer combines alike.

A vector must carry 2048-wide `direction.N` tensors for layers `1..39`; a
Flash-Next vector (2560 wide) is rejected at load. The direction table is
one `[40][2048]` F32 device buffer (320 KiB). Projection off is bitwise
identical to a server without the option (`qwen4_35b_a3b_projection_gate`
gate 0, with the weights).

No Qwen4 direction is published with this model; any vector must be derived
and measured for it. Its effect, including on safety behavior and factual
reliability, depends on the direction being meaningful for these weights.
