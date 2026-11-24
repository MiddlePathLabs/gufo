# Cache

Gufo keeps the work it did for one request so that the next request in the
same conversation only pays for what's new. This page explains what is reused,
what breaks reuse, and how to size the cache in RAM and on disk.

## Why it matters

A coding agent resends the whole conversation on every turn and adds a few
hundred tokens at the end. Without reuse, each turn processes everything
again. As of October 2026, on Strix Halo, the second turn of a long
conversation took:

| Model | Prompt | From scratch | Reused |
| --- | ---: | ---: | ---: |
| Qwen3.8 27B | 101,545 tokens | 280.4 s | 2.4 s |
| Qwen3.8 Flash-Next | 203,047 tokens | 184.4 s | 0.7 s |

![The second request restores the shared prefix and prefills only its new turn.](figures/cache-reuse.svg)

*Figure 1. A repeated prefix is restored, not recomputed.*

## How reuse works

Processing a prompt, **prefill**, leaves the model in a state that depends on
every token so far. Gufo keeps that state at **checkpoints**: positions in a
conversation it can resume from. A new request resumes from the longest
checkpoint whose tokens are an exact prefix of its prompt, then prefills only
the rest.

Exact means exact. Hybrid models such as Qwen3.8 carry recurrent state that
can't be cut back to an earlier token, so a checkpoint helps only if the new
prompt contains all of its tokens unchanged. If you edit a message in the
middle of a conversation, Gufo resumes from the last checkpoint before the
edit, which may be the start.

The cheapest case is continuing the previous turn: the session that answered
it still holds its state, including the tokens it generated, so nothing needs
restoring. Gufo also keeps checkpoints at other positions, such as the end of
a shared system prompt, so different conversations that start the same way
share that work.

When several requests that share a long prefix arrive together, such as
subagents with one system prompt, the later ones wait for the first to
process the shared part and then reuse it, instead of all computing it at
once.

## What breaks reuse

Anything that changes earlier tokens of the prompt:

- adding, removing or reordering **tools**;
- a **system prompt** that changes, for example because it holds the time or
  the working directory;
- a different **response schema**;
- changing, removing or moving an earlier **image** (appending one is fine);
- a different **reasoning effort**, which is part of the prompt.

Sampling settings, `max_tokens`, `stop` and streaming don't affect reuse.

Clients usually drop the model's reasoning when they send the conversation
back. Gufo expects this and keeps a checkpoint before each answer, so the next
turn still reuses everything up to it.

## RAM

The cache lives in host RAM. By default it takes half of the RAM available
when the model loads, up to 32 GiB, and always leaves 4 GiB for the system.

```sh
gufo serve llm --model "$MODEL" --cache-ram-bytes 17179869184   # 16 GiB
```

`--cache-ram-bytes` takes a byte count; `0` means automatic and `off` turns the
RAM cache off. When the cache is full, Gufo drops the checkpoints it ranks as
least useful; the [cache reference](internal/cache.md#what-gets-retained)
describes the order. More RAM keeps more conversations warm; the startup log
reports the budget it settled on.

To let the cache use all free RAM except what you keep for the system, set
`--cache-ram-reserve-bytes`:

```sh
gufo serve llm --model "$MODEL" --cache-ram-reserve-bytes 8589934592   # leave 8 GiB
```

With a reserve set, the automatic budget is the RAM available at load minus
the reserve, without the 32 GiB cap. When other processes later push available
RAM below the reserve, the cache gives memory back until it recovers.

In a container with a memory limit, the cache is budgeted against the room
under the limit, and session state against the GPU memory it uses, unless
the kernel charges GPU memory to the container.

A checkpoint that can't fit in the RAM budget is kept on disk only, or not at
all without `--cache-disk`. Size an explicit `--cache-ram-bytes` to at least
the model's state per token times your longest conversation, plus about 10%:
[Qwen3.8 Flash-Next](models/qwen3.8-flash-next.md#long-context) with MTP
needs about 7 GiB for 262,144 tokens before that headroom. When an explicit
budget can't hold the whole context (`--context`, or the model's native
context), the server warns at startup with `event=ram_budget_below_context`
and the `covered_tokens` it can hold.

## Disk

`--cache-disk DIR` adds a second tier that survives restarts and holds
checkpoints that no longer fit in RAM. It's off by default.

```sh
gufo serve llm --model "$MODEL" \
  --cache-disk /var/cache/gufo/qwen --cache-disk-bytes 68719476736   # 64 GiB
```

- `--cache-disk-bytes` caps the directory, 8 GiB by default. Under pressure,
  superseded history leaves before conversation frontiers; access recency
  includes each checkpoint's descendants.
- `--cache-disk-max-age` removes checkpoints that haven't been stored or
  restored for that long, at startup and while the server is idle. It takes a
  whole number followed by `s`, `m`, `h` or `d`, such as `24h`; by default
  checkpoints stay until the space is needed. Checkpoints in RAM don't expire.
- One server owns a directory; a second server pointed at it fails at startup.
  Give each server its own.
- Finished requests retain their exact executed frontier when the budgets
  allow it, including generated tokens. The disk tier writes that frontier
  during idle work so it can survive RAM eviction and restarts.
- Two recent covered turn ends stay eligible as edit fallbacks. Full budgets
  or a full write queue can still leave you with an earlier checkpoint.

As of October 2026, restoring a 24,866-token prompt from disk after a restart
took 1.8 s, against about 50 s from scratch.

## Per-request controls

| Field | Effect |
| --- | --- |
| `cache_prompt: false` | Don't reuse a checkpoint for this request. Its result can still be kept. |
| `cache_persist: false` | Keep this request's checkpoints in RAM only, never on disk. |
| `cache_capture: false` | Reuse matching checkpoints, but keep nothing new from this request in RAM or on disk. When memory is short, it can use up another conversation's in-memory state. |
| `cache_keep: "name"` | Pin the state where this reply ends under a name (default TTL 1 hour). |
| `cache_keep_ttl: 3600` | TTL in seconds for `cache_keep`, 1 to 86400. |
| `cache_from: "name"` | Prefer that named checkpoint as this request's restore point. |

`cache_prompt`, `cache_persist` and `cache_capture` work on
`/v1/chat/completions`, `/v1/responses`, `/v1/completions` and `/completion`.
Named handles are on
`/v1/chat/completions`; a non-streaming response returns
`X-Gufo-Cache-Handle: name`, or `X-Gufo-Cache-Handle-Error` when no resident
checkpoint was retained (expected with `cache_capture: false`).
`cache_keep` captures the reply-end frontier even
when other requests are running; `usage.gufo.cache_handle_scope` reports
`reply-end`, or `prompt-boundary` when the capture was refused and only the
shallower prompt checkpoint was pinned. Handles point at an existing
checkpoint and add no payload copy. A handle pins its record against pressure
until its TTL expires, it is released or the server restarts. The server holds
at most 64 names and evicts the earliest expiry first. All handles together pin
at most half the RAM cache budget; a keep that would pass it returns
`X-Gufo-Cache-Handle-Error`, so a deep checkpoint needs a large enough
`--cache-ram-bytes`.

The reply end includes the reply's reasoning. A later prompt extends it only
if it replays that reasoning, as `--preserve-thinking on` does; otherwise
`cache_from` reports `not_prefix` and the request restores the prompt
boundary instead.

`cache_from` is advisory about *placement*, never about *state*: when the
named checkpoint is not an exact prefix of this prompt, the request runs from
the ordinary deepest-prefix checkpoint (or cold) and
`usage.gufo.cache_from_status` reports `not_prefix`, `missing`, `fallback` or
`failed` instead of claiming the branch was used. A reported `used` means the
named checkpoint is exactly the state that was restored.

List and release handles without a request:

```sh
curl http://127.0.0.1:8080/v1/cache/handles
curl -X POST http://127.0.0.1:8080/v1/cache/handles/release \
  -H 'content-type: application/json' -d '{"name":"agent-a"}'
```

The listing reports each name, checkpoint id, token boundary, remaining TTL,
and the pinned and budget byte totals.

> **Warning:** Like the rest of the server, these endpoints have no
> authentication. Any client that can reach the port can list, use and release
> every handle, and can pin up to half the RAM cache for a day.

## Checking reuse

Each response reports how much was reused: `timings.cache_n` tokens came from
the cache and `timings.prompt_n` were processed. In Prometheus,
`llamacpp:prompt_tokens_cached_total` adds them up.

When `cache_n` is lower than you expect, start the server with
`--log-level debug`: each skipped checkpoint is logged with the reason it
didn't match. The [cache reference](internal/cache.md) explains every log line
and the design behind the cache.
