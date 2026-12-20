#!/usr/bin/env python3
"""Convert a NemoChonk Nano writer edit into a runtime projection GGUF for
`gufo serve llm --projection-vector`.

The input is a per-block basis file of a directional-ablation edit
`W' = W - B diag(s) B^T W` applied to every dense residual writer of a block
(the mixer's `attn_output` and the FFN's `ffn_down`, `ffn_down_shexp` and
`ffn_latent_up`). Two layouts are read:

- OpenUncensored's `abliteration_edit.safetensors`: `B.<block>` [3072, R] and
  `s.<block>` [R], keyed by block (the mixers of `hybrid_layer_pattern`,
  which is also Gufo's `blk.N`).
- `layers.<N>.basis` [3072, R] and `layers.<N>.strength` [R], keyed by the
  checkpoint layer index; pass `--params params.json` to map each layer to
  its block.

Every writer of a block reaches the residual streams through the block's two
branch outputs (each written into all three streams with scalar weights), so
the edit equals subtracting `B diag(s) B^T y` from each branch output `y`.
Each output block gets `projection.mixer.N` and `projection.ffn.N`, both
`ne = [3072, R]`: column k is `s_k * b_k`. Gufo reads each column's norm back
as its scale and serves the edit on the GGUF's own weights.

The script refuses a basis whose columns are not orthonormal unless
`--allow-general` is given.

    python3 -I tools/nemochonk/convert_projection.py \
        abliteration_edit.safetensors nemochonk-projection.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

_BLOCK = re.compile(r"^B\.(\d+)$")
_LAYER = re.compile(r"^layers\.(\d+)\.basis$")
_GGUF_MAGIC = 0x46554747
_GGUF_VERSION = 3
_TYPE_STRING = 8
_GGML_F32 = 0
_ALIGN = 32
_HIDDEN = 3072
_MAX_RANK = 4


def read_safetensors(path: Path):
    raw = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + header_len])
    meta = header.pop("__metadata__", None) or {}
    base = 8 + header_len
    tensors = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise SystemExit(f"{name}: expected F32, got {info['dtype']}")
        start, end = info["data_offsets"]
        tensors[name] = np.frombuffer(raw[base + start:base + end],
                                      dtype="<f4").reshape(info["shape"])
    return tensors, meta


def layer_to_block(params: Path) -> dict[int, int]:
    """Checkpoint layer index -> block, from params.json's
    hybrid_layer_pattern: each mixer (M or *) opens a block, an FFN (E or -)
    belongs to the block of the mixer before it."""
    pattern = json.loads(params.read_text())["hybrid_layer_pattern"]
    mapping: dict[int, int] = {}
    block = -1
    for layer, kind in enumerate(pattern):
        if kind in "M*":
            block += 1
        elif kind not in "E-":
            raise SystemExit(f"params: unknown layer kind {kind!r}")
        if block < 0:
            raise SystemExit("params: the pattern starts with an FFN")
        mapping[layer] = block
    return mapping


def gguf_string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path: Path, metadata: dict[str, str],
               tensors: list[tuple[str, np.ndarray]]) -> None:
    out = bytearray()
    out += struct.pack("<IIQQ", _GGUF_MAGIC, _GGUF_VERSION, len(tensors),
                       len(metadata))
    for key, value in metadata.items():
        out += gguf_string(key) + struct.pack("<I", _TYPE_STRING)
        out += gguf_string(value)
    offset = 0
    for name, array in tensors:
        out += gguf_string(name)
        out += struct.pack("<I", array.ndim)
        for dim in reversed(array.shape):
            out += struct.pack("<Q", dim)
        out += struct.pack("<IQ", _GGML_F32, offset)
        offset += (array.nbytes + _ALIGN - 1) // _ALIGN * _ALIGN
    out += b"\0" * (-len(out) % _ALIGN)
    for _, array in tensors:
        data = np.ascontiguousarray(array, dtype="<f4").tobytes()
        out += data + b"\0" * (-len(data) % _ALIGN)
    path.write_bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--params", type=Path,
                        help="params.json, for files keyed by checkpoint layer")
    parser.add_argument("--source", default="",
                        help="provenance recorded as projection.source")
    parser.add_argument("--allow-general", action="store_true",
                        help="accept a basis that is not orthonormal "
                        "(served as I - V S V^T)")
    args = parser.parse_args()

    tensors, meta = read_safetensors(args.input)
    entries: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    mapping = layer_to_block(args.params) if args.params else None
    for name in tensors:
        if (m := _BLOCK.match(name)) is not None:
            block = int(m.group(1))
            basis, scale = tensors[name], tensors.get(f"s.{block}")
        elif (m := _LAYER.match(name)) is not None:
            if mapping is None:
                raise SystemExit(f"{name}: keyed by checkpoint layer; "
                                 "pass --params params.json")
            layer = int(m.group(1))
            block = mapping[layer]
            basis = tensors[name]
            scale = tensors.get(f"layers.{layer}.strength")
        else:
            continue
        if scale is None:
            raise SystemExit(f"{name}: no strength tensor")
        if block in entries:
            raise SystemExit(f"block {block} appears twice")
        entries[block] = (basis.astype(np.float64), scale.astype(np.float64))
    if not entries:
        raise SystemExit("no B.<block> or layers.<N>.basis tensors found")

    out: list[tuple[str, np.ndarray]] = []
    for block in sorted(entries):
        basis, scale = entries[block]
        if (basis.ndim != 2 or basis.shape[0] != _HIDDEN or
                not 1 <= basis.shape[1] <= _MAX_RANK or
                scale.shape != (basis.shape[1],)):
            raise SystemExit(f"block {block}: expected B [{_HIDDEN}, R<="
                             f"{_MAX_RANK}] and s [R], got "
                             f"{list(basis.shape)} and {list(scale.shape)}")
        if not (np.all(np.isfinite(basis)) and np.all(np.isfinite(scale))):
            raise SystemExit(f"block {block}: non-finite values")
        if np.any(scale <= 0):
            raise SystemExit(f"block {block}: strengths must be positive")
        off = np.abs(basis.T @ basis - np.eye(basis.shape[1])).max()
        if off > 1e-4 and not args.allow_general:
            raise SystemExit(f"block {block}: basis not orthonormal "
                             f"(max |B^T B - I| {off:.2e}); "
                             "pass --allow-general")
        cols = (basis * scale[None, :]).T  # [R][hidden]: s_k * b_k
        print(f"block {block:2d}: rank {len(scale)}, scales "
              f"{np.array2string(scale, precision=4)}, |B^T B - I| {off:.1e}",
              file=sys.stderr)
        for site in ("mixer", "ffn"):
            out.append((f"projection.{site}.{block}", cols.astype(np.float32)))
    source = args.source or ";".join(f"{k}={v}" for k, v in sorted(meta.items())
                                     if k in ("basis", "blocks", "strength"))
    write_gguf(args.output, {
        "general.architecture": "projection",
        "projection.model_hint": "nemochonk",
        "projection.site": "branch_output",
        "projection.source": source,
    }, out)
    print(f"wrote {len(entries)} blocks to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
