#!/usr/bin/env python3
"""Convert an Inkling 2 Mini attention-writer LoRA into a runtime projection
GGUF for `gufo serve llm --projection-vector`.

The input is a PEFT LoRA (safetensors, F32) on `model.llm.layers.N.attn.wo_ud`
whose update is a projection edit of the writer: `B = -s Q` with an
orthonormal basis `Q [2304, R]` and `A = Q^T W`, so `W + B A = (I - s Q Q^T)
W` (OpenUncensored Inkling-2-Mini-Uncensored-LoRA: R = 2, s = 2.5 or 4).
Only `B` is used: each output tensor `projection.attn.N` holds the R columns
of `-B` (`ne = [2304, R]`); Gufo reads each column's norm back as its scale
`s` and applies `y - s Q Q^T y` to the writer output at runtime, on the
GGUF's own writer weights. `A` is checked against nothing here: it depends on
the BF16 base weights, which the runtime never needs.

The script refuses a LoRA whose `B` columns are not orthogonal with equal
norms (not a projection edit), unless `--allow-general` is given.

    python3 -I tools/inkling2/convert_projection.py adapter_model.safetensors \
        inkling2-projection.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

_MODULE = re.compile(r"(?:^|\.)llm\.layers\.(\d+)\.attn\.wo_ud\.lora_B\.weight$")
_GGUF_MAGIC = 0x46554747
_GGUF_VERSION = 3
_TYPE_STRING = 8
_GGML_F32 = 0
_ALIGN = 32
_HIDDEN = 2304
_MAX_RANK = 4


def read_safetensors(path: Path):
    raw = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + header_len])
    base = 8 + header_len
    header.pop("__metadata__", None)
    tensors = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise SystemExit(f"{name}: expected F32, got {info['dtype']}")
        start, end = info["data_offsets"]
        tensors[name] = np.frombuffer(raw[base + start:base + end],
                                      dtype="<f4").reshape(info["shape"])
    return tensors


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
    parser.add_argument("--source", default="",
                        help="provenance recorded as projection.source")
    parser.add_argument("--allow-general", action="store_true",
                        help="accept B columns that are not an orthogonal "
                        "equal-norm basis (served as I - V S V^T)")
    args = parser.parse_args()

    tensors = read_safetensors(args.input)
    out: list[tuple[str, np.ndarray]] = []
    for name in sorted(tensors):
        match = _MODULE.search(name)
        if match is None:
            continue
        layer = int(match.group(1))
        b = tensors[name].astype(np.float64)
        if b.ndim != 2 or b.shape[0] != _HIDDEN or not 1 <= b.shape[1] <= _MAX_RANK:
            raise SystemExit(f"{name}: expected [{_HIDDEN}, R<={_MAX_RANK}], "
                             f"got {list(b.shape)}")
        cols = -b.T  # [R][hidden]: s_k * q_k
        norms = np.linalg.norm(cols, axis=1)
        if not np.all(np.isfinite(norms)) or np.any(norms == 0):
            raise SystemExit(f"{name}: zero or non-finite column")
        unit = cols / norms[:, None]
        gram = unit @ unit.T
        off = np.abs(gram - np.eye(len(norms))).max()
        spread = (norms.max() - norms.min()) / norms.max()
        if (off > 1e-4 or spread > 1e-4) and not args.allow_general:
            raise SystemExit(
                f"{name}: not a projection edit (max |Q^T Q - I| {off:.2e}, "
                f"scale spread {spread:.2e}); pass --allow-general")
        print(f"layer {layer:2d}: rank {len(norms)}, scale {norms.mean():.6f}, "
              f"|Q^T Q - I| {off:.1e}", file=sys.stderr)
        out.append((f"projection.attn.{layer}", cols.astype(np.float32)))
    if not out:
        raise SystemExit("no model.llm.layers.N.attn.wo_ud lora_B tensors found")
    out.sort(key=lambda item: int(item[0].rsplit(".", 1)[1]))
    write_gguf(args.output, {
        "general.architecture": "projection",
        "projection.model_hint": "inkling2",
        "projection.site": "attn_output",
        "projection.source": args.source,
    }, out)
    print(f"wrote {len(out)} layers to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
