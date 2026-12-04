#!/usr/bin/env python3
"""Convert a writer-level weight edit (safetensors) into a Qwen4-35B-A3B
writer projection GGUF for `gufo serve llm --projection-vector`.

The input is the `edit.safetensors` OpenUncensored publishes with
Qwen4-35B-A3B-Uncensored: for every edited tensor `<name>.B` (F32
`[hidden, rank]`, the basis) and `<name>.s` (F32 `[1]`, the strength) of the
edit `W' = W - s B B^T W` on the output dimension. The edited tensors are the
residual writers of a layer: `linear_attn.out_proj.weight` or
`self_attn.o_proj.weight` (the mixer site), and
`mlp.shared_expert.down_proj.weight` with `mlp.experts.down_proj` (the FFN
site). Gufo applies the FFN site to the combined MoE output, so the shared
and routed entries of a layer must carry the same basis and strength; the
converter refuses a file where they differ.

Output tensors: `projection.{mixer,ffn}.N` F32 `[rank][hidden]` (the basis
columns as rows) and `projection.{mixer,ffn}.N.scale` F32 `[1]`.

    python3 tools/qwen4/convert_projection.py edit.safetensors \
        qwen4-openuncensored-writer.gguf
"""
from __future__ import annotations

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

_ENTRY = re.compile(
    r"(?:^|\.)layers\.(\d+)\.(linear_attn\.out_proj\.weight|"
    r"self_attn\.o_proj\.weight|mlp\.shared_expert\.down_proj\.weight|"
    r"mlp\.experts\.down_proj)\.(B|s)$")
_SITE = {
    "linear_attn.out_proj.weight": "mixer",
    "self_attn.o_proj.weight": "mixer",
    "mlp.shared_expert.down_proj.weight": "shared",
    "mlp.experts.down_proj": "routed",
}
_MAX_RANK = 2
_GGUF_MAGIC = 0x46554747
_GGUF_VERSION = 3
_TYPE_STRING = 8
_TYPE_UINT32 = 4
_GGML_F32 = 0
_ALIGN = 32


def read_safetensors(path: Path):
    raw = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8:8 + header_len])
    base = 8 + header_len
    meta = header.pop("__metadata__", {}) or {}
    tensors = {}
    for name, info in header.items():
        if info["dtype"] != "F32":
            raise SystemExit(f"{name}: expected F32, got {info['dtype']}")
        start, end = info["data_offsets"]
        tensors[name] = np.frombuffer(raw[base + start:base + end],
                                      dtype="<f4").reshape(info["shape"])
    return tensors, meta


def gguf_string(value: str) -> bytes:
    data = value.encode()
    return struct.pack("<Q", len(data)) + data


def write_gguf(path: Path, metadata: dict[str, object],
               tensors: list[tuple[str, np.ndarray]]) -> None:
    out = bytearray()
    out += struct.pack("<IIQQ", _GGUF_MAGIC, _GGUF_VERSION, len(tensors),
                       len(metadata))
    for key, value in metadata.items():
        out += gguf_string(key)
        if isinstance(value, str):
            out += struct.pack("<I", _TYPE_STRING) + gguf_string(value)
        else:
            out += struct.pack("<II", _TYPE_UINT32, int(value))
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
        data = array.astype("<f4").tobytes()
        out += data + b"\0" * (-len(data) % _ALIGN)
    path.write_bytes(out)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model-hint", default="qwen4exp",
                        help="general.architecture the file is meant for")
    parser.add_argument("--hidden", type=int, default=2048)
    args = parser.parse_args()

    tensors, meta = read_safetensors(args.input)
    # entries[(layer, site)] = {"B": array, "s": float}
    entries: dict[tuple[int, str], dict[str, object]] = {}
    for name, value in tensors.items():
        match = _ENTRY.search(name)
        if match is None:
            raise SystemExit(f"{name}: not a Qwen4 residual-writer edit entry")
        layer, module, part = int(match.group(1)), match.group(2), match.group(3)
        slot = entries.setdefault((layer, _SITE[module]), {})
        if part in slot:
            raise SystemExit(f"{name}: layer {layer} {_SITE[module]} claimed "
                             "twice")
        slot[part] = value
    out: list[tuple[str, np.ndarray]] = []
    layers = sorted({layer for layer, _ in entries})
    for layer in layers:
        sites = {}
        for site in ("mixer", "shared", "routed"):
            slot = entries.get((layer, site))
            if slot is None:
                continue
            if "B" not in slot or "s" not in slot:
                raise SystemExit(f"layer {layer} {site}: needs both B and s")
            basis = np.asarray(slot["B"], dtype=np.float32)
            strength = np.asarray(slot["s"], dtype=np.float32).reshape(-1)
            if (basis.ndim != 2 or basis.shape[0] != args.hidden or
                    not 1 <= basis.shape[1] <= _MAX_RANK or
                    strength.size != 1):
                raise SystemExit(f"layer {layer} {site}: B must be "
                                 f"[{args.hidden}, rank<={_MAX_RANK}] and s "
                                 f"one value (got {basis.shape}, "
                                 f"{strength.shape})")
            if not (np.isfinite(basis).all() and np.isfinite(strength).all()):
                raise SystemExit(f"layer {layer} {site}: non-finite values")
            sites[site] = (basis, float(strength[0]))
        ffn = [sites[s] for s in ("shared", "routed") if s in sites]
        if len(ffn) == 2 and not (np.array_equal(ffn[0][0], ffn[1][0]) and
                                  ffn[0][1] == ffn[1][1]):
            raise SystemExit(
                f"layer {layer}: shared and routed down_proj edits differ; "
                "Gufo projects the combined MoE output with one basis")
        if len(ffn) == 1:
            which = "shared" if "shared" in sites else "routed"
            raise SystemExit(
                f"layer {layer}: only the {which} down_proj is edited; Gufo "
                "projects the combined MoE output and cannot edit one alone")
        for site, entry in (("mixer", sites.get("mixer")),
                            ("ffn", ffn[0] if ffn else None)):
            if entry is None:
                continue
            basis, strength = entry
            gram = basis.astype(np.float64).T @ basis.astype(np.float64)
            skew = np.abs(gram - np.eye(gram.shape[0])).max()
            if skew > 1e-3:
                print(f"warning: layer {layer} {site} basis is not "
                      f"orthonormal (max |B^T B - I| = {skew:.2e})",
                      file=sys.stderr)
            out.append((f"projection.{site}.{layer}",
                        np.ascontiguousarray(basis.T)))
            out.append((f"projection.{site}.{layer}.scale",
                        np.array([strength], dtype=np.float32)))
    if not out:
        raise SystemExit("no residual-writer edits found")
    metadata: dict[str, object] = {
        "general.architecture": "projection",
        "projection.kind": "writer",
        "projection.model_hint": args.model_hint,
        "projection.rank": max(a.shape[0] for n, a in out
                               if not n.endswith(".scale")),
        "projection.source_description": str(meta.get("description", "")),
    }
    write_gguf(args.output, metadata, out)
    writers = sum(1 for n, _ in out if not n.endswith(".scale"))
    print(f"wrote {writers} writers (layers {layers[0]}..{layers[-1]}) "
          f"from {len(tensors) // 2} edited tensors to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
