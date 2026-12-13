#!/usr/bin/env python3
"""Convert the Qwen4 PLE embedding table from local safetensors to a .qv sidecar."""

import argparse
import fcntl
import json
from pathlib import Path
import re
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qv_blobs
import qv_format as qv
from qwen4_checkpoint import ConversionOutput, open_local_shard, stage_checkpoint


def read_vector(open_shard, weights, name):
    with open_shard(weights[name]) as source:
        values = source.get_tensor(name)
    if values.ndim != 1 or values.dtype != torch.int64:
        raise ValueError(f"{name}: expected an int64 vector")
    return values.tolist()


def convert(checkpoint, output, bits, device, chunk_rows, open_shard=None, source=None, read_int64=None, group=qv.GROUP):
    if open_shard is None:
        open_shard = lambda name: open_local_shard(checkpoint, name)
    config = json.loads((checkpoint / "config.json").read_text())["text_config"]
    if config["model_type"] != "qwen4_moe_text":
        raise ValueError("expected a Qwen4 MoE checkpoint")
    weights = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    keys = [name for name in weights if name.endswith(".ple_embedding.layer_multipliers")]
    if len(keys) != 1:
        raise ValueError("expected exactly one Qwen4 n-gram table")
    prefix = keys[0].removesuffix("layer_multipliers")
    def read_metadata(name):
        if read_int64 is not None:
            return read_int64(name, weights[name])
        return read_vector(open_shard, weights, name)

    multipliers = read_metadata(keys[0])
    sizes = read_metadata(prefix + "ngram_heads_vocab_sizes")
    offsets = read_metadata(prefix + "ngram_heads_offsets")
    head_count = (config["ngram_size"] - 1) * config["heads_per_ngram"]
    width = config["ple_embed_dim"] // head_count
    if len(multipliers) != config["ngram_size"] or len(sizes) != head_count or len(offsets) != head_count:
        raise ValueError("n-gram metadata does not match the Qwen4 config")
    if width * head_count != config["ple_embed_dim"] or width % group:
        raise ValueError("n-gram row width is incompatible with Q-Volta quantization")

    used_rows = 0
    for size, offset in zip(sizes, offsets):
        if size <= 0 or offset != used_rows:
            raise ValueError("invalid n-gram head range")
        used_rows += size

    pattern = re.compile(re.escape(prefix) + r"ngram_embedding\.shard_(\d+)\.weight")
    shards = sorted(
        (int(match[1]), name) for name in weights if (match := pattern.fullmatch(name))
    )
    if [number for number, _ in shards] != list(range(config["split_ngram_parts"])):
        raise ValueError("incomplete Qwen4 n-gram shards")

    def write_shards(writer, state, commit):
        row_starts = state.get("row_starts", [])
        total_rows = state.get("total_rows", 0)
        start_shard = state.get("next_shard", 0)
        for number, name in shards:
            if number < start_shard:
                continue
            with open_shard(weights[name]) as shard:
                tensor = shard.get_slice(name)
                count, columns = tensor.get_shape()
                if count <= 0 or columns != width or tensor.get_dtype() != "BF16":
                    raise ValueError(f"{name}: unexpected n-gram tensor shape or dtype")
                for start in range(0, count, chunk_rows):
                    end = min(start + chunk_rows, count)
                    matrix = tensor[start:end].to(device=device, dtype=torch.float32)
                    codes, scale, minimum = qv.quantize_rtn(matrix, bits, group=group)
                    metadata = torch.stack((scale, minimum), dim=-1)
                    writer.add_quant(
                        f"ngram.{len(row_starts)}", qv.pack(codes, bits), metadata, bits, matrix.shape, group=group,
                    )
                    row_starts.append(total_rows + start)
                total_rows += count
            commit({"next_shard": number + 1, "row_starts": row_starts, "total_rows": total_rows})
            print(f"n-gram shard {number + 1}/{len(shards)}", flush=True)

        divisor = config["make_ngram_vocab_size_divisible_by"]
        if total_rows != (used_rows + divisor - 1) // divisor * divisor:
            raise ValueError("n-gram table dimensions do not match the head ranges")
        return {
            **config,
            "arch": "qwen4_ngram",
            "conversion_source": source,
            "ngram": {
                "source_tensor_prefix": prefix,
                "multipliers": [str(value) for value in multipliers],
                "head_sizes": sizes,
                "head_offsets": offsets,
                "row_starts": row_starts,
                "total_rows": total_rows,
                "row_width": width,
            },
        }

    if source is not None:
        with ConversionOutput(output, source) as result:
            header = write_shards(result.writer, result.state, result.commit)
            result.publish(header)
    else:
        with tempfile.TemporaryDirectory(prefix=".qwen4-ngram-", dir=output.parent) as temp:
            path = Path(temp) / output.name
            writer = qv.ContainerWriter(path)
            try:
                writer.close(write_shards(writer, {}, lambda _: None))
            finally:
                writer.f.close()
            path.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", type=Path)
    source.add_argument("--repo", help="Hugging Face repo, with at most one shard staged at once")
    parser.add_argument("--revision", help="Hub revision (resolved to a commit before conversion)")
    parser.add_argument("--stage-dir", type=Path, help="reuse a dedicated Hub download staging directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bits", type=int, choices=sorted(qv.PLANES), default=4)
    parser.add_argument("--group", type=int, choices=(64, 128), default=qv.GROUP)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-rows", type=int, default=32768)
    args = parser.parse_args()
    if args.chunk_rows <= 0:
        parser.error("--chunk-rows must be positive")
    if args.repo:
        with args.out.with_suffix(args.out.suffix + ".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            full_revision = args.revision and re.fullmatch(r"[a-f0-9]{40}", args.revision)
            identity = {
                "repo": args.repo, "revision": args.revision,
                "bits": args.bits, "chunk_rows": args.chunk_rows,
            }
            if args.group != qv.GROUP:
                identity["group"] = args.group
            if full_revision and args.out.is_file():
                index, data_offset, _ = qv_blobs.read_header(args.out)
                config = index["config"]
                if (
                    config.get("arch") == "qwen4_ngram"
                    and config.get("conversion_source") == identity
                    and index["tensors"]
                    and qv_blobs.tensor_end(index) + data_offset <= args.out.stat().st_size
                ):
                    print(f"Using already converted n-gram sidecar {args.out}", flush=True)
                    return
            with stage_checkpoint(args.out, args.repo, args.revision, args.stage_dir) as (checkpoint, hub):
                identity["revision"] = hub.revision
                convert(checkpoint, args.out, args.bits, args.device, args.chunk_rows, hub.open_shard, identity, hub.read_int64, group=args.group)
    else:
        convert(args.checkpoint, args.out, args.bits, args.device, args.chunk_rows, group=args.group)


if __name__ == "__main__":
    main()
