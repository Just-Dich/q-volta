#!/usr/bin/env python3
"""Convert the Qwen4 text backbone from local safetensors to a Q-Volta container."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import tempfile

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qv_blobs
import qv_format as qv
from qwen4_checkpoint import ConversionOutput, open_local_shard, stage_checkpoint


def quantize(writer, name, tensor, bits, device):
    shape = tensor.get_shape()
    width = shape[-1]
    row_count = shape[-2]
    stacked = len(shape) == 3
    matrices = shape[0] if stacked else 1
    packed = torch.empty((matrices, row_count, width // 32, bits), dtype=torch.int32)
    metadata = torch.empty((matrices, row_count, width // qv.GROUP, 2), dtype=torch.float16)
    # Keep CUDA scratch bounded independently of vocabulary and expert count.
    matrices_per_batch = min(matrices, max(1, 8192 // row_count))
    for start in range(0, matrices, matrices_per_batch):
        end = min(start + matrices_per_batch, matrices)
        for row in range(0, row_count, 8192):
            last = min(row + 8192, row_count)
            source = tensor[start:end, row:last] if stacked else tensor[row:last]
            matrix = source.to(device=device, dtype=torch.float32).reshape(-1, width)
            codes, scale, minimum = qv.quantize_rtn(matrix, bits)
            target = packed[start:end, row:last]
            target.copy_(qv.pack(codes, bits).reshape(target.shape))
            target = metadata[start:end, row:last]
            target.copy_(torch.stack((scale, minimum), dim=-1).reshape(target.shape))
    if not stacked:
        packed, metadata = packed[0], metadata[0]
    writer.add_quant(name, packed, metadata, bits, shape)


def convert(checkpoint, output, expert_bits, dense_bits, device, open_shard=None, source=None, mtp=False):
    if open_shard is None:
        open_shard = lambda name: open_local_shard(checkpoint, name)
    config = json.loads((checkpoint / "config.json").read_text())["text_config"]
    if config["model_type"] != "qwen4_moe_text":
        raise ValueError("expected a Qwen4 MoE checkpoint")
    config.setdefault("norm_topk_prob", True)
    weights = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    files = defaultdict(list)
    for name, shard in weights.items():
        is_text_weight = name == "lm_head.weight" or (
            name.startswith("model.language_model.") and ".ple_embedding." not in name
        )
        selected = name.startswith("mtp.") if mtp else is_text_weight
        if selected:
            files[shard].append(name)
    if "lm_head.weight" not in weights or "model.language_model.embed_tokens.weight" not in weights:
        raise ValueError("Qwen4 token embeddings or output head missing")
    if mtp and "mtp.fc_hidden.weight" not in weights:
        raise ValueError("Qwen4 MTP projection missing")
    blobs, meta = (None, None) if mtp else qv_blobs.collect_hf_dir(str(checkpoint))

    def write_shards(writer, state, commit):
        start = state.get("next_shard", 0)
        for i, (shard, names) in enumerate(sorted(files.items())):
            if i < start:
                continue
            with open_shard(shard) as source:
                for name in sorted(names):
                    tensor = source.get_slice(name)
                    shape = tensor.get_shape()
                    expert = ".mlp.experts." in name
                    if expert:
                        if len(shape) != 3 or shape[0] != config["num_experts"] or shape[-1] % qv.GROUP:
                            raise ValueError(f"{name}: invalid expert tensor dimensions {shape}")
                        quantize(writer, name, tensor, expert_bits, device)
                    elif name.endswith((".linear_attn.in_proj_a.weight", ".linear_attn.in_proj_b.weight")):
                        writer.add_dense(name, source.get_tensor(name), "f16")
                    elif len(shape) == 2 and shape[-1] % qv.GROUP == 0 and not name.endswith(
                        (".mlp.gate.weight", ".shared_expert_gate.weight", ".block_inject_weight.weight")
                    ):
                        quantize(writer, name, tensor, dense_bits, device)
                    else:
                        writer.add_dense(name, source.get_tensor(name), "f32")
            commit({"next_shard": i + 1})
            print(f"{shard}: {writer.off / 2**30:.2f} GiB written", flush=True)

    options = dict(expert_bits=expert_bits, dense_bits=dense_bits)
    arch = "qwen4_mtp" if mtp else "qwen4_moe"
    header = {**config, "arch": arch, "quant": options, "conversion_source": source}
    if source is not None:
        with ConversionOutput(output, dict(source=source, mtp=True, **options) if mtp else dict(source=source, **options)) as result:
            write_shards(result.writer, result.state, result.commit)
            result.publish(header, blobs, meta)
    else:
        with tempfile.TemporaryDirectory(prefix=".qwen4-", dir=output.parent) as temp:
            path = Path(temp) / output.name
            writer = qv.ContainerWriter(path)
            try:
                write_shards(writer, {}, lambda _: None)
                writer.close(header, blobs=blobs, meta=meta)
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
    parser.add_argument("--mtp", action="store_true", help="convert the MTP weights into a separate container")
    parser.add_argument("--expert-bits", type=int, choices=sorted(qv.PLANES), default=3)
    parser.add_argument("--dense-bits", type=int, choices=sorted(qv.PLANES), default=4)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.repo:
        with stage_checkpoint(args.out, args.repo, args.revision, args.stage_dir) as (checkpoint, hub):
            convert(checkpoint, args.out, args.expert_bits, args.dense_bits, args.device,
                    hub.open_shard, {"repo": hub.repo, "revision": hub.revision}, mtp=args.mtp)
    else:
        convert(args.checkpoint, args.out, args.expert_bits, args.dense_bits, args.device, mtp=args.mtp)


if __name__ == "__main__":
    main()
