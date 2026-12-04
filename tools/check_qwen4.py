#!/usr/bin/env python3
"""Compare CUDA Qwen4 logits against an independent PyTorch text forward on the same weights."""

import argparse
from bisect import bisect_right
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qv_format as qv


class Reference:
    def __init__(self, path):
        self.model = qv.Reader(path)
        self.cfg = self.model.config
        self.hidden = self.cfg["hidden_size"]
        self.streams = self.cfg["hc_count"]
        self.eps = self.cfg["rms_norm_eps"]
        self.prefix = "model.language_model."
        self.ngram = None
        if self.cfg["ple_layer_ids"]:
            self.ngram = qv.Reader(path.with_name(path.stem + "-ngram.qv"))

    def quant_rows(self, reader, name, rows):
        entry = reader.tensors[name]
        count, width = entry["shape"]
        bits, group = entry["bits"], entry["group"]
        codes = reader._arr(entry["off_q"], entry["nbytes_q"], np.int32, (count, width // 32, bits))
        scales = reader._arr(entry["off_sm"], entry["nbytes_sm"], np.float16, (count, width // group, 2))
        return qv.dequant(torch.from_numpy(codes[rows].copy()), torch.from_numpy(scales[rows].copy()), bits, group)

    def norm(self, x, weight, zero_centered=True):
        return x * (x.square().mean(dim=-1, keepdim=True) + self.eps).rsqrt() * (weight + int(zero_centered))

    def mix(self, prefix, residual):
        norm_weight = self.model.dense(prefix + "hc_norm.weight").view(self.streams, self.hidden)
        normalized = self.norm(residual, norm_weight)
        x = normalized.flatten(1)
        down = self.model.dequant(prefix + "input_mix_weight_down.weight")
        up = self.model.dequant(prefix + "input_mix_weight_up.weight")
        gate = (F.silu((x @ down.T) / self.streams) @ up.T).sigmoid().view_as(normalized)
        mixed = (gate * normalized).mean(dim=1)
        name = prefix + "block_inject_weight.weight"
        inject = 2 * ((x @ self.model.dense(name).T) / self.streams).sigmoid() if name in self.model.tensors else None
        return mixed, inject

    def lexical(self, prefix, residual, tokens):
        data = self.ngram.config["ngram"]
        eos = self.cfg["eos_token_id"]
        multipliers = torch.tensor([int(v) for v in data["multipliers"]], dtype=torch.long)
        sizes = torch.tensor(data["head_sizes"])
        offsets = torch.tensor(data["head_offsets"])
        head_count = self.cfg["heads_per_ngram"]
        ids = torch.tensor(tokens)
        positions = torch.arange(len(tokens))
        eos_inclusive = torch.where(ids == eos, positions, -1).cummax(0).values
        segment_start = torch.cat((torch.tensor([-1]), eos_inclusive[:-1])) + 1
        hashed = ids * multipliers[0]
        address = []
        for shift in range(1, len(multipliers)):
            previous = torch.where(positions - segment_start >= shift, ids[(positions - shift).clamp_min(0)], eos)
            hashed ^= previous * multipliers[shift]
            heads = slice((shift - 1) * head_count, shift * head_count)
            address.append(hashed[:, None].remainder(sizes[heads]) + offsets[heads])
        addresses = torch.cat(address, dim=-1)

        starts = data["row_starts"]
        width = data["row_width"]
        rows = torch.empty((*addresses.shape, width), dtype=torch.float32)
        by_chunk = {}
        for i, index in enumerate(addresses.flatten().tolist()):
            chunk = bisect_right(starts, index) - 1
            by_chunk.setdefault(chunk, []).append((i, index - starts[chunk]))
        for chunk, pairs in by_chunk.items():
            dest, source = zip(*pairs)
            rows.view(-1, width)[list(dest)] = self.quant_rows(self.ngram, f"ngram.{chunk}", list(source))

        x = rows.flatten(1)
        key = x @ self.model.dequant(prefix + "key_proj.weight").T
        value = x @ self.model.dequant(prefix + "value_proj.weight").T
        scale = lambda name: self.model.dense(prefix + f"norm_{name}.weight").view(self.streams, self.hidden)
        key = self.norm(key.view_as(residual), scale("key"))
        query = self.norm(residual, scale("query"))
        dot = (key * query).sum(-1) / self.hidden**0.5
        gate = (dot.sign() * dot.abs().clamp_min(1e-6).sqrt()).sigmoid()
        gated = gate[..., None] * value[:, None]
        conv = self.model.dense(prefix + "conv1d.weight")
        normalized = self.norm(gated, scale("conv")).flatten(1)
        padded = F.pad(normalized.T[None], ((conv.shape[-1] - 1) * self.cfg["ngram_size"], 0))
        local = F.conv1d(padded, conv, groups=normalized.shape[-1], dilation=self.cfg["ngram_size"])
        return residual + gated + F.silu(local[0].T).view_as(residual)

    def linear_attention(self, prefix, x):
        c = self.cfg
        kh, vh = c["linear_num_key_heads"], c["linear_num_value_heads"]
        kd, vd = c["linear_key_head_dim"], c["linear_value_head_dim"]
        quant = lambda name: self.model.dequant(prefix + name + ".weight")
        dense = lambda name: self.model.dense(prefix + name)
        conv = dense("conv1d.weight").float()
        projected = (x @ quant("in_proj_qkv").T).T[None]
        padded = F.pad(projected, (conv.shape[-1] - 1, 0))
        q, k, v = F.silu(F.conv1d(padded, conv, groups=projected.shape[1]))[0].T.split((kh * kd, kh * kd, vh * vd), dim=-1)
        q = q.reshape(-1, kh, kd).repeat_interleave(vh // kh, dim=1)
        k = k.reshape(-1, kh, kd).repeat_interleave(vh // kh, dim=1)
        q = q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt() / kd**0.5
        k = k * (k.square().sum(-1, keepdim=True) + 1e-6).rsqrt()
        v = v.reshape(-1, vh, vd)
        z = (x @ quant("in_proj_z").T).view_as(v)
        alpha = (x @ dense("in_proj_a.weight").float().T) + dense("dt_bias")
        beta = (x @ dense("in_proj_b.weight").float().T).sigmoid()
        decay = (-dense("A_log").exp() * F.softplus(alpha)).exp()
        memory = torch.zeros(vh, kd, vd)
        attention = []
        for i in range(len(x)):
            memory = memory * decay[i, :, None, None]
            prediction = torch.einsum("hkd,hk->hd", memory, k[i])
            update = (v[i] - prediction) * beta[i, :, None]
            memory = memory + k[i, :, :, None] * update[:, None, :]
            attention.append(torch.einsum("hkd,hk->hd", memory, q[i]))
        mixed = self.norm(torch.stack(attention), dense("norm.weight"), zero_centered=False) * z.sigmoid()
        return mixed.flatten(1) @ quant("out_proj").T

    def sparse_attention(self, prefix, x):
        c = self.cfg
        heads, kv = c["num_attention_heads"], c["num_key_value_heads"]
        hd, ih, ix = c["head_dim"], c["indexer_n_heads"], c["indexer_head_dim"]
        group, keep = c["indexer_compress_ratio"], c["indexer_budget"] // c["indexer_compress_ratio"]
        rope = c["rope_parameters"]
        rd = int(hd * rope["partial_rotary_factor"])
        inv = rope["rope_theta"] ** (-torch.arange(0, rd, 2).float() / rd)

        def rotate(x, positions):
            angle = positions[:, None, None] * inv
            half = rd // 2
            left, right, tail = x.split((half, half, x.shape[-1] - rd), dim=-1)
            return torch.cat((left * angle.cos() - right * angle.sin(), right * angle.cos() + left * angle.sin(), tail), -1)

        def project(name):
            return x @ self.model.dequant(prefix + name + ".weight").T

        def norm(value, name):
            return self.norm(value, self.model.dense(prefix + name + ".weight"))

        positions = torch.arange(len(x))
        q, gate = project("q_proj").view(-1, heads, hd * 2).chunk(2, dim=-1)
        q = rotate(norm(q, "q_norm"), positions)
        k = rotate(norm(project("k_proj").view(-1, kv, hd), "k_norm"), positions).half().float()
        v = project("v_proj").view(-1, kv, hd).half().float()
        iq, ik = project("indexer.index_qk_proj").split((ih * ix, ix), dim=-1)
        iq = rotate(norm(iq.view(-1, ih, ix), "indexer.q_layernorm"), positions)
        groups = len(x) // group
        pooled = ik[:groups * group].view(groups, group, ix).mean(1)
        pooled = rotate(norm(pooled[:, None], "indexer.k_layernorm"), positions[:groups * group:group])[:, 0]
        mixed = []
        for i in positions.tolist():
            complete = (i + 1) // group
            if complete > keep:
                scores = (iq[i] @ pooled[:complete].T).relu().sum(0)
                picked = scores.argsort(descending=True, stable=True)[:keep]
                selected = (picked[:, None] * group + torch.arange(group)).flatten()
                selected = torch.cat((selected, positions[complete * group:i + 1]))
            else:
                selected = positions[:i + 1]
            keys = k[selected].repeat_interleave(heads // kv, dim=1)
            values = v[selected].repeat_interleave(heads // kv, dim=1)
            prob = (torch.einsum("hd,thd->ht", q[i], keys) / hd**0.5).softmax(-1)
            mixed.append(torch.einsum("ht,thd->hd", prob, values) * gate[i].sigmoid())
        return torch.stack(mixed).flatten(1) @ self.model.dequant(prefix + "o_proj.weight").T

    def moe(self, prefix, x):
        router = self.model.dense(prefix + "gate.weight")
        probs = (x @ router.T).softmax(-1)
        ids = probs.argsort(descending=True, stable=True)[:, :self.cfg["num_experts_per_tok"]]
        weights = probs.gather(-1, ids)
        if self.cfg.get("norm_topk_prob", True):
            weights = weights / weights.sum(-1, keepdim=True)
        result = torch.zeros_like(x)
        for expert in ids.unique().tolist():
            row, slot = torch.where(ids == expert)
            gate_up = self.model.dequant(prefix + "experts.gate_up_proj", expert)
            down = self.model.dequant(prefix + "experts.down_proj", expert)
            gate, up = (x[row] @ gate_up.T).chunk(2, dim=-1)
            result[row] += ((F.silu(gate) * up) @ down.T) * weights[row, slot, None]
        gate = x @ self.model.dequant(prefix + "shared_expert.gate_proj.weight").T
        up = x @ self.model.dequant(prefix + "shared_expert.up_proj.weight").T
        down = self.model.dequant(prefix + "shared_expert.down_proj.weight")
        shared_weight = (x @ self.model.dense(prefix + "shared_expert_gate.weight").T).sigmoid()
        return result + ((F.silu(gate) * up) @ down.T) * shared_weight

    def forward(self, tokens):
        x = self.quant_rows(self.model, self.prefix + "embed_tokens.weight", tokens)
        residual = x[:, None].repeat(1, self.streams, 1)
        for i, kind in enumerate(self.cfg["layer_types"]):
            prefix = self.prefix + f"layers.{i}."
            if i + 1 in self.cfg["ple_layer_ids"]:
                residual = self.lexical(prefix + "ple.", residual, tokens)
            mixed, gate = self.mix(prefix + "attn_hyper_connection.", residual)
            if kind == "linear_attention":
                branch = self.linear_attention(prefix + "linear_attn.", mixed)
            else:
                branch = self.sparse_attention(prefix + "self_attn.", mixed)
            residual = residual + branch[:, None] * gate[..., None]
            mixed, gate = self.mix(prefix + "mlp_hyper_connection.", residual)
            residual = residual + self.moe(prefix + "mlp.", mixed)[:, None] * gate[..., None]

        mixed, _ = self.mix(self.prefix + "hyper_connection_mixer.", residual)
        vocab = self.cfg["vocab_size"]
        chunks = (
            mixed @ self.quant_rows(self.model, "lm_head.weight", slice(i, min(i + 4096, vocab))).T
            for i in range(0, vocab, 4096)
        )
        return torch.cat(list(chunks), dim=-1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--qv-run", type=Path)
    backend.add_argument("--cuda-dump", type=Path, help="existing qv_run --golden output for the supplied tokens")
    parser.add_argument("--tokens", required=True, help="comma-separated integer token IDs")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-relative-l2", type=float, default=0.005)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    tokens = [int(token) for token in args.tokens.split(",")]
    ref = Reference(args.model)
    shape = (len(tokens), ref.cfg["vocab_size"])

    def read_cuda(path):
        values = np.fromfile(path, dtype="<f4", count=shape[0] * shape[1])
        if values.size != shape[0] * shape[1]:
            raise ValueError(f"{path}: CUDA logits dump is shorter than expected")
        return torch.from_numpy(values.reshape(shape))

    if args.cuda_dump:
        actual = read_cuda(args.cuda_dump)
    else:
        with tempfile.TemporaryDirectory(prefix="qwen4-parity-") as directory:
            prompt, output = (Path(directory) / n for n in ("tokens.i32", "golden.f32"))
            np.asarray(tokens, dtype="<i4").tofile(prompt)
            subprocess.run(
                [str(args.qv_run), "--model", str(args.model), "--backend", "cuda", "--golden", str(prompt),
                 "--out", str(output), "--max-ctx", str(len(tokens))],
                check=True,
            )
            actual = read_cuda(output)
    with torch.inference_mode():
        expected = ref.forward(tokens)
    relative = (actual - expected).norm() / expected.norm().clamp_min(1e-12)
    agreement = (actual.argmax(-1) == expected.argmax(-1)).float().mean()
    print(f"tokens={len(tokens)} relative_l2={float(relative):.7g} top1_agreement={float(agreement):.1%}")
    if not torch.isfinite(relative) or relative > args.max_relative_l2:
        raise SystemExit("Qwen4 CUDA logits differ from the PyTorch reference")


if __name__ == "__main__":
    main()
