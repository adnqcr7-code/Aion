"""AION-1B: stable, code-first decoder-only Transformer.

Design goals:
- ~1B parameters with a code-friendly 49,152-token tokenizer.
- Standard, well-understood components rather than stacking unvalidated tricks.
- GQA + QK normalization + RMSNorm + SwiGLU + RoPE.
- Flash/SDPA attention when PyTorch provides it.
- Optional FIM is handled by the data pipeline, not hidden inside the model.
- No benchmark-specific heads, prompts, or answer tables.
"""
from __future__ import annotations
import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


class RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, max_seq_len: int, theta: float = 1_000_000.0):
        super().__init__()
        inv = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos", emb.cos(), persistent=False)
        self.register_buffer("sin", emb.sin(), persistent=False)

    def forward(self, x: torch.Tensor, position_offset: int = 0):
        s = x.shape[-2]
        cos = self.cos[position_offset:position_offset + s].to(dtype=x.dtype, device=x.device)
        sin = self.sin[position_offset:position_offset + s].to(dtype=x.dtype, device=x.device)
        return x * cos[None, None, :, :] + rotate_half(x) * sin[None, None, :, :]


class GQAAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, qk_norm: bool = True, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.rep = n_heads // n_kv_heads
        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = RMSNorm(self.head_dim) if qk_norm else nn.Identity()
        self.dropout = dropout

    def forward(
        self,
        x: torch.Tensor,
        rope: RotaryEmbedding,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ):
        b, s, d = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        offset = past_kv[0].shape[-2] if past_kv is not None else 0
        q = rope(q, offset)
        k = rope(k, offset)

        if past_kv is not None:
            pk, pv = past_kv
            k = torch.cat([pk, k], dim=-2)
            v = torch.cat([pv, v], dim=-2)

        if self.rep > 1:
            k_attn = k.repeat_interleave(self.rep, dim=1)
            v_attn = v.repeat_interleave(self.rep, dim=1)
        else:
            k_attn, v_attn = k, v

        # SDPA selects a fused FlashAttention-style kernel on supported GPUs.
        attn = F.scaled_dot_product_attention(
            q, k_attn, v_attn,
            is_causal=(past_kv is None),
            dropout_p=self.dropout if self.training else 0.0,
        )
        out = attn.transpose(1, 2).contiguous().view(b, s, d)
        out = self.o_proj(out)
        return out, ((k, v) if use_cache else None)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, intermediate_size: int):
        super().__init__()
        self.gate = nn.Linear(d_model, intermediate_size, bias=False)
        self.up = nn.Linear(d_model, intermediate_size, bias=False)
        self.down = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class Block(nn.Module):
    def __init__(self, cfg, layer_idx: int):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn = GQAAttention(cfg.d_model, cfg.n_heads, cfg.n_kv_heads, cfg.qk_norm, cfg.attn_dropout)
        self.norm2 = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mlp = SwiGLU(cfg.d_model, cfg.intermediate_size)
        # Scale residual branch output projections at init for stable deep training.
        self.resid_scale = 1.0 / math.sqrt(2.0 * cfg.n_layers)

    def forward(self, x, rope, past_kv=None, use_cache=False):
        a, new_kv = self.attn(self.norm1(x), rope, past_kv, use_cache)
        x = x + self.resid_scale * a
        x = x + self.resid_scale * self.mlp(self.norm2(x))
        return x, new_kv


class AIONConfig:
    def __init__(
        self,
        vocab_size=49152,
        d_model=2048,
        n_layers=21,
        n_heads=16,
        n_kv_heads=4,
        intermediate_size=5120,
        max_seq_len=8192,
        rope_theta=1_000_000.0,
        norm_eps=1e-6,
        qk_norm=True,
        attn_dropout=0.0,
        aux_code_objectives=False,
        aux_weight_state=0.20,
        aux_weight_entity=0.15,
        aux_weight_hierarchy=0.15,
    ):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.intermediate_size = intermediate_size
        self.max_seq_len = max_seq_len
        self.rope_theta = rope_theta
        self.norm_eps = norm_eps
        self.qk_norm = qk_norm
        self.attn_dropout = attn_dropout
        self.aux_code_objectives = aux_code_objectives
        self.aux_weight_state = aux_weight_state
        self.aux_weight_entity = aux_weight_entity
        self.aux_weight_hierarchy = aux_weight_hierarchy


class AION1B(nn.Module):
    def __init__(self, cfg: AIONConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.d_model // cfg.n_heads, cfg.max_seq_len, cfg.rope_theta)
        self.layers = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Optional code-native auxiliary heads. They are training-only and are
        # inactive at inference, so AION remains a plain text-in/text-out model.
        self.state_head = nn.Linear(cfg.d_model, 16)
        self.entity_head = nn.Linear(cfg.d_model, 64)
        self.hierarchy_head = nn.Linear(cfg.d_model, 8)
        self.lm_head.weight = self.embed.weight
        self.apply(self._init_weights)
        # GPT-2-style scaled init on residual projections.
        for layer in self.layers:
            nn.init.normal_(layer.attn.o_proj.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))
            nn.init.normal_(layer.mlp.down.weight, std=0.02 / math.sqrt(2 * cfg.n_layers))

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, input_ids, labels=None, past_key_values=None, use_cache=False, code_targets=None):
        b, s = input_ids.shape
        if s > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {s} > configured max_seq_len {self.cfg.max_seq_len}")
        x = self.embed(input_ids)
        new_cache = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            pkv = past_key_values[i] if past_key_values is not None else None
            x, kv = layer(x, self.rope, pkv, use_cache)
            if use_cache:
                new_cache.append(kv)
        logits = self.lm_head(self.norm(x))
        loss = None
        losses = {}
        if labels is not None:
            losses["lm"] = F.cross_entropy(
                logits[:, :-1].float().reshape(-1, logits.size(-1)),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = losses["lm"]
        if code_targets is not None and self.cfg.aux_code_objectives:
            # Targets are token-aligned and use -100 for unknown/non-code positions.
            if "state" in code_targets:
                losses["state"] = F.cross_entropy(self.state_head(x).float().reshape(-1,16), code_targets["state"].reshape(-1), ignore_index=-100)
                loss = (loss if loss is not None else 0.0) + self.cfg.aux_weight_state * losses["state"]
            if "entity" in code_targets:
                losses["entity"] = F.cross_entropy(self.entity_head(x).float().reshape(-1,64), code_targets["entity"].reshape(-1), ignore_index=-100)
                loss = (loss if loss is not None else 0.0) + self.cfg.aux_weight_entity * losses["entity"]
            if "hierarchy" in code_targets:
                losses["hierarchy"] = F.cross_entropy(self.hierarchy_head(x).float().reshape(-1,8), code_targets["hierarchy"].reshape(-1), ignore_index=-100)
                loss = (loss if loss is not None else 0.0) + self.cfg.aux_weight_hierarchy * losses["hierarchy"]
        return {"logits": logits, "loss": loss, "losses": losses, "past_key_values": new_cache}

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=256, temperature=0.2, top_p=0.95, eos_token_id=None):
        self.eval()
        cache = None
        out = input_ids
        for _ in range(max_new_tokens):
            step_ids = out if cache is None else out[:, -1:]
            result = self(step_ids, past_key_values=cache, use_cache=True)
            logits = result["logits"][:, -1].float()
            if temperature <= 0:
                next_id = logits.argmax(-1, keepdim=True)
            else:
                logits = logits / temperature
                sorted_logits, sorted_idx = torch.sort(logits, descending=True)
                probs = torch.softmax(sorted_logits, dim=-1)
                cum = probs.cumsum(-1)
                mask = cum > top_p
                mask[..., 1:] = mask[..., :-1].clone()
                mask[..., 0] = False
                sorted_logits[mask] = -float("inf")
                probs = torch.softmax(sorted_logits, dim=-1)
                next_id = sorted_idx.gather(-1, torch.multinomial(probs, 1))
            out = torch.cat([out, next_id], dim=-1)
            cache = result["past_key_values"]
            if eos_token_id is not None and torch.all(next_id == eos_token_id):
                break
        return out


def build_model(config):
    m = config["model"]
    cfg = AIONConfig(**m)
    return AION1B(cfg)


if __name__ == "__main__":
    cfg = AIONConfig()
    model = AION1B(cfg)
    print(f"AION parameters: {model.count_params():,} ({model.count_params()/1e9:.3f}B)")
    x = torch.randint(0, cfg.vocab_size, (1, 128))
    y = model(x, labels=x)
    print("loss:", float(y["loss"]))
