"""
Aion v1 -- final 1B parameter model definition.

Backbone: TinyLlama-style (RoPE, RMSNorm, SwiGLU, GQA) -- proven architecture,
matches configs/aion_v1.yaml exactly. ~1.03B params with tied embeddings.

Optional flags (default OFF, must be explicitly enabled + validated on the
small slice per Phase 2 before use in the full run):
  - use_mod: Mixture-of-Depths routing (Raposo et al., DeepMind 2024),
    tested and confirmed working at 100M scale in aion-100m-test/
  - use_qk_norm: QK-Norm for attention logit stability (from the research
    synthesis report -- cheap, real, sourced)
  - use_z_loss: Z-loss auxiliary term to prevent logit blowup (same source)

Do not enable experimental flags without confirming Gate 2 (validation
slice) results first. All three default to False for the base run.
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        norm = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return norm * self.weight


def precompute_rope(dim, max_seq_len, base=10000.0, device=None):
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos = cos[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    sin = sin[: x.shape[2]].unsqueeze(0).unsqueeze(0)
    rotated = torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return rotated.flatten(-2)


class GQAAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_groups, use_qk_norm=False):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_groups == 0
        self.n_heads = n_heads
        self.n_kv_groups = n_kv_groups
        self.head_dim = d_model // n_heads
        self.n_rep = n_heads // n_kv_groups
        self.use_qk_norm = use_qk_norm

        self.q_proj = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv_groups * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv_groups * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, d_model, bias=False)

        if use_qk_norm:
            # QK-Norm: RMSNorm applied to Q and K per-head before RoPE.
            # Real, sourced technique -- stabilizes attention logits at scale,
            # near-zero param/compute cost. Only active if the flag is set.
            self.q_norm = RMSNorm(self.head_dim)
            self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x, cos, sin):
        b, s, _ = x.shape
        q = self.q_proj(x).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, s, self.n_kv_groups, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv_groups, self.head_dim).transpose(1, 2)

        if self.use_qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, s, -1)
        return self.o_proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model, intermediate_size):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.up_proj = nn.Linear(d_model, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_groups, intermediate_size, use_qk_norm=False):
        super().__init__()
        self.attn_norm = RMSNorm(d_model)
        self.attn = GQAAttention(d_model, n_heads, n_kv_groups, use_qk_norm)
        self.mlp_norm = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, intermediate_size)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.attn_norm(x), cos, sin)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class MoDRouter(nn.Module):
    """Mixture-of-Depths router, confirmed working at 100M scale.
    Kept identical to the tested aion-100m version -- do not change the
    mechanism here without re-validating on the small slice."""

    def __init__(self, d_model, capacity_fraction=0.5):
        super().__init__()
        self.score_proj = nn.Linear(d_model, 1, bias=False)
        self.capacity_fraction = capacity_fraction

    def forward(self, x):
        b, s, _ = x.shape
        scores = self.score_proj(x).squeeze(-1)
        k = max(1, int(s * self.capacity_fraction))
        topk_scores, topk_idx = torch.topk(scores, k, dim=1)
        route_weight = torch.sigmoid(topk_scores).unsqueeze(-1)
        return topk_idx, route_weight


class MoDTransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_groups, intermediate_size, capacity_fraction=0.5, use_qk_norm=False):
        super().__init__()
        self.router = MoDRouter(d_model, capacity_fraction)
        self.block = TransformerBlock(d_model, n_heads, n_kv_groups, intermediate_size, use_qk_norm)

    def forward(self, x, cos, sin):
        b, s, d = x.shape
        topk_idx, route_weight = self.router(x)
        gathered = torch.gather(x, 1, topk_idx.unsqueeze(-1).expand(-1, -1, d))
        processed = self.block(gathered, cos, sin)
        processed = processed * route_weight
        out = x.clone()
        out.scatter_(1, topk_idx.unsqueeze(-1).expand(-1, -1, d), processed)
        return out, {"capacity_fraction": self.router.capacity_fraction, "k": topk_idx.shape[1]}


class AionModel(nn.Module):
    def __init__(
        self,
        vocab_size=32000,
        d_model=2048,
        n_layers=22,
        n_heads=32,
        n_kv_groups=4,
        intermediate_size=5632,
        max_seq_len=2048,
        use_mod=False,
        mod_capacity_fraction=0.5,
        mod_every_n_layers=2,
        use_qk_norm=False,
        use_z_loss=False,
        z_loss_coefficient=1e-4,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.use_z_loss = use_z_loss
        self.z_loss_coefficient = z_loss_coefficient

        self.embed = nn.Embedding(vocab_size, d_model)

        self.layers = nn.ModuleList()
        self.layer_is_mod = []
        for i in range(n_layers):
            if use_mod and (i + 1) % mod_every_n_layers == 0:
                self.layers.append(
                    MoDTransformerBlock(d_model, n_heads, n_kv_groups, intermediate_size, mod_capacity_fraction, use_qk_norm)
                )
                self.layer_is_mod.append(True)
            else:
                self.layers.append(TransformerBlock(d_model, n_heads, n_kv_groups, intermediate_size, use_qk_norm))
                self.layer_is_mod.append(False)

        self.final_norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        head_dim = d_model // n_heads
        cos, sin = precompute_rope(head_dim, max_seq_len)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, input_ids, labels=None):
        x = self.embed(input_ids)
        router_stats = []

        for layer, is_mod in zip(self.layers, self.layer_is_mod):
            if is_mod:
                x, stats = layer(x, self.rope_cos, self.rope_sin)
                router_stats.append(stats)
            else:
                x = layer(x, self.rope_cos, self.rope_sin)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            ce_loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            loss = ce_loss

            if self.use_z_loss:
                # Z-loss: penalizes log-sum-exp of logits growing too large,
                # prevents logit blowup at scale. Real, sourced technique
                # (used in PaLM, ST-MoE). Cheap: one extra term, no extra params.
                logsumexp = torch.logsumexp(shift_logits, dim=-1)
                z_loss = self.z_loss_coefficient * (logsumexp ** 2).mean()
                loss = ce_loss + z_loss

        return {"logits": logits, "loss": loss, "router_stats": router_stats}

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


def build_model_from_config(config: dict) -> AionModel:
    """Build an AionModel from the locked configs/aion_v1.yaml structure."""
    m = config["model"]
    flags = config.get("experimental_flags", {})
    return AionModel(
        vocab_size=m["vocab_size"],
        d_model=m["d_model"],
        n_layers=m["n_layers"],
        n_heads=m["n_heads"],
        n_kv_groups=m["n_kv_groups"],
        intermediate_size=m["intermediate_size"],
        max_seq_len=m["context_length"],
        use_mod=flags.get("use_mod", False),
        use_qk_norm=flags.get("gqa_qk_norm", False),
        use_z_loss=flags.get("z_loss", False),
        z_loss_coefficient=flags.get("z_loss_coefficient", 1e-4),
    )


if __name__ == "__main__":
    model = AionModel()
    n_params = model.count_params()
    print(f"Aion v1 param count: {n_params / 1e9:.3f}B")

    x = torch.randint(0, 32000, (1, 64))
    labels = x.clone()
    out = model(x, labels)
    print(f"Loss: {out['loss'].item():.4f} (expect ~{math.log(32000):.2f} at random init)")
    print(f"Logits shape: {out['logits'].shape}")
