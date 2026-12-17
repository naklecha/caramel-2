# Added 2026-12-17 by caramel-2-recomped contributors as a native PyTorch
# backend for Windows/Linux/CUDA, implemented from the upstream caramel.py
# (fork of naklecha/caramel-2, base commit
# f44268ee688ffb1d857c65905e0e35a5e5dd30f8, original code by Cloudy).
# Loads the exact same upstream safetensors weights without conversion.

"""PyTorch backend for Caramel-2 (CPU and CUDA)."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from caramel import AUDIO_START_ID, SCHEDULES, STYLES, VOICES, _guidance_schedule

SUPPORTED_DEVICES = ("auto", "cpu", "cuda")
SUPPORTED_DTYPES = ("fp32", "bf16")
def _sdpa_supports_gqa() -> bool:
    try:
        q = torch.zeros((1, 2, 1, 4), dtype=torch.float32)
        k = torch.zeros((1, 1, 1, 4), dtype=torch.float32)
        F.scaled_dot_product_attention(q, k, k, enable_gqa=True)
        return True
    except Exception:
        return False


_SDPA_SUPPORTS_GQA = _sdpa_supports_gqa()


def resolve_torch_device(device: str = "auto") -> str:
    if device not in SUPPORTED_DEVICES:
        raise ValueError(f"Unknown device {device!r}. Choose from: {', '.join(SUPPORTED_DEVICES)}")
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested but torch.cuda.is_available() is False. "
            "Install a CUDA PyTorch build or use --device cpu."
        )
    return device


def resolve_torch_dtype(dtype: Optional[str], device: str) -> torch.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if dtype in (None, "auto"):
        if device == "cuda" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float32
    if dtype == "fp32":
        return torch.float32
    if dtype == "bf16":
        if device == "cuda" and torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            raise RuntimeError(
                "BF16 was requested but this CUDA device does not support native BF16. "
                "Use --dtype fp32."
            )
        return torch.bfloat16
    raise ValueError(f"Unknown dtype {dtype!r}. Choose from: {', '.join(SUPPORTED_DTYPES)}")


# ---------------------------------------------------------------------------
# Caramel-2 Transformer Backbone
# ---------------------------------------------------------------------------

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


def _apply_rope(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    dtype = q.dtype
    qf, kf = q.float(), k.float()
    return ((qf * cos) + (_rotate_half(qf) * sin)).to(dtype), ((kf * cos) + (_rotate_half(kf) * sin)).to(dtype)


class RotaryTable:
    def __init__(self, head_dim: int, theta: float, max_pos: int, orig_max_pos: int,
                 short_factor: List[float], long_factor: List[float], cache_len: int,
                 device: str | torch.device = "cpu"):
        scale = max_pos / orig_max_pos
        factor = math.sqrt(1.0 + math.log(scale) / math.log(orig_max_pos))
        inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float32) / head_dim))
        ext = np.array(long_factor if max_pos > orig_max_pos else short_factor, dtype=np.float32)
        freqs = np.outer(np.arange(cache_len, dtype=np.float32), 1.0 / ext) * inv_freq
        angles = np.concatenate([freqs, freqs], axis=-1)
        cos_np = np.cos(angles) * factor
        sin_np = np.sin(angles) * factor
        self.cos = torch.from_numpy(np.ascontiguousarray(cos_np, dtype=np.float32)).to(device=device)
        self.sin = torch.from_numpy(np.ascontiguousarray(sin_np, dtype=np.float32)).to(device=device)

    def slice(self, length: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.cos[offset:offset + length], self.sin[offset:offset + length]

    def at(self, pos) -> Tuple[torch.Tensor, torch.Tensor]:
        p = int(pos)
        return self.cos[p][None, None, None, :], self.sin[p][None, None, None, :]


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


def _causal_mask(q_len: int, k_len: int, device: torch.device) -> torch.Tensor:
    # MLX's mask="causal" aligns to the bottom-right when q_len < k_len.
    return torch.tril(torch.ones((q_len, k_len), dtype=torch.bool, device=device), diagonal=k_len - q_len)


def _sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scale: float,
          mask: Optional[torch.Tensor]) -> torch.Tensor:
    kwargs = {"scale": scale}
    if mask is not None:
        kwargs["attn_mask"] = mask
    if k.shape[1] != q.shape[1]:
        if _SDPA_SUPPORTS_GQA:
            return F.scaled_dot_product_attention(q, k, v, enable_gqa=True, **kwargs)
        repeat = q.shape[1] // k.shape[1]
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    return F.scaled_dot_product_attention(q, k, v, **kwargs)


class Attention(nn.Module):
    def __init__(self, hidden: int, heads: int, kv_heads: int, head_dim: int):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.q_dim = heads * head_dim
        self.kv_dim = kv_heads * head_dim
        self.scale = head_dim ** -0.5
        self.q_proj = nn.Linear(hidden, self.q_dim, bias=False)
        self.k_proj = nn.Linear(hidden, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden, bias=False)

    def forward(self, x: torch.Tensor, rope: Optional[Tuple[torch.Tensor, torch.Tensor]], causal: bool,
                past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        mask = None
        if causal and (L > 1 or past_kv is not None):
            mask = _causal_mask(L, k.shape[2], q.device)
        out = _sdpa(q, k, v, self.scale, mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, L, self.q_dim)), (k, v)

    def step(self, x: torch.Tensor, rope: Optional[Tuple[torch.Tensor, torch.Tensor]],
             kc: torch.Tensor, vc: torch.Tensor, pos: int, mask: torch.Tensor):
        B = x.shape[0]
        p = int(pos)
        q = self.q_proj(x).reshape(B, 1, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).reshape(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).reshape(B, 1, self.kv_heads, self.head_dim).transpose(1, 2)
        if rope is not None:
            q, k = _apply_rope(q, k, *rope)
        # The cache buffers are preallocated and owned by the inference call.
        kc[:, :, p:p + 1, :] = k
        vc[:, :, p:p + 1, :] = v
        out = _sdpa(q, kc, vc, self.scale, mask)
        return self.o_proj(out.transpose(1, 2).reshape(B, 1, self.q_dim)), kc, vc


class SwiGLU(nn.Module):
    def __init__(self, hidden: int, intermediate: int):
        super().__init__()
        self.intermediate = intermediate
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = nn.Linear(intermediate, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, hidden: int, intermediate: int, heads: int, kv_heads: int, head_dim: int, eps: float):
        super().__init__()
        self.self_attn = Attention(hidden, heads, kv_heads, head_dim)
        self.mlp = SwiGLU(hidden, intermediate)
        self.input_layernorm = RMSNorm(hidden, eps)
        self.post_attention_layernorm = RMSNorm(hidden, eps)

    def forward(self, x: torch.Tensor, rope, causal: bool,
                past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        h, kv = self.self_attn(self.input_layernorm(x), rope, causal, past_kv)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kv

    def step(self, x: torch.Tensor, rope, kc: torch.Tensor, vc: torch.Tensor, pos: int, mask: torch.Tensor):
        h, kc, vc = self.self_attn.step(self.input_layernorm(x), rope, kc, vc, pos, mask)
        x = x + h
        return x + self.mlp(self.post_attention_layernorm(x)), kc, vc


class TransformerStack(nn.Module):
    def __init__(self, hidden: int, intermediate: int, layers: int, heads: int, kv_heads: int,
                 head_dim: int, eps: float, vocab_size: int = 0, rope: Optional[RotaryTable] = None):
        super().__init__()
        if vocab_size > 0:
            self.embed_tokens = nn.Embedding(vocab_size, hidden)
        self.layers = nn.ModuleList(
            [TransformerBlock(hidden, intermediate, heads, kv_heads, head_dim, eps) for _ in range(layers)]
        )
        self.norm = RMSNorm(hidden, eps)
        self._rope = rope

    def forward(self, x: torch.Tensor, causal: bool = True,
                past_kvs: Optional[Tuple[List[torch.Tensor], List[torch.Tensor]]] = None,
                pos_offset: int = 0):
        rope = self._rope.slice(x.shape[1], pos_offset) if self._rope is not None else None
        kvs = []
        for i, layer in enumerate(self.layers):
            past = (past_kvs[0][i], past_kvs[1][i]) if past_kvs is not None else None
            x, kv = layer(x, rope, causal, past)
            kvs.append(kv)
        return self.norm(x), kvs

    def step(self, x: torch.Tensor, kcs: List[torch.Tensor], vcs: List[torch.Tensor],
             pos: int, mask: torch.Tensor):
        rope = self._rope.at(pos) if self._rope is not None else None
        nks, nvs = [], []
        for i, layer in enumerate(self.layers):
            x, kc, vc = layer.step(x, rope, kcs[i], vcs[i], pos, mask)
            nks.append(kc)
            nvs.append(vc)
        return self.norm(x), nks, nvs


class BottleneckQuantizer(nn.Module):
    def __init__(self, dim: int, latent_dim: int, scale: int):
        super().__init__()
        self.scale = float(scale)
        self.in_proj = nn.Linear(dim, latent_dim, bias=True)
        self.out_proj = nn.Linear(latent_dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(self.in_proj(x))
        return self.out_proj(torch.round(h * self.scale) / self.scale)


class PatchEncoder(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.register_buffer("special_token", torch.zeros((1, 1, 1, h)))
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.encoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, P, _ = x.shape
        h = self.in_proj(x)
        cls = self.special_token.to(dtype=h.dtype).expand(B, T, 1, h.shape[-1])
        out, _ = self.encoder(torch.cat([cls, h], dim=2).reshape(B * T, P + 1, h.shape[-1]), causal=False)
        return out[:, 0, :].reshape(B, T, -1)


class TimeMLP(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.linear_1 = nn.Linear(dim, dim, bias=True)
        self.linear_2 = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear_2(F.silu(self.linear_1(x)))


class FlowEstimator(nn.Module):
    def __init__(self, cfg: dict, kv_heads: int, eps: float, rope: RotaryTable, feat_dim: int):
        super().__init__()
        h = cfg["hidden_size"]
        self.hidden = h
        self.in_proj = nn.Linear(feat_dim, h, bias=True)
        self.cond_proj = nn.Linear(feat_dim, h, bias=True)
        self.out_proj = nn.Linear(h, feat_dim, bias=True)
        self.time_mlp = TimeMLP(h)
        self.delta_time_mlp = TimeMLP(h)
        self.decoder = TransformerStack(h, cfg["intermediate_size"], cfg["num_layers"],
                                        cfg["num_heads"], kv_heads, cfg["head_dim"], eps, rope=rope)

    def _sin_freqs(self) -> np.ndarray:
        half = self.hidden // 2
        freq = getattr(self, "_sin_freq_cache", None)
        if freq is None or freq.shape[0] != half:
            freq = np.exp(np.arange(half, dtype=np.float32) * -(math.log(10000.0) / (half - 1)))
            self._sin_freq_cache = freq
        return freq

    def _as_weight_tensor(self, arr: np.ndarray) -> torch.Tensor:
        w = self.time_mlp.linear_1.weight
        return torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(device=w.device, dtype=w.dtype)

    def _sin_emb(self, val: float) -> torch.Tensor:
        ang = 1000.0 * float(val) * self._sin_freqs()
        return self._as_weight_tensor(np.concatenate([np.sin(ang), np.cos(ang)])[None, :])

    def _sin_emb_batch(self, vals: np.ndarray) -> torch.Tensor:
        ang = 1000.0 * np.asarray(vals, dtype=np.float32)[:, None] * self._sin_freqs()[None, :]
        return self._as_weight_tensor(np.concatenate([np.sin(ang), np.cos(ang)], axis=-1))

    def time_table(self, t_span: np.ndarray) -> torch.Tensor:
        dt0 = self.delta_time_mlp(self._sin_emb(0.0))
        emb = self._sin_emb_batch(t_span[:-1])
        return (self.time_mlp(emb) + dt0)[:, None, None, :]

    def velocity(self, x: torch.Tensor, both_mu: torch.Tensor, t_emb: torch.Tensor,
                 both_cond: torch.Tensor) -> torch.Tensor:
        xp = self.in_proj(x)
        t_b = torch.broadcast_to(t_emb, (both_mu.shape[0], 1, self.hidden))
        seq = torch.cat([both_mu, t_b, both_cond, torch.cat([xp, xp], dim=0)], dim=1)
        hidden, _ = self.decoder(seq, causal=False)
        return self.out_proj(hidden[:, both_cond.shape[1] + both_mu.shape[1] + 1:, :])


class CaramelAcousticModel(nn.Module):
    def __init__(self, cfg: dict, rope_device: str | torch.device = "cpu"):
        super().__init__()
        b = cfg["backbone"]
        lm_rope = RotaryTable(b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                              b["rope_short_factor"], b["rope_long_factor"], cfg["max_length"],
                              device=rope_device)
        local_rope = RotaryTable(cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                                 b["rope_short_factor"], b["rope_long_factor"], 64, device=rope_device)
        self.base_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["num_layers"],
                                        b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                        vocab_size=b["vocab_size"], rope=lm_rope)
        self.residual_lm = TransformerStack(b["hidden_size"], b["intermediate_size"], b["residual_layers"],
                                            b["num_heads"], b["num_kv_heads"], b["head_dim"], b["rms_eps"],
                                            rope=None if b["residual_no_rope"] else lm_rope)
        self.feat_encoder = PatchEncoder(cfg["encoder"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.estimator = FlowEstimator(cfg["flow"], b["num_kv_heads"], b["rms_eps"], local_rope, cfg["feat_dim"])
        self.fsq_layer = BottleneckQuantizer(b["hidden_size"], cfg["fsq_dim"], cfg["fsq_scale"])
        self.enc_to_lm_proj = nn.Linear(cfg["encoder"]["hidden_size"], b["hidden_size"], bias=True)
        self.lm_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.res_to_dit_proj = nn.Linear(b["hidden_size"], cfg["flow"]["hidden_size"], bias=True)
        self.fusion_concat_proj = nn.Linear(b["hidden_size"] * 2, b["hidden_size"], bias=True)
        self.stop_proj = nn.Linear(b["hidden_size"], b["hidden_size"], bias=True)
        self.stop_head = nn.Linear(b["hidden_size"], 2, bias=False)

    def load_checkpoint(self, path: Path, dtype: torch.dtype = torch.float32,
                        device: str | torch.device = "cpu") -> None:
        from safetensors import safe_open

        expected = {k: tuple(v.shape) for k, v in self.state_dict().items()}
        with safe_open(str(path), framework="pt", device="cpu") as f:
            raw_keys = list(f.keys())
            reverse = {}
            extra = []
            for rk in raw_keys:
                mk = rk[len("feat_decoder."):] if rk.startswith("feat_decoder.estimator.") else rk
                if mk in expected:
                    reverse[mk] = rk
                else:
                    extra.append(rk)
            missing = [k for k in expected if k not in reverse]
            if missing or extra:
                raise ValueError(
                    f"Checkpoint {path} does not match model state: "
                    f"missing={missing[:5]} ({len(missing)}), extra={extra[:5]} ({len(extra)})"
                )
            # Load one tensor at a time and assign it directly so a full second copy
            # of the checkpoint never has to live in memory at once.
            for mk, shape in expected.items():
                t = f.get_tensor(reverse[mk])
                if tuple(t.shape) != shape:
                    raise ValueError(
                        f"Shape mismatch for {mk} ({reverse[mk]}): checkpoint {tuple(t.shape)} vs model {shape}"
                    )
                if t.is_floating_point():
                    t = t.to(device=device, dtype=dtype)
                else:
                    t = t.to(device=device)
                self.load_state_dict({mk: t}, strict=False, assign=True)
                del t
        self.requires_grad_(False)


# ---------------------------------------------------------------------------
# Caramel-2 Audio Vocoder
# ---------------------------------------------------------------------------

def _snake(x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    s = torch.sin(a * x)
    return x + (1.0 / (a + 1e-9)) * (s * s)


def _cconv(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, pad: int,
           dil: int = 1, groups: int = 1) -> torch.Tensor:
    if pad > 0:
        x = F.pad(x, (pad, 0))
    return F.conv1d(x, w, stride=1, padding=0, dilation=dil, groups=groups) + b.view(1, -1, 1)


def _snake_vec(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(1, -1, 1)


class CaramelVocoder:
    def __init__(self, path: Path, rates: List[int], device: str | torch.device = "cpu"):
        from safetensors import safe_open

        self.device = torch.device(device)
        self.rates = rates
        with safe_open(str(path), framework="pt", device="cpu") as f:
            def raw(name: str) -> torch.Tensor:
                return f.get_tensor(name).to(device=self.device, dtype=torch.float32)

            in0_raw = raw("in0.w")
            self.in0_g = int(in0_raw.shape[0])
            self.in0_w = in0_raw.transpose(1, 2).contiguous()
            self.in0_b = raw("in0.b")
            self.in1_w = raw("in1.w").transpose(1, 2).contiguous()
            self.in1_b = raw("in1.b")

            self.blocks = []
            for bi, stride in enumerate(rates):
                bp = f"b{bi}"
                pad = math.ceil(stride / 2)
                rus = []
                for ri, dil in enumerate((1, 3, 9)):
                    rp = f"{bp}.r{ri}"
                    w1_raw = raw(f"{rp}.w1")
                    g1 = int(w1_raw.shape[0])
                    rus.append((
                        _snake_vec(raw(f"{rp}.a0")),
                        w1_raw.transpose(1, 2).contiguous(),
                        raw(f"{rp}.b1"),
                        g1,
                        dil,
                        6 * dil,
                        _snake_vec(raw(f"{rp}.a2")),
                        raw(f"{rp}.w3").transpose(1, 2).contiguous(),
                        raw(f"{rp}.b3"),
                    ))
                self.blocks.append((
                    _snake_vec(raw(f"{bp}.sr_scale")),
                    _snake_vec(raw(f"{bp}.sr_bias")),
                    _snake_vec(raw(f"{bp}.up_a")),
                    raw(f"{bp}.up_w").permute(2, 0, 1).contiguous(),
                    raw(f"{bp}.up_b"),
                    stride,
                    pad * 2 - (stride % 2),
                    rus,
                ))
            self.out_a = _snake_vec(raw("out.a"))
            self.out_w = raw("out.w").transpose(1, 2).contiguous()
            self.out_b = raw("out.b")

    def decode(self, latents: torch.Tensor, state: Optional[dict] = None) -> np.ndarray:
        """Decode a full utterance or carry convolution history between live chunks."""
        if isinstance(latents, np.ndarray):
            latents = torch.from_numpy(latents)
        x = latents.to(device=self.device, dtype=torch.float32)
        if x.ndim == 2:
            x = x.unsqueeze(0)
        x = x.transpose(1, 2).contiguous()  # NLC -> NCL

        def causal(key, x, w, b, pad, groups=1, dil=1):
            if state is not None:
                if key in state:
                    x = torch.cat([state[key], x], dim=2)
                else:
                    if pad > 0:
                        x = F.pad(x, (pad, 0))
                if pad > 0:
                    state[key] = x[:, :, -pad:].clone()
                pad = 0
            return _cconv(x, w, b, pad=pad, dil=dil, groups=groups)

        x = causal("in", x, self.in0_w, self.in0_b, 6, self.in0_g)
        x = _cconv(x, self.in1_w, self.in1_b, pad=0)
        for i, (sr_s, sr_b, up_a, up_w, up_b, stride, trim, rus) in enumerate(self.blocks):
            x = _snake(x * sr_s + sr_b, up_a)
            x = F.conv_transpose1d(x, up_w, stride=stride, padding=0)
            if state is not None and trim:
                tail = x[:, :, -trim:].clone()
                x = x[:, :, :-trim]
                if i in state:
                    x = torch.cat([x[:, :, :trim] + state[i], x[:, :, trim:]], dim=2)
                state[i] = tail
            elif trim:
                x = x[:, :, :-trim]
            x = x + up_b.view(1, -1, 1)
            for j, (a0, w1, b1, g1, dil, pad, a2, w3, b3) in enumerate(rus):
                y = causal((i, j), _snake(x, a0), w1, b1, pad, g1, dil)
                x = x + _cconv(_snake(y, a2), w3, b3, pad=0)
        x = torch.tanh(causal("out", _snake(x, self.out_a), self.out_w, self.out_b, 6))
        return x[0, 0, :].detach().to(torch.float32).cpu().numpy()


class TorchEngine:
    """PyTorch implementation of the Caramel-2 acoustic + vocoder forward pass."""

    def __init__(self, weights_dir: Path, cfg: dict, tokenizer, device: str = "auto", dtype=None):
        device_str = resolve_torch_device(device)
        self.device = torch.device(device_str)
        self.torch_dtype = resolve_torch_dtype(dtype, device_str)
        self.dtype_name = "bf16" if self.torch_dtype == torch.bfloat16 else "fp32"

        self.cfg = cfg
        self.patch_size = int(cfg["patch_size"])
        self.feat_dim = int(cfg["feat_dim"])
        self.max_length = int(cfg["max_length"])
        self.tokenizer = tokenizer

        from safetensors import safe_open

        voices_path = weights_dir / "voices.safetensors"
        with safe_open(str(voices_path), framework="pt", device="cpu") as f:
            keys = set(f.keys())
            self.voices: Dict[str, Dict[str, object]] = {}
            for v in VOICES:
                if f"{v}.bk" not in keys:
                    continue
                self.voices[v] = {
                    "bk": f.get_tensor(f"{v}.bk").to(device=self.device, dtype=self.torch_dtype),
                    "bv": f.get_tensor(f"{v}.bv").to(device=self.device, dtype=self.torch_dtype),
                    "rk": f.get_tensor(f"{v}.rk").to(device=self.device, dtype=self.torch_dtype),
                    "rv": f.get_tensor(f"{v}.rv").to(device=self.device, dtype=self.torch_dtype),
                    "vec": f.get_tensor(f"{v}.vec").to(dtype=torch.float32).cpu().numpy().astype(np.float32),
                }

        with torch.device("meta"):
            self.model = CaramelAcousticModel(self.cfg, rope_device=self.device)
        self.model.load_checkpoint(weights_dir / "model.safetensors", dtype=self.torch_dtype, device=self.device)
        self.vocoder = CaramelVocoder(weights_dir / "vocoder.safetensors", self.cfg["vocoder_rates"],
                                      device=self.device)

        self._flow_steps: Dict[int, object] = {}
        self._ar_steps: Dict[Tuple[int, int], object] = {}
        self._sched_cache: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]] = {}

    def _get_schedule(self, n_steps: int, schedule: str = "cosine125_180"):
        key = (n_steps, schedule)
        if key not in self._sched_cache:
            t_span, w_np, zero = _guidance_schedule(n_steps, schedule)
            dts = torch.tensor(t_span[:-1] - t_span[1:], dtype=torch.float32, device=self.device)
            ws = torch.tensor(w_np, dtype=torch.float32, device=self.device)
            t_embs = self.model.estimator.time_table(t_span)
            self._sched_cache[key] = (dts, ws, t_embs, zero)
        return self._sched_cache[key]

    def _get_flow_step(self, batch_size: int = 1):
        if batch_size not in self._flow_steps:
            est = self.model.estimator
            b = int(batch_size)

            def step(x, both_mu, t_emb, both_cond, w_s, dt_s):
                vel = est.velocity(x, both_mu, t_emb, both_cond)
                pos_v, neg_v = vel[:b], vel[b:]
                pf = pos_v.float().reshape(b, -1)
                nf = neg_v.float().reshape(b, -1)
                st = (pf * nf).sum(dim=1, keepdim=True) / ((nf * nf).sum(dim=1, keepdim=True) + 1e-8)
                base = neg_v * st.reshape(b, 1, 1).to(pos_v.dtype)
                guided = base + (w_s * (pos_v - base).float()).to(pos_v.dtype)
                return x - dt_s.to(x.dtype) * guided

            self._flow_steps[batch_size] = step
        return self._flow_steps[batch_size]

    def _get_ar_step(self, cache_len: int, batch_size: int = 1):
        key = (cache_len, batch_size)
        if key not in self._ar_steps:
            m = self.model
            nb, nr = len(m.base_lm.layers), len(m.residual_lm.layers)

            def step(lm_h, pred_feat, pos, *caches):
                pos_i = int(pos)
                bk, bv = list(caches[:nb]), list(caches[nb:2 * nb])
                rk, rv = list(caches[2 * nb:2 * nb + nr]), list(caches[2 * nb + nr:])
                stop = torch.argmax(m.stop_head(F.silu(m.stop_proj(lm_h))), dim=-1)
                emb = m.enc_to_lm_proj(m.feat_encoder(pred_feat[:, None, :, :]))
                idx = torch.arange(cache_len, dtype=torch.long, device=self.device)
                mask = torch.where(
                    idx <= pos_i,
                    torch.zeros((), dtype=lm_h.dtype, device=self.device),
                    torch.full((), -1e9, dtype=lm_h.dtype, device=self.device),
                )[None, None, None, :]
                nlm, nbk, nbv = m.base_lm.step(emb, bk, bv, pos_i, mask)
                nlm_q = m.fsq_layer(nlm)
                rin = m.fusion_concat_proj(torch.cat([nlm_q, emb], dim=-1))
                nres, nrk, nrv = m.residual_lm.step(rin, rk, rv, pos_i, mask)
                return (stop, nlm_q[:, 0, :], nres[:, 0, :], *nbk, *nbv, *nrk, *nrv)

            self._ar_steps[key] = step
        return self._ar_steps[key]

    def _prepare_prefix(self, text: str, voice: str, style: str, schedule: str):
        if voice not in self.voices:
            raise ValueError(f"Unknown voice {voice!r}. Choose from: {', '.join(VOICES)}")
        if style not in STYLES:
            raise ValueError(f"Unknown tone {style!r}. Choose from: {', '.join(STYLES)}")
        if schedule not in SCHEDULES:
            raise ValueError(f"Unknown schedule {schedule!r}. Choose from: {', '.join(SCHEDULES)}")

        prompt_text = f"({STYLES[style]}){text}" if STYLES[style] else text
        text_ids = self.tokenizer.encode(prompt_text) + [AUDIO_START_ID]
        v = self.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])

        prefix_len = ref_prefix_len + len(text_ids)
        cap = min(4096, 6 * (len(text_ids) - 1) + 10)
        cache_len = 512
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, self.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        m = self.model
        tok = torch.tensor(np.asarray(text_ids, dtype=np.int32)[None, :], dtype=torch.long, device=self.device)
        text_emb = m.base_lm.embed_tokens(tok)
        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len

        def pad_cache(t: torch.Tensor) -> torch.Tensor:
            if pad == 0:
                return t
            zeros = torch.zeros((t.shape[0], t.shape[1], pad, t.shape[3]), dtype=t.dtype, device=t.device)
            return torch.cat([t, zeros], dim=2)

        caches = (
            *[pad_cache(kv[0]) for kv in base_kvs],
            *[pad_cache(kv[1]) for kv in base_kvs],
            *[pad_cache(kv[0]) for kv in res_kvs],
            *[pad_cache(kv[1]) for kv in res_kvs],
        )
        prefix_cond = torch.zeros((1, self.patch_size, self.feat_dim), dtype=self.torch_dtype, device=self.device)
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    def _generator(self, seed: int) -> torch.Generator:
        gen = torch.Generator(device=self.device.type)
        gen.manual_seed(int(seed))
        return gen

    def _randn(self, shape, seed: int) -> torch.Tensor:
        gen = self._generator(seed)
        t = torch.randn(shape, generator=gen, device=self.device, dtype=torch.float32)
        if self.torch_dtype != torch.float32:
            t = t.to(self.torch_dtype)
        return t

    def _patches(self, text: str, voice: str, seed: int, steps: int, style: str,
                 schedule: str) -> Iterator[torch.Tensor]:
        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        m = self.model
        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        flow_step = self._get_flow_step(1)
        ar_step = self._get_ar_step(cache_len, 1)
        noise = self._randn((cap, 1, self.patch_size, self.feat_dim), int(seed))

        for i in range(cap):
            mu = torch.cat([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=-1).reshape(1, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat([cp, cp], dim=0)

            x = noise[i]
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            out = ar_step(lm_h, pred, prefix_len + i, *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred
            yield pred
            if i > 2 and int(stop[0].item()) == 1:
                break

    def _patches_batch(self, text: str, voice: str, seed: int, steps: int, style: str,
                       schedule: str, batch_size: int) -> list:
        """Generate `batch_size` seeds in parallel using one shared prefix prefill."""
        b = max(1, min(4, int(batch_size)))
        if b == 1:
            seq = list(self._patches(text, voice, seed, steps, style, schedule))
            return [(torch.cat(seq, dim=1), True)]

        lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len = self._prepare_prefix(
            text, voice, style, schedule
        )
        m = self.model
        lm_h = lm_h.repeat(b, 1)
        res_h = res_h.repeat(b, 1)
        prefix_cond = prefix_cond.repeat(b, 1, 1)
        caches = tuple(c.repeat(b, 1, 1, 1) for c in caches)

        noises = [self._randn((cap, 1, self.patch_size, self.feat_dim), int(seed) + k) for k in range(b)]
        noise = torch.cat(noises, dim=1)

        dts, ws, t_embs, zero = self._get_schedule(steps, schedule)
        flow_step = self._get_flow_step(b)
        ar_step = self._get_ar_step(cache_len, b)

        seqs = [[] for _ in range(b)]
        done = [False] * b
        finish_lens = []
        runaway_cap = cap

        for i in range(cap):
            mu = torch.cat([m.lm_to_dit_proj(lm_h), m.res_to_dit_proj(res_h)], dim=-1).reshape(b, 2, -1)
            both_mu = torch.cat([mu, torch.zeros_like(mu)], dim=0)
            cp = m.estimator.cond_proj(prefix_cond)
            both_cond = torch.cat([cp, cp], dim=0)

            x = noise[i]
            for j in range(zero, steps):
                x = flow_step(x, both_mu, t_embs[j], both_cond, ws[j], dts[j])
            pred = x

            out = ar_step(lm_h, pred, prefix_len + i, *caches)
            stop, lm_h, res_h, caches = out[0], out[1], out[2], out[3:]
            prefix_cond = pred

            stops = stop.tolist()
            for k in range(b):
                if not done[k]:
                    seqs[k].append(pred[k:k + 1])
                    if i > 2 and int(stops[k]) == 1:
                        done[k] = True
                        finish_lens.append(i + 1)

            if all(done):
                break
            if len(finish_lens) >= (b + 1) // 2:
                runaway_cap = min(cap, int(np.median(finish_lens) * 1.35) + 4)
            if i + 1 >= runaway_cap:
                break

        return [(torch.cat(seqs[k], dim=1), done[k]) for k in range(b)]

    def decode(self, patches: torch.Tensor, state: Optional[dict] = None) -> np.ndarray:
        return self.vocoder.decode(patches, state)

    def concat_patches(self, patches: List[torch.Tensor]) -> torch.Tensor:
        return torch.cat(patches, dim=1)

    def to_numpy(self, patches: torch.Tensor) -> np.ndarray:
        return patches.detach().to(torch.float32).cpu().numpy().astype(np.float32)

    def clear_cache(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
