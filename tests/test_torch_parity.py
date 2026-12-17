# SPDX-License-Identifier: Apache-2.0
"""Numerical parity checks for the PyTorch backend against the MLX backend.

Synthetic tests build a tiny model/vocoder checkpoint from random weights and
exercise every building block plus a deterministic end-to-end generation.
Real-weight tests run each backend in its own subprocess, exchange bounded
array outputs through .npz files, and never hold two full models in memory.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import caramel  # noqa: E402
import caramel_torch as ct  # noqa: E402

WEIGHTS = ROOT / "weights"
PARITY_AVAILABLE = (
    importlib.util.find_spec("mlx") is not None
    and importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("safetensors") is not None
)
REAL_WEIGHTS_AVAILABLE = PARITY_AVAILABLE and all(
    (WEIGHTS / name).is_file()
    for name in ("model.safetensors", "vocoder.safetensors", "voices.safetensors",
                 "config.json", "tokenizer.json")
)
TORCH_AVAILABLE = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("safetensors") is not None
)


def _diff(a, b) -> tuple[float, float]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise AssertionError(f"shape mismatch: {a.shape} vs {b.shape}")
    d = np.abs(a - b)
    if d.size == 0:
        return 0.0, 0.0
    return float(d.max()), float(np.sqrt(np.mean(d * d)))


def _tiny_config() -> dict:
    return {
        "model": "caramel-2-tiny",
        "sample_rate": 48000,
        "patch_size": 2,
        "feat_dim": 4,
        "max_length": 16,
        "fsq_dim": 8,
        "fsq_scale": 9,
        "backbone": {
            "vocab_size": 128,
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "head_dim": 4,
            "rms_eps": 1e-5,
            "rope_theta": 10000,
            "max_pos": 64,
            "rope_orig_max_pos": 64,
            "rope_short_factor": [1.0, 1.0],
            "rope_long_factor": [1.0, 1.0],
            "residual_layers": 1,
            "residual_no_rope": True,
        },
        "encoder": {
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_layers": 1,
            "num_heads": 4,
            "head_dim": 4,
        },
        "flow": {
            "hidden_size": 16,
            "intermediate_size": 24,
            "num_layers": 1,
            "num_heads": 4,
            "head_dim": 4,
        },
        "vocoder_rates": [2, 2],
    }


class _FixedTokenizer:
    def encode(self, text: str) -> list[int]:
        return [1, 2, 3, 5]


def _tiny_vocoder_state(rates: list[int], feat_dim: int, seed: int = 99) -> dict:
    rng = np.random.default_rng(seed)

    def arr(shape, scale=0.08):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    def positive(shape, scale=0.15):
        return np.exp(rng.standard_normal(shape) * scale).astype(np.float32)

    sd = {}
    c0 = feat_dim
    sd["in0.w"] = arr((c0, 7, 1), 0.1)
    sd["in0.b"] = arr((c0,), 0.01)
    c1 = 8
    sd["in1.w"] = arr((c1, 1, c0), 0.1)
    sd["in1.b"] = arr((c1,), 0.01)
    in_ch = c1
    for bi, stride in enumerate(rates):
        out_ch = in_ch // 2
        if out_ch < 1:
            raise ValueError("tiny vocoder needs fewer channels/rates")
        bp = f"b{bi}"
        sd[f"{bp}.sr_scale"] = (1.0 + rng.standard_normal((1, 1, in_ch)) * 0.05).astype(np.float32)
        sd[f"{bp}.sr_bias"] = arr((1, 1, in_ch), 0.01)
        sd[f"{bp}.up_a"] = positive((1, 1, in_ch))
        sd[f"{bp}.up_w"] = arr((out_ch, 2 * stride, in_ch), 0.5 / math.sqrt(in_ch))
        sd[f"{bp}.up_b"] = arr((out_ch,), 0.01)
        for ri, dil in enumerate((1, 3, 9)):
            rp = f"{bp}.r{ri}"
            sd[f"{rp}.a0"] = positive((1, 1, out_ch))
            sd[f"{rp}.w1"] = arr((out_ch, 7, 1), 0.1)
            sd[f"{rp}.b1"] = arr((out_ch,), 0.01)
            sd[f"{rp}.a2"] = positive((1, 1, out_ch))
            sd[f"{rp}.w3"] = arr((out_ch, 1, out_ch), 0.5 / math.sqrt(out_ch))
            sd[f"{rp}.b3"] = arr((out_ch,), 0.01)
        in_ch = out_ch
    sd["out.a"] = positive((1, 1, in_ch))
    sd["out.w"] = arr((1, 7, in_ch), 0.1)
    sd["out.b"] = arr((1,), 0.01)
    return sd


def _write_tiny_weights(weights_dir: Path) -> dict:
    from safetensors.numpy import save_file

    cfg = _tiny_config()
    model = ct.CaramelAcousticModel(cfg)
    rng = np.random.default_rng(12345)
    raw = {}
    for key, tensor in model.state_dict().items():
        shape = tuple(tensor.shape)
        if "layernorm.weight" in key:
            data = np.ones(shape, dtype=np.float32)
        elif key == "stop_head.weight":
            data = np.zeros(shape, dtype=np.float32)
        else:
            data = (rng.standard_normal(shape) * 0.03).astype(np.float32)
        raw_key = "feat_decoder." + key if key.startswith("estimator.") else key
        raw[raw_key] = data
    save_file(raw, str(weights_dir / "model.safetensors"))

    b = cfg["backbone"]
    voices = {}
    for voice in caramel.VOICES:
        for name, layers in (
            ("bk", b["num_layers"]),
            ("bv", b["num_layers"]),
            ("rk", b["residual_layers"]),
            ("rv", b["residual_layers"]),
        ):
            shape = (layers, 1, b["num_kv_heads"], 3, b["head_dim"])
            voices[f"{voice}.{name}"] = (rng.standard_normal(shape) * 0.05).astype(np.float32)
        voices[f"{voice}.vec"] = rng.standard_normal((cfg["feat_dim"],)).astype(np.float32)
    save_file(voices, str(weights_dir / "voices.safetensors"))
    save_file(_tiny_vocoder_state(cfg["vocoder_rates"], cfg["feat_dim"]),
              str(weights_dir / "vocoder.safetensors"))
    return cfg


class _NoiseSource:
    def __init__(self):
        self.count = 0

    def reset(self):
        self.count = 0

    def next(self, shape) -> np.ndarray:
        rng = np.random.default_rng(7000 + self.count)
        self.count += 1
        return rng.standard_normal(tuple(shape)).astype(np.float32)


@unittest.skipUnless(PARITY_AVAILABLE, "mlx, torch and safetensors are required for parity tests")
class SyntheticParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not PARITY_AVAILABLE:
            raise unittest.SkipTest("mlx/torch/safetensors unavailable")
        import caramel_mlx as cm
        import mlx.core as mx
        import torch

        cls.cm = cm
        cls.mx = mx
        cls.torch = torch
        base = Path("/tmp/opencode") if Path("/tmp/opencode").is_dir() else None
        cls._tmp = tempfile.TemporaryDirectory(prefix="caramel-parity-", dir=str(base) if base else None)
        cls.weights_dir = Path(cls._tmp.name)
        cls.cfg = _write_tiny_weights(cls.weights_dir)
        cls.tok = _FixedTokenizer()
        cls.mlx_engine = cm.MLXEngine(cls.weights_dir, cls.cfg, cls.tok)
        cls.torch_engine = ct.TorchEngine(
            cls.weights_dir, cls.cfg, cls.tok, device="cpu", dtype="bf16"
        )

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _mx_np(self, x):
        return np.array(x.astype(self.mx.float32), dtype=np.float32)

    def _torch_np(self, x):
        return x.detach().to(self.torch.float32).cpu().numpy().astype(np.float32)

    def _mx_bf16(self, arr):
        return self.mx.array(np.asarray(arr, dtype=np.float32)).astype(self.mx.bfloat16)

    def _torch_bf16(self, arr):
        return self.torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(self.torch.bfloat16)

    def _assert_close(self, a, b, max_abs, rms, label=""):
        got = _diff(a, b)
        self.assertLessEqual(got[0], max_abs, f"{label} max_abs={got[0]} rms={got[1]}")
        self.assertLessEqual(got[1], rms, f"{label} max_abs={got[0]} rms={got[1]}")
        return got

    def test_rotary_table_and_rope(self):
        b = self.cfg["backbone"]
        args = (b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
                b["rope_short_factor"], b["rope_long_factor"], 16)
        rope_mx = self.cm.RotaryTable(*args)
        rope_t = ct.RotaryTable(*args)
        cos_mx, sin_mx = rope_mx.slice(5, 2)
        cos_t, sin_t = rope_t.slice(5, 2)
        self._assert_close(self._mx_np(cos_mx), self._torch_np(cos_t), 1e-6, 1e-6, "rotary cos")
        self._assert_close(self._mx_np(sin_mx), self._torch_np(sin_t), 1e-6, 1e-6, "rotary sin")
        pos = 3
        at_mx = rope_mx.at(self.mx.array(pos, dtype=self.mx.int32))
        at_t = rope_t.at(pos)
        self._assert_close(self._mx_np(at_mx[0]), self._torch_np(at_t[0]), 1e-6, 1e-6, "rotary at")

        rng = np.random.default_rng(1)
        q = rng.standard_normal((1, 2, 5, b["head_dim"])).astype(np.float32)
        k = rng.standard_normal((1, 2, 5, b["head_dim"])).astype(np.float32)
        q_mx = self._mx_bf16(q)
        k_mx = self._mx_bf16(k)
        q_t = self._torch_bf16(q)
        k_t = self._torch_bf16(k)
        rq_mx, rk_mx = self.cm._apply_rope(q_mx, k_mx, cos_mx, sin_mx)
        rq_t, rk_t = ct._apply_rope(q_t, k_t, cos_t, sin_t)
        self._assert_close(self._mx_np(rq_mx), self._torch_np(rq_t), 1e-2, 1e-3, "apply_rope q")
        self._assert_close(self._mx_np(rk_mx), self._torch_np(rk_t), 1e-2, 1e-3, "apply_rope k")
        half = q.shape[-1] // 2
        self._assert_close(
            self._mx_np(self.cm._rotate_half(q_mx)),
            self._torch_np(ct._rotate_half(q_t)), 1e-2, 1e-3, "rotate_half",
        )
        self.assertGreater(half, 0)

    def test_attention_prefill_and_step(self):
        b = self.cfg["backbone"]
        attn_mx = self.mlx_engine.model.base_lm.layers[0].self_attn
        attn_t = self.torch_engine.model.base_lm.layers[0].self_attn
        rope_mx = self.mlx_engine.model.base_lm._rope
        rope_t = self.torch_engine.model.base_lm._rope
        rng = np.random.default_rng(2)

        x = (rng.standard_normal((1, 4, b["hidden_size"])) * 0.2).astype(np.float32)
        x_mx = self._mx_bf16(x)
        x_t = self._torch_bf16(x)
        out_mx, (k_mx, v_mx) = attn_mx(x_mx, rope_mx.slice(4), True)
        out_t, (k_t, v_t) = attn_t(x_t, rope_t.slice(4), True)
        self._assert_close(self._mx_np(out_mx), self._torch_np(out_t), 0.05, 0.01, "attention prefill")
        self._assert_close(self._mx_np(k_mx), self._torch_np(k_t), 0.05, 0.01, "attention k")
        self._assert_close(self._mx_np(v_mx), self._torch_np(v_t), 0.05, 0.01, "attention v")

        # Causal prefill with a voice/past prefix uses bottom-right alignment.
        past = rng.standard_normal((1, b["num_kv_heads"], 3, b["head_dim"])).astype(np.float32)
        pk_mx = self._mx_bf16(past)
        pv_mx = self._mx_bf16(past * 0.5)
        pk_t = self._torch_bf16(past)
        pv_t = self._torch_bf16(past * 0.5)
        out2_mx, (k2_mx, v2_mx) = attn_mx(x_mx, rope_mx.slice(4, 3), True, (pk_mx, pv_mx))
        out2_t, (k2_t, v2_t) = attn_t(x_t, rope_t.slice(4, 3), True, (pk_t, pv_t))
        self._assert_close(self._mx_np(out2_mx), self._torch_np(out2_t), 0.05, 0.01, "attention past")
        self._assert_close(self._mx_np(k2_mx), self._torch_np(k2_t), 0.05, 0.01, "attention past k")

        cache_len = 8
        pos = 3
        kc = rng.standard_normal((1, b["num_kv_heads"], cache_len, b["head_dim"])).astype(np.float32)
        vc = rng.standard_normal((1, b["num_kv_heads"], cache_len, b["head_dim"])).astype(np.float32)
        x_step = (rng.standard_normal((1, 1, b["hidden_size"])) * 0.2).astype(np.float32)
        mask_np = np.where(np.arange(cache_len) <= pos, 0.0, -1e9).astype(np.float32)[None, None, None, :]
        kc_mx, vc_mx = self._mx_bf16(kc), self._mx_bf16(vc)
        kc_t, vc_t = self._torch_bf16(kc), self._torch_bf16(vc)
        out_s_mx, kcs_mx, vcs_mx = attn_mx.step(
            self._mx_bf16(x_step), rope_mx.at(self.mx.array(pos, dtype=self.mx.int32)),
            kc_mx, vc_mx, self.mx.array(pos, dtype=self.mx.int32), self._mx_bf16(mask_np),
        )
        out_s_t, kcs_t, vcs_t = attn_t.step(
            self._torch_bf16(x_step), rope_t.at(pos), kc_t, vc_t, pos, self._torch_bf16(mask_np)
        )
        self._assert_close(self._mx_np(out_s_mx), self._torch_np(out_s_t), 0.05, 0.01, "attention step")
        self._assert_close(self._mx_np(kcs_mx), self._torch_np(kcs_t), 0.05, 0.01, "attention step k")
        self._assert_close(self._mx_np(vcs_mx), self._torch_np(vcs_t), 0.05, 0.01, "attention step v")

    def test_swiglu_and_rmsnorm(self):
        b = self.cfg["backbone"]
        rng = np.random.default_rng(3)
        x = (rng.standard_normal((1, 3, b["hidden_size"])) * 0.3).astype(np.float32)
        x_mx = self._mx_bf16(x)
        x_t = self._torch_bf16(x)
        mlp_mx = self.mlx_engine.model.base_lm.layers[0].mlp
        mlp_t = self.torch_engine.model.base_lm.layers[0].mlp
        self._assert_close(self._mx_np(mlp_mx(x_mx)), self._torch_np(mlp_t(x_t)), 0.02, 0.005, "swiglu")
        norm_mx = self.mlx_engine.model.base_lm.layers[0].input_layernorm
        norm_t = self.torch_engine.model.base_lm.layers[0].input_layernorm
        self._assert_close(self._mx_np(norm_mx(x_mx)), self._torch_np(norm_t(x_t)), 0.05, 0.01, "rmsnorm")

    def test_transformer_stack_prefill_and_step(self):
        b = self.cfg["backbone"]
        rng = np.random.default_rng(4)
        base_mx = self.mlx_engine.model.base_lm
        base_t = self.torch_engine.model.base_lm
        ids = np.array([[1, 2, 3, 5]], dtype=np.int32)
        emb_mx = base_mx.embed_tokens(self.mx.array(ids))
        emb_t = base_t.embed_tokens(self.torch.from_numpy(ids.astype(np.int64)))
        self._assert_close(self._mx_np(emb_mx), self._torch_np(emb_t), 0.01, 0.005, "embedding")

        x = (rng.standard_normal((1, 4, b["hidden_size"])) * 0.2).astype(np.float32)
        out_mx, kvs_mx = base_mx(self._mx_bf16(x), causal=True)
        out_t, kvs_t = base_t(self._torch_bf16(x), causal=True)
        self._assert_close(self._mx_np(out_mx), self._torch_np(out_t), 0.05, 0.01, "base stack")
        for i, ((km, vm), (kt, vt)) in enumerate(zip(kvs_mx, kvs_t)):
            self._assert_close(self._mx_np(km), self._torch_np(kt), 0.05, 0.01, f"base k{i}")
            self._assert_close(self._mx_np(vm), self._torch_np(vt), 0.05, 0.01, f"base v{i}")

        # AR-style single-token step with padded KV caches.
        cache_len = 8
        pos = 3
        kcs_np = []
        vcs_np = []
        for km, vm in kvs_mx:
            k_np = self._mx_np(km)
            v_np = self._mx_np(vm)
            pad = ((0, 0), (0, 0), (0, cache_len - k_np.shape[2]), (0, 0))
            kcs_np.append(np.pad(k_np, pad).astype(np.float32))
            vcs_np.append(np.pad(v_np, pad).astype(np.float32))
        mask_np = np.where(np.arange(cache_len) <= pos, 0.0, -1e9).astype(np.float32)[None, None, None, :]
        x_step = (rng.standard_normal((1, 1, b["hidden_size"])) * 0.2).astype(np.float32)
        out_s_mx, nks_mx, nvs_mx = base_mx.step(
            self._mx_bf16(x_step), [self._mx_bf16(k) for k in kcs_np],
            [self._mx_bf16(v) for v in vcs_np],
            self.mx.array(pos, dtype=self.mx.int32), self._mx_bf16(mask_np),
        )
        out_s_t, nks_t, nvs_t = base_t.step(
            self._torch_bf16(x_step), [self._torch_bf16(k) for k in kcs_np],
            [self._torch_bf16(v) for v in vcs_np], pos, self._torch_bf16(mask_np),
        )
        self._assert_close(self._mx_np(out_s_mx), self._torch_np(out_s_t), 0.05, 0.01, "base step")
        for i, (km, kt) in enumerate(zip(nks_mx, nks_t)):
            self._assert_close(self._mx_np(km), self._torch_np(kt), 0.05, 0.01, f"base step k{i}")
        for i, (vm, vt) in enumerate(zip(nvs_mx, nvs_t)):
            self._assert_close(self._mx_np(vm), self._torch_np(vt), 0.05, 0.01, f"base step v{i}")

    def test_patch_encoder_and_fsq(self):
        cfg = self.cfg
        rng = np.random.default_rng(5)
        x = (rng.standard_normal((1, 2, cfg["patch_size"], cfg["feat_dim"])) * 0.2).astype(np.float32)
        enc_mx = self.mlx_engine.model.feat_encoder(self._mx_bf16(x))
        enc_t = self.torch_engine.model.feat_encoder(self._torch_bf16(x))
        self._assert_close(self._mx_np(enc_mx), self._torch_np(enc_t), 0.05, 0.01, "patch encoder")

        h = rng.standard_normal((1, 3, cfg["backbone"]["hidden_size"])).astype(np.float32)
        fsq_mx = self.mlx_engine.model.fsq_layer(self._mx_bf16(h))
        fsq_t = self.torch_engine.model.fsq_layer(self._torch_bf16(h))
        self._assert_close(self._mx_np(fsq_mx), self._torch_np(fsq_t), 0.05, 0.01, "fsq")

    def test_flow_estimator_time_table_and_velocity(self):
        cfg = self.cfg
        flow_h = cfg["flow"]["hidden_size"]
        t_span, _, _ = caramel._guidance_schedule(8, "flat125")
        tt_mx = self.mlx_engine.model.estimator.time_table(t_span)
        tt_t = self.torch_engine.model.estimator.time_table(t_span)
        self._assert_close(self._mx_np(tt_mx), self._torch_np(tt_t), 0.5, 0.03, "time_table")

        rng = np.random.default_rng(6)
        x = (rng.standard_normal((1, cfg["patch_size"], cfg["feat_dim"])) * 0.2).astype(np.float32)
        both_mu = (rng.standard_normal((2, 2, flow_h)) * 0.1).astype(np.float32)
        t_emb = self._mx_np(tt_mx[0])
        both_cond = (rng.standard_normal((2, 2, flow_h)) * 0.1).astype(np.float32)
        v_mx = self.mlx_engine.model.estimator.velocity(
            self._mx_bf16(x), self._mx_bf16(both_mu), self._mx_bf16(t_emb), self._mx_bf16(both_cond)
        )
        v_t = self.torch_engine.model.estimator.velocity(
            self._torch_bf16(x), self._torch_bf16(both_mu), self._torch_bf16(t_emb),
            self._torch_bf16(both_cond),
        )
        self._assert_close(self._mx_np(v_mx), self._torch_np(v_t), 0.05, 0.01, "velocity")

    def test_vocoder_and_streaming_state(self):
        rng = np.random.default_rng(7)
        lat = rng.standard_normal((1, 3, self.cfg["feat_dim"])).astype(np.float32)
        voc_mx = self.mlx_engine.vocoder
        voc_t = self.torch_engine.vocoder
        out_mx = voc_mx.decode(self.mx.array(lat))
        out_t = voc_t.decode(lat)
        self._assert_close(out_mx, out_t, 1e-4, 1e-5, "vocoder full")

        state_mx = {}
        a_mx = voc_mx.decode(self.mx.array(lat[:, :2, :].copy()), state_mx)
        b_mx = voc_mx.decode(self.mx.array(lat[:, 2:, :].copy()), state_mx)
        state_t = {}
        a_t = voc_t.decode(lat[:, :2, :].copy(), state_t)
        b_t = voc_t.decode(lat[:, 2:, :].copy(), state_t)
        self._assert_close(a_mx, a_t, 1e-4, 1e-5, "vocoder stream first")
        self._assert_close(b_mx, b_t, 1e-4, 1e-5, "vocoder stream second")
        self._assert_close(np.concatenate([a_mx, b_mx]), out_mx, 1e-4, 1e-5, "mlx stream vs full")
        self._assert_close(np.concatenate([a_t, b_t]), out_t, 1e-4, 1e-5, "torch stream vs full")

    def test_engine_prefix_and_schedule(self):
        voice = caramel.VOICES[0]
        p_mx = self.mlx_engine._prepare_prefix("hello", voice, "normal", "flat125")
        p_t = self.torch_engine._prepare_prefix("hello", voice, "normal", "flat125")
        for idx, label in ((0, "lm_h"), (1, "res_h"), (2, "prefix_cond")):
            self._assert_close(self._mx_np(p_mx[idx]), self._torch_np(p_t[idx]), 0.05, 0.01, label)
        self.assertEqual(p_mx[4:], p_t[4:])
        self.assertEqual(len(p_mx[3]), len(p_t[3]))
        for i, (a, b) in enumerate(zip(p_mx[3], p_t[3])):
            self._assert_close(self._mx_np(a), self._torch_np(b), 0.05, 0.01, f"cache {i}")

        s_mx = self.mlx_engine._get_schedule(3, "flat125")
        s_t = self.torch_engine._get_schedule(3, "flat125")
        self._assert_close(self._mx_np(s_mx[0]), self._torch_np(s_t[0]), 1e-6, 1e-6, "dts")
        self._assert_close(self._mx_np(s_mx[1]), self._torch_np(s_t[1]), 1e-6, 1e-6, "weights")
        self._assert_close(self._mx_np(s_mx[2]), self._torch_np(s_t[2]), 0.5, 0.03, "t_embs")
        self.assertEqual(s_mx[3], s_t[3])

    def _run_noisy_batch(self, engine, role: str, batch_size: int = 2):
        noise = _NoiseSource()
        kwargs = dict(text="hello", voice=caramel.VOICES[0], seed=7, steps=2,
                      style="normal", schedule="flat125", batch_size=batch_size)
        if role == "mlx":
            orig = self.mx.random.normal

            def fake_normal(shape, dtype=None):
                arr = noise.next(shape)
                out = self.mx.array(arr)
                return out.astype(dtype) if dtype is not None else out.astype(self.mx.float32)

            self.mx.random.normal = fake_normal
            try:
                result = engine._patches_batch(**kwargs)
            finally:
                self.mx.random.normal = orig
            return [(self._mx_np(p), done) for p, done in result]

        def fake_randn(shape, seed):
            arr = noise.next(shape)
            return self.torch.from_numpy(arr).to(device=engine.device, dtype=engine.torch_dtype)

        orig_randn = engine._randn
        engine._randn = fake_randn
        try:
            result = engine._patches_batch(**kwargs)
        finally:
            engine._randn = orig_randn
        return [(self._torch_np(p), done) for p, done in result]

    def test_full_tiny_e2e_patches_and_audio(self):
        cands_mx = self._run_noisy_batch(self.mlx_engine, "mlx", batch_size=2)
        cands_t = self._run_noisy_batch(self.torch_engine, "torch", batch_size=2)
        self.assertEqual(len(cands_mx), len(cands_t))
        for i, ((p_mx, done_mx), (p_t, done_t)) in enumerate(zip(cands_mx, cands_t)):
            self.assertEqual(done_mx, done_t, f"candidate {i} stop flag")
            self._assert_close(p_mx, p_t, 0.05, 0.01, f"e2e patches {i}")
            audio_mx = self.mlx_engine.decode(self.mx.array(p_mx))
            audio_t = self.torch_engine.decode(p_t)
            self._assert_close(audio_mx, audio_t, 1e-3, 1e-4, f"e2e audio {i}")
            self.assertEqual(audio_mx.dtype, np.float32)
            self.assertGreater(audio_mx.size, 0)

    def test_torch_engine_uses_meta_safe_loading_and_fp32_vocoder(self):
        for name, param in self.torch_engine.model.named_parameters():
            self.assertNotEqual(param.device.type, "meta", name)
            self.assertEqual(param.dtype, self.torch.bfloat16, name)
        for buf in self.torch_engine.model.buffers():
            self.assertNotEqual(buf.device.type, "meta")
            self.assertEqual(buf.dtype, self.torch.bfloat16)
        # Vocoder stays FP32 even when the acoustic model is BF16.
        for tensor in (self.torch_engine.vocoder.in0_w, self.torch_engine.vocoder.in1_w,
                       self.torch_engine.vocoder.out_w):
            self.assertEqual(tensor.dtype, self.torch.float32)
            self.assertEqual(tensor.device.type, "cpu")


@unittest.skipUnless(TORCH_AVAILABLE, "torch and safetensors are required")
class TorchSyntheticSmokeTests(unittest.TestCase):
    """Torch-only synthetic smoke test (used by the Windows CI workflow)."""

    def test_torch_only_synthetic_generation_and_vocoder(self):
        import torch

        base = Path("/tmp/opencode") if Path("/tmp/opencode").is_dir() else None
        with tempfile.TemporaryDirectory(
            prefix="caramel-torch-smoke-", dir=str(base) if base else None
        ) as td:
            weights_dir = Path(td)
            cfg = _write_tiny_weights(weights_dir)
            engine = ct.TorchEngine(
                weights_dir, cfg, _FixedTokenizer(), device="cpu", dtype="bf16"
            )
            self.assertEqual(engine.torch_dtype, torch.bfloat16)

            voc = engine.vocoder
            lat = np.random.default_rng(11).standard_normal((1, 4, cfg["feat_dim"])).astype(np.float32)
            full = voc.decode(lat)
            state = {}
            first = voc.decode(lat[:, :2, :].copy(), state)
            second = voc.decode(lat[:, 2:, :].copy(), state)
            streamed = np.concatenate([first, second])
            max_abs, rms = _diff(full, streamed)
            self.assertLessEqual(max_abs, 1e-4)
            self.assertLessEqual(rms, 1e-5)
            self.assertTrue(np.isfinite(full).all())
            self.assertEqual(full.dtype, np.float32)

            noise = _NoiseSource()
            orig_randn = engine._randn
            engine._randn = lambda shape, seed: torch.from_numpy(noise.next(shape)).to(
                device=engine.device, dtype=engine.torch_dtype
            )
            try:
                candidates = engine._patches_batch(
                    text="hello", voice=caramel.VOICES[0], seed=7, steps=2,
                    style="normal", schedule="flat125", batch_size=2,
                )
            finally:
                engine._randn = orig_randn
            self.assertEqual(len(candidates), 2)
            for patches, done in candidates:
                self.assertIsInstance(done, bool)
                self.assertEqual(patches.shape[0], 1)
                self.assertEqual(patches.shape[2], cfg["feat_dim"])
                self.assertGreater(patches.shape[1], 0)
                audio = engine.decode(patches)
                self.assertGreater(audio.size, 0)
                self.assertTrue(np.isfinite(audio).all())


class TorchDeviceDtypeTests(unittest.TestCase):
    def test_device_and_dtype_rules(self):
        import torch

        self.assertEqual(ct.resolve_torch_device("cpu"), "cpu")
        self.assertIn(ct.resolve_torch_device("auto"), ("cpu", "cuda"))
        with self.assertRaises(ValueError):
            ct.resolve_torch_device("bogus")
        with mock.patch.object(torch.cuda, "is_available", return_value=False):
            with self.assertRaises(RuntimeError):
                ct.resolve_torch_device("cuda")
            self.assertEqual(ct.resolve_torch_dtype(None, "cpu"), torch.float32)
        self.assertEqual(ct.resolve_torch_dtype("fp32", "cpu"), torch.float32)
        self.assertEqual(ct.resolve_torch_dtype("bf16", "cpu"), torch.bfloat16)
        with self.assertRaises(ValueError):
            ct.resolve_torch_dtype("fp64", "cpu")
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "is_bf16_supported", return_value=True):
            self.assertEqual(ct.resolve_torch_dtype(None, "cuda"), torch.bfloat16)
        with mock.patch.object(torch.cuda, "is_available", return_value=True), \
                mock.patch.object(torch.cuda, "is_bf16_supported", return_value=False):
            self.assertEqual(ct.resolve_torch_dtype(None, "cuda"), torch.float32)
            with self.assertRaises(RuntimeError):
                ct.resolve_torch_dtype("bf16", "cuda")


def _real_worker_main(role: str, out_path: Path) -> None:
    """Run one bounded real-weight workload in a fresh process."""
    from safetensors import safe_open

    cfg = json.loads((WEIGHTS / "config.json").read_text(encoding="utf-8"))
    b = cfg["backbone"]
    t_span, _, _ = caramel._guidance_schedule(16, "cosine125_180")
    out = {}
    model_path = str(WEIGHTS / "model.safetensors")

    if role == "mlx":
        import mlx.core as mx
        import caramel_mlx as cm

        rope = cm.RotaryTable(
            cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
            b["rope_short_factor"], b["rope_long_factor"], 64,
        )
        est = cm.FlowEstimator(
            cfg["flow"], b["num_kv_heads"], b["rms_eps"], rope, cfg["feat_dim"]
        )
        needed = {}
        with safe_open(model_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(("feat_decoder.estimator.time_mlp.",
                                 "feat_decoder.estimator.delta_time_mlp.")):
                    key = k[len("feat_decoder.estimator."):]
                    needed[key] = mx.array(f.get_tensor(k).float().numpy()).astype(mx.bfloat16)
        est.load_weights(list(needed.items()), strict=False)
        mx.eval(*needed.values())
        tt = est.time_table(t_span)
        mx.eval(tt)
        out["time_table"] = np.array(tt.astype(mx.float32), dtype=np.float32)

        voc = cm.CaramelVocoder(WEIGHTS / "vocoder.safetensors", cfg["vocoder_rates"])
        rng = np.random.default_rng(42)
        lat_np = rng.standard_normal((1, 4, 64)).astype(np.float32)
        out["vocoder_full"] = np.asarray(voc.decode(mx.array(lat_np)), dtype=np.float32)
        state = {}
        out["vocoder_c1"] = np.asarray(voc.decode(mx.array(lat_np[:, :2, :].copy()), state), np.float32)
        out["vocoder_c2"] = np.asarray(voc.decode(mx.array(lat_np[:, 2:, :].copy()), state), np.float32)

        prefix = "base_lm.layers.0."
        block = cm.TransformerBlock(
            b["hidden_size"], b["intermediate_size"], b["num_heads"], b["num_kv_heads"],
            b["head_dim"], b["rms_eps"],
        )
        with safe_open(model_path, framework="pt", device="cpu") as f:
            raw = {}
            for k in f.keys():
                if k.startswith(prefix):
                    raw[k[len(prefix):]] = mx.array(f.get_tensor(k).float().numpy()).astype(mx.bfloat16)
        q = raw["self_attn.q_proj.weight"]
        k = raw["self_attn.k_proj.weight"]
        v = raw["self_attn.v_proj.weight"]
        g = raw["mlp.gate_proj.weight"]
        u = raw["mlp.up_proj.weight"]
        weights = [
            ("self_attn.qkv_proj.weight", mx.concatenate([q, k, v], axis=0)),
            ("self_attn.o_proj.weight", raw["self_attn.o_proj.weight"]),
            ("mlp.gate_up_proj.weight", mx.concatenate([g, u], axis=0)),
            ("mlp.down_proj.weight", raw["mlp.down_proj.weight"]),
            ("input_layernorm.weight", raw["input_layernorm.weight"]),
            ("post_attention_layernorm.weight", raw["post_attention_layernorm.weight"]),
        ]
        block.load_weights(weights, strict=True)
        mx.eval(block.parameters())
        block_rope = cm.RotaryTable(
            b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
            b["rope_short_factor"], b["rope_long_factor"], 64,
        )
        x_np = (np.random.default_rng(123).standard_normal((1, 3, b["hidden_size"])) * 0.2).astype(np.float32)
        block_out, block_kv = block(mx.array(x_np).astype(mx.bfloat16), block_rope.slice(3, 0), True)
        mx.eval(block_out, block_kv[0], block_kv[1])
        out["block_out"] = np.array(block_out.astype(mx.float32), dtype=np.float32)
        out["block_k"] = np.array(block_kv[0].astype(mx.float32), dtype=np.float32)
        out["block_v"] = np.array(block_kv[1].astype(mx.float32), dtype=np.float32)
    else:
        import torch

        rope = ct.RotaryTable(
            cfg["flow"]["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
            b["rope_short_factor"], b["rope_long_factor"], 64, device="cpu",
        )
        est = ct.FlowEstimator(
            cfg["flow"], b["num_kv_heads"], b["rms_eps"], rope, cfg["feat_dim"]
        ).to(dtype=torch.bfloat16)
        with safe_open(model_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.startswith(("feat_decoder.estimator.time_mlp.",
                                 "feat_decoder.estimator.delta_time_mlp.")):
                    key = k[len("feat_decoder.estimator."):]
                    est.load_state_dict(
                        {key: f.get_tensor(k).to(torch.bfloat16)}, strict=False
                    )
        est.requires_grad_(False)
        with torch.no_grad():
            tt = est.time_table(t_span)
        out["time_table"] = tt.detach().to(torch.float32).cpu().numpy().astype(np.float32)

        voc = ct.CaramelVocoder(
            WEIGHTS / "vocoder.safetensors", cfg["vocoder_rates"], device="cpu"
        )
        lat_np = np.random.default_rng(42).standard_normal((1, 4, 64)).astype(np.float32)
        out["vocoder_full"] = np.asarray(voc.decode(lat_np), dtype=np.float32)
        state = {}
        out["vocoder_c1"] = np.asarray(voc.decode(lat_np[:, :2, :].copy(), state), dtype=np.float32)
        out["vocoder_c2"] = np.asarray(voc.decode(lat_np[:, 2:, :].copy(), state), dtype=np.float32)

        prefix = "base_lm.layers.0."
        block = ct.TransformerBlock(
            b["hidden_size"], b["intermediate_size"], b["num_heads"], b["num_kv_heads"],
            b["head_dim"], b["rms_eps"],
        )
        with safe_open(model_path, framework="pt", device="cpu") as f:
            state_dict = {
                k[len(prefix):]: f.get_tensor(k).to(torch.bfloat16)
                for k in f.keys() if k.startswith(prefix)
            }
        block.load_state_dict(state_dict, strict=True)
        block.requires_grad_(False)
        block_rope = ct.RotaryTable(
            b["head_dim"], b["rope_theta"], b["max_pos"], b["rope_orig_max_pos"],
            b["rope_short_factor"], b["rope_long_factor"], 64, device="cpu",
        )
        x_np = (np.random.default_rng(123).standard_normal((1, 3, b["hidden_size"])) * 0.2).astype(np.float32)
        with torch.no_grad():
            block_out, block_kv = block(
                torch.from_numpy(x_np).to(torch.bfloat16), block_rope.slice(3, 0), True
            )
        out["block_out"] = block_out.detach().to(torch.float32).cpu().numpy().astype(np.float32)
        out["block_k"] = block_kv[0].detach().to(torch.float32).cpu().numpy().astype(np.float32)
        out["block_v"] = block_kv[1].detach().to(torch.float32).cpu().numpy().astype(np.float32)

    np.savez(str(out_path), **out)


@unittest.skipUnless(REAL_WEIGHTS_AVAILABLE, "real weights and both backends are required")
class RealWeightParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REAL_WEIGHTS_AVAILABLE:
            raise unittest.SkipTest("real weights or backends unavailable")
        base = Path("/tmp/opencode") if Path("/tmp/opencode").is_dir() else None
        cls._tmp = tempfile.TemporaryDirectory(prefix="caramel-real-parity-", dir=str(base) if base else None)
        cls.out_dir = Path(cls._tmp.name)
        cls.mlx_npz = cls.out_dir / "mlx.npz"
        cls.torch_npz = cls.out_dir / "torch.npz"
        for role, path in (("mlx", cls.mlx_npz), ("torch", cls.torch_npz)):
            env = os.environ.copy()
            env.pop("CARAMEL_BACKEND", None)
            r = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), "_real_worker", role, str(path)],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=600, env=env,
            )
            if r.returncode != 0:
                raise AssertionError(f"real worker {role} failed ({r.returncode}):\n{r.stderr[-4000:]}")
        cls.mlx_data = np.load(cls.mlx_npz)
        cls.torch_data = np.load(cls.torch_npz)

    @classmethod
    def tearDownClass(cls):
        if hasattr(cls, "_tmp"):
            cls._tmp.cleanup()

    def _check(self, key, max_abs, rms):
        self.assertIn(key, self.mlx_data)
        self.assertIn(key, self.torch_data)
        got = _diff(self.mlx_data[key], self.torch_data[key])
        self.assertLessEqual(got[0], max_abs, f"{key} max_abs={got[0]} rms={got[1]}")
        self.assertLessEqual(got[1], rms, f"{key} max_abs={got[0]} rms={got[1]}")

    def test_real_time_table_parity(self):
        self.assertEqual(self.mlx_data["time_table"].shape, (16, 1, 1, 1024))
        self._check("time_table", 0.5, 0.03)

    def test_real_vocoder_parity_and_streaming(self):
        self.assertEqual(self.mlx_data["vocoder_full"].shape, (7680,))
        self._check("vocoder_full", 1e-4, 1e-5)
        self._check("vocoder_c1", 1e-4, 1e-5)
        self._check("vocoder_c2", 1e-4, 1e-5)
        mlx_stream = np.concatenate([self.mlx_data["vocoder_c1"], self.mlx_data["vocoder_c2"]])
        torch_stream = np.concatenate([self.torch_data["vocoder_c1"], self.torch_data["vocoder_c2"]])
        max_abs, rms = _diff(mlx_stream, self.mlx_data["vocoder_full"])
        self.assertLessEqual(max_abs, 1e-4)
        self.assertLessEqual(rms, 1e-5)
        max_abs, rms = _diff(torch_stream, self.torch_data["vocoder_full"])
        self.assertLessEqual(max_abs, 1e-4)
        self.assertLessEqual(rms, 1e-5)

    def test_real_acoustic_block_parity(self):
        self.assertEqual(self.mlx_data["block_out"].shape, (1, 3, 2048))
        self._check("block_out", 0.05, 0.005)
        self._check("block_k", 0.05, 0.01)
        self._check("block_v", 0.005, 0.001)


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "_real_worker":
        _real_worker_main(sys.argv[2], Path(sys.argv[3]))
    else:
        unittest.main()
