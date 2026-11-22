"""Download and convert appearance-based gaze estimation models to Core ML fp16 (.mlpackage, ANE):
  - Model A (MIT, ultra-fast): MobileOne-S0 from yakhyo/gaze-estimation -> models/MobileOneGaze.mlpackage
  - Model B (SOTA cross-domain, MG-NC-RAI-2.0): UniGaze ViT-B/16 from UniGaze/UniGaze-models -> models/UniGazeB16.mlpackage

Verifies strict numerical parity against PyTorch (and official ONNX for MobileOneGaze) and
benchmarks on Apple Neural Engine (CPU_AND_NE).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import shutil
import time
import urllib.request
from functools import partial
from pathlib import Path
from typing import Any, List, Optional, Tuple

import coremltools as ct
import numpy as np
import onnxruntime as ort
import timm.models.vision_transformer as timm_vit
import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file as load_safetensors


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _save_mlpackage_safe(mlmodel: ct.models.MLModel, dst: Path) -> None:
    """Save via /tmp then copytree to avoid atomic rename issues on virtual/external filesystems."""
    tmp = Path("/tmp") / f"_fovea_stage_{dst.name}"
    if tmp.exists():
        shutil.rmtree(tmp)
    mlmodel.save(str(tmp))
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(tmp, dst)
    shutil.rmtree(tmp)


def benchmark_mlmodel(
    mlmodel: ct.models.MLModel,
    sample_inputs: dict[str, Any],
    warmup: int = 50,
    iters: int = 100,
) -> dict[str, float]:
    for _ in range(warmup):
        mlmodel.predict(sample_inputs)
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        mlmodel.predict(sample_inputs)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms, dtype=np.float64)
    med = float(np.median(arr))
    p95 = float(np.percentile(arr, 95))
    mean = float(np.mean(arr))
    return {
        "median_ms": round(med, 4),
        "p95_ms": round(p95, 4),
        "mean_ms": round(mean, 4),
        "fps": round(1000.0 / med, 1) if med > 0 else 0.0,
    }


def _pitchyaw_to_vec(pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
    """Standard gaze vector in NCS (pointing from face toward camera: straight ahead = (0, 0, -1))."""
    x = -np.cos(pitch) * np.sin(yaw)
    y = -np.sin(pitch)
    z = -np.cos(pitch) * np.cos(yaw)
    v = np.stack([x, y, z], axis=-1)
    return v / np.clip(np.linalg.norm(v, axis=-1, keepdims=True), 1e-8, None)


def _angular_error_deg(pitch1: float, yaw1: float, pitch2: float, yaw2: float) -> float:
    v1 = _pitchyaw_to_vec(np.array([pitch1]), np.array([yaw1]))[0]
    v2 = _pitchyaw_to_vec(np.array([pitch2]), np.array([yaw2]))[0]
    cos_sim = float(np.clip(np.dot(v1, v2), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_sim)))


# ---------------------------------------------------------------------------
# Model A: MobileOne-S0 Gaze (yakhyo/gaze-estimation, MIT license)
# ---------------------------------------------------------------------------

class MobileOneBlockInfer(nn.Module):
    """Reparameterized MobileOne block for inference mode (single fused conv + ReLU)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.reparam_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
            bias=True,
        )
        self.activation = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(self.reparam_conv(x))


class MobileOneS0Gaze(nn.Module):
    """Exact inference-mode MobileOne-S0 gaze model matching yakhyo/gaze-estimation."""

    def __init__(self, num_classes: int = 90) -> None:
        super().__init__()
        width_multipliers = (0.75, 1.0, 1.0, 2.0)
        num_blocks_per_stage = [2, 8, 10, 1]
        self.in_planes = min(64, int(64 * width_multipliers[0]))  # 48

        self.stage0 = MobileOneBlockInfer(3, self.in_planes, kernel_size=3, stride=2, padding=1)
        self.stage1 = self._make_stage(int(64 * width_multipliers[0]), num_blocks_per_stage[0])
        self.stage2 = self._make_stage(int(128 * width_multipliers[1]), num_blocks_per_stage[1])
        self.stage3 = self._make_stage(int(256 * width_multipliers[2]), num_blocks_per_stage[2])
        self.stage4 = self._make_stage(int(512 * width_multipliers[3]), num_blocks_per_stage[3])
        self.gap = nn.AdaptiveAvgPool2d(output_size=1)
        self.fc_yaw = nn.Linear(int(512 * width_multipliers[3]), num_classes)
        self.fc_pitch = nn.Linear(int(512 * width_multipliers[3]), num_classes)

    def _make_stage(self, planes: int, num_blocks: int) -> nn.Sequential:
        strides = [2] + [1] * (num_blocks - 1)
        blocks = []
        for stride in strides:
            blocks.append(
                MobileOneBlockInfer(
                    self.in_planes, self.in_planes, kernel_size=3, stride=stride, padding=1, groups=self.in_planes
                )
            )
            blocks.append(MobileOneBlockInfer(self.in_planes, planes, kernel_size=1, stride=1, padding=0, groups=1))
            self.in_planes = planes
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.stage0(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.gap(x)
        x = x.flatten(1)
        return self.fc_yaw(x), self.fc_pitch(x)


class ImageNetNormWrapper(nn.Module):
    """Applies exact per-channel ImageNet normalization on [0, 1] RGB tensors."""

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("inv_std", torch.tensor([1.0 / s for s in IMAGENET_STD], dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x: torch.Tensor):
        x = (x - self.mean) * self.inv_std
        return self.inner(x)


def _decode_mobileone_bins(yaw_logits: np.ndarray, pitch_logits: np.ndarray) -> tuple[float, float]:
    """Decode yakhyo Gaze360 90-bin logits -> (pitch_rad, yaw_rad)."""
    def _exp_angle_deg(logits: np.ndarray) -> float:
        l = logits.reshape(-1).astype(np.float64)
        l = l - np.max(l)
        probs = np.exp(l) / np.sum(np.exp(l))
        idx = np.arange(90, dtype=np.float64)
        return float(np.sum(probs * idx) * 4.0 - 180.0)
    yaw_deg = _exp_angle_deg(yaw_logits)
    pitch_deg = _exp_angle_deg(pitch_logits)
    return math.radians(pitch_deg), math.radians(yaw_deg)


def _equalize_mobileone_for_fp16(model: MobileOneS0Gaze) -> MobileOneS0Gaze:
    """Exact cross-layer weight equalization for ReLU CNN chains (zero mathematical change).

    Reparameterized MobileOne fused-BN convs can have weights up to ~30 and biases up to ~60
    with intermediate activations > 400, amplifying fp16 rounding. Rescaling adjacent positive-
    homogeneous ReLU conv pairs brings max(|W|, |b|) into ~[5, 7] and cuts fp16 gaze error >2.5x.
    """
    eq = copy.deepcopy(model)
    convs: list[nn.Conv2d] = [eq.stage0.reparam_conv]
    for st in (eq.stage1, eq.stage2, eq.stage3, eq.stage4):
        for blk in st:
            convs.append(blk.reparam_conv)

    for _ in range(5):
        for i in range(len(convs) - 1):
            c1, c2 = convs[i], convs[i + 1]
            r1 = torch.maximum(c1.weight.detach().abs().amax(dim=(1, 2, 3)), c1.bias.detach().abs())
            if c2.groups == c2.in_channels:
                r2 = c2.weight.detach().abs().amax(dim=(1, 2, 3))
            else:
                r2 = c2.weight.detach().abs().amax(dim=(0, 2, 3))
            s = torch.clamp(torch.sqrt((r1 + 1e-6) / (r2 + 1e-6)), 0.05, 20.0)
            c1.weight.data /= s.view(-1, 1, 1, 1)
            c1.bias.data /= s
            if c2.groups == c2.in_channels:
                c2.weight.data *= s.view(-1, 1, 1, 1)
            else:
                c2.weight.data *= s.view(1, -1, 1, 1)

    c_last = convs[-1]
    r1 = torch.maximum(c_last.weight.detach().abs().amax(dim=(1, 2, 3)), c_last.bias.detach().abs())
    r2 = torch.maximum(eq.fc_yaw.weight.detach().abs().amax(dim=0), eq.fc_pitch.weight.detach().abs().amax(dim=0))
    s = torch.clamp(torch.sqrt((r1 + 1e-6) / (r2 + 1e-6)), 0.05, 20.0)
    c_last.weight.data /= s.view(-1, 1, 1, 1)
    c_last.bias.data /= s
    eq.fc_yaw.weight.data *= s.view(1, -1)
    eq.fc_pitch.weight.data *= s.view(1, -1)
    return eq


def convert_mobileone_gaze(
    out_dir: Path,
    keep_tmp: bool = False,
    real_images: list[Path] | None = None,
) -> dict[str, Any]:
    pt_path = Path("/tmp/mobileone_s0.pt")
    onnx_path = Path("/tmp/mobileone_s0_gaze.onnx")
    if not pt_path.exists():
        print("[MobileOneGaze] Downloading mobileone_s0.pt...")
        urllib.request.urlretrieve(
            "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0.pt",
            pt_path,
        )
    if not onnx_path.exists():
        print("[MobileOneGaze] Downloading mobileone_s0_gaze.onnx for cross-verification...")
        urllib.request.urlretrieve(
            "https://github.com/yakhyo/gaze-estimation/releases/download/weights/mobileone_s0_gaze.onnx",
            onnx_path,
        )

    base_model = MobileOneS0Gaze(num_classes=90).eval()
    sd = torch.load(pt_path, map_location="cpu", weights_only=True)
    base_model.load_state_dict(sd, strict=True)
    ref_wrapper = ImageNetNormWrapper(base_model).eval()

    eq_model = _equalize_mobileone_for_fp16(base_model).eval()
    eq_wrapper = ImageNetNormWrapper(eq_model).eval()

    # Build test images: real face crops (if provided) + smooth + random
    ort_sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.RandomState(42)
    test_imgs: list[tuple[str, np.ndarray]] = []
    for idx, rpath in enumerate(real_images or []):
        im = Image.open(rpath).convert("RGB")
        w, h = im.size
        crop = im.crop((int(w * 0.18), int(h * 0.08), int(w * 0.82), int(h * 0.72))).resize(
            (448, 448), Image.BILINEAR
        )
        test_imgs.append((f"real_{idx}", np.asarray(crop, dtype=np.uint8)))
    yy, xx = np.mgrid[0:448, 0:448].astype(np.float32)
    r = np.clip(210 - 0.5 * np.hypot(xx - 224, yy - 224), 0, 255)
    g = np.clip(170 - 0.5 * np.hypot(xx - 224, yy - 224), 0, 255)
    b = np.clip(145 - 0.5 * np.hypot(xx - 224, yy - 224), 0, 255)
    test_imgs.append(("smooth", np.stack([r, g, b], axis=-1).astype(np.uint8)))
    for k in range(5):
        test_imgs.append((f"rand_{k}", rng.randint(0, 256, size=(448, 448, 3), dtype=np.uint8)))

    pt_vs_onnx_max = 0.0
    eq_vs_ref_max = 0.0
    pt_refs = []
    mean_np = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 3, 1, 1)
    std_np = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 3, 1, 1)

    for _, img_u8 in test_imgs:
        x_01 = np.transpose(img_u8.astype(np.float32) / 255.0, (2, 0, 1))[None]
        x_norm = (x_01 - mean_np) / std_np
        with torch.no_grad():
            py_yaw, py_pitch = ref_wrapper(torch.from_numpy(x_01))
            eq_yaw, eq_pitch = eq_wrapper(torch.from_numpy(x_01))
        py_yaw_np, py_pitch_np = py_yaw.numpy(), py_pitch.numpy()
        pt_refs.append((py_yaw_np, py_pitch_np))
        eq_vs_ref_max = max(
            eq_vs_ref_max,
            float(np.max(np.abs(eq_yaw.numpy() - py_yaw_np))),
            float(np.max(np.abs(eq_pitch.numpy() - py_pitch_np))),
        )
        o_yaw, o_pitch = ort_sess.run(None, {"input": x_norm})
        pt_vs_onnx_max = max(
            pt_vs_onnx_max,
            float(np.max(np.abs(py_yaw_np - o_yaw))),
            float(np.max(np.abs(py_pitch_np - o_pitch))),
        )
    print(f"\n[MobileOneGaze] PyTorch vs official ONNX max logit diff: {pt_vs_onnx_max:.7f}")
    print(f"[MobileOneGaze] Equalized PyTorch vs ref max logit diff: {eq_vs_ref_max:.7f}")
    assert pt_vs_onnx_max < 1e-4 and eq_vs_ref_max < 1e-4

    # Convert equalized model to Core ML fp16 MLProgram with ImageType RGB [0, 1]
    example = torch.zeros(1, 3, 448, 448, dtype=torch.float32)
    traced = torch.jit.trace(eq_wrapper, example)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, 448, 448),
                scale=1.0 / 255.0,
                bias=[0.0, 0.0, 0.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="yaw_logits", dtype=np.float32),
            ct.TensorType(name="pitch_logits", dtype=np.float32),
        ],
        minimum_deployment_target=ct.target.macOS14,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )

    out_path = out_dir / "MobileOneGaze.mlpackage"
    _save_mlpackage_safe(mlmodel, out_path)
    loaded = ct.models.MLModel(str(out_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    max_logit_diff = 0.0
    real_ang_errs = []
    all_ang_errs = []
    for (tag, img_u8), (py_yaw, py_pitch) in zip(test_imgs, pt_refs):
        pil_img = Image.fromarray(img_u8, mode="RGB")
        pred = loaded.predict({"image": pil_img})
        c_yaw = pred["yaw_logits"]
        c_pitch = pred["pitch_logits"]
        max_logit_diff = max(
            max_logit_diff,
            float(np.max(np.abs(c_yaw - py_yaw))),
            float(np.max(np.abs(c_pitch - py_pitch))),
        )
        p1, y1 = _decode_mobileone_bins(py_yaw, py_pitch)
        p2, y2 = _decode_mobileone_bins(c_yaw, c_pitch)
        err = _angular_error_deg(p1, y1, p2, y2)
        all_ang_errs.append(err)
        if tag.startswith("real_"):
            real_ang_errs.append(err)

    bench = benchmark_mlmodel(loaded, {"image": Image.fromarray(test_imgs[0][1], mode="RGB")})
    print(
        f"[MobileOneGaze] CoreML fp16 vs PyTorch: max_logit_diff={max_logit_diff:.5f}, "
        f"real_ang_errs={[round(e, 4) for e in real_ang_errs]} deg, median_all={np.median(all_ang_errs):.5f} deg"
    )
    print(f"[MobileOneGaze] ANE Bench (CPU_AND_NE): {bench}")

    if not keep_tmp:
        for p in (pt_path, onnx_path):
            if p.exists():
                p.unlink()

    return {
        "model": "MobileOneGaze",
        "path": str(out_path),
        "pt_vs_onnx_max_logit_diff": pt_vs_onnx_max,
        "coreml_parity": {
            "max_logit_diff": max_logit_diff,
            "real_face_angular_errors_deg": real_ang_errs,
            "median_angular_error_deg": float(np.median(all_ang_errs)),
            "max_angular_error_deg": float(np.max(all_ang_errs)),
        },
        "bench": bench,
    }


# ---------------------------------------------------------------------------
# Model B: UniGaze ViT-B/16 (UniGaze/UniGaze-models, MG-NC-RAI-2.0)
# ---------------------------------------------------------------------------

class UniGazeViTB16(nn.Module):
    """Exact UniGaze ViT-B/16 (MAE_Gaze with global_pool=False, patch16, 224x224).

    Supports both standard PyTorch attention (`attn_mode="explicit"` or `"sdpa"`) and
    ANE-optimized 4D Conv2d + split-head attention (`attn_mode="ane_4d"`) for benchmarking.
    """

    def __init__(self, attn_mode: str = "explicit") -> None:
        super().__init__()
        self.attn_mode = attn_mode
        self.vit = timm_vit.VisionTransformer(
            img_size=224,
            patch_size=16,
            embed_dim=768,
            depth=12,
            num_heads=12,
            mlp_ratio=4.0,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
        )
        # Toggle fused SDPA vs explicit matmul on timm Attention blocks
        for blk in self.vit.blocks:
            blk.attn.fused_attn = (attn_mode == "sdpa")
        self.gaze_fc = nn.Linear(768, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        x = self.vit.patch_embed(x)
        cls_tokens = self.vit.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)
        x = x + self.vit.pos_embed
        for blk in self.vit.blocks:
            x = blk(x)
        x = self.vit.norm(x)
        cls_feat = x[:, 0]
        return self.gaze_fc(cls_feat)


class ANEConvBlock(nn.Module):
    """Mathematically equivalent ViT Transformer block expressed in 4D NCHW (1, C, 1, S)
    using 1x1 Conv2d and split-head attention for optimal Apple Neural Engine throughput."""

    def __init__(self, blk: nn.Module) -> None:
        super().__init__()
        dim = 768
        self.num_heads = 12
        self.head_dim = 64
        self.scale = self.head_dim ** -0.5

        # LayerNorm parameters
        self.norm1_w = nn.Parameter(blk.norm1.weight.detach().clone().view(1, dim, 1, 1))
        self.norm1_b = nn.Parameter(blk.norm1.bias.detach().clone().view(1, dim, 1, 1))
        self.norm2_w = nn.Parameter(blk.norm2.weight.detach().clone().view(1, dim, 1, 1))
        self.norm2_b = nn.Parameter(blk.norm2.bias.detach().clone().view(1, dim, 1, 1))

        # Split QKV into 3 separate 1x1 Conv2d projections
        qkv_w = blk.attn.qkv.weight.detach().clone()  # (3*dim, dim)
        qkv_b = blk.attn.qkv.bias.detach().clone()    # (3*dim,)
        qw, kw, vw = qkv_w.chunk(3, dim=0)
        qb, kb, vb = qkv_b.chunk(3, dim=0)

        self.q_proj = self._make_1x1(qw, qb)
        self.k_proj = self._make_1x1(kw, kb)
        self.v_proj = self._make_1x1(vw, vb)
        self.out_proj = self._make_1x1(blk.attn.proj.weight.detach().clone(), blk.attn.proj.bias.detach().clone())

        self.fc1 = self._make_1x1(blk.mlp.fc1.weight.detach().clone(), blk.mlp.fc1.bias.detach().clone())
        self.fc2 = self._make_1x1(blk.mlp.fc2.weight.detach().clone(), blk.mlp.fc2.bias.detach().clone())

    @staticmethod
    def _make_1x1(w: torch.Tensor, b: torch.Tensor) -> nn.Conv2d:
        out_c, in_c = w.shape
        conv = nn.Conv2d(in_c, out_c, kernel_size=1, bias=True)
        conv.weight.data.copy_(w.view(out_c, in_c, 1, 1))
        conv.bias.data.copy_(b)
        return conv

    @staticmethod
    def _ln_4d(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        diff = x - mean
        var = (diff * diff).mean(dim=1, keepdim=True)
        return diff * torch.rsqrt(var + 1e-6) * w + b

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, 768, 1, 197]
        h = self._ln_4d(x, self.norm1_w, self.norm1_b)
        q = self.q_proj(h).view(1, self.num_heads, self.head_dim, 197)  # [1, 12, 64, 197]
        k = self.k_proj(h).view(1, self.num_heads, self.head_dim, 197)
        v = self.v_proj(h).view(1, self.num_heads, self.head_dim, 197)

        # Split-head einsum/matmul on 4D tensors:
        # q^T @ k -> [1, 12, 197, 197]
        attn = torch.matmul(q.transpose(2, 3), k) * self.scale
        attn = F.softmax(attn, dim=-1)
        # v @ attn^T -> [1, 12, 64, 197]
        out = torch.matmul(v, attn.transpose(2, 3)).reshape(1, 768, 1, 197)
        x = x + self.out_proj(out)

        h2 = self._ln_4d(x, self.norm2_w, self.norm2_b)
        h2 = self.fc2(F.gelu(self.fc1(h2)))
        return x + h2


class UniGazeViTB16ANE4D(nn.Module):
    """ANE-optimized 4D-Conv2d formulation of UniGaze ViT-B/16 with identical weights."""

    def __init__(self, ref_model: UniGazeViTB16) -> None:
        super().__init__()
        self.patch_proj = nn.Conv2d(3, 768, kernel_size=16, stride=16, bias=True)
        self.patch_proj.weight.data.copy_(ref_model.vit.patch_embed.proj.weight.detach())
        self.patch_proj.bias.data.copy_(ref_model.vit.patch_embed.proj.bias.detach())

        # cls_token: [1, 768, 1, 1], pos_embed: [1, 768, 1, 197]
        self.cls_token = nn.Parameter(ref_model.vit.cls_token.detach().clone().permute(0, 2, 1).unsqueeze(2))
        self.pos_embed = nn.Parameter(ref_model.vit.pos_embed.detach().clone().permute(0, 2, 1).unsqueeze(2))

        self.blocks = nn.ModuleList([ANEConvBlock(blk) for blk in ref_model.vit.blocks])
        self.norm_w = nn.Parameter(ref_model.vit.norm.weight.detach().clone().view(1, 768))
        self.norm_b = nn.Parameter(ref_model.vit.norm.bias.detach().clone().view(1, 768))
        self.gaze_fc = nn.Linear(768, 2)
        self.gaze_fc.weight.data.copy_(ref_model.gaze_fc.weight.detach())
        self.gaze_fc.bias.data.copy_(ref_model.gaze_fc.bias.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [1, 3, 224, 224]
        x = self.patch_proj(x)              # [1, 768, 14, 14]
        x = x.reshape(1, 768, 1, 196)       # [1, 768, 1, 196]
        x = torch.cat((self.cls_token, x), dim=3)  # [1, 768, 1, 197]
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        cls_feat = x[:, :, 0, 0]            # [1, 768]
        mean = cls_feat.mean(dim=-1, keepdim=True)
        diff = cls_feat - mean
        var = (diff * diff).mean(dim=-1, keepdim=True)
        cls_feat = diff * torch.rsqrt(var + 1e-6) * self.norm_w + self.norm_b
        return self.gaze_fc(cls_feat)


def convert_unigaze_b16(
    out_dir: Path,
    keep_tmp: bool = False,
    real_images: list[Path] | None = None,
) -> dict[str, Any]:
    st_path = Path("/tmp/unigaze_b16_joint.safetensors")
    if not st_path.exists():
        print("[UniGazeB16] Downloading unigaze_b16_joint.safetensors from HuggingFace...")
        dl = hf_hub_download(
            repo_id="UniGaze/UniGaze-models",
            filename="unigaze_b16_joint.safetensors",
            local_dir="/tmp",
        )
        st_path = Path(dl)

    state_dict = load_safetensors(str(st_path))
    ref_vit = UniGazeViTB16(attn_mode="explicit").eval()
    ref_vit.load_state_dict(state_dict, strict=True)
    ref_wrapper = ImageNetNormWrapper(ref_vit).eval()

    rng = np.random.RandomState(2026)
    test_imgs: list[tuple[str, np.ndarray]] = []
    for idx, rpath in enumerate(real_images or []):
        im = Image.open(rpath).convert("RGB")
        w, h = im.size
        crop = im.crop((int(w * 0.18), int(h * 0.08), int(w * 0.82), int(h * 0.72))).resize(
            (224, 224), Image.BILINEAR
        )
        test_imgs.append((f"real_{idx}", np.asarray(crop, dtype=np.uint8)))
    yy, xx = np.mgrid[0:224, 0:224].astype(np.float32)
    r = np.clip(215 - 0.9 * np.hypot(xx - 112, yy - 112), 0, 255)
    g = np.clip(175 - 0.9 * np.hypot(xx - 112, yy - 112), 0, 255)
    b = np.clip(150 - 0.9 * np.hypot(xx - 112, yy - 112), 0, 255)
    test_imgs.append(("smooth", np.stack([r, g, b], axis=-1).astype(np.uint8)))
    for k in range(5):
        test_imgs.append((f"rand_{k}", rng.randint(0, 256, size=(224, 224, 3), dtype=np.uint8)))

    pt_refs = []
    for _, img_u8 in test_imgs:
        x_01 = np.transpose(img_u8.astype(np.float32) / 255.0, (2, 0, 1))[None]
        with torch.no_grad():
            pt_refs.append(ref_wrapper(torch.from_numpy(x_01)).numpy())

    # Compare standard ViT (explicit & sdpa) vs ANE-4D Conv2d ViT on M4 Max ANE!
    candidates: list[tuple[str, nn.Module]] = [
        ("explicit", ref_wrapper),
        ("ane_4d", ImageNetNormWrapper(UniGazeViTB16ANE4D(ref_vit)).eval()),
    ]
    sdpa_vit = UniGazeViTB16(attn_mode="sdpa").eval()
    sdpa_vit.load_state_dict(state_dict, strict=True)
    candidates.append(("sdpa", ImageNetNormWrapper(sdpa_vit).eval()))

    comparison: dict[str, Any] = {}
    best_name = None
    best_med = float("inf")
    best_mlmodel = None

    for cname, mod in candidates:
        x0 = torch.from_numpy(np.transpose(test_imgs[0][1].astype(np.float32) / 255.0, (2, 0, 1))[None])
        with torch.no_grad():
            pt_diff = float(np.max(np.abs(mod(x0).numpy() - pt_refs[0])))
        print(f"\n[UniGazeB16:{cname}] PyTorch parity vs ref: {pt_diff:.2e} rad")
        assert pt_diff < 1e-5, f"{cname} PyTorch mismatch: {pt_diff}"

        try:
            traced = torch.jit.trace(mod, torch.zeros(1, 3, 224, 224, dtype=torch.float32))
            mlmodel = ct.convert(
                traced,
                inputs=[
                    ct.ImageType(
                        name="image",
                        shape=(1, 3, 224, 224),
                        scale=1.0 / 255.0,
                        bias=[0.0, 0.0, 0.0],
                        color_layout=ct.colorlayout.RGB,
                    )
                ],
                outputs=[ct.TensorType(name="gaze_pitch_yaw", dtype=np.float32)],
                minimum_deployment_target=ct.target.macOS14,
                convert_to="mlprogram",
                compute_precision=ct.precision.FLOAT16,
                compute_units=ct.ComputeUnit.CPU_AND_NE,
            )
        except Exception as exc:
            print(f"[UniGazeB16:{cname}] Conversion failed: {exc}")
            comparison[cname] = {"error": str(exc)}
            continue

        tmp_pkg = Path(f"/tmp/UniGazeB16_{cname}.mlpackage")
        if tmp_pkg.exists():
            shutil.rmtree(tmp_pkg)
        mlmodel.save(str(tmp_pkg))
        loaded = ct.models.MLModel(str(tmp_pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)

        max_rad_diff = 0.0
        real_ang_errs = []
        all_ang_errs = []
        for (tag, img_u8), ref_py in zip(test_imgs, pt_refs):
            pred = loaded.predict({"image": Image.fromarray(img_u8, mode="RGB")})["gaze_pitch_yaw"]
            max_rad_diff = max(max_rad_diff, float(np.max(np.abs(pred - ref_py))))
            err = _angular_error_deg(
                float(ref_py[0, 0]), float(ref_py[0, 1]), float(pred[0, 0]), float(pred[0, 1])
            )
            all_ang_errs.append(err)
            if tag.startswith("real_"):
                real_ang_errs.append(err)
        bench = benchmark_mlmodel(loaded, {"image": Image.fromarray(test_imgs[0][1], mode="RGB")})
        print(
            f"[UniGazeB16:{cname}] CoreML fp16 vs PyTorch: max_rad_diff={max_rad_diff:.6f}, "
            f"real_ang_errs={[round(e, 5) for e in real_ang_errs]} deg, "
            f"median_all={np.median(all_ang_errs):.5f} deg, max_all={np.max(all_ang_errs):.5f} deg | ANE Bench: {bench}"
        )
        comparison[cname] = {
            "coreml_parity": {
                "max_rad_diff": max_rad_diff,
                "real_face_angular_errors_deg": real_ang_errs,
                "median_angular_error_deg": float(np.median(all_ang_errs)),
                "max_angular_error_deg": float(np.max(all_ang_errs)),
            },
            "bench": bench,
        }
        shutil.rmtree(tmp_pkg)
        real_ok = (max(real_ang_errs) < 0.05) if real_ang_errs else (float(np.median(all_ang_errs)) < 0.08)
        if real_ok and float(np.max(all_ang_errs)) < 0.30 and bench["median_ms"] < best_med:
            best_med = bench["median_ms"]
            best_name = cname
            best_mlmodel = mlmodel

    assert best_mlmodel is not None and best_name is not None, "No UniGaze variant met parity criteria!"
    out_path = out_dir / "UniGazeB16.mlpackage"
    _save_mlpackage_safe(best_mlmodel, out_path)
    print(f"[UniGazeB16] Selected best variant: '{best_name}' ({best_med:.4f} ms median) -> {out_path}")

    final_loaded = ct.models.MLModel(str(out_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    final_bench = benchmark_mlmodel(final_loaded, {"image": Image.fromarray(test_imgs[0][1], mode="RGB")})

    if not keep_tmp and st_path.exists():
        st_path.unlink()

    return {
        "model": "UniGazeB16",
        "path": str(out_path),
        "selected_variant": best_name,
        "variant_comparison": comparison,
        "coreml_parity": comparison[best_name]["coreml_parity"],
        "bench": final_bench,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert MobileOneGaze and UniGazeB16 to Core ML fp16.")
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument("--out-dir", type=Path, default=repo_root / "models")
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--keep-tmp", action="store_true")
    parser.add_argument("--only", choices=["all", "mobileone", "unigaze"], default="all")
    parser.add_argument("--real-face", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    if args.only in ("all", "mobileone"):
        results["MobileOneGaze"] = convert_mobileone_gaze(
            args.out_dir, keep_tmp=args.keep_tmp, real_images=args.real_face
        )
    if args.only in ("all", "unigaze"):
        results["UniGazeB16"] = convert_unigaze_b16(
            args.out_dir, keep_tmp=args.keep_tmp, real_images=args.real_face
        )

    if args.report_json:
        args.report_json.write_text(json.dumps(results, indent=2))
    print("\n=== Gaze Conversion Summary ===")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
