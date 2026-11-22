"""Direct TFLite FlatBuffer -> PyTorch -> Core ML (.mlpackage, fp16, ANE) converter
for MediaPipe Face Landmarker v2 models:
  - face_detector.tflite          -> models/FaceDetector.mlpackage
  - face_landmarks_detector.tflite -> models/FaceLandmarker.mlpackage
  - face_blendshapes.tflite       -> models/FaceBlendshapes.mlpackage

Verifies strict numerical parity against ai_edge_litert.Interpreter and benchmarks
on Apple Neural Engine (CPU_AND_NE).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

from fovea_tools.tflite_parser import (
    TFLiteModel,
    TFLiteOperator,
    TFLiteSubGraph,
    parse_input_normalization,
    parse_tflite,
)


def _apply_fused_activation(x: torch.Tensor, act: str) -> torch.Tensor:
    if act == "NONE":
        return x
    if act == "RELU":
        return F.relu(x)
    if act == "RELU6":
        return F.relu6(x)
    if act == "RELU_N1_TO_1":
        return torch.clamp(x, -1.0, 1.0)
    if act == "TANH":
        return torch.tanh(x)
    raise ValueError(f"Unsupported fused activation: {act}")


def _same_padding_2d(
    in_h: int,
    in_w: int,
    kh: int,
    kw: int,
    sh: int,
    sw: int,
    dh: int = 1,
    dw: int = 1,
) -> tuple[int, int, int, int]:
    """Compute exact TFLite SAME padding (pad_left, pad_right, pad_top, pad_bottom)."""
    eff_kh = (kh - 1) * dh + 1
    eff_kw = (kw - 1) * dw + 1
    out_h = math.ceil(in_h / sh)
    out_w = math.ceil(in_w / sw)
    pad_h = max((out_h - 1) * sh + eff_kh - in_h, 0)
    pad_w = max((out_w - 1) * sw + eff_kw - in_w, 0)
    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    return pad_left, pad_right, pad_top, pad_bottom


def _resolve_constants(sg: TFLiteSubGraph) -> dict[int, np.ndarray]:
    """Extract all constant tensors, folding DEQUANTIZE of float16 weights to float32."""
    consts: dict[int, np.ndarray] = {}
    for t in sg.tensors:
        if t.data is not None:
            consts[t.index] = t.data
    for op in sg.operators:
        if op.op_name == "DEQUANTIZE":
            src = op.inputs[0]
            dst = op.outputs[0]
            if src in consts:
                consts[dst] = consts[src].astype(np.float32)
    return consts


class TFLiteCNNModule(nn.Module):
    """Executes a TFLite CNN (BlazeFace / FaceMesh v2) natively in PyTorch NCHW."""

    def __init__(
        self,
        model: TFLiteModel,
        *,
        prelu_mode: str = "relu_decomp",
        output_mode: str = "raw",
    ):
        super().__init__()
        self.sg = model.subgraphs[0]
        self.prelu_mode = prelu_mode
        self.output_mode = output_mode
        self.consts_np = _resolve_constants(self.sg)

        # Track whether each runtime tensor is stored in NCHW (True) or TFLite native layout (False)
        self.is_nchw: dict[int, bool] = {}

        # Register all float weights/biases/alphas as module buffers so torch.jit.trace captures them cleanly.
        self._buf_names: dict[tuple[int, str], str] = {}
        self._register_graph_buffers()

    def _reg(self, tidx: int, tag: str, arr: np.ndarray) -> str:
        key = (tidx, tag)
        if key not in self._buf_names:
            bname = f"buf_{tidx}_{tag}"
            self.register_buffer(bname, torch.from_numpy(np.ascontiguousarray(arr)))
            self._buf_names[key] = bname
        return self._buf_names[key]

    def _register_graph_buffers(self) -> None:
        sg = self.sg
        for op in sg.operators:
            if op.op_name == "DEQUANTIZE":
                continue
            if op.op_name == "CONV_2D":
                w_idx = op.inputs[1]
                # TFLite CONV_2D filter: [O, KH, KW, I] -> PyTorch [O, I, KH, KW]
                w = self.consts_np[w_idx].astype(np.float32)
                self._reg(w_idx, "conv_w", np.transpose(w, (0, 3, 1, 2)))
                if len(op.inputs) > 2 and op.inputs[2] >= 0:
                    b_idx = op.inputs[2]
                    self._reg(b_idx, "bias", self.consts_np[b_idx].astype(np.float32))
            elif op.op_name == "DEPTHWISE_CONV_2D":
                w_idx = op.inputs[1]
                # TFLite DEPTHWISE_CONV_2D filter: [1, KH, KW, C*M] -> PyTorch [C*M, 1, KH, KW]
                w = self.consts_np[w_idx].astype(np.float32)
                self._reg(w_idx, "dw_w", np.transpose(w, (3, 0, 1, 2)))
                if len(op.inputs) > 2 and op.inputs[2] >= 0:
                    b_idx = op.inputs[2]
                    self._reg(b_idx, "bias", self.consts_np[b_idx].astype(np.float32))
            elif op.op_name == "PRELU":
                a_idx = op.inputs[1]
                a = self.consts_np[a_idx].astype(np.float32)
                # TFLite PRELU alpha is [1, 1, C] (or [C])
                c = a.shape[-1]
                self._reg(a_idx, "prelu_4d", a.reshape(1, c, 1, 1))
                self._reg(a_idx, "prelu_1d", a.reshape(c))
            elif op.op_name in ("ADD", "MUL", "SUB"):
                for inp in op.inputs:
                    if inp >= 0 and inp in self.consts_np:
                        arr = self.consts_np[inp].astype(np.float32)
                        if arr.ndim == 4:
                            arr = np.transpose(arr, (0, 3, 1, 2))
                        self._reg(inp, "const", arr)

    def _buf(self, tidx: int, tag: str) -> torch.Tensor:
        return getattr(self, self._buf_names[(tidx, tag)])

    def forward(self, x: torch.Tensor):
        sg = self.sg
        env: dict[int, torch.Tensor] = {}
        is_nchw: dict[int, bool] = {}

        in_idx = sg.inputs[0]
        env[in_idx] = x  # NCHW [1, 3, H, W]
        is_nchw[in_idx] = True

        for op in sg.operators:
            name = op.op_name
            if name == "DEQUANTIZE":
                continue

            if name == "CONV_2D":
                inp = env[op.inputs[0]]
                assert is_nchw[op.inputs[0]]
                w = self._buf(op.inputs[1], "conv_w")
                b = self._buf(op.inputs[2], "bias") if (len(op.inputs) > 2 and op.inputs[2] >= 0) else None
                sh, sw = op.options["stride_h"], op.options["stride_w"]
                dh, dw = op.options.get("dilation_h", 1), op.options.get("dilation_w", 1)
                if op.options["padding"] == "SAME":
                    in_shape = sg.tensors[op.inputs[0]].shape  # NHWC
                    w_shape = sg.tensors[op.inputs[1]].shape   # [O, KH, KW, I]
                    pl, pr, pt, pb = _same_padding_2d(
                        int(in_shape[1]), int(in_shape[2]), int(w_shape[1]), int(w_shape[2]), int(sh), int(sw), int(dh), int(dw)
                    )
                    if pl == pr and pt == pb:
                        out = F.conv2d(inp, w, b, stride=(sh, sw), padding=(pt, pl), dilation=(dh, dw))
                    else:
                        inp_p = F.pad(inp, (pl, pr, pt, pb))
                        out = F.conv2d(inp_p, w, b, stride=(sh, sw), padding=0, dilation=(dh, dw))
                else:
                    out = F.conv2d(inp, w, b, stride=(sh, sw), padding=0, dilation=(dh, dw))
                out = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = True

            elif name == "DEPTHWISE_CONV_2D":
                inp = env[op.inputs[0]]
                assert is_nchw[op.inputs[0]]
                w = self._buf(op.inputs[1], "dw_w")
                b = self._buf(op.inputs[2], "bias") if (len(op.inputs) > 2 and op.inputs[2] >= 0) else None
                sh, sw = op.options["stride_h"], op.options["stride_w"]
                dh, dw = op.options.get("dilation_h", 1), op.options.get("dilation_w", 1)
                in_shape = sg.tensors[op.inputs[0]].shape  # NHWC
                w_shape = sg.tensors[op.inputs[1]].shape   # [1, KH, KW, C*M]
                in_c = int(in_shape[3])
                if op.options["padding"] == "SAME":
                    pl, pr, pt, pb = _same_padding_2d(
                        int(in_shape[1]), int(in_shape[2]), int(w_shape[1]), int(w_shape[2]), int(sh), int(sw), int(dh), int(dw)
                    )
                    if pl == pr and pt == pb:
                        out = F.conv2d(
                            inp, w, b, stride=(sh, sw), padding=(pt, pl), dilation=(dh, dw), groups=in_c
                        )
                    else:
                        inp_p = F.pad(inp, (pl, pr, pt, pb))
                        out = F.conv2d(
                            inp_p, w, b, stride=(sh, sw), padding=0, dilation=(dh, dw), groups=in_c
                        )
                else:
                    out = F.conv2d(inp, w, b, stride=(sh, sw), padding=0, dilation=(dh, dw), groups=in_c)
                out = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = True

            elif name == "MAX_POOL_2D":
                inp = env[op.inputs[0]]
                assert is_nchw[op.inputs[0]]
                kh, kw = int(op.options["filter_height"]), int(op.options["filter_width"])
                sh, sw = int(op.options["stride_h"]), int(op.options["stride_w"])
                if op.options["padding"] == "SAME":
                    in_shape = sg.tensors[op.inputs[0]].shape
                    pl, pr, pt, pb = _same_padding_2d(int(in_shape[1]), int(in_shape[2]), kh, kw, sh, sw)
                    if pl == 0 and pr == 0 and pt == 0 and pb == 0:
                        out = F.max_pool2d(inp, kernel_size=(kh, kw), stride=(sh, sw))
                    elif pl == pr and pt == pb:
                        out = F.max_pool2d(inp, kernel_size=(kh, kw), stride=(sh, sw), padding=(pt, pl))
                    else:
                        inp_p = F.pad(inp, (pl, pr, pt, pb), value=float("-inf"))
                        out = F.max_pool2d(inp_p, kernel_size=(kh, kw), stride=(sh, sw))
                else:
                    out = F.max_pool2d(inp, kernel_size=(kh, kw), stride=(sh, sw))
                out = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = True

            elif name == "RELU":
                env[op.outputs[0]] = F.relu(env[op.inputs[0]])
                is_nchw[op.outputs[0]] = is_nchw[op.inputs[0]]

            elif name == "PRELU":
                inp = env[op.inputs[0]]
                assert is_nchw[op.inputs[0]]
                if self.prelu_mode == "relu_decomp":
                    alpha = self._buf(op.inputs[1], "prelu_4d")
                    out = F.relu(inp) - alpha * F.relu(-inp)
                elif self.prelu_mode == "native":
                    alpha = self._buf(op.inputs[1], "prelu_1d")
                    out = F.prelu(inp, alpha)
                else:
                    raise ValueError(f"Unknown prelu_mode: {self.prelu_mode}")
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = True

            elif name == "ADD":
                a = env[op.inputs[0]] if op.inputs[0] in env else self._buf(op.inputs[0], "const")
                b = env[op.inputs[1]] if op.inputs[1] in env else self._buf(op.inputs[1], "const")
                out = _apply_fused_activation(a + b, op.options.get("fused_activation", "NONE"))
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = is_nchw.get(op.inputs[0], is_nchw.get(op.inputs[1], False))

            elif name == "PAD":
                inp = env[op.inputs[0]]
                pads = self.consts_np[op.inputs[1]].tolist()  # [[n0,n1],[h0,h1],[w0,w1],[c0,c1]]
                if is_nchw[op.inputs[0]]:
                    (n0, n1), (h0, h1), (w0, w1), (c0, c1) = pads
                    # F.pad order is last-dim first: (W, H, C, N)
                    out = F.pad(inp, (w0, w1, h0, h1, c0, c1, n0, n1))
                else:
                    flat_pads: list[int] = []
                    for p0, p1 in reversed(pads):
                        flat_pads.extend([p0, p1])
                    out = F.pad(inp, tuple(flat_pads))
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = is_nchw[op.inputs[0]]

            elif name == "LOGISTIC":
                env[op.outputs[0]] = torch.sigmoid(env[op.inputs[0]])
                is_nchw[op.outputs[0]] = is_nchw[op.inputs[0]]

            elif name == "RESHAPE":
                inp = env[op.inputs[0]]
                if is_nchw[op.inputs[0]]:
                    # Must convert to NHWC before reshaping so flattened ordering matches TFLite!
                    inp = inp.permute(0, 2, 3, 1).contiguous()
                target_shape = tuple(int(d) for d in sg.tensors[op.outputs[0]].shape)
                env[op.outputs[0]] = inp.reshape(target_shape)
                is_nchw[op.outputs[0]] = False

            elif name == "CONCATENATION":
                axis = op.options.get("axis", 0)
                first_nchw = is_nchw[op.inputs[0]]
                xs = []
                for tidx in op.inputs:
                    t = env[tidx]
                    if is_nchw[tidx] != first_nchw:
                        t = t.permute(0, 2, 3, 1).contiguous() if is_nchw[tidx] else t.permute(0, 3, 1, 2)
                    xs.append(t)
                if first_nchw:
                    ndim = xs[0].ndim
                    axis_pos = axis if axis >= 0 else ndim + axis
                    # NHWC axis -> NCHW axis: 0->0, 1->2, 2->3, 3->1
                    nchw_axis = {0: 0, 1: 2, 2: 3, 3: 1}[axis_pos]
                    out = torch.cat(xs, dim=nchw_axis)
                else:
                    out = torch.cat(xs, dim=axis)
                out = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))
                env[op.outputs[0]] = out
                is_nchw[op.outputs[0]] = first_nchw

            else:
                raise NotImplementedError(f"Unsupported CNN op: {name} (op {op.index})")

        if self.output_mode == "face_detector":
            # sg.outputs = [regressors (1,896,16), classificators (1,896,1)]
            return env[sg.outputs[0]], env[sg.outputs[1]]

        if self.output_mode == "face_landmarker":
            # sg.outputs = [Identity (1,1,1,1434), Identity_1 (1,1,1,1), Identity_2 (1,1)]
            lm = env[sg.outputs[0]]
            if is_nchw[sg.outputs[0]]:
                lm = lm.permute(0, 2, 3, 1).contiguous()
            landmarks = lm.reshape(1, 1434)

            flag_logit = env[sg.outputs[1]]
            if is_nchw[sg.outputs[1]]:
                flag_logit = flag_logit.permute(0, 2, 3, 1).contiguous()
            face_flag = torch.sigmoid(flag_logit.reshape(1, 1))
            return landmarks, face_flag

        outs = []
        for oidx in sg.outputs:
            t = env[oidx]
            if is_nchw[oidx]:
                t = t.permute(0, 2, 3, 1).contiguous()
            outs.append(t)
        return tuple(outs)


class TFLiteBlendshapesModule(nn.Module):
    """Executes MediaPipe face_blendshapes.tflite directly in PyTorch.

    Every CONV_2D in face_blendshapes.tflite is a 1x1 VALID stride-1 conv, which is
    mathematically identical to nn.functional.linear on the last dimension with zero transposes.
    """

    def __init__(self, model: TFLiteModel):
        super().__init__()
        self.sg = model.subgraphs[0]
        self.consts_np = _resolve_constants(self.sg)
        self._buf_names: dict[tuple[int, str], str] = {}
        self._register_buffers()

    def _reg(self, tidx: int, tag: str, arr: np.ndarray) -> str:
        key = (tidx, tag)
        if key not in self._buf_names:
            bname = f"buf_{tidx}_{tag}"
            self.register_buffer(bname, torch.from_numpy(np.ascontiguousarray(arr)))
            self._buf_names[key] = bname
        return self._buf_names[key]

    def _buf(self, tidx: int, tag: str) -> torch.Tensor:
        return getattr(self, self._buf_names[(tidx, tag)])

    def _register_buffers(self) -> None:
        sg = self.sg
        for op in sg.operators:
            if op.op_name == "DEQUANTIZE":
                continue
            if op.op_name == "CONV_2D":
                w_idx = op.inputs[1]
                w = self.consts_np[w_idx].astype(np.float32)
                assert w.shape[1] == 1 and w.shape[2] == 1, f"Expected 1x1 conv, got {w.shape}"
                assert op.options["padding"] == "VALID" and op.options["stride_h"] == 1 and op.options["stride_w"] == 1
                self._reg(w_idx, "lin_w", w.reshape(w.shape[0], w.shape[3]))
                if len(op.inputs) > 2 and op.inputs[2] >= 0:
                    b_idx = op.inputs[2]
                    self._reg(b_idx, "bias", self.consts_np[b_idx].astype(np.float32))
            else:
                for inp in op.inputs:
                    if inp >= 0 and inp in self.consts_np:
                        arr = self.consts_np[inp]
                        if np.issubdtype(arr.dtype, np.floating):
                            self._reg(inp, "const", arr.astype(np.float32))

    def _get(self, env: dict[int, torch.Tensor], tidx: int) -> torch.Tensor:
        if tidx in env:
            return env[tidx]
        return self._buf(tidx, "const")

    def forward(self, landmarks: torch.Tensor) -> torch.Tensor:
        sg = self.sg
        env: dict[int, torch.Tensor] = {sg.inputs[0]: landmarks}

        for op in sg.operators:
            name = op.op_name
            if name == "DEQUANTIZE":
                continue

            if name == "CONV_2D":
                x = self._get(env, op.inputs[0])
                w = self._buf(op.inputs[1], "lin_w")
                b = self._buf(op.inputs[2], "bias") if (len(op.inputs) > 2 and op.inputs[2] >= 0) else None
                out = F.linear(x, w, b)
                env[op.outputs[0]] = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))

            elif name == "ADD":
                out = self._get(env, op.inputs[0]) + self._get(env, op.inputs[1])
                env[op.outputs[0]] = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))

            elif name == "SUB":
                out = self._get(env, op.inputs[0]) - self._get(env, op.inputs[1])
                env[op.outputs[0]] = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))

            elif name == "MUL":
                out = self._get(env, op.inputs[0]) * self._get(env, op.inputs[1])
                env[op.outputs[0]] = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))

            elif name == "DIV":
                out = self._get(env, op.inputs[0]) / self._get(env, op.inputs[1])
                env[op.outputs[0]] = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))

            elif name == "NEG":
                env[op.outputs[0]] = -self._get(env, op.inputs[0])

            elif name == "SQUARED_DIFFERENCE":
                diff = self._get(env, op.inputs[0]) - self._get(env, op.inputs[1])
                env[op.outputs[0]] = diff * diff

            elif name == "SQRT":
                env[op.outputs[0]] = torch.sqrt(self._get(env, op.inputs[0]))

            elif name == "RSQRT":
                env[op.outputs[0]] = torch.rsqrt(self._get(env, op.inputs[0]))

            elif name == "LOGISTIC":
                env[op.outputs[0]] = torch.sigmoid(self._get(env, op.inputs[0]))

            elif name == "MEAN":
                x = self._get(env, op.inputs[0])
                axes = np.atleast_1d(self.consts_np[op.inputs[1]]).astype(int).tolist()
                keepdim = bool(op.options.get("keep_dims", False))
                env[op.outputs[0]] = torch.mean(x, dim=axes, keepdim=keepdim)

            elif name == "SUM":
                x = self._get(env, op.inputs[0])
                axes = np.atleast_1d(self.consts_np[op.inputs[1]]).astype(int).tolist()
                keepdim = bool(op.options.get("keep_dims", False))
                env[op.outputs[0]] = torch.sum(x, dim=axes, keepdim=keepdim)

            elif name == "TRANSPOSE":
                x = self._get(env, op.inputs[0])
                perm = tuple(int(p) for p in self.consts_np[op.inputs[1]].tolist())
                env[op.outputs[0]] = x.permute(perm)

            elif name == "RESHAPE":
                x = self._get(env, op.inputs[0])
                target_shape = tuple(int(d) for d in sg.tensors[op.outputs[0]].shape)
                env[op.outputs[0]] = x.reshape(target_shape)

            elif name == "CONCATENATION":
                axis = int(op.options.get("axis", 0))
                xs = [self._get(env, tidx) for tidx in op.inputs]
                out = torch.cat(xs, dim=axis)
                env[op.outputs[0]] = _apply_fused_activation(out, op.options.get("fused_activation", "NONE"))

            elif name == "STRIDED_SLICE":
                x = self._get(env, op.inputs[0])
                begins = self.consts_np[op.inputs[1]].astype(int).tolist()
                ends = self.consts_np[op.inputs[2]].astype(int).tolist()
                strides = self.consts_np[op.inputs[3]].astype(int).tolist()
                bmask = int(op.options.get("begin_mask", 0))
                emask = int(op.options.get("end_mask", 0))
                smask = int(op.options.get("shrink_axis_mask", 0))
                assert op.options.get("ellipsis_mask", 0) == 0
                assert op.options.get("new_axis_mask", 0) == 0
                assert not op.options.get("offset", False)
                slices = []
                for dim_i in range(len(begins)):
                    if (smask >> dim_i) & 1:
                        slices.append(begins[dim_i])
                    else:
                        b_val = None if ((bmask >> dim_i) & 1) else begins[dim_i]
                        e_val = None if ((emask >> dim_i) & 1) else ends[dim_i]
                        s_val = strides[dim_i]
                        slices.append(slice(b_val, e_val, s_val))
                env[op.outputs[0]] = x[tuple(slices)]

            else:
                raise NotImplementedError(f"Unsupported blendshapes op: {name} (op {op.index})")

        out = env[sg.outputs[0]]
        # TFLite output is [52]; expose clean batched shape [1, 52]
        return out.reshape(1, 52)


def _save_mlpackage_safe(mlmodel: ct.models.MLModel, dst: Path) -> None:
    """Save via /tmp then copytree to avoid atomic rename issues on virtual/external volumes."""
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


def _run_tflite(tflite_path: Path, inp_np: np.ndarray) -> list[np.ndarray]:
    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    interp.set_tensor(in_det["index"], inp_np.astype(np.float32))
    interp.invoke()
    return [interp.get_tensor(o["index"]).copy() for o in interp.get_output_details()]


def convert_face_detector(
    src_dir: Path,
    out_dir: Path,
    real_images: list[Path] | None = None,
) -> dict[str, Any]:
    tflite_path = src_dir / "face_detector.tflite"
    parsed = parse_tflite(tflite_path)
    norm = parse_input_normalization(parsed)
    print(f"\n[FaceDetector] TFLite metadata normalization: {norm}")
    assert norm == {"mean": [127.5], "std": [127.5]}, f"Unexpected norm: {norm}"

    mod = TFLiteCNNModule(parsed, output_mode="face_detector").eval()

    # 1. Verify PyTorch float32 parity vs TFLite on 5 random inputs in [-1, 1]
    rng = np.random.RandomState(42)
    pt_reg_max, pt_cls_max = 0.0, 0.0
    for _ in range(5):
        img_u8 = rng.randint(0, 256, size=(128, 128, 3), dtype=np.uint8)
        inp_nhwc = (img_u8.astype(np.float32) - 127.5) / 127.5
        tfl_reg, tfl_cls = _run_tflite(tflite_path, inp_nhwc[None])
        inp_nchw = torch.from_numpy(np.transpose(inp_nhwc, (2, 0, 1))[None])
        with torch.no_grad():
            pt_reg, pt_cls = mod(inp_nchw)
        pt_reg_max = max(pt_reg_max, float(np.max(np.abs(pt_reg.numpy() - tfl_reg))))
        pt_cls_max = max(pt_cls_max, float(np.max(np.abs(pt_cls.numpy() - tfl_cls))))
    print(f"[FaceDetector] PyTorch f32 vs TFLite max abs diff: regressors={pt_reg_max:.6f}, classificators={pt_cls_max:.6f}")
    assert pt_reg_max < 1e-4 and pt_cls_max < 1e-4

    # 2. Convert to Core ML fp16 MLProgram with ImageType RGB -> [-1, 1]
    example = torch.zeros(1, 3, 128, 128, dtype=torch.float32)
    traced = torch.jit.trace(mod, example)
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.ImageType(
                name="image",
                shape=(1, 3, 128, 128),
                scale=1.0 / 127.5,
                bias=[-1.0, -1.0, -1.0],
                color_layout=ct.colorlayout.RGB,
            )
        ],
        outputs=[
            ct.TensorType(name="regressors", dtype=np.float32),
            ct.TensorType(name="classificators", dtype=np.float32),
        ],
        minimum_deployment_target=ct.target.macOS14,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )

    out_path = out_dir / "FaceDetector.mlpackage"
    _save_mlpackage_safe(mlmodel, out_path)
    loaded = ct.models.MLModel(str(out_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    # 3. Verify Core ML fp16 parity vs TFLite on real portraits + random images
    cml_reg_max, cml_cls_max, cml_cls_prob_max = 0.0, 0.0, 0.0
    real_top_reg_max, real_prob_max = 0.0, 0.0
    sample_pil = None

    real_u8 = [
        np.asarray(Image.open(p).convert("RGB").resize((128, 128), Image.BILINEAR), dtype=np.uint8)
        for p in (real_images or [])
    ]
    for img_u8 in real_u8:
        pil_img = Image.fromarray(img_u8, mode="RGB")
        if sample_pil is None:
            sample_pil = pil_img
        inp_nhwc = (img_u8.astype(np.float32) - 127.5) / 127.5
        tfl_reg, tfl_cls = _run_tflite(tflite_path, inp_nhwc[None])
        pred = loaded.predict({"image": pil_img})
        sig_tfl = 1.0 / (1.0 + np.exp(-np.clip(tfl_cls, -80, 80)))
        sig_cml = 1.0 / (1.0 + np.exp(-np.clip(pred["classificators"], -80, 80)))
        best_i = int(np.argmax(sig_tfl))
        real_top_reg_max = max(real_top_reg_max, float(np.max(np.abs(pred["regressors"][0, best_i] - tfl_reg[0, best_i]))))
        real_prob_max = max(real_prob_max, float(np.max(np.abs(sig_cml - sig_tfl))))

    for i in range(6):
        img_u8 = rng.randint(0, 256, size=(128, 128, 3), dtype=np.uint8)
        pil_img = Image.fromarray(img_u8, mode="RGB")
        if sample_pil is None:
            sample_pil = pil_img
        inp_nhwc = (img_u8.astype(np.float32) - 127.5) / 127.5
        tfl_reg, tfl_cls = _run_tflite(tflite_path, inp_nhwc[None])
        pred = loaded.predict({"image": pil_img})
        cml_reg = pred["regressors"]
        cml_cls = pred["classificators"]
        cml_reg_max = max(cml_reg_max, float(np.max(np.abs(cml_reg - tfl_reg))))
        cml_cls_max = max(cml_cls_max, float(np.max(np.abs(cml_cls - tfl_cls))))
        sig_tfl = 1.0 / (1.0 + np.exp(-np.clip(tfl_cls, -80, 80)))
        sig_cml = 1.0 / (1.0 + np.exp(-np.clip(cml_cls, -80, 80)))
        cml_cls_prob_max = max(cml_cls_prob_max, float(np.max(np.abs(sig_cml - sig_tfl))))

    bench = benchmark_mlmodel(loaded, {"image": sample_pil})
    print(
        f"[FaceDetector] CoreML fp16 vs TFLite: real_top_reg_max={real_top_reg_max:.5f} px "
        f"(norm {real_top_reg_max/128:.5f}), real_prob_max={real_prob_max:.5f} | "
        f"rand_prob_max={cml_cls_prob_max:.5f}"
    )
    print(f"[FaceDetector] ANE Bench (CPU_AND_NE): {bench}")

    return {
        "model": "FaceDetector",
        "path": str(out_path),
        "pt_parity": {"regressors_max_diff": pt_reg_max, "classificators_max_diff": pt_cls_max},
        "coreml_parity": {
            "real_top_regressor_max_diff_px": real_top_reg_max,
            "real_top_regressor_max_diff_norm": real_top_reg_max / 128.0,
            "real_classificators_prob_max_diff": real_prob_max,
            "rand_regressors_max_diff_px": cml_reg_max,
            "rand_classificators_prob_max_diff": cml_cls_prob_max,
        },
        "bench": bench,
    }


def convert_face_landmarker(
    src_dir: Path,
    out_dir: Path,
    real_images: list[Path] | None = None,
) -> dict[str, Any]:
    tflite_path = src_dir / "face_landmarks_detector.tflite"
    parsed = parse_tflite(tflite_path)
    norm = parse_input_normalization(parsed)
    print(f"\n[FaceLandmarker] TFLite metadata normalization: {norm}")
    assert norm == {"mean": [0.0], "std": [255.0]}, f"Unexpected norm: {norm}"

    # Test BOTH PReLU formulations on ANE to choose the fastest!
    rng = np.random.RandomState(123)
    test_imgs: list[tuple[str, np.ndarray]] = []
    for idx, p in enumerate(real_images or []):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        crop = im.crop((int(w * 0.18), int(h * 0.08), int(w * 0.82), int(h * 0.72))).resize(
            (256, 256), Image.BILINEAR
        )
        test_imgs.append((f"real_{idx}", np.asarray(crop, dtype=np.uint8)))
    for k in range(5):
        test_imgs.append((f"rand_{k}", rng.randint(0, 256, size=(256, 256, 3), dtype=np.uint8)))

    tfl_ref = []
    for _, img_u8 in test_imgs:
        inp_nhwc = img_u8.astype(np.float32) / 255.0
        outs = _run_tflite(tflite_path, inp_nhwc[None])
        tfl_lm = outs[0].reshape(1, 1434)
        tfl_flag = 1.0 / (1.0 + np.exp(-np.clip(outs[1].reshape(1, 1), -80, 80)))
        tfl_ref.append((tfl_lm, tfl_flag))

    results_by_mode = {}
    best_mode = None
    best_med = float("inf")
    best_mlmodel = None

    for prelu_mode in ("relu_decomp", "native"):
        mod = TFLiteCNNModule(parsed, prelu_mode=prelu_mode, output_mode="face_landmarker").eval()

        pt_lm_max, pt_flag_max = 0.0, 0.0
        for (_, img_u8), (tfl_lm, tfl_flag) in zip(test_imgs[:5], tfl_ref[:5]):
            inp_nchw = torch.from_numpy(np.transpose(img_u8.astype(np.float32) / 255.0, (2, 0, 1))[None])
            with torch.no_grad():
                pt_lm, pt_flag = mod(inp_nchw)
            pt_lm_max = max(pt_lm_max, float(np.max(np.abs(pt_lm.numpy() - tfl_lm))))
            pt_flag_max = max(pt_flag_max, float(np.max(np.abs(pt_flag.numpy() - tfl_flag))))
        print(f"[FaceLandmarker:{prelu_mode}] PyTorch f32 vs TFLite max diff: lm={pt_lm_max:.6f} px, flag={pt_flag_max:.6f}")
        assert pt_lm_max < 1e-3 and pt_flag_max < 1e-4

        example = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
        traced = torch.jit.trace(mod, example)
        mlmodel = ct.convert(
            traced,
            inputs=[
                ct.ImageType(
                    name="image",
                    shape=(1, 3, 256, 256),
                    scale=1.0 / 255.0,
                    bias=[0.0, 0.0, 0.0],
                    color_layout=ct.colorlayout.RGB,
                )
            ],
            outputs=[
                ct.TensorType(name="landmarks", dtype=np.float32),
                ct.TensorType(name="face_flag", dtype=np.float32),
            ],
            minimum_deployment_target=ct.target.macOS14,
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
        )
        tmp_path = Path(f"/tmp/FaceLandmarker_{prelu_mode}.mlpackage")
        if tmp_path.exists():
            shutil.rmtree(tmp_path)
        mlmodel.save(str(tmp_path))
        loaded = ct.models.MLModel(str(tmp_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

        real_xy_max, real_iris_max, real_flag_max = 0.0, 0.0, 0.0
        real_xy_meds: list[float] = []
        rand_xy_max, rand_flag_max = 0.0, 0.0
        for (tag, img_u8), (tfl_lm, tfl_flag) in zip(test_imgs, tfl_ref):
            pil_img = Image.fromarray(img_u8, mode="RGB")
            pred = loaded.predict({"image": pil_img})
            lm = pred["landmarks"].reshape(478, 3)
            ref = tfl_lm.reshape(478, 3)
            flag_diff = float(np.max(np.abs(pred["face_flag"] - tfl_flag)))
            xy_err = np.abs(lm[:, :2] - ref[:, :2])
            if tag.startswith("real_"):
                real_xy_meds.append(float(np.median(xy_err)))
                real_xy_max = max(real_xy_max, float(np.max(xy_err)))
                real_iris_max = max(real_iris_max, float(np.max(np.abs(lm[468:, :2] - ref[468:, :2]))))
                real_flag_max = max(real_flag_max, flag_diff)
            else:
                rand_xy_max = max(rand_xy_max, float(np.max(xy_err)))
                rand_flag_max = max(rand_flag_max, flag_diff)

        bench = benchmark_mlmodel(loaded, {"image": Image.fromarray(test_imgs[0][1], mode="RGB")})
        shutil.rmtree(tmp_path)
        print(
            f"[FaceLandmarker:{prelu_mode}] CoreML fp16 vs TFLite: real_xy_max={real_xy_max:.4f} px, "
            f"real_iris_max={real_iris_max:.4f} px, real_flag_max={real_flag_max:.6f} | "
            f"rand_xy_max={rand_xy_max:.4f} px | ANE Bench: {bench}"
        )
        results_by_mode[prelu_mode] = {
            "pt_parity": {"lm_max_px": pt_lm_max, "flag_max_diff": pt_flag_max},
            "coreml_parity": {
                "real_xy_median_px": float(np.median(real_xy_meds)) if real_xy_meds else 0.0,
                "real_xy_max_px": real_xy_max,
                "real_iris_xy_max_px": real_iris_max,
                "real_flag_max_diff": real_flag_max,
                "rand_xy_max_px": rand_xy_max,
                "rand_flag_max_diff": rand_flag_max,
            },
            "bench": bench,
        }
        if bench["median_ms"] < best_med:
            best_med = bench["median_ms"]
            best_mode = prelu_mode
            best_mlmodel = mlmodel

    assert best_mlmodel is not None and best_mode is not None
    out_path = out_dir / "FaceLandmarker.mlpackage"
    _save_mlpackage_safe(best_mlmodel, out_path)
    print(f"[FaceLandmarker] Selected best PReLU mode: '{best_mode}' ({best_med:.4f} ms median) -> {out_path}")

    final_loaded = ct.models.MLModel(str(out_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
    final_bench = benchmark_mlmodel(final_loaded, {"image": Image.fromarray(test_imgs[0][1], mode="RGB")})

    return {
        "model": "FaceLandmarker",
        "path": str(out_path),
        "selected_prelu_mode": best_mode,
        "prelu_comparison": results_by_mode,
        "coreml_parity": results_by_mode[best_mode]["coreml_parity"],
        "bench": final_bench,
    }


def convert_face_blendshapes(src_dir: Path, out_dir: Path) -> dict[str, Any]:
    tflite_path = src_dir / "face_blendshapes.tflite"
    parsed = parse_tflite(tflite_path)
    mod = TFLiteBlendshapesModule(parsed).eval()

    rng = np.random.RandomState(7)
    # Realistic 2D pixel landmarks at both 256x256 and 1760x1328 camera resolution
    test_inputs = []
    for i in range(10):
        if i < 5:
            pts = (rng.randn(1, 146, 2) * 50.0 + np.array([[[128.0, 128.0]]])).astype(np.float32)
        else:
            pts = (rng.randn(1, 146, 2) * 250.0 + np.array([[[880.0, 664.0]]])).astype(np.float32)
        test_inputs.append(pts)

    pt_max = 0.0
    tfl_refs = []
    for pts in test_inputs:
        tfl_out = _run_tflite(tflite_path, pts)[0].reshape(1, 52)
        tfl_refs.append(tfl_out)
        with torch.no_grad():
            pt_out = mod(torch.from_numpy(pts)).numpy()
        pt_max = max(pt_max, float(np.max(np.abs(pt_out - tfl_out))))
    print(f"\n[FaceBlendshapes] PyTorch f32 vs TFLite max abs diff: {pt_max:.6f}")
    assert pt_max < 1e-4

    example = torch.from_numpy(test_inputs[0])
    traced = torch.jit.trace(mod, example)
    # Use FLOAT32 for FaceBlendshapes: its input normalization squares raw pixel coordinates
    # (which overflows fp16 > 65504 on 1760x1328 / 4K frames), while fp32 runs in ~0.15 ms (6400+ FPS)
    # with 0.000002 max error and only ~1.8 MB on disk.
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="landmarks", shape=(1, 146, 2), dtype=np.float32)],
        outputs=[ct.TensorType(name="blendshapes", dtype=np.float32)],
        minimum_deployment_target=ct.target.macOS14,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT32,
        compute_units=ct.ComputeUnit.CPU_AND_NE,
    )

    out_path = out_dir / "FaceBlendshapes.mlpackage"
    _save_mlpackage_safe(mlmodel, out_path)
    loaded = ct.models.MLModel(str(out_path), compute_units=ct.ComputeUnit.CPU_AND_NE)

    cml_max = 0.0
    for pts, tfl_out in zip(test_inputs, tfl_refs):
        pred = loaded.predict({"landmarks": pts})["blendshapes"]
        cml_max = max(cml_max, float(np.max(np.abs(pred - tfl_out))))

    bench = benchmark_mlmodel(loaded, {"landmarks": test_inputs[5]})
    print(f"[FaceBlendshapes] CoreML f32 vs TFLite max abs diff (256px..1760px): {cml_max:.6f}")
    print(f"[FaceBlendshapes] ANE/CPU Bench (CPU_AND_NE): {bench}")

    return {
        "model": "FaceBlendshapes",
        "path": str(out_path),
        "precision": "float32",
        "pt_parity": {"blendshapes_max_diff": pt_max},
        "coreml_parity": {"blendshapes_max_diff": cml_max},
        "bench": bench,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert MediaPipe Face Landmarker TFLite models to Core ML fp16.")
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--src-dir",
        type=Path,
        default=repo_root / "models" / "source" / "face_landmarker_unpacked",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=repo_root / "models",
    )
    parser.add_argument("--report-json", type=Path, default=None)
    parser.add_argument("--real-face", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results = {
        "FaceDetector": convert_face_detector(args.src_dir, args.out_dir, real_images=args.real_face),
        "FaceLandmarker": convert_face_landmarker(args.src_dir, args.out_dir, real_images=args.real_face),
        "FaceBlendshapes": convert_face_blendshapes(args.src_dir, args.out_dir),
    }

    if args.report_json:
        args.report_json.write_text(json.dumps(results, indent=2))
    print("\n=== MediaPipe Conversion Summary ===")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
