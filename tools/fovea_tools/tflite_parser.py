"""Minimal, zero-dependency TFLite FlatBuffer parser for direct PyTorch/Core ML conversion.

Parses Model -> SubGraph -> Tensors, Buffers, Operators, BuiltinOptions, and Metadata
directly from the TFLite binary FlatBuffer using official TF Lite schema.fbs vtable layouts.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# TensorType enum from tensorflow/compiler/mlir/lite/schema/schema.fbs
TENSOR_TYPE_TO_DTYPE: dict[int, np.dtype] = {
    0: np.dtype(np.float32),  # FLOAT32
    1: np.dtype(np.float16),  # FLOAT16
    2: np.dtype(np.int32),    # INT32
    3: np.dtype(np.uint8),    # UINT8
    4: np.dtype(np.int64),    # INT64
    6: np.dtype(np.bool_),    # BOOL
    7: np.dtype(np.int16),    # INT16
    9: np.dtype(np.int8),     # INT8
    10: np.dtype(np.float64), # FLOAT64
    12: np.dtype(np.uint64),  # UINT64
    15: np.dtype(np.uint32),  # UINT32
    16: np.dtype(np.uint16),  # UINT16
}

BUILTIN_OPERATOR_NAMES: dict[int, str] = {
    0: "ADD",
    1: "AVERAGE_POOL_2D",
    2: "CONCATENATION",
    3: "CONV_2D",
    4: "DEPTHWISE_CONV_2D",
    5: "DEPTH_TO_SPACE",
    6: "DEQUANTIZE",
    8: "FLOOR",
    9: "FULLY_CONNECTED",
    11: "L2_NORMALIZATION",
    14: "LOGISTIC",
    17: "MAX_POOL_2D",
    18: "MUL",
    19: "RELU",
    20: "RELU_N1_TO_1",
    21: "RELU6",
    22: "RESHAPE",
    23: "RESIZE_BILINEAR",
    25: "SOFTMAX",
    26: "SPACE_TO_DEPTH",
    28: "TANH",
    32: "CUSTOM",
    34: "PAD",
    36: "GATHER",
    39: "TRANSPOSE",
    40: "MEAN",
    41: "SUB",
    42: "DIV",
    43: "SQUEEZE",
    45: "STRIDED_SLICE",
    47: "EXP",
    49: "SPLIT",
    51: "DELEGATE",
    53: "CAST",
    54: "PRELU",
    55: "MAXIMUM",
    57: "MINIMUM",
    59: "NEG",
    60: "PADV2",
    65: "SLICE",
    67: "TRANSPOSE_CONV",
    69: "TILE",
    70: "EXPAND_DIMS",
    73: "LOG",
    74: "SUM",
    75: "SQRT",
    76: "RSQRT",
    77: "SHAPE",
    78: "POW",
    81: "REDUCE_PROD",
    82: "REDUCE_MAX",
    83: "PACK",
    88: "UNPACK",
    89: "REDUCE_MIN",
    92: "SQUARE",
    97: "RESIZE_NEAREST_NEIGHBOR",
    98: "LEAKY_RELU",
    99: "SQUARED_DIFFERENCE",
    100: "MIRROR_PAD",
    101: "ABS",
    102: "SPLIT_V",
    106: "ADD_N",
    117: "HARD_SWISH",
    126: "BATCH_MATMUL",
    127: "PLACEHOLDER_FOR_GREATER_OP_CODES",
    150: "GELU",
}

PADDING_NAMES = {0: "SAME", 1: "VALID"}
ACTIVATION_NAMES = {
    0: "NONE",
    1: "RELU",
    2: "RELU_N1_TO_1",
    3: "RELU6",
    4: "TANH",
    5: "SIGN_BIT",
}


class _FBReader:
    """Minimal FlatBuffers binary reader."""

    def __init__(self, buf: bytes):
        self.buf = buf

    def u8(self, pos: int) -> int:
        return self.buf[pos]

    def i8(self, pos: int) -> int:
        return struct.unpack_from("<b", self.buf, pos)[0]

    def u16(self, pos: int) -> int:
        return struct.unpack_from("<H", self.buf, pos)[0]

    def i32(self, pos: int) -> int:
        return struct.unpack_from("<i", self.buf, pos)[0]

    def u32(self, pos: int) -> int:
        return struct.unpack_from("<I", self.buf, pos)[0]

    def u64(self, pos: int) -> int:
        return struct.unpack_from("<Q", self.buf, pos)[0]

    def f32(self, pos: int) -> float:
        return struct.unpack_from("<f", self.buf, pos)[0]

    def root_table(self) -> int:
        return self.u32(0)

    def field_pos(self, table: int, slot: int) -> int:
        """Return absolute offset of field `slot` in `table`, or 0 if absent."""
        vtable = table - self.i32(table)
        vtable_len = self.u16(vtable)
        vo = 4 + 2 * slot
        if vo >= vtable_len:
            return 0
        off = self.u16(vtable + vo)
        return (table + off) if off != 0 else 0

    def get_u8(self, table: int, slot: int, default: int = 0) -> int:
        p = self.field_pos(table, slot)
        return self.u8(p) if p else default

    def get_i8(self, table: int, slot: int, default: int = 0) -> int:
        p = self.field_pos(table, slot)
        return self.i8(p) if p else default

    def get_bool(self, table: int, slot: int, default: bool = False) -> bool:
        p = self.field_pos(table, slot)
        return bool(self.u8(p)) if p else default

    def get_i32(self, table: int, slot: int, default: int = 0) -> int:
        p = self.field_pos(table, slot)
        return self.i32(p) if p else default

    def get_u32(self, table: int, slot: int, default: int = 0) -> int:
        p = self.field_pos(table, slot)
        return self.u32(p) if p else default

    def get_u64(self, table: int, slot: int, default: int = 0) -> int:
        p = self.field_pos(table, slot)
        return self.u64(p) if p else default

    def get_string(self, table: int, slot: int) -> str:
        p = self.field_pos(table, slot)
        if not p:
            return ""
        s_off = p + self.u32(p)
        length = self.u32(s_off)
        return self.buf[s_off + 4 : s_off + 4 + length].decode("utf-8", errors="replace")

    def get_table(self, table: int, slot: int) -> int:
        p = self.field_pos(table, slot)
        if not p:
            return 0
        return p + self.u32(p)

    def get_vector_header(self, table: int, slot: int) -> tuple[int, int]:
        """Returns (data_start, count) or (0, 0) if absent."""
        p = self.field_pos(table, slot)
        if not p:
            return 0, 0
        vec = p + self.u32(p)
        count = self.u32(vec)
        return vec + 4, count

    def get_i32_vec(self, table: int, slot: int) -> list[int]:
        start, count = self.get_vector_header(table, slot)
        if count == 0:
            return []
        return list(struct.unpack_from(f"<{count}i", self.buf, start))

    def get_f32_vec(self, table: int, slot: int) -> list[float]:
        start, count = self.get_vector_header(table, slot)
        if count == 0:
            return []
        return list(struct.unpack_from(f"<{count}f", self.buf, start))

    def get_bytes_vec(self, table: int, slot: int) -> bytes:
        start, count = self.get_vector_header(table, slot)
        if count == 0:
            return b""
        return self.buf[start : start + count]

    def get_table_vec(self, table: int, slot: int) -> list[int]:
        start, count = self.get_vector_header(table, slot)
        if count == 0:
            return []
        out = []
        for i in range(count):
            elem_p = start + 4 * i
            out.append(elem_p + self.u32(elem_p))
        return out


@dataclass
class TFLiteTensor:
    index: int
    name: str
    shape: tuple[int, ...]
    dtype: np.dtype
    buffer_index: int
    data: np.ndarray | None = None


@dataclass
class TFLiteOperator:
    index: int
    op_name: str
    inputs: list[int]
    outputs: list[int]
    options: dict[str, Any] = field(default_factory=dict)


@dataclass
class TFLiteSubGraph:
    name: str
    tensors: list[TFLiteTensor]
    inputs: list[int]
    outputs: list[int]
    operators: list[TFLiteOperator]


@dataclass
class TFLiteModel:
    description: str
    subgraphs: list[TFLiteSubGraph]
    metadata: dict[str, bytes] = field(default_factory=dict)


def _parse_builtin_options(fb: _FBReader, opt_type: int, opt_table: int) -> dict[str, Any]:
    if opt_table == 0 or opt_type == 0:
        return {}
    if opt_type == 1:  # Conv2DOptions
        return {
            "padding": PADDING_NAMES[fb.get_i8(opt_table, 0, 0)],
            "stride_w": fb.get_i32(opt_table, 1, 1),
            "stride_h": fb.get_i32(opt_table, 2, 1),
            "fused_activation": ACTIVATION_NAMES[fb.get_i8(opt_table, 3, 0)],
            "dilation_w": fb.get_i32(opt_table, 4, 1),
            "dilation_h": fb.get_i32(opt_table, 5, 1),
        }
    if opt_type == 2:  # DepthwiseConv2DOptions
        return {
            "padding": PADDING_NAMES[fb.get_i8(opt_table, 0, 0)],
            "stride_w": fb.get_i32(opt_table, 1, 1),
            "stride_h": fb.get_i32(opt_table, 2, 1),
            "depth_multiplier": fb.get_i32(opt_table, 3, 1),
            "fused_activation": ACTIVATION_NAMES[fb.get_i8(opt_table, 4, 0)],
            "dilation_w": fb.get_i32(opt_table, 5, 1),
            "dilation_h": fb.get_i32(opt_table, 6, 1),
        }
    if opt_type == 5:  # Pool2DOptions
        return {
            "padding": PADDING_NAMES[fb.get_i8(opt_table, 0, 0)],
            "stride_w": fb.get_i32(opt_table, 1, 1),
            "stride_h": fb.get_i32(opt_table, 2, 1),
            "filter_width": fb.get_i32(opt_table, 3, 1),
            "filter_height": fb.get_i32(opt_table, 4, 1),
            "fused_activation": ACTIVATION_NAMES[fb.get_i8(opt_table, 5, 0)],
        }
    if opt_type == 10:  # ConcatenationOptions
        return {
            "axis": fb.get_i32(opt_table, 0, 0),
            "fused_activation": ACTIVATION_NAMES[fb.get_i8(opt_table, 1, 0)],
        }
    if opt_type in (11, 21, 28, 29):  # Add, Mul, Sub, Div
        return {
            "fused_activation": ACTIVATION_NAMES[fb.get_i8(opt_table, 0, 0)],
        }
    if opt_type == 17:  # ReshapeOptions
        return {
            "new_shape": fb.get_i32_vec(opt_table, 0),
        }
    if opt_type == 22:  # PadOptions
        return {}
    if opt_type == 26:  # TransposeOptions
        return {}
    if opt_type == 27:  # ReducerOptions (MEAN, SUM, etc.)
        return {
            "keep_dims": fb.get_bool(opt_table, 0, False),
        }
    if opt_type == 32:  # StridedSliceOptions
        return {
            "begin_mask": fb.get_i32(opt_table, 0, 0),
            "end_mask": fb.get_i32(opt_table, 1, 0),
            "ellipsis_mask": fb.get_i32(opt_table, 2, 0),
            "new_axis_mask": fb.get_i32(opt_table, 3, 0),
            "shrink_axis_mask": fb.get_i32(opt_table, 4, 0),
            "offset": fb.get_bool(opt_table, 5, False),
        }
    if opt_type == 76:  # SquaredDifferenceOptions
        return {}
    return {"_unparsed_opt_type": opt_type}


def parse_tflite(path: Path | str) -> TFLiteModel:
    buf = Path(path).read_bytes()
    fb = _FBReader(buf)
    root = fb.root_table()

    # Model table slots:
    # 0: version, 1: operator_codes, 2: subgraphs, 3: description, 4: buffers, 5: metadata_buffer, 6: metadata
    description = fb.get_string(root, 3)

    # Buffers
    buffer_tables = fb.get_table_vec(root, 4)
    buffers: list[bytes] = []
    for bt in buffer_tables:
        data = fb.get_bytes_vec(bt, 0)
        if not data:
            offset = fb.get_u64(bt, 1, 0)
            size = fb.get_u64(bt, 2, 0)
            if offset > 1 and size > 0:
                data = buf[offset : offset + size]
        buffers.append(data)

    # Metadata
    metadata: dict[str, bytes] = {}
    for mt in fb.get_table_vec(root, 6):
        mname = fb.get_string(mt, 0)
        mbuf_idx = fb.get_u32(mt, 1, 0)
        if 0 <= mbuf_idx < len(buffers):
            metadata[mname] = buffers[mbuf_idx]

    # OperatorCodes
    # 0: deprecated_builtin_code (i8), 1: custom_code (string), 2: version (i32), 3: builtin_code (i32)
    opcodes: list[str] = []
    for ot in fb.get_table_vec(root, 1):
        dep = fb.get_i8(ot, 0, 0)
        ext = fb.get_i32(ot, 3, 0)
        code = ext if (dep == 127 or ext > 127) else (dep & 0xFF if dep < 0 else dep)
        if code == 32:  # CUSTOM
            custom = fb.get_string(ot, 1)
            opcodes.append(f"CUSTOM:{custom}")
        else:
            opcodes.append(BUILTIN_OPERATOR_NAMES.get(code, f"OP_{code}"))

    # SubGraphs
    # 0: tensors, 1: inputs, 2: outputs, 3: operators, 4: name
    subgraphs: list[TFLiteSubGraph] = []
    for sgt in fb.get_table_vec(root, 2):
        sg_name = fb.get_string(sgt, 4)
        sg_inputs = fb.get_i32_vec(sgt, 1)
        sg_outputs = fb.get_i32_vec(sgt, 2)

        tensors: list[TFLiteTensor] = []
        for idx, tt in enumerate(fb.get_table_vec(sgt, 0)):
            # Tensor slots: 0: shape, 1: type, 2: buffer, 3: name
            shape = tuple(fb.get_i32_vec(tt, 0))
            ttype = fb.get_i8(tt, 1, 0)
            dtype = TENSOR_TYPE_TO_DTYPE.get(ttype, np.dtype(np.float32))
            buf_idx = fb.get_u32(tt, 2, 0)
            tname = fb.get_string(tt, 3)

            arr = None
            raw = buffers[buf_idx] if buf_idx < len(buffers) else b""
            if raw:
                arr = np.frombuffer(raw, dtype=dtype).copy()
                if shape:
                    arr = arr.reshape(shape)
                elif arr.size == 1:
                    arr = arr.reshape(())

            tensors.append(TFLiteTensor(
                index=idx,
                name=tname,
                shape=shape,
                dtype=dtype,
                buffer_index=buf_idx,
                data=arr,
            ))

        operators: list[TFLiteOperator] = []
        for op_idx, opt in enumerate(fb.get_table_vec(sgt, 3)):
            # Operator slots:
            # 0: opcode_index (u32), 1: inputs ([i32]), 2: outputs ([i32]),
            # 3: builtin_options_type (u8), 4: builtin_options (table)
            opcode_idx = fb.get_u32(opt, 0, 0)
            op_name = opcodes[opcode_idx]
            inputs = fb.get_i32_vec(opt, 1)
            outputs = fb.get_i32_vec(opt, 2)
            opt_type = fb.get_u8(opt, 3, 0)
            opt_table = fb.get_table(opt, 4)
            options = _parse_builtin_options(fb, opt_type, opt_table)
            operators.append(TFLiteOperator(
                index=op_idx,
                op_name=op_name,
                inputs=inputs,
                outputs=outputs,
                options=options,
            ))

        subgraphs.append(TFLiteSubGraph(
            name=sg_name,
            tensors=tensors,
            inputs=sg_inputs,
            outputs=sg_outputs,
            operators=operators,
        ))

    return TFLiteModel(description=description, subgraphs=subgraphs, metadata=metadata)


def parse_input_normalization(model: TFLiteModel) -> dict[str, Any] | None:
    """Extract NormalizationOptions (mean, std) from TFLITE_METADATA if present."""
    raw = model.metadata.get("TFLITE_METADATA")
    if not raw:
        return None
    fb = _FBReader(raw)
    root = fb.root_table()
    # ModelMetadata slots: 0: name, 1: description, 2: version, 3: subgraph_metadata
    sub_metas = fb.get_table_vec(root, 3)
    if not sub_metas:
        return None
    sm = sub_metas[0]
    # SubGraphMetadata slots: 0: name, 1: description, 2: input_tensor_metadata
    in_metas = fb.get_table_vec(sm, 2)
    if not in_metas:
        return None
    tm = in_metas[0]
    # TensorMetadata slots: 0: name, 1: description, 2: dimension_names, 3: content, 4: process_units
    proc_units = fb.get_table_vec(tm, 4)
    for pu in proc_units:
        # ProcessUnit slots: 0: options_type (u8), 1: options (table)
        # ProcessUnitOptions::NormalizationOptions == 1
        if fb.get_u8(pu, 0, 0) == 1:
            norm_tbl = fb.get_table(pu, 1)
            if norm_tbl:
                # NormalizationOptions slots: 0: mean ([f32]), 1: std ([f32])
                return {
                    "mean": fb.get_f32_vec(norm_tbl, 0),
                    "std": fb.get_f32_vec(norm_tbl, 1),
                }
    return None
