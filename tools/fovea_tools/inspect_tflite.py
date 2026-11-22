"""Печатает интерфейс TFLite-модели: входы, выходы, формы, типы, состав операций.

Нужен до всякой конверсии. Без точного знания формата входа и порядка выходов любая
конверсия даёт правдоподобный, но неверный результат, а проявляется это уже на уровне
«взгляд считается, но зеркально» — то есть максимально поздно и дорого.

Состав операций нужен отдельно: он показывает, есть ли в графе слои, которые Core ML
не положит на Neural Engine.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter


def describe(path: Path) -> dict:
    interpreter = Interpreter(model_path=str(path))
    interpreter.allocate_tensors()

    print(f"\n=== {path.name} ({path.stat().st_size / 1024:.0f} KB) ===")

    summary = {"inputs": [], "outputs": []}
    for key, kind, tensors in (("inputs", "ВХОД ", interpreter.get_input_details()),
                               ("outputs", "ВЫХОД", interpreter.get_output_details())):
        for t in tensors:
            scale, zero = t.get("quantization", (0.0, 0))
            quant = "" if (scale, zero) == (0.0, 0) else f"  quant=({scale:g}, {zero})"
            print(f"  {kind} {t['name']:<46s} {str(list(t['shape'])):<20s} "
                  f"{np.dtype(t['dtype']).name}{quant}")
            summary[key].append({"name": t["name"], "shape": list(map(int, t["shape"])),
                                 "dtype": np.dtype(t["dtype"]).name})

    try:
        ops = interpreter._get_ops_details()
    except AttributeError:
        ops = []
    if ops:
        counts: dict[str, int] = {}
        for op in ops:
            counts[op["op_name"]] = counts.get(op["op_name"], 0) + 1
        top = sorted(counts.items(), key=lambda kv: -kv[1])
        print(f"  операций {len(ops)}, уникальных {len(counts)}")
        print("  " + ", ".join(f"{name}×{n}" for name, n in top[:12]))
        summary["ops"] = counts
    return summary


def main() -> int:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        print("использование: inspect_tflite.py <model.tflite> ...", file=sys.stderr)
        return 2
    for path in paths:
        if not path.exists():
            print(f"нет файла: {path}", file=sys.stderr)
            return 1
        describe(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
