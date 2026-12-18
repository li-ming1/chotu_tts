"""Extract the CHOTU02 weight blob without importing onnxruntime.

The execution plan already fixes every constant's offset and byte size. This
tool reads those offsets, loads ONNX initializers, evaluates the constant Cast
nodes, and writes the same aligned blob used by the C engine.
"""
import argparse
import re
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


DTYPES = {
    "F32": np.float32,
    "F16": np.float16,
    "I32": np.int32,
    "I64": np.int64,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def read_plan(path):
    text = path.read_text(encoding="utf-8")
    size = int(re.search(r"const size_t g_weight_size = (\d+);", text).group(1))
    section = text.split("const ValueDef g_values[] = {", 1)[1].split("};", 1)[0]
    values = {}
    pattern = re.compile(
        r'\s*\{"(.*)", DT_(\w+), \{([^}]*)\}, (\d+), (\d+), (\d+), (\d+)\},'
    )
    for line in section.splitlines():
        match = pattern.match(line)
        if not match:
            continue
        name, dtype, dims, rank, nbytes, offset, is_const = match.groups()
        if int(is_const):
            values[name] = (dtype, tuple(map(int, dims.split(",")))[:int(rank)],
                            int(nbytes), int(offset))
    if not values:
        raise ValueError(f"no constants found in {path}")
    return size, values


def cast_dtype(value):
    target = {
        TensorProto.FLOAT: np.float32,
        TensorProto.FLOAT16: np.float16,
        TensorProto.INT64: np.int64,
        TensorProto.INT32: np.int32,
        TensorProto.UINT8: np.uint8,
        TensorProto.BOOL: np.bool_,
    }
    return target.get(value)


def load_constants(model):
    graph = onnx.load(model).graph
    values = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    quantized = {
        node.input[1]: node.input[3]
        for node in graph.node
        if node.op_type == "MatMulInteger" and len(node.input) > 3
    }
    pending = list(graph.node)
    changed = True
    while changed:
        changed = False
        for node in pending:
            if node.op_type != "Cast" or not node.input or node.input[0] not in values:
                continue
            target = next((attr.i for attr in node.attribute if attr.name == "to"), None)
            dtype = cast_dtype(target)
            if dtype is None or node.output[0] in values:
                continue
            values[node.output[0]] = values[node.input[0]].astype(dtype)
            changed = True
    return values, quantized


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="chotu_tts_v0_3_int8_mm.onnx")
    parser.add_argument("--plan", default="src/model_plan.c")
    parser.add_argument("--out", default="model.weights")
    args = parser.parse_args()

    weight_size, plan = read_plan(Path(args.plan))
    values, quantized = load_constants(Path(args.model))
    blob = bytearray(b"CHOTU02\0")
    for name, (dtype, shape, nbytes, offset) in sorted(plan.items(), key=lambda item: item[1][3]):
        if name not in values:
            raise ValueError(f"constant {name} is not an initializer or Cast output")
        array = np.ascontiguousarray(values[name])
        expected_dtype = DTYPES[dtype]
        shape_matches = array.shape == shape or (not shape and array.size == 1)
        if array.dtype != expected_dtype or not shape_matches or array.nbytes != nbytes:
            raise ValueError(
                f"{name}: got {array.dtype} {array.shape} {array.nbytes} bytes, "
                f"plan expects {dtype} {shape} {nbytes} bytes"
            )
        if name in quantized:
            if array.dtype != np.uint8 or array.ndim != 2 or array.shape[0] % 2:
                raise ValueError(f"unsupported quantized matrix {name}")
            zero = int(np.asarray(values[quantized[name]]).item())
            centered = array.astype(np.int16) - zero
            data = centered.sum(axis=0, dtype=np.int32).tobytes()
            data += centered.reshape(array.shape[0] // 2, 2, array.shape[1]).transpose(0, 2, 1).tobytes()
        else:
            data = array.tobytes()
        if len(blob) > offset:
            raise ValueError(f"weight overlap at {name}")
        blob.extend(b"\0" * (offset - len(blob)))
        blob.extend(data)
    if len(blob) != weight_size:
        raise ValueError(f"generated {len(blob)} bytes, plan expects {weight_size}")
    Path(args.out).write_bytes(blob)
    print(f"wrote {args.out}: {len(blob)} bytes from {len(plan)} constants")


if __name__ == "__main__":
    main()
