"""Compile Chotu-TTS into an execution plan and aligned constant weights.

Use --fixtures to also record the reference inputs, outputs and intermediates.
The probe supplies dtype, rank and initial capacities. Actual dimensions are
computed by the C engine on every invocation.
"""
from collections import Counter
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, shape_inference, numpy_helper

SRC = "chotu_tts_v0_3_int8_mm.onnx"
PLAN = "src/model_plan.c"
WEIGHTS = "model.weights"
REF = "tools/_ref.npz"

# config.json: the engine runs one commit of 32 phonemes with 8 of lookahead
COMMIT, HALO = 32, 8
CHUNK = COMMIT + HALO

NPDT = {np.dtype(np.float32): ("f32", 4), np.dtype(np.int64): ("i64", 8),
        np.dtype(np.int32): ("i32", 4), np.dtype(np.uint8): ("u8", 1),
        np.dtype(np.int8): ("i8", 1), np.dtype(np.bool_): ("bool", 1),
        np.dtype(np.float16): ("f16", 2)}

def fusion_points(nodes, data, pinned, last):
    """Coalesce private MatMulInteger -> Cast -> Mul -> Add chains."""
    uses = Counter(x for node in nodes for x in node.input)
    fused = set()
    for i, node in enumerate(nodes):
        if node.op_type != 'MatMulInteger' or i + 3 >= len(nodes):
            continue
        cast, mul, add = nodes[i+1:i+4]
        if [cast.op_type, mul.op_type, add.op_type] != ['Cast', 'Mul', 'Add']:
            continue
        chain = (node.output[0], cast.output[0], mul.output[0])
        if (chain == (cast.input[0], mul.input[0], add.input[1])
                and all(uses[x] == 1 and x not in pinned for x in chain)
                and data[mul.input[1]].size == 1
                and data[add.input[0]].shape == (data[node.input[1]].shape[1],)):
            fused.add(i)
            # Do not recycle a fused input slot before the final write.
            for x in (*node.input, mul.input[1]):
                last[x] = max(last[x], i + 3)
    return fused


def main():
    m = onnx.load(SRC)
    # Preserve the symbolic phoneme axis, including Shape(phoneme_chunk).
    m = shape_inference.infer_shapes(m)
    g = m.graph

    # ---- 1. expose every value: ORT hands back all intermediates ------------
    outputs = [v.name for v in g.output]
    have = set(outputs)
    for v in list(g.value_info):
        if v.name and v.name not in have:
            g.output.append(helper.make_tensor_value_info(
                v.name, v.type.tensor_type.elem_type, None))

    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    sess = ort.InferenceSession(m.SerializeToString(), so,
                                providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    print(f"session: {len(in_names)} in, {len(out_names)} out")

    def feeds(seed):
        rng = np.random.default_rng(seed)
        f = {}
        for meta in sess.get_inputs():
            shape = [d if isinstance(d, int) else (CHUNK if j == 1 else 1)
                     for j, d in enumerate(meta.shape)]
            if meta.type == "tensor(int64)":
                if meta.name == "phoneme_chunk":
                    f[meta.name] = rng.integers(1, 114, size=shape).astype(np.int64)
                elif meta.name in ("enc_pos", "dec_pos", "noise_pos"):
                    f[meta.name] = np.zeros(shape, dtype=np.int64)
                else:
                    f[meta.name] = np.full(shape, COMMIT, dtype=np.int64)
            else:
                f[meta.name] = np.zeros(shape, dtype=np.float32)
        return f

    f1 = feeds(1)
    run_a = dict(zip(out_names, sess.run(None, f1)))

    # ---- 2. classify values: constant (baked) or live -----------------------
    # data for every named value: fed inputs, initializers, or an ORT output
    A = {i.name: f1[i.name] for i in g.input}
    for i in g.initializer:
        A[i.name] = numpy_helper.to_array(i)
    for nm in out_names:
        A[nm] = run_a[nm]

    is_const = {}
    fed_names = {i.name for i in g.input}
    # A value is constant only when the graph proves that it has no path from
    # any caller-fed input. Comparing two zero-heavy probe runs misclassifies
    # voice and streaming state tensors as constants.
    dynamic = set(fed_names)
    for n in g.node:
        if any(x in dynamic for x in n.input):
            dynamic.update(x for x in n.output if x)
    for nm in A:
        is_const[nm] = nm not in dynamic

    # ---- 3. assign ids in a stable order: inputs, weights, then the rest -----
    order, seen = [], set()

    def add(nm):
        if nm and nm not in seen:
            seen.add(nm)
            order.append(nm)

    for i in g.input:
        add(i.name)
    for i in g.initializer:
        add(i.name)
    for n in g.node:
        for o in n.output:
            add(o)
    for v in g.value_info:
        add(v.name)
    for o in g.output:
        add(o.name)
    vid = {nm: k for k, nm in enumerate(order)}

    # ---- 4. weight blob + values table --------------------------------------
    quantized = {n.input[1]: n.input[3] for n in g.node if n.op_type == 'MatMulInteger'}
    blob = bytearray(b'CHOTU02\0')
    voff = {}
    for nm in order:
        if not is_const.get(nm, False):
            continue
        arr = np.ascontiguousarray(A[nm])
        while len(blob) % 64:
            blob.append(0)
        voff[nm] = len(blob)
        if nm in quantized:
            rows, cols = arr.shape
            if rows % 2 or arr.dtype != np.uint8:
                raise ValueError(f'unsupported quantized matrix {nm}')
            # Each pair contributes one int32 lane with no int16 saturation.
            centered = arr.astype(np.int16) - int(A[quantized[nm]].item())
            blob += centered.sum(axis=0, dtype=np.int32).tobytes()
            blob += centered.reshape(rows // 2, 2, cols).transpose(0, 2, 1).tobytes()
        else:
            blob += arr.tobytes()

    vals = []
    for nm in order:
        arr = A[nm]
        dts, esz = NPDT[arr.dtype]
        if arr.ndim > 6:
            raise ValueError(f"{nm}: rank {arr.ndim}")
        dims = list(arr.shape) + [1] * max(0, 6 - len(arr.shape))
        vals.append((nm, dts, arr.dtype, dims, arr.nbytes, voff.get(nm, 0),
                     is_const.get(nm, False), len(arr.shape)))

    pool = sum(v[4] for v in vals if not v[6])
    print(f"values {len(vals)}, naive pool {pool/1e6:.2f} MB, "
          f"weights {len(blob)/1e6:.2f} MB")

    # ---- 4b. static pool layout over last-use lifetimes --------------------
    # Nodes whose outputs are all constant are already baked into the blob.
    kept = [n for n in g.node
            if not all(is_const.get(o, False) for o in n.output if o)]
    print(f"nodes {len(g.node)} -> {len(kept)}")

    # Keep graph I/O pinned. Temporary storage is coloured by lifetime,
    # with a single growable overflow allocation per slot for longer speech.
    pinned = fed_names | set(outputs)
    last = {x: i for i, node in enumerate(kept) for x in node.input}
    fused = fusion_points(kept, A, pinned, last)
    print(f"{len(fused)} fused projections")
    # Shape-only ops can reuse a non-pinned input slot instead of copying.
    alias_src = {}
    for node in kept:
        if not node.input or len(node.output) != 1:
            continue
        if node.op_type in ("Reshape", "Squeeze", "Unsqueeze"):
            view = True
        elif node.op_type == "Gather":
            data = node.input[0]
            idx = node.input[1]
            axis = next((a.i for a in node.attribute if a.name == "axis"), 0)
            view = (data in A and idx in A and A[idx].size == 1
                    and (axis % max(1, A[data].ndim)) == 0)
        else:
            view = False
        if view:
            src, out = node.input[0], node.output[0]
            src_ok = src not in pinned or node.op_type == "Gather"
            if (src_ok and src in dynamic and out in dynamic and out in last
                    and out not in pinned and src != out):
                alias_src[out] = src
    for node in reversed(kept):
        for out in node.output:
            src = alias_src.get(out)
            if src is not None:
                last[src] = max(last.get(src, -1), last[out])
    print(f"{len(alias_src)} zero-copy reshapes")
    expires = [[] for _ in kept]
    for name, index in last.items():
        if name in dynamic and name not in pinned and name not in alias_src:
            expires[index].append(name)
    available = set()
    capacities = []
    slots = {}

    def reserve(name):
        k = vid[name]
        size = max(64, (vals[k][4] + 63) & ~63)
        larger = [j for j in available if capacities[j] >= size]
        if larger:
            slot = min(larger, key=lambda j: (capacities[j], j))
        elif available:
            slot = max(available, key=lambda j: (capacities[j], -j))
        else:
            slot = len(capacities)
            capacities.append(0)
        capacities[slot] = max(capacities[slot], size)
        available.discard(slot)
        slots[k] = slot

    for name in in_names:
        reserve(name)
    for i, node in enumerate(kept):
        for name in node.output:
            if name:
                src = alias_src.get(name)
                if src is not None:
                    k, sk = vid[name], vid[src]
                    slot = slots[sk]
                    slots[k] = slot
                    size = max(64, (vals[k][4] + 63) & ~63)
                    capacities[slot] = max(capacities[slot], size)
                    available.discard(slot)
                else:
                    reserve(name)
        for name in expires[i]:
            available.add(slots[vid[name]])
        for name in node.output:
            if name and name not in last and name not in pinned:
                available.add(slots[vid[name]])
    offsets = []
    peak = 0
    for size in capacities:
        offsets.append(peak)
        peak += size
    live_offsets = {k: offsets[slot] for k, slot in slots.items()}
    print(f"pool layout: {len(offsets)} slots, {peak/1e6:.2f} MB")

    vals = [(nm, dts, dims, nbytes, wo, c, live_offsets.get(k, 0), rank)
            for k, (nm, dts, dt, dims, nbytes, wo, c, rank) in enumerate(vals)]

    # ---- 5. emit ------------------------------------------------------------
    opcode = {}
    for n in kept:
        opcode.setdefault(n.op_type, len(opcode))

    emit_plan(vals, kept, vid, opcode, in_names, outputs, peak, slots, capacities, fused, len(blob))
    with open(WEIGHTS, "wb") as fh:
        fh.write(blob)

    # Debug fixtures for src/engine_test.exe: one feed blob, one expectation
    # blob, each with a "name nbytes" manifest so the C side needs no parser.
    if "--fixtures" not in sys.argv:
        return
    outs = outputs
    with open("tools/_feed.txt", "w", encoding="utf-8", newline="\n") as fh:
        for nm in in_names:
            fh.write(f"{nm} {A[nm].nbytes}\n")
    with open("tools/_feed.bin", "wb") as fh:
        for nm in in_names:
            fh.write(A[nm].tobytes())
    with open("tools/_expect.txt", "w", encoding="utf-8", newline="\n") as fh:
        for nm in outs:
            fh.write(f"{nm} {A[nm].nbytes}\n")
    with open("tools/_expect.bin", "wb") as fh:
        for nm in outs:
            fh.write(A[nm].tobytes())
    np.savez_compressed(REF, **{k: A[k] for k in A if not is_const.get(k)})
    print(f"wrote {PLAN}, {WEIGHTS}, {REF}")


def attrs_of(n):
    """Normalise a node's attributes into the packed (i[], v[]) form."""
    i, v = [], []
    a = {x.name: x for x in n.attribute}
    op = n.op_type

    def ints(name):
        return list(a[name].ints) if name in a and a[name].ints else (
            [a[name].i] if name in a else [])

    if op == "ConstantOfShape":
        # the fill value is a TensorProto attribute, not an input
        i.append(1 if "value" in a else 0)
        if "value" in a:
            v.append(float(onnx.numpy_helper.to_array(a["value"].t).ravel()[0]))
    elif op == "LayerNormalization":
        i.append(a["axis"].i if "axis" in a else -1)
        v.append(a["epsilon"].f if "epsilon" in a else 1e-5)
    elif op in ("Transpose",):
        perm = ints("perm")
        if not perm:
            perm = []
        i.append(len(perm))
        v.extend(perm)
    elif op in ("Unsqueeze", "Squeeze", "ReduceSum", "ReduceMean"):
        axes = ints("axes")
        i.append(len(axes))
        v.extend(axes)
        if op in ("ReduceSum", "ReduceMean"):
            i.append(1 if (a.get("keepdims") and a["keepdims"].i) else 0)
    elif op == "Slice":
        st = ints("starts")
        sp = ints("steps")
        ax = ints("axes")
        i += [len(st), len(ax)]
        v.extend(st)
        v.extend(sp if sp else [1] * len(st))
        v.extend(ax if ax else list(range(len(st))))
    elif op == "Pad":
        p = ints("pads")
        i.append(len(p) // 2)
        v.extend(p)
        v.extend([0] * 0)
    elif op in ("Concat", "CumSum", "Softmax", "Gather"):
        i.append(a["axis"].i if "axis" in a else 0)
    elif op == "Conv":
        # ia: [group, nspatial]; fa: kernel[], strides[], dilations[], pads[]
        kg = list(a["kernel_shape"].ints) if "kernel_shape" in a else [1]
        st = list(a["strides"].ints) if "strides" in a else [1] * len(kg)
        di = list(a["dilations"].ints) if "dilations" in a else [1] * len(kg)
        pd = list(a["pads"].ints) if "pads" in a else [0] * (2 * len(kg))
        i += [a["group"].i if "group" in a else 1, len(kg)]
        v += list(kg) + list(st) + list(di) + list(pd)
    elif op in ("Cast",):
        i.append(a["to"].i if "to" in a else TensorProto.FLOAT)
    return i, v


def emit_plan(vals, nodes, vid, opcode, in_names, out_names, pool_size, slots, capacities, fused, weight_size):
    L = []
    w = L.append
    w("/* Chotu-TTS v0.3 by KingNish (Apache-2.0). Converted from int8_mm ONNX")
    w(" * to a C execution plan by tools/onnx2c.py. See NOTICE for modifications. */")
    w('#include "engine.h"')
    w("")
    w(f"const int g_n_values = {len(vals)};")
    w(f"const int g_n_nodes = {len(nodes)};")
    w(f"const int g_n_ops = {len(opcode)};")
    w(f"const size_t g_pool_size = {pool_size};")
    w(f"const size_t g_weight_size = {weight_size};")
    w("")
    w("const ValueDef g_values[] = {")
    for nm, dts, dims, nbytes, off, c, _o, rank in vals:
        nm_s = nm.replace('\\', '\\\\').replace('"', '\\"')
        w(f'  {{"{nm_s}", DT_{dts.upper()}, {{{",".join(map(str, dims))}}}, '
          f"{rank}, {nbytes}, {off}, {1 if c else 0}}},")
    w("};")
    w("")
    w("const unsigned g_pool_offsets[] = {")
    w("  " + ",".join(str(v[6]) for v in vals))
    w("};")
    w("")
    w(f"const int g_n_slots = {len(capacities)};")
    w("const int g_slots[] = {" + ",".join(str(slots.get(k, -1)) for k in range(len(vals))) + "};")
    w("const int g_capacity[] = {" + ",".join(map(str, capacities)) + "};")
    w("const int g_outputs[] = {" + ",".join(str(vid[name]) for name in out_names) + "};")
    w("const char* const g_op_names[] = {")
    # The public header defines dispatch order, independent of graph traversal.
    import re
    header = open("include/engine.h", encoding="utf-8").read().split("enum {")[-1].split("};")[0]
    names = {key.upper(): key for key in opcode}
    for tag in re.findall(r"OP_([A-Z0-9_]+)", header):
        k = names.pop(tag, tag)
        w(f'  "{k}",')
    w("};")
    w("")
    if names:
        raise ValueError(f"operators missing from engine.h: {names}")
    w("const NodeDef g_nodes[] = {")
    for index, n in enumerate(nodes):
        i, v = attrs_of(n)
        if index in fused:
            i = [1]
        ins = [vid[x] if x else -1 for x in n.input]
        outs = [vid[x] if x and x in vid else -1 for x in n.output]
        ins += [-1] * (8 - len(ins))
        outs += [-1] * (4 - len(outs))
        i += [0] * (8 - len(i))
        v = v[:24] + [0] * (24 - len(v))
        w(f"  {{OP_{n.op_type.upper()}, {len(n.input)}, {len(n.output)}, "
          f"{{{','.join(map(str, ins[:8]))}}}, {{{','.join(map(str, outs[:4]))}}}, "
          f"{{{','.join(map(str, i[:8]))}}}, {{{','.join(map(str, v))}}}}},")
    w("};")
    w("")
    w(f"const int g_fed_values[] = {{ {', '.join(str(vid[n]) for n in in_names)} }};")
    w("")
    # newline="\n": the plan is generated in place, and CRLF would make
    # `git status` dirty for every contributor on the only supported OS.
    with open(PLAN, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
