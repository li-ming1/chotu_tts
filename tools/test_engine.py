"""Compare the C engine with the offline ORT reference at identical boundaries."""
import json
import os
import subprocess
import sys

import numpy as np
import onnxruntime as ort

from test_cli import IPA, ROOT
from check_dump import parse_plan

ENGINE_TEST = ROOT / ('engine_test.exe' if os.name == 'nt' else 'engine_test')


def kernels():
    fixture = ROOT / 'tools/_ref.npz'
    if not fixture.exists():
        raise SystemExit('fixtures missing. Run: python tools/onnx2c.py --fixtures')
    values, nodes = parse_plan(ROOT / 'src/model_plan.c')
    with np.load(fixture) as reference, subprocess.Popen(
            [ENGINE_TEST, 'kernels'], cwd=ROOT, stdin=subprocess.PIPE) as worker:
        for _, ids in nodes:
            for idx in ids:
                if idx >= 0:
                    data = reference[values[idx][0]].tobytes()
                    worker.stdin.write(len(data).to_bytes(4, 'little'))
                    worker.stdin.write(data)
        worker.stdin.close()
        return worker.wait(timeout=30)


def step(worker, tensors, expected):
    length = tensors[0].size
    worker.stdin.write(length.to_bytes(4, 'little'))
    for array in tensors:
        worker.stdin.write(array.tobytes())
    worker.stdin.flush()
    results = []
    for ref in expected:
        length = worker.stdout.read(4)
        if len(length) != 4:
            raise RuntimeError('incomplete C engine response')
        size = int.from_bytes(length, 'little')
        data = worker.stdout.read(size)
        if len(data) != size:
            raise RuntimeError('truncated C output')
        results.append(np.frombuffer(data, dtype=ref.dtype))
    return results


def main():
    if '--kernels' in sys.argv:
        return kernels()
    model = ROOT / 'chotu_tts_v0_3_int8_mm.onnx'
    if not model.exists():
        raise SystemExit('ONNX reference model missing. Generate fixtures or provide the model.')
    vocab = json.loads((ROOT / 'vocab.json').read_text(encoding='utf-8'))
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT / 'chotu_tts_v0_3_int8_mm.onnx'), opts,
                                   providers=['CPUExecutionProvider'])
    inputs = session.get_inputs()
    names = [x.name for x in inputs]
    output_names = [x.name for x in session.get_outputs()]
    strict = '--strict' in sys.argv
    differences = 0
    cases = [('af_heart', 32, 32), ('am_adam', 8, 32), ('bf_emma', 64, 64)]
    with subprocess.Popen([ENGINE_TEST, 'stream'], cwd=ROOT,
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as worker:
        for voice, first, chunk in cases:
            ids = np.array([vocab[c] for c in IPA * 2 if c in vocab], dtype=np.int64)
            speaker = np.fromfile(ROOT / (voice + '.bin'), np.float32).reshape(1, 224)
            state = [np.zeros(x.shape, np.int64 if x.type == 'tensor(int64)' else np.float32)
                     for x in inputs[3:]]
            native = state
            offset = 0
            while offset < len(ids):
                commit = min(first if not offset else chunk, len(ids) - offset)
                prefix = [ids[None, offset:offset + commit + 8], speaker, np.array([commit], np.int64)]
                ref = session.run(None, dict(zip(names, prefix + state)))
                actual = step(worker, prefix + native, ref)
                errors = []
                for name, value, target in zip(output_names, actual, ref):
                    if not np.isfinite(value).all():
                        raise ValueError(f'{voice} {offset} {name} nonfinite')
                    if value.size != target.size or not np.allclose(value, target.ravel(), atol=1e-4, rtol=0):
                        errors.append(name)
                differences += len(errors)
                print(voice, offset, commit, 'samples C/reference', actual[0].size, ref[0].size,
                      'over tolerance', len(errors))
                native, state = actual[1:], ref[1:]
                offset += commit
        worker.stdin.close()
        if worker.wait(timeout=15):
            raise RuntimeError('engine failed')
    print('divergent outputs', differences)
    return int(strict and differences > 0)


if __name__ == '__main__':
    sys.exit(main())
