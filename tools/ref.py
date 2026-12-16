"""Dump a reference WAV with the exact same ids/chunk/halo the C program used,
so the two outputs can be byte-compared (plumbing check)."""
import json, os, sys, wave, numpy as np, onnxruntime as ort

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

V = json.load(open('vocab.json', encoding='utf-8'))
so = ort.SessionOptions(); so.intra_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession('chotu_tts_v0_3_int8_mm.onnx', so, providers=['CPUExecutionProvider'])
names_out = [o.name for o in sess.get_outputs()]
voice = np.fromfile('af_heart.bin', dtype=np.float32).reshape(1, 224)

ipa = sys.argv[1]
chunk = int(sys.argv[2]) if len(sys.argv) > 2 else 8
halo = int(sys.argv[3]) if len(sys.argv) > 3 else 8
out = sys.argv[4] if len(sys.argv) > 4 else '_ref.wav'

# greedy longest match, exactly like ipa_to_ids() in chotu_tts.c
keys = sorted(V.items(), key=lambda kv: -len(kv[0].encode()))
ids, i = [], 0
while i < len(ipa):
    for k, v in keys:
        if ipa.startswith(k, i):
            ids.append(v); i += len(k); break
    else:
        i += 1
print('ids', len(ids))

st = dict(enc_kv=np.zeros((4, 2, 1, 4, 60, 24), np.float32),
          dec_kv=np.zeros((4, 2, 1, 4, 122, 40), np.float32),
          enc_pos=np.zeros((1,), np.int64), dec_pos=np.zeros((1,), np.int64),
          stem_buf=np.zeros((1, 88, 3), np.float32), conv_buf=np.zeros((1, 120, 90), np.float32),
          phase_state=np.zeros((1,), np.float32), ola_tail=np.zeros((1, 212), np.float32),
          noise_pos=np.zeros((1,), np.int64))
order = ['enc_kv', 'dec_kv', 'enc_pos', 'dec_pos', 'stem_buf', 'conv_buf', 'phase_state', 'ola_tail', 'noise_pos']

audios = []
i = 0
while i < len(ids):
    c = min(chunk, len(ids) - i)
    body = ids[i:i + c + halo]
    feed = {'phoneme_chunk': np.array([body], np.int64), 'voice_vec': voice,
            'commit_len': np.array([c], np.int64)}
    feed.update(st)
    o = dict(zip(names_out, sess.run(names_out, feed)))
    st = {k: o['new_' + k] for k in order}
    a = o['audio_chunk'].reshape(-1)
    audios.append(a)
    print('step', len(audios) - 1, 'in', c, '+', len(body) - c, 'out', len(a))
    i += c

a = np.concatenate(audios)
w = wave.open(out, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
w.writeframes((np.clip(a, -1, 1) * 32767).astype('<i2').tobytes()); w.close()
print('wrote', out, len(a), 'samples')
