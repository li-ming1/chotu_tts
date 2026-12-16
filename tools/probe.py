import json, os, time, wave, numpy as np, onnxruntime as ort

os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

V = json.load(open('vocab.json', encoding='utf-8'))
so = ort.SessionOptions(); so.intra_op_num_threads = 1
so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
sess = ort.InferenceSession('chotu_tts_v0_3_int8_mm.onnx', so, providers=['CPUExecutionProvider'])
names_out = [o.name for o in sess.get_outputs()]
voice = np.fromfile('af_heart.bin', dtype=np.float32).reshape(1, 224)

def init_state():
    return dict(enc_kv=np.zeros((4, 2, 1, 4, 60, 24), np.float32),
                dec_kv=np.zeros((4, 2, 1, 4, 122, 40), np.float32),
                enc_pos=np.zeros((1,), np.int64), dec_pos=np.zeros((1,), np.int64),
                stem_buf=np.zeros((1, 88, 3), np.float32), conv_buf=np.zeros((1, 120, 90), np.float32),
                phase_state=np.zeros((1,), np.float32), ola_tail=np.zeros((1, 212), np.float32),
                noise_pos=np.zeros((1,), np.int64))

def run(ids, commit=8, halo=0):
    st = init_state(); outs = []; i = 0; n = len(ids); t = 0
    while i < n:
        c = ids[i:i + commit]; ncommit = len(c)
        body = ids[i:i + commit + halo]
        i += ncommit
        feed = {'phoneme_chunk': np.array([body], np.int64), 'voice_vec': voice,
                'commit_len': np.array([ncommit], np.int64)}; feed.update(st)
        t0 = time.perf_counter(); o = dict(zip(names_out, sess.run(names_out, feed))); t += time.perf_counter() - t0
        st = {k[4:]: o['new_' + k[4:]] for k in ['new_enc_kv', 'new_dec_kv', 'new_enc_pos', 'new_dec_pos',
              'new_stem_buf', 'new_conv_buf', 'new_phase_state', 'new_ola_tail', 'new_noise_pos']}
        outs.append(o['audio_chunk'].reshape(-1))
    return np.concatenate(outs), t

def ph(s): return [V[c] for c in s if c in V]

test = 'həlˈoʊ wˈɜːld, ðɪs ɪz ə tˈɛst ʌv sˈɪmpəl spˈiːtʃ.'
ids = ph(test)
print('phonemes:', len(ids))

def wav(p, a):
    w = wave.open(p, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(24000)
    w.writeframes((np.clip(a, -1, 1) * 32767).astype('<i2').tobytes()); w.close()

res = {}
for name, c, h in [('batch49', 200, 0), ('c8h0', 8, 0), ('c8h8', 8, 8), ('c16h8', 16, 8), ('c32h8', 32, 8), ('c64h8', 64, 8), ('c4h4', 4, 4)]:
    try:
        a, t = run(ids, c, h); res[name] = a
        print(f'{name:8s} frames={a.shape[0]//300:4d} dur={a.shape[0]/24000:.3f}s cpu={t*1e3:6.1f}ms '
              f'peak={np.abs(a).max():.3f} rms={np.sqrt((a**2).mean()):.4f}')
        wav(f'_v_{name}.wav', a)
    except Exception as e:
        print(f'{name} FAILED {str(e)[:120]}')

ref = res['batch49']
for k, a in res.items():
    m = min(len(a), len(ref))
    # best-alignment correlation over small lag window
    best = (-9, 0)
    for lag in range(-600, 601, 100):
        s1 = ref[max(0, lag):m + min(0, lag)]; s2 = a[max(0, -lag):m + min(0, -lag)]
        L = min(len(s1), len(s2))
        c = np.corrcoef(s1[:L], s2[:L])[0, 1]
        if c > best[0]: best = (c, lag)
    print(f'corr {k:8s} vs batch49 = {best[0]:.4f} (lag {best[1]})')
