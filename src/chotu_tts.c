/* chotu_tts.c -- Chotu-TTS v0.3.4 (streaming, 24 kHz, English) in plain C11.
 *
 * Pipeline:  text --espeak-ng--> IPA --vocab.json--> phoneme ids
 *            ids --onnxruntime--> 24 kHz float audio --+--> WAV
 *
 * Both native deps are loaded with LoadLibrary at runtime, so building needs
 * no import libraries and no .lib files:
 *     onnxruntime.dll  (required)
 *     espeak-ng.dll + espeak-ng-data/ (optional: only for plain-text input,
 *                                      skip with --ipa)
 *
 * Redistributable layout next to the exe (all of it in this folder):
 *     onnxruntime.dll  chotu_tts_v0_3_int8_mm.onnx  vocab.json  af_heart.bin
 *     espeak-ng.dll  espeak-ng-data\
 *
 * build:  gcc -O2 -std=c11 -o chotu_tts.exe chotu_tts.c
 * run  :  chotu_tts.exe "hello world" -o hello.wav
 *         chotu_tts.exe --ipa "həlˈoʊ wˈɜːld" -o hello.wav
 *
 * Streaming protocol (reverse engineered from the ONNX graph + config.json):
 *   every call feeds the next `commit` phonemes plus `halo` phonemes of right
 *   context, returns the audio for the committed phonemes only, and hands back
 *   all vocoder/predictor state.  halo=0 truncates the tail (measured: 209
 *   frames instead of 242 for a 49 phoneme sentence), so keep halo>0.
 *
 * Performance: one call costs ~7 ms of fixed state/KV work plus ~0.12 ms per
 * audio frame, so the whole game is how many phonemes one call commits.  This
 * tool defaults to 32 (2.7x faster than the config's 8) and --chunk controls it.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <winsock2.h>          /* must precede windows.h */
#include <windows.h>
#include <shellapi.h>
#include <mmsystem.h>          /* waveOut, for --play */
#include "onnxruntime_c_api.h"

#define SR          24000          /* config.json: sample_rate */
#define HOP         300            /* config.json: hop_80hz (80 Hz frame) */
#define CHUNK_DEF   32             /* config.json: chunk_size_default is 8, but the
                                    * per-call cost is dominated by the fixed KV
                                    * concat/slice over the 60/122 frame windows,
                                    * so 8 pays that 4x more often: 32 is 2.7x
                                    * faster (measured, see README). Streaming
                                    * latency at 32 is ~0.6 s of audio. */
#define HALO_DEF    8              /* config.json: lookahead_halo_phonemes */
#define MAX_PHON    8192

static void die(const char* m)
{
    fprintf(stderr, "chotu_tts: %s\n", m);
    exit(1);
}
static void* xmalloc(size_t n)
{
    void* p = malloc(n ? n : 1);
    if (!p) die("out of memory");
    return p;
}

/* exe directory with trailing backslash (static buffer) */
static const char* exe_dir(void)
{
    static char dir[MAX_PATH] = { 0 };
    if (!dir[0]) {
        wchar_t w[MAX_PATH];
        GetModuleFileNameW(NULL, w, MAX_PATH);
        char u[MAX_PATH * 2] = { 0 };
        WideCharToMultiByte(CP_UTF8, 0, w, -1, u, sizeof u, NULL, NULL);
        char* s = strrchr(u, '\\');
        if (s) s[1] = 0;
        strcpy(dir, u);
    }
    return dir;
}

/* same, prefixed onto a relative name */
static const char* beside_exe(const char* name)
{
    static char buf[MAX_PATH * 2];
    snprintf(buf, sizeof buf, "%s%s", exe_dir(), name);
    return buf;
}

/* ============================ onnxruntime ============================ */
static const OrtApi* ort = NULL;
static OrtEnv* g_env = NULL;
static OrtMemoryInfo* g_mem = NULL;

#define OK(expr)                                                                     \
    do {                                                                             \
        OrtStatus* _st = (expr);                                                     \
        if (_st) {                                                                   \
            fprintf(stderr, "\n[onnxruntime] %s\n", ort->GetErrorMessage(_st));      \
            ort->ReleaseStatus(_st);                                                 \
            exit(1);                                                                 \
        }                                                                            \
    } while (0)

static void ort_load(void)
{
    HMODULE h = LoadLibraryA(beside_exe("onnxruntime.dll"));
    if (!h) h = LoadLibraryA("onnxruntime.dll");
    if (!h) die("cannot load onnxruntime.dll (put it next to the exe)");

    typedef const OrtApiBase*(ORT_API_CALL * GetApiBaseFn)(void);
    GetApiBaseFn fn = (GetApiBaseFn)(void*)GetProcAddress(h, "OrtGetApiBase");
    if (!fn) die("onnxruntime.dll has no OrtGetApiBase export");

    const OrtApiBase* base = fn();
    /* OrtApi only grows with new versions, so an older version still works */
    static const int versions[] = { ORT_API_VERSION, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
                                    10, 9, 8, 7, 6, 5, 4, 3, 2, 1 };
    int chosen = 0;
    for (size_t i = 0; i < sizeof versions / sizeof versions[0] && !ort; i++) {
        ort = base->GetApi(versions[i]);
        chosen = versions[i];
    }
    if (!ort) die("onnxruntime.dll is too old for this header");
    fprintf(stderr, "[ort] %s (api v%d)\n", base->GetVersionString(), chosen);

    OK(ort->CreateEnv(ORT_LOGGING_LEVEL_ERROR, "chotu_tts", &g_env));
    OK(ort->CreateCpuMemoryInfo(OrtArenaAllocator, OrtMemTypeDefault, &g_mem));
}

static size_t dtype_size(ONNXTensorElementDataType t)
{
    switch (t) {
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: return 8;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT32: return 4;
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_BOOL:
    case ONNX_TENSOR_ELEMENT_DATA_TYPE_UINT8: return 1;
    default: die("unsupported tensor element type in model");
    }
    return 0;
}

/* ============================== vocab ============================== */
typedef struct {
    char key[8];   /* UTF-8 phoneme, not NUL terminated internally */
    int len;
    int id;
} Ph;

static Ph vocab[256];
static int n_vocab = 0;

/* vocab.json is a flat {"phoneme": id, ...} map; only \" is escaped in it. */
static void vocab_load(const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "chotu_tts: cannot open %s\n", path);
        exit(1);
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* s = xmalloc((size_t)n + 1);
    if (fread(s, 1, (size_t)n, f) != (size_t)n) die("short read on vocab.json");
    s[n] = 0;
    fclose(f);

    char* p = s;
    while (*p && n_vocab < 256) {
        p = strchr(p, '"');
        if (!p) break;
        p++;
        char key[8];
        int klen = 0;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p++;     /* \" -> " */
            if (klen < (int)sizeof key) key[klen++] = *p;
            p++;
        }
        if (!*p) break;
        p++;                                  /* closing quote */
        char* colon = strchr(p, ':');
        if (!colon) break;
        int id = atoi(colon + 1);
        if (klen > 0) {
            memcpy(vocab[n_vocab].key, key, (size_t)klen);
            vocab[n_vocab].len = klen;
            vocab[n_vocab].id = id;
            n_vocab++;
        }
        p = colon + 1;
    }
    free(s);
    if (n_vocab < 100) die("vocab.json looks wrong");
    fprintf(stderr, "[vocab] %d phonemes\n", n_vocab);
}

/* greedy longest-match: "ɜː" is two phonemes, "ʧ" one, " " one, ... */
static int ipa_to_ids(const char* ipa, int64_t* out, int cap)
{
    int n = 0, unknown = 0;
    const unsigned char* p = (const unsigned char*)ipa;
    while (*p) {
        int best = 0;
        for (int len = 4; len >= 1 && !best; len--) {
            int avail = 0;
            while (avail < len && p[avail]) avail++;   /* UTF-8 never has 0 inside */
            if (avail < len) continue;
            for (int i = 0; i < n_vocab; i++) {
                if (vocab[i].len == len && !memcmp(vocab[i].key, p, (size_t)len)) {
                    if (n >= cap) die("phoneme sequence too long");
                    out[n++] = vocab[i].id;
                    best = len;
                    break;
                }
            }
        }
        if (!best) {
            if (unknown++ < 8) fprintf(stderr, "[warn] drop unknown IPA byte 0x%02x\n", *p);
            best = 1;
        }
        p += best;
    }
    return n;
}

/* ================================ clock ================================ */
/* GetTickCount64 only has ~15.6 ms resolution, useless for a 5 ms model call.
 * Wall clock is also unusable for tuning on a loaded desktop, so the benchmark
 * number is this process's own CPU time (immune to other processes). */
static double now_s(void)
{
    static LARGE_INTEGER freq;
    LARGE_INTEGER c;
    if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart / (double)freq.QuadPart;
}

static double proc_cpu_s(void)
{
    FILETIME c, e, k, u;
    ULARGE_INTEGER K, U;
    if (!GetProcessTimes(GetCurrentProcess(), &c, &e, &k, &u)) return 0.0;
    K.LowPart = k.dwLowDateTime;
    K.HighPart = k.dwHighDateTime;
    U.LowPart = u.dwLowDateTime;
    U.HighPart = u.dwHighDateTime;
    return (double)(K.QuadPart + U.QuadPart) / 1e7;   /* 100 ns ticks */
}

/* ============================ espeak-ng G2P ============================ */
#define ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS 2
#define ESPEAK_CHARS_UTF8 1
#define ESPEAK_PHONEMES_IPA 0x02

typedef const char*(__cdecl * ttp_t)(const void**, int, int);

static ttp_t g_ttp;                    /* espeak's init costs ~100 ms and reloads its
                                          dictionary, so do it once, not per sentence */

static void espeak_load(void)
{
    if (g_ttp) return;
    HMODULE h = LoadLibraryA(beside_exe("espeak-ng.dll"));
    if (!h) h = LoadLibraryA("espeak-ng.dll");
    if (!h)
        die("cannot load espeak-ng.dll (put espeak-ng.dll + espeak-ng-data\\ next to "
            "the exe, or pass IPA text directly with --ipa)");

    typedef int(__cdecl * init_t)(int, int, const char*, int);
    typedef int(__cdecl * voice_t)(const char*);
    init_t ep_init = (init_t)(void*)GetProcAddress(h, "espeak_Initialize");
    voice_t ep_voice = (voice_t)(void*)GetProcAddress(h, "espeak_SetVoiceByName");
    g_ttp = (ttp_t)(void*)GetProcAddress(h, "espeak_TextToPhonemes");
    if (!ep_init || !ep_voice || !g_ttp) die("espeak-ng.dll is missing expected exports");

    if (ep_init(ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS, 0, beside_exe("espeak-ng-data"), 0) <= 0)
        die("espeak_Initialize failed (is espeak-ng-data\\ next to the exe?)");
    if (ep_voice("en-us") != 0) fprintf(stderr, "[espeak] voice en-us unavailable, using default\n");
}

static char* text_to_ipa(const char* text)
{
    espeak_load();
    size_t cap = strlen(text) * 4 + 256, n = 0;
    char* out = xmalloc(cap);
    out[0] = 0;
    const void* p = text;
    const char* s;
    while ((s = g_ttp(&p, ESPEAK_CHARS_UTF8, ESPEAK_PHONEMES_IPA)) != NULL && *s) {
        size_t k = strlen(s);
        if (n + k + 2 > cap) {
            cap = (n + k + 2) * 2;
            char* bigger = realloc(out, cap);
            if (!bigger) die("out of memory");
            out = bigger;
        }
        memcpy(out + n, s, k);
        n += k;
        out[n++] = ' ';      /* word separator; id 16 is in the vocab */
        out[n] = 0;
    }
    return out;
}

/* ================================ WAV ================================ */
typedef struct {
    FILE* f;
    uint32_t frames;
} Wav;

static void put32(uint8_t* p, uint32_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); p[2] = (uint8_t)(v >> 16); p[3] = (uint8_t)(v >> 24); }
static void put16(uint8_t* p, uint16_t v) { p[0] = (uint8_t)v; p[1] = (uint8_t)(v >> 8); }

static void wav_open(Wav* w, const char* path)
{
    w->f = fopen(path, "wb");
    if (!w->f) {
        fprintf(stderr, "chotu_tts: cannot write %s\n", path);
        exit(1);
    }
    w->frames = 0;
    uint8_t h[44] = { 0 };
    memcpy(h, "RIFF", 4);
    memcpy(h + 8, "WAVEfmt ", 8);
    put32(h + 16, 16);
    put16(h + 20, 1);              /* PCM */
    put16(h + 22, 1);              /* mono */
    put32(h + 24, SR);
    put32(h + 28, SR * 2);         /* byte rate */
    put16(h + 32, 2);              /* block align */
    put16(h + 34, 16);             /* bits */
    memcpy(h + 36, "data", 4);
    fwrite(h, 1, sizeof h, w->f);
}

static void wav_write(Wav* w, const int16_t* s16, size_t n)
{
    if (!n) return;
    fwrite(s16, sizeof *s16, n, w->f);
    w->frames += (uint32_t)n;
}

static void wav_patch(Wav* w)          /* keep the header valid even if we get killed */
{
    uint8_t b[4];
    fflush(w->f);
    put32(b, 36 + w->frames * 2);
    fseek(w->f, 4, SEEK_SET);
    fwrite(b, 1, 4, w->f);
    put32(b, w->frames * 2);
    fseek(w->f, 40, SEEK_SET);
    fwrite(b, 1, 4, w->f);
    fseek(w->f, 44 + (long)w->frames * 2, SEEK_SET);   /* back to the audio end */
}

static void wav_close(Wav* w)
{
    wav_patch(w);
    fclose(w->f);
}

/* =============================== player =============================== */
/* waveOut with PL_BUF rotating buffers.  A full buffer is handed to the driver
   and we move on; only when we come back around to a buffer that is still
   playing do we wait for it.  So the model runs ahead by PL_BUF * cap samples
   (~300 ms) and only stalls if the audio device is the real-time bottleneck. */
#define PL_BUF 3

typedef struct {
    HWAVEOUT hwo;
    WAVEHDR hdr[PL_BUF];
    int16_t* mem;
    size_t cap;                     /* samples per buffer */
    size_t fill;                    /* samples in the buffer being filled */
    int cur;
    unsigned char used[PL_BUF];     /* submitted at least once */
} Player;

static int g_preempt;                 /* @stop: abandon whatever is being said */
static int pump_pending(void);        /* serve loop; also polled while the driver drains */
static void player_stop(Player* p);

static int player_open(Player* p)
{
    WAVEFORMATEX wf;
    memset(p, 0, sizeof *p);
    memset(&wf, 0, sizeof wf);
    wf.wFormatTag = WAVE_FORMAT_PCM;
    wf.nChannels = 1;
    wf.nSamplesPerSec = SR;
    wf.wBitsPerSample = 16;
    wf.nBlockAlign = 2;
    wf.nAvgBytesPerSec = SR * 2;
    if (waveOutOpen(&p->hwo, WAVE_MAPPER, &wf, 0, 0, CALLBACK_NULL) != MMSYSERR_NOERROR) {
        p->hwo = NULL;
        return 0;
    }
    p->cap = SR / 20;               /* 50 ms: bounds how much audio can sit in the driver,
                                       so @stop loses at most PL_BUF * 50 ms */
    p->mem = xmalloc(p->cap * PL_BUF * sizeof *p->mem);
    for (int i = 0; i < PL_BUF; i++) {
        p->hdr[i].lpData = (LPSTR)(p->mem + (size_t)i * p->cap);
        p->hdr[i].dwBufferLength = (DWORD)(p->cap * 2);
    }
    return 1;
}

static void player_flush(Player* p)
{
    WAVEHDR* h;
    if (!p->fill) return;
    h = &p->hdr[p->cur];
    h->dwFlags = 0;
    h->dwBufferLength = (DWORD)(p->fill * 2);
    if (waveOutPrepareHeader(p->hwo, h, sizeof *h) == MMSYSERR_NOERROR &&
        waveOutWrite(p->hwo, h, sizeof *h) == MMSYSERR_NOERROR)
        p->used[p->cur] = 1;
    p->fill = 0;
    p->cur = (p->cur + 1) % PL_BUF;

    h = &p->hdr[p->cur];
    if (p->used[p->cur]) {
        while (!(h->dwFlags & WHDR_DONE)) {
            /* The driver holds up to PL_BUF buffers; waiting for one to drain is the
               longest we can go deaf, so poll the control socket here too.  That takes
               @stop latency from a whole model chunk down to a single buffer. */
            if (pump_pending()) {
                g_preempt = 1;
                player_stop(p);
                return;
            }
            Sleep(1);
        }
        waveOutUnprepareHeader(p->hwo, h, sizeof *h);
        p->used[p->cur] = 0;
    }
}

/* drop everything not yet heard: used by @stop */
static void player_stop(Player* p)
{
    if (!p->hwo) return;
    waveOutReset(p->hwo);            /* marks every pending buffer done */
    for (int i = 0; i < PL_BUF; i++) {
        if (!p->used[i]) continue;
        waveOutUnprepareHeader(p->hwo, &p->hdr[i], sizeof(WAVEHDR));
        p->used[i] = 0;
    }
    p->fill = 0;
    p->cur = 0;
}

static void player_write(Player* p, const int16_t* s, size_t n)
{
    while (n) {
        if (g_preempt) return;          /* @stop already drained the queue: drop the rest */
        size_t room = p->cap - p->fill;
        size_t take = n < room ? n : room;
        memcpy(p->mem + (size_t)p->cur * p->cap + p->fill, s, take * sizeof *s);
        p->fill += take;
        s += take;
        n -= take;
        if (p->fill == p->cap) player_flush(p);
    }
}

static void player_close(Player* p)
{
    if (!p->hwo) return;
    player_flush(p);                /* the tail, possibly shorter than cap */
    for (int i = 0; i < PL_BUF; i++) {
        if (!p->used[i]) continue;
        while (!(p->hdr[i].dwFlags & WHDR_DONE)) Sleep(1);
        waveOutUnprepareHeader(p->hwo, &p->hdr[i], sizeof(WAVEHDR));
        p->used[i] = 0;
    }
    waveOutClose(p->hwo);
    p->hwo = NULL;
    free(p->mem);
    p->mem = NULL;
}

/* ============================== model ============================== */
typedef struct {
    char name[64];
    int64_t shape[8];
    size_t rank;
    ONNXTensorElementDataType type;
    size_t elem_size;      /* 4 or 8 */
    size_t count;          /* elements, with dynamic dims filled in */
    void* data;
    OrtValue* val;
} Slot;

typedef struct {
    OrtSession* s;
    size_t n_in, n_out;
    char** in_names;
    char** out_names;
    Slot in[16];
    Slot st[16];           /* state tensors = inputs 3..12, filled after each run */
} Model;

static void model_open(Model* m, const int threads)
{
    if (!ort) ort_load();
    static const char* candidates[] = { "chotu_tts_v0_3_int8_mm.onnx",
                                        "chotu_tts_v0_3_int8_all.onnx",
                                        "chotu_tts_v0_3_fp32.onnx" };
    const char* file = NULL;
    for (size_t i = 0; i < sizeof candidates / sizeof candidates[0]; i++)
        if (GetFileAttributesA(beside_exe(candidates[i])) != INVALID_FILE_ATTRIBUTES) {
            file = candidates[i];
            break;
        }
    if (!file) die("no chotu_tts_v0_3_*.onnx next to the exe");

    wchar_t wpath[MAX_PATH];
    MultiByteToWideChar(CP_UTF8, 0, beside_exe(file), -1, wpath, MAX_PATH);

    OrtSessionOptions* so = NULL;
    OK(ort->CreateSessionOptions(&so));
    OK(ort->SetIntraOpNumThreads(so, threads));
    /* ALL packs the weights at load; that is exactly what the ~3 s cold start buys,
       and BASIC/EXTENDED make both loading and inference slower (measured). */
    OK(ort->SetSessionGraphOptimizationLevel(so, ORT_ENABLE_ALL));
    OrtStatus* st = ort->CreateSession(g_env, wpath, so, &m->s);
    ort->ReleaseSessionOptions(so);
    if (st) {
        fprintf(stderr, "\n[onnxruntime] %s\n  while loading %s\n", ort->GetErrorMessage(st), file);
        exit(1);
    }
    OK(ort->SessionGetInputCount(m->s, &m->n_in));
    OK(ort->SessionGetOutputCount(m->s, &m->n_out));
    if (m->n_in != 12 || m->n_out != 10) {
        fprintf(stderr, "chotu_tts: model has %zu inputs / %zu outputs, expected 12 / 10\n",
                m->n_in, m->n_out);
        exit(1);
    }

    m->in_names = xmalloc(m->n_in * sizeof(char*));
    m->out_names = xmalloc(m->n_out * sizeof(char*));
    OrtAllocator* alloc = NULL;
    OK(ort->GetAllocatorWithDefaultOptions(&alloc));

    for (size_t i = 0; i < m->n_in; i++) {
        Slot* s = &m->in[i];
        OK(ort->SessionGetInputName(m->s, i, alloc, &m->in_names[i]));
        snprintf(s->name, sizeof s->name, "%s", m->in_names[i]);

        OrtTypeInfo* ti = NULL;
        const OrtTensorTypeAndShapeInfo* ts = NULL;
        OK(ort->SessionGetInputTypeInfo(m->s, i, &ti));
        OK(ort->CastTypeInfoToTensorInfo(ti, &ts));
        OK(ort->GetDimensionsCount(ts, &s->rank));
        if (s->rank > 8) die("tensor rank too large");
        OK(ort->GetDimensions(ts, s->shape, s->rank));
        OK(ort->GetTensorElementType(ts, &s->type));
        s->elem_size = dtype_size(s->type);
        ort->ReleaseTypeInfo(ti);

        size_t count = 1;
        for (size_t d = 0; d < s->rank; d++) count *= (size_t)s->shape[d];   /* -1 stays 0-ish */
        s->count = count;   /* 0 for phoneme_chunk (dynamic chunk_len) */
    }
    for (size_t i = 0; i < m->n_out; i++) OK(ort->SessionGetOutputName(m->s, i, alloc, &m->out_names[i]));

    if (strcmp(m->in[0].name, "phoneme_chunk") || strcmp(m->in[1].name, "voice_vec") ||
        strcmp(m->in[2].name, "commit_len"))
        die("model inputs are not in the expected order");
    if (strcmp(m->out_names[0], "audio_chunk")) die("model output 0 is not audio_chunk");

    /* voice_vec, commit_len and the 10 state tensors are all statically shaped */
    for (size_t i = 1; i < m->n_in; i++) {
        Slot* s = &m->in[i];
        if (s->count == 0) {
            fprintf(stderr, "chotu_tts: input %s has a dynamic shape we cannot fill\n", s->name);
            exit(1);
        }
        s->data = xmalloc(s->count * s->elem_size);
        memset(s->data, 0, s->count * s->elem_size);
        OK(ort->CreateTensorWithDataAsOrtValue(g_mem, s->data, s->count * s->elem_size, s->shape,
                                               s->rank, s->type, &s->val));
        if (i >= 3) m->st[i - 3] = *s;      /* state slot shares the same buffer */
    }
    fprintf(stderr, "[ort] %s  (%zu in / %zu out)\n", file, m->n_in, m->n_out);
}

/* write the voice vector into input 1; 0 means the file is missing or wrong size */
static int model_set_voice(Model* m, const char* path)
{
    FILE* f = fopen(path, "rb");
    if (!f) return 0;
    size_t want = m->in[1].count * m->in[1].elem_size;
    size_t got = fread(m->in[1].data, 1, want, f);
    fclose(f);
    if (got != want) {
        fprintf(stderr, "chotu_tts: voice %s is %zu bytes, model wants %zu\n", path, got, want);
        return 0;
    }
    return 1;
}

/* playback rate. 1.0 = as generated; anything else resamples, so pitch moves
   with speed (a tape deck, not a time-stretcher). Deliberate: it doubles as a
   cheap voice variant and costs 20 lines instead of a WSOLA block. */
static double g_rate = 1.0;
static double g_phase = 0.0;             /* fractional source position, carried across chunks */

static size_t resample(const int16_t* in, size_t n, int16_t* out)
{
    size_t on = 0;
    double pos = g_phase;
    while (pos < (double)n) {
        size_t i = (size_t)pos;
        double f = pos - (double)i;
        double a = in[i];
        double b = (i + 1 < n) ? in[i + 1] : in[i];
        double v = a + (b - a) * f;
        out[on++] = (int16_t)(v < -32768.0 ? -32768.0 : v > 32767.0 ? 32767.0 : v);
        pos += g_rate;
    }
    g_phase = pos - (double)n;           /* always lands in [0, rate) */
    return on;
}

/* audio for `commit` phonemes; `halo` extra phonemes give the model right context */
static void model_step(Model* m, const int64_t* ids, int commit, int halo, Wav* wav, Player* play,
                       long* frames_out)
{
    Slot* ph = &m->in[0];
    Slot* cm = &m->in[2];
    int body = commit + halo;

    if (ph->val) { ort->ReleaseValue(ph->val); ph->val = NULL; }
    free(ph->data);
    ph->data = xmalloc((size_t)body * sizeof(int64_t));
    memcpy(ph->data, ids, (size_t)body * sizeof(int64_t));
    int64_t shape[2] = { 1, body };
    OK(ort->CreateTensorWithDataAsOrtValue(g_mem, ph->data, (size_t)body * sizeof(int64_t), shape,
                                           2, ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64, &ph->val));
    ((int64_t*)cm->data)[0] = commit;

    OrtValue* ins[16];
    OrtValue* outs[16] = { 0 };
    for (size_t i = 0; i < m->n_in; i++) ins[i] = m->in[i].val;
    OK(ort->Run(m->s, NULL, (const char* const*)m->in_names, (const OrtValue* const*)ins, m->n_in,
                (const char* const*)m->out_names, m->n_out, outs));

    /* audio_chunk -> WAV */
    OrtTensorTypeAndShapeInfo* info = NULL;
    OK(ort->GetTensorTypeAndShape(outs[0], &info));
    size_t n = 0;
    OK(ort->GetTensorShapeElementCount(info, &n));
    ort->ReleaseTensorTypeAndShapeInfo(info);
    float* pcm = NULL;
    OK(ort->GetTensorMutableData(outs[0], (void**)&pcm));
    /* one float->int16 pass, then every sink sees the same samples */
    int16_t* s16 = xmalloc(n * sizeof *s16);
    for (size_t i = 0; i < n; i++) {
        float v = pcm[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        s16[i] = (int16_t)(v * 32767.0f);
    }
    int16_t* out = s16;
    size_t on = n;
    if (g_rate != 1.0) {
        on = (size_t)((double)n / g_rate) + 2;
        out = xmalloc(on * sizeof *out);
        on = resample(s16, n, out);
    }
    if (wav) wav_write(wav, out, on);
    if (play) player_write(play, out, on);
    if (out != s16) free(out);
    free(s16);
    *frames_out = (long)(n / HOP);

    /* new_* (outputs 1..10) -> the matching state input buffers */
    for (size_t j = 0; j < m->n_out - 1; j++) {
        Slot* s = &m->st[j];
        OK(ort->GetTensorTypeAndShape(outs[j + 1], &info));
        size_t cnt = 0;
        OK(ort->GetTensorShapeElementCount(info, &cnt));
        ort->ReleaseTensorTypeAndShapeInfo(info);
        if (cnt != s->count) {
            fprintf(stderr,
                    "chotu_tts: state %s changed size (%zu vs %zu) -- model/python mismatch\n",
                    s->name, cnt, s->count);
            exit(1);
        }
        void* src = NULL;
        OK(ort->GetTensorMutableData(outs[j + 1], &src));
        memcpy(s->data, src, cnt * s->elem_size);
    }
    for (size_t j = 0; j < m->n_out; j++) ort->ReleaseValue(outs[j]);
}

/* ================================ main ================================ */
/* back to the initial condition model_open leaves the state tensors at */
static void model_reset(Model* m)
{
    for (size_t i = 0; i < m->n_in - 3; i++)
        memset(m->st[i].data, 0, m->st[i].count * m->st[i].elem_size);
}

/* the model is English-only: refuse CJK instead of speaking nonsense */
static int is_english(const char* s)
{
    for (const unsigned char* p = (const unsigned char*)s; *p; p++)
        if (*p >= 0xE0) return 0;          /* U+0800+: CJK, kana, hangul, emoji */
    return 1;
}

/* In --serve mode the daemon keeps talking while clients arrive, so it has to take
   them off the listen socket itself. A connection whose first byte is '@' is pure
   control and runs at once (@stop really does stop). Anything else is speech: it
   is parked still-unread and served in order afterwards, so a burst of sentences
   never drops or reorders anything. Control connections skip the token -- they can
   change voice/rate or stop, but they cannot make the daemon talk.
   g_ls stays invalid outside --serve, which disables all of this. */
static SOCKET g_ls = INVALID_SOCKET;
static Model* g_model;
static Player* g_ply;
static SOCKET pend_fd[64];
static int pend_n = 0;

static int read_line(SOCKET c, char* out, size_t cap);

/* speak one utterance; returns samples written, sets *steps_out to model calls */
static size_t say(Model* m, Wav* wav, Player* ply, const char* text, int is_ipa, int chunk,
                  int halo, int quiet, int64_t* ids, int* steps_out)
{
    size_t samples = 0;
    int steps = 0;
    char* ipa;
    if (!is_english(text)) {
        fprintf(stderr, "chotu_tts: English only, skipped: %s\n", text);
        if (steps_out) *steps_out = 0;
        return 0;
    }
    ipa = is_ipa ? (char*)text : text_to_ipa(text);
    int n = ipa_to_ids(ipa, ids, MAX_PHON);
    if (!quiet) fprintf(stderr, "[ipa] %s\n[ids] %d phonemes\n", ipa, n);
    if (!n) fprintf(stderr, "chotu_tts: no phonemes in \"%s\"\n", text);
    for (int i = 0; i < n;) {
        if (pump_pending()) {            /* @stop arrived: abandon this sentence */
            g_preempt = 1;
            break;
        }
        int commit = n - i < chunk ? n - i : chunk;
        int body = n - i < chunk + halo ? n - i : chunk + halo;
        long frames = 0;
        double ts = now_s();
        model_step(m, ids + i, commit, body - commit, wav, ply && ply->hwo ? ply : NULL, &frames);
        if (!quiet)
            fprintf(stderr, "[step %2d] in=%2d (+%d halo) out=%ld frames  %6.2f ms\n", steps,
                    commit, body - commit, frames, (now_s() - ts) * 1000.0);
        samples += (size_t)frames * HOP;
        i += commit;
        steps++;
        if (g_preempt) break;            /* @stop landed while the driver was draining */
    }
    if (!is_ipa) free(ipa);
    if (steps_out) *steps_out = steps;
    return samples;
}

/* every *.bin next to the exe is a voice */
static void list_voices(void)
{
    char pat[MAX_PATH * 2];
    WIN32_FIND_DATAA fd;
    snprintf(pat, sizeof pat, "%s*.bin", exe_dir());
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    fprintf(stderr, "[voices]");
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) continue;
        char* dot = strrchr(fd.cFileName, '.');
        if (dot) *dot = 0;
        fprintf(stderr, " %s", fd.cFileName);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    fprintf(stderr, "\n");
}

/* a line starting with '@' is a control command, not something to say */
static void do_cmd(const char* line, Model* m, Player* ply)
{
    const char* a = line + 1;
    while (*a == ' ') a++;
    if (!strcmp(a, "voices")) {          /* must precede @voice: "voices" starts with "voice" */
        list_voices();
        return;
    }
    if (!strncmp(a, "voice", 5)) {
        const char* name = a + 5;
        while (*name == ' ') name++;
        if (!*name) {
            fprintf(stderr, "[cmd] usage: @voice af_bella  (@voices lists them)\n");
            return;
        }
        char path[MAX_PATH * 2];
        snprintf(path, sizeof path, "%s%s.bin", exe_dir(), name);
        if (model_set_voice(m, path)) {
            model_reset(m);          /* the old voice's KV is no longer valid */
            fprintf(stderr, "[cmd] voice %s\n", name);
        } else {
            fprintf(stderr, "[cmd] no %s.bin next to the exe; try @voices\n", name);
        }
        return;
    }
    if (!strncmp(a, "rate", 4)) {
        double r = atof(a + 4);
        if (r < 0.5 || r > 2.0) {
            fprintf(stderr, "[cmd] rate must be 0.5 .. 2.0\n");
            return;
        }
        g_rate = r;
        g_phase = 0.0;
        fprintf(stderr, "[cmd] rate %.2fx\n", r);
        return;
    }
    if (!strcmp(a, "stop")) {
        player_stop(ply);
        g_preempt = 1;                   /* tells the caller to drop what is left */
        fprintf(stderr, "[cmd] stop\n");
        return;
    }
    fprintf(stderr, "[cmd] unknown: %s  (@voice NAME | @rate R | @stop | @voices)\n", line);
}

/* Look at one client without consuming anything.  Returns 1 if a @stop was
   applied, -1 if it is a speech client (leave it alone), 0 otherwise; *closed
   then tells the caller to closesocket(). */
static int client_poll(SOCKET c, int* closed)
{
    *closed = 0;
    fd_set r;
    FD_ZERO(&r);
    FD_SET(c, &r);
    struct timeval tv = {0, 0};
    if (select(0, &r, NULL, NULL, &tv) <= 0) return 0;   /* nothing yet */
    char peek[256];
    int n = recv(c, peek, sizeof peek - 1, MSG_PEEK);
    if (n <= 0) {
        *closed = 1;
        return 0;
    }
    peek[n] = 0;
    if (peek[0] != '@') return -1;                       /* speech, still unread */
    char line[512];
    g_preempt = 0;
    if (read_line(c, line, sizeof line) > 0) do_cmd(line, g_model, g_ply);
    int stopped = g_preempt;
    g_preempt = 0;
    *closed = 1;
    return stopped;
}

/* Run control connections the moment they arrive, park the rest. Returns 1 if a
   @stop came through, which means: stop talking now. */
static int pump_pending(void)
{
    if (g_ls == INVALID_SOCKET) return 0;
    /* Parked clients are re-checked on every call.  A client that connects and
       has not written yet lands here during the accept/park path; without this
       scan its @stop sat unread until the sentence it was meant to cut finished. */
    for (int i = 0; i < pend_n;) {
        int closed = 0;
        int stopped = client_poll(pend_fd[i], &closed);
        if (stopped > 0) {
            closesocket(pend_fd[i]);
            pend_fd[i] = pend_fd[--pend_n];
            return 1;
        }
        if (closed) {
            closesocket(pend_fd[i]);
            pend_fd[i] = pend_fd[--pend_n];
            continue;
        }
        i++;
    }
    while (pend_n < (int)(sizeof pend_fd / sizeof pend_fd[0])) {
        fd_set r;
        FD_ZERO(&r);
        FD_SET(g_ls, &r);
        struct timeval tv = {0, 0};
        if (select(0, &r, NULL, NULL, &tv) <= 0) return 0;
        SOCKET c = accept(g_ls, NULL, NULL);
        if (c == INVALID_SOCKET) return 0;
        int closed = 0;
        int stopped = client_poll(c, &closed);
        if (stopped > 0) {
            closesocket(c);
            return 1;
        }
        if (closed) closesocket(c);
        else pend_fd[pend_n++] = c;                      /* silent: park it */
    }
    return 0;
}

/* a line-oriented feed: every complete line becomes one utterance */
typedef struct {
    char buf[16384];
    size_t n;
} Feed;

static int g_utt;                        /* utterance counter, file scope so it spans clients */

static void feed_byte(Feed* f, int c, Model* m, Wav* wav, Player* ply, int is_ipa, int chunk,
                      int halo, int quiet, int64_t* ids)
{
    if (c != '\n') {
        if (f->n < sizeof f->buf - 1) f->buf[f->n++] = (char)c;
        return;
    }
    while (f->n && f->buf[f->n - 1] == '\r') f->n--;
    f->buf[f->n] = 0;
    if (!f->n) return;
    if (f->buf[0] == '@') {              /* control line, not speech */
        do_cmd(f->buf, m, ply);
        f->n = 0;
        return;
    }
    g_utt++;
    model_reset(m);
    double lt = now_s();
    int st = 0;
    size_t sm = say(m, wav, ply, f->buf, is_ipa, chunk, halo, quiet, ids, &st);
    if (!quiet)
        fprintf(stderr, "[utt %d] %s   %.2fs audio  %.0f ms\n", g_utt, f->buf, sm / (double)SR,
                (now_s() - lt) * 1000.0);
    fflush(stderr);
    wav_patch(wav);                  /* so a killed daemon still leaves a playable file */
    f->n = 0;
}

/* read one line from a socket; returns its length, or -1 if the peer went away */
static int read_line(SOCKET c, char* out, size_t cap)
{
    size_t n = 0;
    for (;;) {
        char ch;
        if (recv(c, &ch, 1, 0) <= 0) return -1;
        if (ch == '\n') {
            while (n && out[n - 1] == '\r') n--;
            out[n] = 0;
            return (int)n;
        }
        if (n < cap - 1) out[n++] = ch;
    }
}

/* bind+listen before the model loads, so a client can connect right away and
   just waits in the backlog instead of getting ECONNREFUSED */
static SOCKET listen_local(int port)
{
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) die("WSAStartup failed");
    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls == INVALID_SOCKET) die("socket() failed");
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);      /* loopback only, not exposed */
    a.sin_port = htons((unsigned short)port);
    if (bind(ls, (struct sockaddr*)&a, sizeof a) == SOCKET_ERROR) die("bind failed (port busy?)");
    if (listen(ls, SOMAXCONN) == SOCKET_ERROR) die("listen failed");
    fprintf(stderr, "[serve] tcp 127.0.0.1:%d  -- send one sentence per line\n", port);
    fflush(stderr);
    return ls;
}

/* one client, start to finish */
static void serve_one(SOCKET c, Model* m, Wav* wav, Player* ply, const char* token, int is_ipa,
                      int chunk, int halo, int quiet, int64_t* ids)
{
    Feed fd = {0};
    char in[4096];
    if (token) {                     /* first line must match, else drop the client */
        char got[512];
        if (read_line(c, got, sizeof got) < 0 || strcmp(got, token)) {
            closesocket(c);
            return;
        }
    }
    for (;;) {
        int n = recv(c, in, sizeof in, 0);
        if (n <= 0) break;
        for (int i = 0; i < n; i++) {
            feed_byte(&fd, in[i], m, wav, ply, is_ipa, chunk, halo, quiet, ids);
            if (g_preempt) {         /* @stop: the rest of this client is stale */
                fd.n = 0;
                closesocket(c);
                return;
            }
        }
    }
    if (fd.n)                        /* client sent a last line without a newline */
        feed_byte(&fd, '\n', m, wav, ply, is_ipa, chunk, halo, quiet, ids);
    closesocket(c);
}

/* --serve PORT: speak every line a TCP client on 127.0.0.1 sends */
static void serve(SOCKET ls, Model* m, Wav* wav, Player* ply, const char* token, int is_ipa,
                  int chunk, int halo, int quiet, int64_t* ids)
{
    g_ls = ls;
    g_model = m;
    g_ply = ply;
    for (;;) {
        SOCKET c;
        if (pend_n > 0) {                        /* parked speech comes first, in order */
            c = pend_fd[0];
            memmove(pend_fd, pend_fd + 1, (size_t)(--pend_n) * sizeof(SOCKET));
        } else {
            c = accept(ls, NULL, NULL);
            if (c == INVALID_SOCKET) continue;
        }
        serve_one(c, m, wav, ply, token, is_ipa, chunk, halo, quiet, ids);
        g_preempt = 0;
        if (pend_n) fprintf(stderr, "[serve] %d parked client(s)\n", pend_n);
    }
}

static char* read_stdin(void)
{
    size_t cap = 4096, n = 0;
    char* s = xmalloc(cap);
    size_t k;
    while ((k = fread(s + n, 1, cap - n - 1, stdin)) > 0) {
        n += k;
        if (n + 1 >= cap) {
            cap *= 2;
            char* b = realloc(s, cap);
            if (!b) die("out of memory");
            s = b;
        }
    }
    s[n] = 0;
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) s[--n] = 0;
    return s;
}

/* main(argc,argv) arrives through the ANSI code page, which destroys IPA text
 * ("həlˈoʊ" becomes '?'). Re-read the real command line and hand out UTF-8. */
static char** utf8_argv(int* argc)
{
    int n = 0;
    wchar_t** w = CommandLineToArgvW(GetCommandLineW(), &n);
    if (!w || n < 1) return NULL;
    char** a = xmalloc((size_t)n * sizeof *a);
    for (int i = 0; i < n; i++) {
        int len = WideCharToMultiByte(CP_UTF8, 0, w[i], -1, NULL, 0, NULL, NULL);
        a[i] = xmalloc((size_t)len);
        WideCharToMultiByte(CP_UTF8, 0, w[i], -1, a[i], len, NULL, NULL);
    }
    LocalFree(w);
    *argc = n;
    return a;
}

/* ORT spends ~130 ms building kernels during the first Run of a session.  Pay it
   here, at startup, instead of in front of a listener waiting for the first word. */
static void model_warm(Model* m)
{
    char* ipa = text_to_ipa("warm up");   /* espeak loads its dictionary on first use */
    free(ipa);
    int64_t ids[1] = {4};              /* ".": always in the vocab */
    long frames = 0;
    model_step(m, ids, 1, 0, NULL, NULL, &frames);
    model_reset(m);
}

int main(int argc, char** argv)
{
    {
        int n2 = 0;
        char** a2 = utf8_argv(&n2);
        if (a2) {
            argc = n2;
            argv = a2;
        }
    }
    const char* text = NULL;
    const char* out = "out.wav";
    const char* voice = "af_heart";
    const int chunk = CHUNK_DEF, halo = HALO_DEF;   /* settled by measurement, not options */
    int is_ipa = 0, quiet = 0, play = 0;
    int lines = 0;
    int port = 0;
    const char* token = NULL;

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (!strcmp(a, "-o") || !strcmp(a, "--out")) out = argv[++i];
        else if (!strcmp(a, "-v") || !strcmp(a, "--voice")) voice = argv[++i];
        else if (!strcmp(a, "--ipa")) is_ipa = 1;
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "-p") || !strcmp(a, "--play")) play = 1;
        else if (!strcmp(a, "-i") || !strcmp(a, "--stdin-lines")) lines = 1;
        else if (!strcmp(a, "--serve")) port = atoi(argv[++i]);
        else if (!strcmp(a, "--token")) token = argv[++i];
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            printf("usage: chotu_tts.exe \"text to say\" [-o out.wav] [-v af_heart] [--ipa] [-p] [-q]\n"
                   "       chotu_tts.exe -i                  one utterance per stdin line\n"
                   "       chotu_tts.exe --serve PORT        resident, speak every line sent\n"
                   "\n"
                   "  -o,--out FILE   write a 24 kHz / 16-bit / mono WAV (default out.wav)\n"
                   "  -v,--voice NAME voice vector read from <NAME>.bin (default af_heart)\n"
                   "  --ipa           treat the text as IPA, skip espeak-ng\n"
                   "  -p,--play       play it as it is generated\n"
                   "  -q,--quiet      only the final one-line summary\n"
                   "  -i              resident: one utterance per stdin line, until EOF\n"
                   "  --serve PORT    resident: speak every line a TCP client sends\n"
                   "  --token S       with --serve: first line of each connection must be S\n"
                   "no text argument: text is read from stdin\n");
            return 0;
        }
        else text = a;
    }
    if (port && (port < 1 || port > 65535)) die("bad --serve port");
    SOCKET ls = port ? listen_local(port) : INVALID_SOCKET;   /* listen while the model loads */
    if (token) fprintf(stderr, "[serve] first line of each connection must be the token\n");

    char* owned = NULL;
    if (!lines && !port) {
        if (!text) text = owned = read_stdin();
        if (!*text) die("empty input");
    }
    char voice_path[MAX_PATH * 2];
    snprintf(voice_path, sizeof voice_path, "%s%s.bin", exe_dir(), voice);

    vocab_load(beside_exe("vocab.json"));
    int64_t* ids = xmalloc(MAX_PHON * sizeof *ids);

    Model m;
    memset(&m, 0, sizeof m);
    model_open(&m, 1);                 /* 1 thread: the graph is bandwidth-bound, extra
                                          threads measurably hurt */
    if (!model_set_voice(&m, voice_path)) {
        fprintf(stderr, "chotu_tts: cannot load voice %s\n", voice_path);
        list_voices();
        exit(1);
    }
    if (!quiet) list_voices();

    Wav wav;
    wav_open(&wav, out);

    Player ply;
    memset(&ply, 0, sizeof ply);
    if (play && !player_open(&ply)) {
        fprintf(stderr, "chotu_tts: no audio output device, --play ignored\n");
        play = 0;
    }

    model_warm(&m);
    double t0 = now_s(), c0 = proc_cpu_s();
    int n_steps = 0;
    size_t total_samples = 0;
    if (port) {
        serve(ls, &m, &wav, &ply, token, is_ipa, chunk, halo, quiet, ids);
    } else if (lines) {
        char buf[16384];
        int ln = 0;
        while (fgets(buf, sizeof buf, stdin)) {
            size_t len = strlen(buf);
            while (len && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) buf[--len] = 0;
            if (!len) continue;
            if (buf[0] == '@') { do_cmd(buf, &m, &ply); continue; }
            ln++;
            model_reset(&m);            /* each line is its own utterance */
            double lt = now_s();
            int st = 0;
            size_t sm = say(&m, &wav, &ply, buf, is_ipa, chunk, halo, quiet, ids, &st);
            total_samples += sm;
            n_steps += st;
            if (!quiet)
                fprintf(stderr, "[utt %d] %.2fs audio  %.0f ms\n", ln, sm / (double)SR,
                        (now_s() - lt) * 1000.0);
            fflush(stderr);
        }
    } else {
        int st = 0;
        total_samples = say(&m, &wav, &ply, text, is_ipa, chunk, halo, quiet, ids, &st);
        n_steps = st;
    }
    double wall = now_s() - t0;
    double cpu = proc_cpu_s() - c0;
    double sec = total_samples / (double)SR;
    wav_close(&wav);

    if (cpu <= 0.0) cpu = wall;
    fprintf(stderr,
            "[done] %s  %d steps  %.2fs audio  %.1fms cpu / %.1fms wall  RTF %.4f  speed %.0fx\n",
            out, n_steps, sec, cpu * 1000.0, wall * 1000.0, cpu / sec, sec / cpu);
    player_close(&ply);                /* let the tail finish instead of cutting it */
    free(owned);
    free(ids);
    return 0;
}
