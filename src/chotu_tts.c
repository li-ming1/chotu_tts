/* chotu_tts.c -- local English TTS in plain C11. Runs the Chotu-TTS v0.3 model
 * (upstream revision v0.3.4-s15) at 24 kHz, streaming or to a WAV file.
 *
 * Pipeline:  text --espeak-ng--> IPA --vocab.json--> phoneme ids
 *            ids --C engine--> 24 kHz float audio --> WAV or playback
 *
 * Files next to the executable: model.weights, vocab.json, <voice>.bin.
 * Plain text also needs espeak-ng (dll/dylib/so) and espeak-ng-data/ for G2P.
 *
 * build:  build.bat (Windows), ./build.sh (macOS/Linux)
 * run  :  chotu_tts.exe "hello world" -o hello.wav
 *         ./chotu_tts --ipa "həlˈoʊ wˈɜːld" -o hello.wav
 *
 * Streaming protocol (reverse engineered from the ONNX graph + config.json):
 *   every call feeds the next `commit` phonemes plus `halo` phonemes of right
 *   context, returns the audio for the committed phonemes only, and hands back
 *   all vocoder/predictor state.  halo=0 truncates the tail (measured: 209
 *   frames instead of 242 for a 49 phoneme sentence), so keep halo>0.
 *
 * Use --first-chunk for latency and --chunk for subsequent commits.
 */
#if defined(__linux__)
#define _GNU_SOURCE
#elif defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <wchar.h>
#include <errno.h>
#ifdef _WIN32
#include <winsock2.h>          /* must precede windows.h */
#include <windows.h>
#include <shellapi.h>
#include <mmsystem.h>          /* waveOut, for --play */
#else
#include <arpa/inet.h>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <limits.h>
#include <netinet/in.h>
#include <sys/resource.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#include <AudioToolbox/AudioToolbox.h>
#include <pthread.h>
#endif
#endif
#include "engine.h"

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#ifdef _WIN32
typedef wchar_t path_char;
#define PATH_BUF MAX_PATH
#else
typedef int SOCKET;
#define INVALID_SOCKET (-1)
#define SOCKET_ERROR (-1)
#define closesocket close
typedef char path_char;
#define PATH_BUF PATH_MAX
#endif

#define SR          24000          /* config.json: sample_rate */
#define HOP         300            /* config.json: hop_80hz (80 Hz frame) */
#define CHUNK_DEF   32
#define HALO_DEF    8              /* config.json: lookahead_halo_phonemes */
#define MAX_PHON    8192
#define MAX_LINE_BYTES (1u << 20)
static int first_chunk;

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
static void* xrealloc(void* p, size_t n)
{
    void* q = realloc(p, n ? n : 1);
    if (!q) die("out of memory");
    return q;
}

/* Resolve the caller's output path first. eSpeak NG opens dictionaries using
 * narrow fopen, so give it an ASCII relative path inside the runtime directory
 * even when the parent folder is outside the Windows ANSI code page. */
static void enter_runtime_dir(const char* output, path_char* wav_path)
{
#ifdef _WIN32
    wchar_t path[MAX_PATH];
    if (output) {
        if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, output, -1, path, MAX_PATH))
            die("invalid or too long WAV path");
        DWORD len = GetFullPathNameW(path, MAX_PATH, wav_path, NULL);
        if (!len || len >= MAX_PATH) die("cannot resolve WAV path (check its length)");
    }
    DWORD len = GetModuleFileNameW(NULL, path, MAX_PATH);
    if (!len || len >= MAX_PATH) die("cannot resolve executable path (check its length)");
    wchar_t* slash = wcsrchr(path, L'\\');
    if (!slash) die("invalid executable path");
    slash[1] = 0;
    if (!SetCurrentDirectoryW(path)) die("cannot enter the runtime directory");
#else
    if (output) {
        if (output[0] == '/') {
            if (strlen(output) >= PATH_MAX) die("invalid or too long WAV path");
            strcpy(wav_path, output);
        } else {
            char cwd[PATH_MAX];
            if (!getcwd(cwd, sizeof cwd)) die("cannot resolve WAV path");
            if (snprintf(wav_path, PATH_MAX, "%s/%s", cwd, output) >= PATH_MAX)
                die("invalid or too long WAV path");
        }
    }
    char exe[PATH_MAX], resolved[PATH_MAX];
#ifdef __APPLE__
    uint32_t sz = sizeof exe;
    if (_NSGetExecutablePath(exe, &sz) != 0 || !realpath(exe, resolved))
        die("cannot resolve executable path");
#else
    ssize_t n = readlink("/proc/self/exe", exe, sizeof exe - 1);
    if (n <= 0) die("cannot resolve executable path");
    exe[n] = 0;
    if (!realpath(exe, resolved)) die("cannot resolve executable path");
#endif
    char* slash = strrchr(resolved, '/');
    if (!slash) die("invalid executable path");
    if (slash == resolved) slash[1] = 0;
    else *slash = 0;
    if (chdir(resolved) != 0) die("cannot enter the runtime directory");
#endif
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
                    if (n >= cap) {
                        fprintf(stderr, "chotu_tts: phoneme sequence is too long (limit %d); split the input\n", cap);
                        return -1;
                    }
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
#ifdef _WIN32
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
#else
static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

static double proc_cpu_s(void)
{
    struct rusage ru;
    if (getrusage(RUSAGE_SELF, &ru)) return 0.0;
    return (double)(ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) +
           (double)(ru.ru_utime.tv_usec + ru.ru_stime.tv_usec) * 1e-6;
}
#endif

/* ============================ espeak-ng G2P ============================ */
#define ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS 2
#define ESPEAK_CHARS_UTF8 1
#define ESPEAK_PHONEMES_IPA 0x02

#ifdef _WIN32
typedef const char*(__cdecl * ttp_t)(const void**, int, int);
#else
typedef const char*(* ttp_t)(const void**, int, int);
#endif

static ttp_t g_ttp;                    /* espeak's init costs ~100 ms and reloads its
                                          dictionary, so do it once, not per sentence */

#ifdef _WIN32
static void espeak_load(void)
{
    if (g_ttp) return;
    HMODULE h = LoadLibraryW(L"espeak-ng.dll");
    if (!h)
        die("cannot load espeak-ng.dll (run tools/setup-english.ps1, check the Visual C++ "
            "x64 runtime, or pass IPA directly with --ipa)");

    typedef int(__cdecl * init_t)(int, int, const char*, int);
    typedef int(__cdecl * voice_t)(const char*);
    init_t ep_init = (init_t)(void*)GetProcAddress(h, "espeak_Initialize");
    voice_t ep_voice = (voice_t)(void*)GetProcAddress(h, "espeak_SetVoiceByName");
    g_ttp = (ttp_t)(void*)GetProcAddress(h, "espeak_TextToPhonemes");
    if (!ep_init || !ep_voice || !g_ttp) die("espeak-ng.dll is missing expected exports");

    if (ep_init(ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS, 0, "espeak-ng-data", 0) <= 0)
        die("espeak_Initialize failed (is espeak-ng-data\\ next to the exe?)");
    if (ep_voice("en-us") != 0) fprintf(stderr, "[espeak] voice en-us unavailable, using default\n");
}
#else
static void espeak_load(void)
{
    if (g_ttp) return;
    static const char* const names[] = {
        "./libespeak-ng.dylib", "libespeak-ng.dylib",
        "/opt/homebrew/lib/libespeak-ng.1.dylib", "/opt/homebrew/lib/libespeak-ng.dylib",
        "/usr/local/lib/libespeak-ng.1.dylib", "/usr/local/lib/libespeak-ng.dylib",
        "/opt/local/lib/libespeak-ng.1.dylib", "/opt/local/lib/libespeak-ng.dylib",
        "./libespeak-ng.so", "./libespeak-ng.so.1", "libespeak-ng.so.1", "libespeak-ng.so",
        "/usr/lib/x86_64-linux-gnu/libespeak-ng.so.1",
        "/usr/lib/aarch64-linux-gnu/libespeak-ng.so.1",
        "/usr/lib64/libespeak-ng.so.1", "/usr/lib/libespeak-ng.so.1",
        "/usr/local/lib/libespeak-ng.so.1", NULL
    };
    void* h = NULL;
    for (int i = 0; names[i] && !h; i++) h = dlopen(names[i], RTLD_NOW | RTLD_LOCAL);
    if (!h)
        die("cannot load libespeak-ng (install espeak-ng, or pass IPA directly with --ipa)");

    typedef int(*init_t)(int, int, const char*, int);
    typedef int(*voice_t)(const char*);
    init_t ep_init = (init_t)(void*)dlsym(h, "espeak_Initialize");
    voice_t ep_voice = (voice_t)(void*)dlsym(h, "espeak_SetVoiceByName");
    g_ttp = (ttp_t)(void*)dlsym(h, "espeak_TextToPhonemes");
    if (!ep_init || !ep_voice || !g_ttp) die("libespeak-ng is missing expected exports");

    static const char* const data_dirs[] = {
        "espeak-ng-data", "/opt/homebrew/share/espeak-ng-data",
        "/usr/local/share/espeak-ng-data", "/opt/local/share/espeak-ng-data",
        "/usr/share/espeak-ng-data", "/usr/lib/espeak-ng-data",
        "/usr/lib64/espeak-ng-data", "/usr/lib/x86_64-linux-gnu/espeak-ng-data",
        "/usr/lib/aarch64-linux-gnu/espeak-ng-data",
        "/usr/local/lib/espeak-ng-data", NULL
    };
    const char* data = NULL;
    for (int i = 0; data_dirs[i] && !data; i++) {
        char probe[PATH_MAX];
        int plen = snprintf(probe, sizeof probe, "%s/phontab", data_dirs[i]);
        if (plen > 0 && plen < (int)sizeof probe && access(probe, R_OK) == 0)
            data = data_dirs[i];
    }
    if (ep_init(ESPEAK_AUDIO_OUTPUT_SYNCHRONOUS, 0, data, 0) <= 0)
        die("espeak_Initialize failed (install espeak-ng-data)");
    if (ep_voice("en-us") != 0) fprintf(stderr, "[espeak] voice en-us unavailable, using default\n");
}
#endif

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

static void wav_open(Wav* w, const path_char* path)
{
#ifdef _WIN32
    w->f = _wfopen(path, L"wb");
    if (!w->f) {
        fprintf(stderr, "chotu_tts: cannot write %ls\n", path);
        exit(1);
    }
#else
    w->f = fopen(path, "wb");
    if (!w->f) {
        fprintf(stderr, "chotu_tts: cannot write %s\n", path);
        exit(1);
    }
#endif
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
    if (!w) return;
    uint8_t b[4];
    fflush(w->f);
    put32(b, 36 + w->frames * 2);
    fseek(w->f, 4, SEEK_SET);
    fwrite(b, 1, 4, w->f);
    put32(b, w->frames * 2);
    fseek(w->f, 40, SEEK_SET);
    fwrite(b, 1, 4, w->f);
    if (fseek(w->f, 0, SEEK_END) || ferror(w->f)) die("WAV update failed");
}

static void wav_close(Wav* w)
{
    wav_patch(w);
    fclose(w->f);
}

/* =============================== player =============================== */
/* A stalled device must not block WAV generation or a resident server forever.
   Normal buffers are 50 ms. Bound each wait for progress, not the utterance. */
#define PLAY_TIMEOUT_S 5.0
static int playback_failed;

static void player_error(const char* message)
{
    fprintf(stderr, "chotu_tts: playback failed: %s\n", message);
    playback_failed = 1;
}

#ifdef _WIN32
/* waveOut with PL_BUF rotating buffers.  A full buffer is handed to the driver
   and we move on; only when we come back around to a buffer that is still
   playing do we wait for it.  So the model runs ahead by PL_BUF * cap samples
   (~150 ms) and only stalls if the audio device is the real-time bottleneck. */
#define PL_BUF 3

typedef struct {
    HWAVEOUT hwo;
    HANDLE ready;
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
    p->ready = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (!p->ready) return 0;
    if (waveOutOpen(&p->hwo, WAVE_MAPPER, &wf, (DWORD_PTR)p->ready, 0, CALLBACK_EVENT) != MMSYSERR_NOERROR) {
        CloseHandle(p->ready);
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
    if (waveOutPrepareHeader(p->hwo, h, sizeof *h) != MMSYSERR_NOERROR ||
        waveOutWrite(p->hwo, h, sizeof *h) != MMSYSERR_NOERROR) {
        waveOutUnprepareHeader(p->hwo, h, sizeof *h);
        player_error("waveOut submission");
        player_stop(p);
        return;
    }
    p->used[p->cur] = 1;
    p->fill = 0;
    p->cur = (p->cur + 1) % PL_BUF;

    h = &p->hdr[p->cur];
    if (p->used[p->cur]) {
        double deadline = now_s() + PLAY_TIMEOUT_S;
        while (!(h->dwFlags & WHDR_DONE)) {
            if (now_s() >= deadline) {
                player_error("waveOut buffer timeout");
                player_stop(p);
                return;
            }
            /* The driver holds up to PL_BUF buffers; waiting for one to drain is the
               longest we can go deaf, so poll the control socket here too.  That takes
               @stop latency from a whole model chunk down to a single buffer. */
            if (pump_pending()) {
                g_preempt = 1;
                return;
            }
            /* Check for control commands during a long buffer, even without a callback. */
            WaitForSingleObject(p->ready, 10);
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
    while (n && !playback_failed) {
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
    double deadline = now_s() + PLAY_TIMEOUT_S;
    for (int i = 0; i < PL_BUF; i++) {
        if (!p->used[i]) continue;
        while (!(p->hdr[i].dwFlags & WHDR_DONE) && now_s() < deadline)
            WaitForSingleObject(p->ready, 100);
        if (!(p->hdr[i].dwFlags & WHDR_DONE)) {
            player_error("waveOut drain timeout");
            player_stop(p);
            break;
        }
        waveOutUnprepareHeader(p->hwo, &p->hdr[i], sizeof(WAVEHDR));
        p->used[i] = 0;
    }
    waveOutClose(p->hwo);
    CloseHandle(p->ready);
    p->hwo = NULL;
    free(p->mem);
    p->mem = NULL;
}

static int player_is_open(const Player* p) { return p->hwo != NULL; }
#else
static void player_pause(void)
{
    struct timespec ts = {0, 2000000};
    nanosleep(&ts, NULL);
}

#ifdef __APPLE__
/* AudioQueue playback comes from AudioToolbox.framework (see build.sh). */
#define PL_BUF 3
typedef struct {
    AudioQueueRef q;
    AudioQueueBufferRef buf[PL_BUF];
    unsigned char done[PL_BUF];
    size_t cap, fill;
    int cur, active;
    pthread_mutex_t mu;
} Player;

static int g_preempt;
static int pump_pending(void);
static void player_stop(Player* p);

static void aq_ready(void* user, AudioQueueRef q, AudioQueueBufferRef b)
{
    (void)q;
    Player* p = (Player*)user;
    pthread_mutex_lock(&p->mu);
    for (int i = 0; i < PL_BUF; i++) if (p->buf[i] == b) p->done[i] = 1;
    pthread_mutex_unlock(&p->mu);
}

static int player_open(Player* p)
{
    memset(p, 0, sizeof *p);
    if (pthread_mutex_init(&p->mu, NULL) != 0) return 0;
    AudioStreamBasicDescription f;
    memset(&f, 0, sizeof f);
    f.mSampleRate = SR;
    f.mFormatID = kAudioFormatLinearPCM;
    f.mFormatFlags = kLinearPCMFormatFlagIsSignedInteger | kLinearPCMFormatFlagIsPacked;
    f.mBytesPerPacket = 2;
    f.mFramesPerPacket = 1;
    f.mBytesPerFrame = 2;
    f.mChannelsPerFrame = 1;
    f.mBitsPerChannel = 16;
    if (AudioQueueNewOutput(&f, aq_ready, p, NULL, NULL, 0, &p->q) != noErr) goto failed;
    p->cap = SR / 20;
    for (int i = 0; i < PL_BUF; i++) {
        if (AudioQueueAllocateBuffer(p->q, (UInt32)(p->cap * 2), &p->buf[i]) != noErr)
            goto failed;
        p->done[i] = 1;
    }
    if (AudioQueueStart(p->q, NULL) != noErr) goto failed;
    p->active = 1;
    return 1;
failed:
    if (p->q) AudioQueueDispose(p->q, true);
    p->q = NULL;
    pthread_mutex_destroy(&p->mu);
    return 0;
}

static int player_wait_slot(Player* p, int idx)
{
    double deadline = now_s() + PLAY_TIMEOUT_S;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        int ready = p->done[idx];
        pthread_mutex_unlock(&p->mu);
        if (ready) return 1;
        if (g_preempt) return 0;
        if (now_s() >= deadline) {
            player_error("AudioQueue buffer timeout");
            p->active = 0;
            return 0;
        }
        if (pump_pending()) {
            g_preempt = 1;
            return 0;
        }
        player_pause();
    }
}

static void player_flush(Player* p)
{
    if (!p->active || !p->fill) return;
    int idx = p->cur;
    if (!player_wait_slot(p, idx)) return;
    AudioQueueBufferRef b = p->buf[idx];
    b->mAudioDataByteSize = (UInt32)(p->fill * 2);
    pthread_mutex_lock(&p->mu);
    p->done[idx] = 0;
    pthread_mutex_unlock(&p->mu);
    if (AudioQueueEnqueueBuffer(p->q, b, 0, NULL) != noErr) {
        player_error("AudioQueue enqueue");
        p->active = 0;
        p->fill = 0;
        return;
    }
    p->fill = 0;
    p->cur = (idx + 1) % PL_BUF;
    player_wait_slot(p, p->cur);
}

static void player_stop(Player* p)
{
    if (!p->active) return;
    if (AudioQueueStop(p->q, true) != noErr) {
        player_error("AudioQueue stop");
        p->active = 0;
        return;
    }
    pthread_mutex_lock(&p->mu);
    for (int i = 0; i < PL_BUF; i++) p->done[i] = 1;
    pthread_mutex_unlock(&p->mu);
    p->fill = 0;
    p->cur = 0;
    if (AudioQueueStart(p->q, NULL) != noErr) {
        player_error("AudioQueue restart");
        p->active = 0;
    }
}

static void player_write(Player* p, const int16_t* s, size_t n)
{
    while (n && p->active) {
        if (g_preempt) return;
        int idx = p->cur;
        if (!player_wait_slot(p, idx)) return;
        size_t room = p->cap - p->fill;
        size_t take = n < room ? n : room;
        memcpy((int16_t*)p->buf[idx]->mAudioData + p->fill, s, take * sizeof *s);
        p->fill += take;
        s += take;
        n -= take;
        if (p->fill == p->cap) player_flush(p);
    }
}

static void player_close(Player* p)
{
    if (!p->q) return;
    if (p->fill && !g_preempt) player_flush(p);
    /* Returned buffers can still have samples in the device. Drain before disposal. */
    if (p->active && !g_preempt) {
        double deadline = now_s() + PLAY_TIMEOUT_S;
        OSStatus status = AudioQueueStop(p->q, false);
        UInt32 running = 1;
        while (!status && running && now_s() < deadline) {
            player_pause();
            UInt32 size = sizeof running;
            status = AudioQueueGetProperty(p->q, kAudioQueueProperty_IsRunning, &running, &size);
        }
        if (status || running) player_error("AudioQueue drain failed or timed out");
    }
    AudioQueueDispose(p->q, true);
    p->q = NULL;
    p->active = 0;
    pthread_mutex_destroy(&p->mu);
}

static int player_is_open(const Player* p) { return p && p->active; }
#else
/* ALSA through dlopen so the binary carries no build-time dependency. */
typedef struct _snd_pcm snd_pcm_t;
typedef struct {
    void* lib;
    snd_pcm_t* pcm;
    int (*snd_open)(snd_pcm_t**, const char*, int, int);
    int (*snd_set_params)(snd_pcm_t*, int, int, unsigned, unsigned, int, unsigned);
    long (*snd_writei)(snd_pcm_t*, const void*, unsigned long);
    int (*snd_prepare)(snd_pcm_t*);
    int (*snd_drop)(snd_pcm_t*);
    int (*snd_drain)(snd_pcm_t*);
    int (*snd_close)(snd_pcm_t*);
    int16_t* mem;
    size_t cap, fill;
    int active;
} Player;

static int g_preempt;
static int pump_pending(void);
static void player_stop(Player* p);

static int player_open(Player* p)
{
    memset(p, 0, sizeof *p);
    p->lib = dlopen("libasound.so.2", RTLD_NOW | RTLD_LOCAL);
    if (!p->lib) p->lib = dlopen("libasound.so", RTLD_NOW | RTLD_LOCAL);
    if (!p->lib) return 0;
    p->snd_open = (int(*)(snd_pcm_t**, const char*, int, int))(void*)dlsym(p->lib, "snd_pcm_open");
    p->snd_set_params = (int(*)(snd_pcm_t*, int, int, unsigned, unsigned, int, unsigned))(void*)dlsym(p->lib, "snd_pcm_set_params");
    p->snd_writei = (long(*)(snd_pcm_t*, const void*, unsigned long))(void*)dlsym(p->lib, "snd_pcm_writei");
    p->snd_prepare = (int(*)(snd_pcm_t*))(void*)dlsym(p->lib, "snd_pcm_prepare");
    p->snd_drop = (int(*)(snd_pcm_t*))(void*)dlsym(p->lib, "snd_pcm_drop");
    p->snd_drain = (int(*)(snd_pcm_t*))(void*)dlsym(p->lib, "snd_pcm_drain");
    p->snd_close = (int(*)(snd_pcm_t*))(void*)dlsym(p->lib, "snd_pcm_close");
    if (!p->snd_open || !p->snd_set_params || !p->snd_writei ||
        !p->snd_prepare || !p->snd_drop || !p->snd_drain || !p->snd_close)
        goto failed;
    /* SND_PCM_NONBLOCK lets us poll controls and enforce a deadline on stalled writes. */
    if (p->snd_open(&p->pcm, "default", 0, 1) < 0) goto failed;
    /* S16_LE=2, RW_INTERLEAVED=3, mono=1, rate=SR, soft_resample=1, 50 ms latency */
    if (p->snd_set_params(p->pcm, 2, 3, 1, SR, 1, 50000) < 0) {
        p->snd_close(p->pcm);
        p->pcm = NULL;
        goto failed;
    }
    p->cap = SR / 20;
    p->mem = xmalloc(p->cap * sizeof *p->mem);
    p->active = 1;
    return 1;
failed:
    dlclose(p->lib);
    p->lib = NULL;
    return 0;
}

static void player_stop(Player* p)
{
    if (!p->active || !p->pcm) return;
    if (p->snd_drop(p->pcm) < 0 || p->snd_prepare(p->pcm) < 0) {
        player_error("ALSA restart");
        p->active = 0;
    }
    p->fill = 0;
}

static void player_flush(Player* p)
{
    if (!p->active || !p->fill) return;
    size_t off = 0;
    double deadline = now_s() + PLAY_TIMEOUT_S;
    while (off < p->fill) {
        if (g_preempt) return;
        if (pump_pending()) {
            g_preempt = 1;
            return;
        }
        if (now_s() >= deadline) {
            player_error("ALSA write timeout");
            p->active = 0;
            break;
        }
        long w = p->snd_writei(p->pcm, p->mem + off, (unsigned long)(p->fill - off));
        if (w == -EAGAIN || w == -EINTR || w == 0) {
            player_pause();
            continue;
        }
        if (w < 0) {
            if ((w == -EPIPE || w == -ESTRPIPE) && p->snd_prepare(p->pcm) >= 0) {
                player_pause();
                continue;
            }
            player_error("ALSA write");
            p->active = 0;
            break;
        }
        off += (size_t)w;
        deadline = now_s() + PLAY_TIMEOUT_S;
    }
    p->fill = 0;
}

static void player_write(Player* p, const int16_t* s, size_t n)
{
    while (n && p->active) {
        if (g_preempt) return;
        size_t room = p->cap - p->fill;
        size_t take = n < room ? n : room;
        memcpy(p->mem + p->fill, s, take * sizeof *s);
        p->fill += take;
        s += take;
        n -= take;
        if (p->fill == p->cap) player_flush(p);
    }
}

static void player_close(Player* p)
{
    if (!p->lib) return;
    if (p->fill && !g_preempt) player_flush(p);
    if (p->active && !g_preempt) {
        double deadline = now_s() + PLAY_TIMEOUT_S;
        int status;
        do {
            status = p->snd_drain(p->pcm);
            if (status != -EAGAIN) break;
            player_pause();
        } while (now_s() < deadline);
        if (status < 0) player_error("ALSA drain failed or timed out");
    }
    p->snd_drop(p->pcm);
    p->snd_close(p->pcm);
    dlclose(p->lib);
    free(p->mem);
    memset(p, 0, sizeof *p);
}

static int player_is_open(const Player* p) { return p && p->active; }
#endif
#endif

/* ============================== model ============================== */
typedef struct {
    Eng* engine;
    void* weights;
    float voice[224];      /* snapshot into input 1 at the start of each utterance */
    int16_t* samples;
    size_t capacity;
    double inference;
} Model;

static void model_open(Model* m)
{
    FILE* f = fopen("model.weights", "rb");
    if (!f) die("cannot open model.weights (run python tools/extract_weights.py)");
    m->weights = xmalloc(g_weight_size);
    size_t got = fread(m->weights, 1, g_weight_size, f);
    int extra = fgetc(f);
    fclose(f);
    if (extra != EOF || !(m->engine = eng_open(m->weights, got)))
        die("invalid model.weights (run python tools/extract_weights.py)");
    if (eng_bytes(m->engine, g_fed_values[1]) != sizeof m->voice)
        die("unexpected voice dimensions");
    fprintf(stderr, "[c] %s, model.weights\n", eng_kernel(m->engine));
}

/* Snapshot the selected speaker for the next utterance. */
static int model_set_voice(Model* m, const char* name)
{
#ifdef _WIN32
    wchar_t path[MAX_PATH];
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, name, -1, path, MAX_PATH - 4))
        return 0;
    wcscat(path, L".bin");
    FILE* f = _wfopen(path, L"rb");
#else
    char path[PATH_MAX];
    if (snprintf(path, sizeof path, "%s.bin", name) >= (int)sizeof path) return 0;
    FILE* f = fopen(path, "rb");
#endif
    if (!f) return 0;
    size_t want = sizeof m->voice;
    float data[224];
    size_t got = fread(data, 1, want, f);
    int extra = fgetc(f);
    fclose(f);
    if (got != want || extra != EOF) {
        fprintf(stderr, "chotu_tts: voice %s.bin must be exactly %zu bytes\n", name, want);
        return 0;
    }
    memcpy(m->voice, data, want);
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

static size_t native_step(Model* m, const int64_t* ids, int commit, int body, float** pcm)
{
    Eng* e = m->engine;
    if (!eng_prepare(e, body)) die("invalid phoneme chunk");
    memcpy(eng_data(e, g_fed_values[0]), ids, body * sizeof *ids);
    *(int64_t*)eng_data(e, g_fed_values[2]) = commit;
    double start = now_s();
    if (!eng_run(e)) die("C inference failed");
    m->inference += now_s() - start;
    for (int i = 3; i < 12; i++) {
        int result = g_outputs[i - 2];
        int bytes = eng_bytes(e, result);
        if (bytes != eng_bytes(e, g_fed_values[i])) die("unexpected C state size");
        memcpy(eng_data(e, g_fed_values[i]), eng_data(e, result), bytes);
    }
    *pcm = eng_data(e, g_outputs[0]);
    return eng_bytes(e, g_outputs[0]) / sizeof(float);
}

static size_t model_step(Model* m, const int64_t* ids, int commit, int halo, Wav* wav, Player* play,
                         long* frames_out)
{
    float* pcm = NULL;
    size_t n = native_step(m, ids, commit, commit + halo, &pcm);
    /* one float->int16 pass, then every sink sees the same samples */
    size_t need = n + (g_rate == 1.0 ? 0 : (size_t)(n / g_rate) + 2);
    if (need > m->capacity) {
        free(m->samples);
        m->capacity = need + need / 4;
        m->samples = xmalloc(m->capacity * sizeof *m->samples);
    }
    int16_t* s16 = m->samples;
    for (size_t i = 0; i < n; i++) {
        float v = pcm[i];
        if (v > 1.0f) v = 1.0f;
        if (v < -1.0f) v = -1.0f;
        s16[i] = (int16_t)(v * 32767.0f);
    }
    int16_t* out = s16;
    size_t on = n;
    if (g_rate != 1.0) {
        out = s16 + n;
        on = resample(s16, n, out);
    }
    if (wav) wav_write(wav, out, on);
    if (play) player_write(play, out, on);
    *frames_out = (long)(n / HOP);
    return on;
}

/* ================================ main ================================ */
/* back to the initial condition model_open leaves the state tensors at */
static void model_reset(Model* m)
{
    memcpy(eng_data(m->engine, g_fed_values[1]), m->voice, sizeof m->voice);
    for (int i = 3; i < 12; i++) eng_zero(m->engine, g_fed_values[i]);
    g_phase = 0;
    m->inference = 0;
}

/* the model is English-only: refuse CJK instead of speaking nonsense */
static int is_english(const char* s)
{
    for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
        if (*p < 0xE0) continue;
        /* Common English smart quotes, dashes and ellipsis. */
        if (p[0] == 0xe2 && p[1] == 0x80 &&
            ((p[2] >= 0x90 && p[2] <= 0x9f) || p[2] == 0xa6)) {
            p += 2;
            continue;
        }
        return 0;
    }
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
    double utterance = now_s();
    model_reset(m);
    int steps = 0;
    char* ipa;
    if (!is_english(text)) {
        fprintf(stderr, "chotu_tts: English only, skipped: %s\n", text);
        if (steps_out) *steps_out = 0;
        return 0;
    }
    ipa = is_ipa ? (char*)text : text_to_ipa(text);
    int n = ipa_to_ids(ipa, ids, MAX_PHON);
    if (n < 0) {
        if (!is_ipa) free(ipa);
        if (steps_out) *steps_out = 0;
        return 0;
    }
    if (!quiet) fprintf(stderr, "[ipa] %s\n[ids] %d phonemes\n", ipa, n);
    if (!n) fprintf(stderr, "chotu_tts: no phonemes in \"%s\"\n", text);
    for (int i = 0; i < n;) {
        if (pump_pending()) {            /* @stop arrived: abandon this sentence */
            g_preempt = 1;
            break;
        }
        int limit = steps ? chunk : first_chunk;
        int commit = n - i < limit ? n - i : limit;
        int body = n - i < commit + halo ? n - i : commit + halo;
        long frames = 0;
        double ts = now_s();
        samples += model_step(m, ids + i, commit, body - commit, wav,
                              player_is_open(ply) ? ply : NULL, &frames);
        if (!quiet && !steps)
            fprintf(stderr, "[first] %.2f ms to PCM\n", (ts - utterance + m->inference) * 1000);
        if (!quiet)
            fprintf(stderr, "[step %2d] in=%2d (+%d halo) out=%ld frames  %6.2f ms\n", steps,
                    commit, body - commit, frames, (now_s() - ts) * 1000.0);
        i += commit;
        steps++;
        if (g_preempt) break;            /* @stop landed while the driver was draining */
    }
    if (player_is_open(ply) && !g_preempt) player_flush(ply);
    if (!quiet) fprintf(stderr, "[inference] %.2f ms\n", m->inference * 1000);
    if (!is_ipa) free(ipa);
    if (steps_out) *steps_out = steps;
    return samples;
}

/* every *.bin next to the exe is a voice */
static void list_voices(void)
{
#ifdef _WIN32
    WIN32_FIND_DATAW fd;
    HANDLE h = FindFirstFileW(L"*.bin", &fd);
    if (h == INVALID_HANDLE_VALUE) return;
    fprintf(stderr, "[voices]");
    do {
        if (fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY || fd.nFileSizeHigh ||
            fd.nFileSizeLow != 224 * sizeof(float)) continue;
        wchar_t* dot = wcsrchr(fd.cFileName, L'.');
        if (dot) *dot = 0;
        char name[MAX_PATH * 3];
        if (WideCharToMultiByte(CP_UTF8, 0, fd.cFileName, -1, name, sizeof name, NULL, NULL))
            fprintf(stderr, " %s", name);
    } while (FindNextFileW(h, &fd));
    FindClose(h);
    fprintf(stderr, "\n");
#else
    DIR* d = opendir(".");
    if (!d) return;
    fprintf(stderr, "[voices]");
    struct dirent* e;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l <= 4 || strcmp(e->d_name + l - 4, ".bin")) continue;
        struct stat st;
        if (stat(e->d_name, &st) || !S_ISREG(st.st_mode) || st.st_size != 224 * (long)sizeof(float))
            continue;
        fprintf(stderr, " %.*s", (int)(l - 4), e->d_name);
    }
    closedir(d);
    fprintf(stderr, "\n");
#endif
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
        if (model_set_voice(m, name)) {
            fprintf(stderr, "[cmd] voice %s\n", name);
        } else {
            fprintf(stderr, "[cmd] no %s.bin next to the exe; try @voices\n", name);
        }
        return;
    }
    if (!strncmp(a, "rate", 4)) {
        double r = atof(a + 4);
        if (!(r >= 0.5 && r <= 2.0)) {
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
    if (select((int)c + 1, &r, NULL, NULL, &tv) <= 0) return 0;   /* nothing yet */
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
        if (select((int)g_ls + 1, &r, NULL, NULL, &tv) <= 0) return 0;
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
    char* buf;
    size_t n;
    size_t cap;
    int controls_only;
    int overflow;
} Feed;

typedef struct {
    size_t samples;
    int steps;
} StreamStats;

static void feed_free(Feed* f)
{
    free(f->buf);
    f->buf = NULL;
    f->n = f->cap = 0;
}

static void feed_append(Feed* f, int c)
{
    if (f->n + 1 >= MAX_LINE_BYTES) {
        f->overflow = 1;
        return;
    }
    if (f->n + 1 >= f->cap) {
        size_t next = f->cap ? f->cap * 2 : 4096;
        f->buf = xrealloc(f->buf, next);
        f->cap = next;
    }
    f->buf[f->n++] = (char)c;
}

static int g_utt;                        /* utterance counter, file scope so it spans clients */

static void feed_byte(Feed* f, int c, Model* m, Wav* wav, Player* ply, int is_ipa, int chunk,
                      int halo, int quiet, int64_t* ids, StreamStats* stats)
{
    if (c != '\n') {
        feed_append(f, c);
        return;
    }
    while (f->n && f->buf[f->n - 1] == '\r') f->n--;
    if (f->overflow) {
        fprintf(stderr, "chotu_tts: input line exceeds %u bytes; skipped\n",
                (unsigned)(MAX_LINE_BYTES - 1));
        f->n = 0;
        f->overflow = 0;
        return;
    }
    if (!f->n) return;
    f->buf[f->n] = 0;
    if (f->controls_only && f->buf[0] != '@') {
        fprintf(stderr, "[serve] token required for speech connections\n");
        f->n = 0;
        return;
    }
    if (f->buf[0] == '@') {              /* control line, not speech */
        do_cmd(f->buf, m, ply);
        f->n = 0;
        return;
    }
    g_utt++;
    double lt = now_s();
    int st = 0;
    g_preempt = 0;
    size_t sm = say(m, wav, ply, f->buf, is_ipa, chunk, halo, quiet, ids, &st);
    if (stats) {
        stats->samples += sm;
        stats->steps += st;
    }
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
    int overflow = 0;
    for (;;) {
        char ch;
        if (recv(c, &ch, 1, 0) <= 0) return -1;
        if (ch == '\n') {
            while (n && out[n - 1] == '\r') n--;
            out[n] = 0;
            return overflow ? -2 : (int)n;
        }
        if (n < cap - 1) out[n++] = ch;
        else overflow = 1;
    }
}

/* bind+listen before the model loads, so a client can connect right away and
   just waits in the backlog instead of getting ECONNREFUSED */
static SOCKET listen_local(int port)
{
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa)) die("WSAStartup failed");
#endif
    SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
    if (ls == INVALID_SOCKET) die("socket() failed");
#ifndef _WIN32
    int yes = 1;
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
#endif
    struct sockaddr_in a;
    memset(&a, 0, sizeof a);
    a.sin_family = AF_INET;
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);      /* loopback only, not exposed */
    a.sin_port = htons((unsigned short)port);
#ifdef _WIN32
    if (bind(ls, (struct sockaddr*)&a, sizeof a) == SOCKET_ERROR) die("bind failed (port busy?)");
    if (listen(ls, SOMAXCONN) == SOCKET_ERROR) die("listen failed");
#else
    if (bind(ls, (struct sockaddr*)&a, sizeof a) < 0) die("bind failed (port busy?)");
    if (listen(ls, SOMAXCONN) < 0) die("listen failed");
#endif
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
    if (token) {                     /* a control line may bypass the token */
        char got[512];
        int first = read_line(c, got, sizeof got);
        if (first < 0 || (first == -2) ||
            (strcmp(got, token) && got[0] != '@')) {
            if (first == -2) fprintf(stderr, "[serve] token line too long\n");
            closesocket(c);
            feed_free(&fd);
            return;
        }
        if (strcmp(got, token)) {
            fd.controls_only = 1;
            do_cmd(got, m, ply);
            if (g_preempt) {
                closesocket(c);
                feed_free(&fd);
                return;
            }
        }
    }
    for (;;) {
        int n = recv(c, in, sizeof in, 0);
        if (n <= 0) break;
        for (int i = 0; i < n; i++) {
            feed_byte(&fd, in[i], m, wav, ply, is_ipa, chunk, halo, quiet, ids, NULL);
            if (g_preempt) {         /* @stop: the rest of this client is stale */
                fd.n = 0;
                closesocket(c);
                feed_free(&fd);
                return;
            }
        }
    }
    if (fd.n)                        /* client sent a last line without a newline */
        feed_byte(&fd, '\n', m, wav, ply, is_ipa, chunk, halo, quiet, ids, NULL);
    closesocket(c);
    feed_free(&fd);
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
#ifdef _WIN32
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
#else
    (void)argc;
    return NULL;                       /* POSIX argv is already UTF-8 */
#endif
}

/* Preheat resident sessions only. */
static void model_warm(Model* m, int is_ipa)
{
    if (!is_ipa) free(text_to_ipa("warm up"));
    int64_t ids[1] = {4};              /* ".": always in the vocab */
    long frames = 0;
    model_reset(m);
    model_step(m, ids, 1, 0, NULL, NULL, &frames);
}

static const char* argument(int argc, char** argv, int* i)
{
    if (++*i >= argc || !*argv[*i]) die("missing option value");
    return argv[*i];
}

static int parse_number(const char* value, int low, int high)
{
    char* end;
    long number = strtol(value, &end, 10);
    if (*end || number < low || number > high) die("option outside supported range");
    return (int)number;
}

int main(int argc, char** argv)
{
    double started = now_s();
    {
        int n2 = 0;
        char** a2 = utf8_argv(&n2);
        if (a2) {
            argc = n2;
            argv = a2;
        }
    }
    const char* text = NULL;
    const char* out = NULL;
    const char* voice = "af_heart";
    int chunk = CHUNK_DEF, halo = HALO_DEF;
    int is_ipa = 0, quiet = 0, play = 0;
    int lines = 0;
    int port = 0;
    const char* token = NULL;

    for (int i = 1; i < argc; i++) {
        const char* a = argv[i];
        if (!strcmp(a, "-o") || !strcmp(a, "--out")) out = argument(argc, argv, &i);
        else if (!strcmp(a, "-v") || !strcmp(a, "--voice")) voice = argument(argc, argv, &i);
        else if (!strcmp(a, "--chunk")) chunk = parse_number(argument(argc, argv, &i), 1, 128);
        else if (!strcmp(a, "--first-chunk")) first_chunk = parse_number(argument(argc, argv, &i), 1, 128);
        else if (!strcmp(a, "--halo")) halo = parse_number(argument(argc, argv, &i), 0, 32);
        else if (!strcmp(a, "--ipa")) is_ipa = 1;
        else if (!strcmp(a, "-q") || !strcmp(a, "--quiet")) quiet = 1;
        else if (!strcmp(a, "-p") || !strcmp(a, "--play")) play = 1;
        else if (!strcmp(a, "-i") || !strcmp(a, "--stdin-lines")) lines = 1;
        else if (!strcmp(a, "--serve")) port = parse_number(argument(argc, argv, &i), 1, 65535);
        else if (!strcmp(a, "--token")) token = argument(argc, argv, &i);
        else if (!strcmp(a, "-h") || !strcmp(a, "--help")) {
            printf("usage: chotu_tts \"text to say\" [-o out.wav] [-v af_heart] [--ipa] [-p] [-q]\n"
                   "       chotu_tts -i                  one utterance per stdin line\n"
                   "       chotu_tts --serve PORT        resident, speak every line sent\n"
                   "\n"
                   "  -o,--out FILE   24 kHz mono WAV (default out.wav, optional for resident playback and --serve)\n"
                   "  --chunk N       commit 1..128 phonemes (32)\n"
                   "  --first-chunk N first commit (up to 8 for playback/server, else chunk)\n"
                   "  --halo N        lookahead 0..32 (8)\n"
                   "  -v,--voice NAME voice vector read from <NAME>.bin (default af_heart)\n"
                   "  --ipa           treat the text as IPA, skip espeak-ng\n"
                   "  -p,--play       play it as it is generated\n"
                   "  -q,--quiet      only the final one-line summary\n"
                   "  -i              resident: one utterance per stdin line, until EOF\n"
                   "  --serve PORT    resident: speak every line a TCP client sends\n"
                   "  --token S       with --serve: first line of speech connections (controls are open)\n"
                   "no text argument: text is read from stdin\n");
            return 0;
        }
        else if (*a == '-' || text) die("unexpected argument (see --help)");
        else text = a;
    }
    if ((port && lines) || (text && (port || lines))) die("choose one input mode");
    if (!first_chunk) first_chunk = (port || play) && chunk > 8 ? 8 : chunk;
    if (!out && !port && !(lines && play)) out = "out.wav";
    SOCKET ls = port ? listen_local(port) : INVALID_SOCKET;   /* listen while the model loads */
    if (token) fprintf(stderr, "[serve] speech connections require a token, controls are open\n");

    char* owned = NULL;
    if (!lines && !port) {
        if (!text) text = owned = read_stdin();
        if (!*text) die("empty input");
    }
    path_char wav_path[PATH_BUF];
    enter_runtime_dir(out, wav_path);
    vocab_load("vocab.json");
    if (!is_ipa) espeak_load();
    int64_t* ids = xmalloc(MAX_PHON * sizeof *ids);

    Model m;
    memset(&m, 0, sizeof m);
    model_open(&m);
    if (!model_set_voice(&m, voice)) {
        fprintf(stderr, "chotu_tts: cannot load voice %s.bin\n", voice);
        list_voices();
        exit(1);
    }
    if (!quiet) list_voices();

    Wav file;
    Wav* wav = out ? &file : NULL;
    if (wav) wav_open(wav, wav_path);

    Player ply;
    memset(&ply, 0, sizeof ply);
    if (play && !player_open(&ply)) {
        fprintf(stderr, "chotu_tts: no audio output device, --play ignored\n");
        play = 0;
    }

    if (port || lines) model_warm(&m, is_ipa);
    double t0 = now_s(), c0 = proc_cpu_s();
    if (!quiet) fprintf(stderr, "[startup] %.2f ms\n", (t0 - started) * 1000);
    int n_steps = 0;
    size_t total_samples = 0;
    if (port) {
        serve(ls, &m, wav, &ply, token, is_ipa, chunk, halo, quiet, ids);
    } else if (lines) {
        Feed fd = {0};
        StreamStats stats = {0};
        int c;
        while ((c = fgetc(stdin)) != EOF)
            feed_byte(&fd, c, &m, wav, &ply, is_ipa, chunk, halo, quiet, ids, &stats);
        if (ferror(stdin)) die("stdin read failed");
        if (fd.n) feed_byte(&fd, '\n', &m, wav, &ply, is_ipa, chunk, halo, quiet, ids, &stats);
        feed_free(&fd);
        total_samples = stats.samples;
        n_steps = stats.steps;
    } else {
        int st = 0;
        total_samples = say(&m, wav, &ply, text, is_ipa, chunk, halo, quiet, ids, &st);
        n_steps = st;
    }
    double wall = now_s() - t0;
    double cpu = proc_cpu_s() - c0;
    double sec = total_samples / (double)SR;
    if (wav) wav_close(wav);

    if (cpu <= 0.0) cpu = wall;
    fprintf(stderr,
            "[done] %s  %d steps  %.2fs audio  %.1fms cpu / %.1fms wall  RTF %.4f  speed %.0fx\n",
            out ? out : "playback", n_steps, sec, cpu * 1000.0, wall * 1000.0,
            sec ? cpu / sec : 0, cpu ? sec / cpu : 0);
    player_close(&ply);                /* let the tail finish instead of cutting it */
    if (play && !quiet && !playback_failed && total_samples && !g_preempt)
        fprintf(stderr, "[play] drained\n");
    free(owned);
    free(m.samples);
    eng_close(m.engine);
    free(m.weights);
    free(ids);
    return playback_failed ? 1 : 0;
}
