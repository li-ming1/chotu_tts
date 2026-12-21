/* Hand-written kernels for the Chotu-TTS graph.  See include/engine.h for the
 * plan ABI and tools/onnx2c.py for how the plan is produced.
 *
 */
#if defined(__linux__)
#define _GNU_SOURCE
#elif defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#include "engine.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <malloc.h>
#include <windows.h>
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
#endif

/* AArch64 (Apple Silicon and arm64 Linux) always has Advanced SIMD. */
#if (defined(__aarch64__) || defined(__arm64__)) && !defined(CHOTU_NO_SIMD)
#include <arm_neon.h>
#define CHOTU_NEON 1
#if defined(__clang__) || (defined(__GNUC__) && __GNUC__ >= 10)
#define CHOTU_NEON_DOT 1
#define NEON_DOT_FN __attribute__((target("arch=armv8.2-a+dotprod")))
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
static int HAS_DOTPROD(void)
{
#if defined(__APPLE__)
    int v = 0;
    size_t sz = sizeof v;
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &v, &sz, NULL, 0)) return 0;
    return v != 0;
#elif defined(__linux__)
    return (getauxval(AT_HWCAP) & (1UL << 20)) != 0; /* HWCAP_ASIMDDP */
#else
    return 0;
#endif
}
#endif
#endif

#ifndef _WIN32
static void* eng_alloc(size_t n)
{
    void* p = NULL;
    return posix_memalign(&p, 64, n ? n : 1) ? NULL : p;
}
#define _aligned_malloc(n, align) ((void)(align), eng_alloc(n))
#define _aligned_free(p) free(p)
#endif

#ifdef CHOTU_PROFILE
static unsigned long long prof_t[128], prof_n[128];
static int prof_on = -1;
static double prof_freq;
#ifdef _WIN32
static double prof_now(void)
{
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart;
}
static void prof_set_freq(void)
{
    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    prof_freq = (double)f.QuadPart;
}
#else
static double prof_now(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e9 + (double)ts.tv_nsec;
}
static void prof_set_freq(void)
{
    prof_freq = 1e9;
}
#endif
#endif

/* Keep the rest of the executable runnable on machines without AVX2. */
#if defined(__GNUC__) && !defined(CHOTU_NO_SIMD) && (defined(__x86_64__) || defined(__i386__))
#include <cpuid.h>
#include <immintrin.h>
#define AVX2_FN __attribute__((target("avx2,fma")))
static int HAS_AVX2(void)
{
    unsigned a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d)) return 0;
    const unsigned required = (1u << 27) | (1u << 28) | (1u << 12); /* OSXSAVE, AVX, FMA */
    if ((c & required) != required) return 0;
    unsigned xcr0_lo, xcr0_hi;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    (void)xcr0_hi;
    if ((xcr0_lo & 6u) != 6u) return 0; /* OS enables XMM and YMM state */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    return (b & (1u << 5)) != 0; /* AVX2 */
}
#if !defined(__clang__) && __GNUC__ >= 12
#define VNNI_FN __attribute__((target("avx2,fma,avxvnni")))
static int HAS_VNNI(void)
{
    unsigned a, b, c, d;
    if (!HAS_AVX2() || !__get_cpuid_count(7, 1, &a, &b, &c, &d)) return 0;
    return (a & (1u << 4)) != 0; /* AVX-VNNI */
}
#endif
#elif defined(_MSC_VER) && defined(_M_X64)
#include <immintrin.h>
#ifdef PF_AVX2_INSTRUCTIONS_AVAILABLE
#define AVX2_FN __declspec(noinline)
static int HAS_AVX2(void)
{
    int cpu[4];
    __cpuid(cpu, 1);
    return (cpu[2] & (1 << 12)) && IsProcessorFeaturePresent(PF_AVX2_INSTRUCTIONS_AVAILABLE);
}
#endif
#endif

#ifdef _WIN32
typedef LONG eng_atomic_t;
#else
typedef int eng_atomic_t;
#endif

typedef void (*EngJob)(void* ctx, int tid, int nt);
typedef struct {
    int softmax_node, mul_node, add_node;
    int x_val, mask_val, out_val;
    int full, qk_node, q_val, k_val, v_val;
    float scale;
    float* out;
    size_t out_cap;
} AttnPlan;

typedef struct {
    int mul2_node, sig_node, mul1_node;
    int gate_val, up_val, out_val;
    int cols; /* >0: packed gate|up source; 0: separate tensors */
} SwiPlan;

typedef struct {
    int cast_node, mul_node, add_node;
    int scale_val, bias_val, out_val;
    float* out;
    size_t out_cap;
} ProjPlan;

#define ENG_MAX_THREADS 16
#ifdef _WIN32
typedef struct {
    Eng* e;
    int idx;
    LONG seen;
} EngWorker;
#else
typedef struct {
    Eng* e;
    int idx;
} EngWorker;
#endif

struct Eng {
    void** d;      /* per-value pointer: weight blob or pool */
    char* pool;
    ValueDef* values;
    void** overflow;
    int* capacity;
    int avx2;
    int fuse;
    int error;
    int nthreads;
    int dotprod;
    float* pad_b;
    size_t pad_b_cap;
#ifdef VNNI_FN
    int vnni;
    signed char** vnni_w;
    int32_t** vnni_kc;
#endif
#ifdef CHOTU_NEON_DOT
    uint8_t** neon_w;
    int32_t** neon_kc;
#endif
#ifdef _WIN32
    HANDLE wake[ENG_MAX_THREADS - 1];
    HANDLE threads[ENG_MAX_THREADS - 1];
    EngWorker workers[ENG_MAX_THREADS - 1];
    EngJob job;
    void* job_ctx;
    volatile eng_atomic_t gen;
    volatile eng_atomic_t sleepers;
    volatile eng_atomic_t ack;
    volatile eng_atomic_t stop;
    volatile eng_atomic_t active;
#else
    pthread_mutex_t mu;
    pthread_cond_t cv_work;
    pthread_cond_t cv_done;
    pthread_t threads[ENG_MAX_THREADS - 1];
    EngWorker workers[ENG_MAX_THREADS - 1];
    EngJob job;
    void* job_ctx;
    unsigned long gen;
    int ack;
    int stop;
    int active;
#endif
    unsigned char* skip;
    int* attn_at;
    int* swiglu_at;
    int* proj_at;
    int n_attn;
    int n_swiglu;
    int n_proj;
    AttnPlan attn[16];
    SwiPlan swiglu[16];
    ProjPlan proj[16];
};

#define D(idx) (e->d[(idx)])

#ifdef _WIN32
static DWORD WINAPI eng_thread_main(LPVOID arg)
{
    EngWorker* w = (EngWorker*)arg;
    Eng* e = w->e;
    int idx = w->idx;
    for (;;) {
        LONG seen = w->seen;
        if (e->gen == seen) {
            for (int i = 0; i < 4096 && e->gen == seen; i++) YieldProcessor();
            if (e->gen == seen) {
                InterlockedIncrement(&e->sleepers);
                MemoryBarrier();
                if (e->gen == seen) WaitForSingleObject(e->wake[idx - 1], INFINITE);
                InterlockedDecrement(&e->sleepers);
                continue;
            }
        }
        MemoryBarrier();
        w->seen = e->gen;
        if (e->stop) return 0;
        int nt = (int)e->active;
        if (idx < nt) {
            EngJob job = e->job;
            job(e->job_ctx, idx, nt);
        }
        InterlockedIncrement(&e->ack);
    }
}

static void eng_threads_init(Eng* e)
{
    e->nthreads = 1;
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    int maxw = (int)si.dwNumberOfProcessors;
    if (maxw > ENG_MAX_THREADS) maxw = ENG_MAX_THREADS;
    int want = maxw > 4 ? 4 : maxw;
    const char* limit_env = getenv("CHOTU_ENGINE_THREADS");
    if (limit_env) {
        int limit = atoi(limit_env);
        if (limit < 1) limit = 1;
        want = limit < maxw ? limit : maxw;
    }
    for (int i = 0; i + 1 < want; i++) {
        e->wake[i] = CreateEventA(NULL, FALSE, FALSE, NULL);
        if (!e->wake[i]) break;
        e->workers[i].e = e;
        e->workers[i].idx = i + 1;
        e->workers[i].seen = 0;
        e->threads[i] = CreateThread(NULL, 0, eng_thread_main, &e->workers[i], 0, NULL);
        if (!e->threads[i]) break;
        e->nthreads++;
    }
}

static void eng_threads_close(Eng* e)
{
    if (e->nthreads > 1) {
        InterlockedExchange(&e->stop, 1);
        InterlockedIncrement(&e->gen);
        for (int i = 0; i < e->nthreads - 1; i++) SetEvent(e->wake[i]);
        WaitForMultipleObjects((DWORD)(e->nthreads - 1), e->threads, TRUE, INFINITE);
    }
    for (int i = 0; i < ENG_MAX_THREADS - 1; i++) {
        if (e->threads[i]) CloseHandle(e->threads[i]);
        if (e->wake[i]) CloseHandle(e->wake[i]);
        e->threads[i] = NULL;
        e->wake[i] = NULL;
    }
    e->nthreads = 0;
}
#else
static void* eng_thread_main(void* arg)
{
    EngWorker* w = (EngWorker*)arg;
    Eng* e = w->e;
    int idx = w->idx;
    unsigned long seen = 0;
    pthread_mutex_lock(&e->mu);
    for (;;) {
        while (!e->stop && e->gen == seen)
            pthread_cond_wait(&e->cv_work, &e->mu);
        if (e->stop) break;
        seen = e->gen;
        int nt = e->active;
        EngJob job = e->job;
        void* ctx = e->job_ctx;
        pthread_mutex_unlock(&e->mu);
        if (idx < nt) job(ctx, idx, nt);
        pthread_mutex_lock(&e->mu);
        if (++e->ack == e->nthreads - 1) pthread_cond_signal(&e->cv_done);
    }
    pthread_mutex_unlock(&e->mu);
    return NULL;
}

static void eng_threads_init(Eng* e)
{
    e->nthreads = 1;
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    int maxw = n > 0 && n < ENG_MAX_THREADS ? (int)n : ENG_MAX_THREADS;
    int want = maxw > 4 ? 4 : maxw;
    const char* limit_env = getenv("CHOTU_ENGINE_THREADS");
    if (limit_env) {
        int limit = atoi(limit_env);
        if (limit < 1) limit = 1;
        want = limit < maxw ? limit : maxw;
    }
    if (want <= 1) return;
    if (pthread_mutex_init(&e->mu, NULL) || pthread_cond_init(&e->cv_work, NULL)) return;
    if (pthread_cond_init(&e->cv_done, NULL)) {
        pthread_cond_destroy(&e->cv_work);
        pthread_mutex_destroy(&e->mu);
        return;
    }
    e->gen = 0;
    e->ack = 0;
    e->stop = 0;
    e->active = 1;
    for (int i = 0; i + 1 < want; i++) {
        e->workers[i].e = e;
        e->workers[i].idx = i + 1;
        if (pthread_create(&e->threads[i], NULL, eng_thread_main, &e->workers[i]) != 0) break;
        e->nthreads++;
    }
    if (e->nthreads == 1) {
        pthread_cond_destroy(&e->cv_done);
        pthread_cond_destroy(&e->cv_work);
        pthread_mutex_destroy(&e->mu);
    }
}

static void eng_threads_close(Eng* e)
{
    if (e->nthreads > 1) {
        pthread_mutex_lock(&e->mu);
        e->stop = 1;
        pthread_cond_broadcast(&e->cv_work);
        pthread_mutex_unlock(&e->mu);
        for (int i = 0; i < e->nthreads - 1; i++) pthread_join(e->threads[i], NULL);
        pthread_cond_destroy(&e->cv_done);
        pthread_cond_destroy(&e->cv_work);
        pthread_mutex_destroy(&e->mu);
    }
    e->nthreads = 0;
}
#endif

static int eng_parallel(Eng* e, EngJob job, void* ctx, int want)
{
#ifdef _WIN32
    if (e->nthreads > 1) {
        int nt = want;
        if (nt > e->nthreads) nt = e->nthreads;
        if (nt > 1) {
            e->job = job;
            e->job_ctx = ctx;
            InterlockedExchange(&e->ack, 0);
            InterlockedExchange(&e->active, nt);
            InterlockedIncrement(&e->gen);
            MemoryBarrier();
            if (InterlockedCompareExchange(&e->sleepers, 0, 0) > 0) {
                for (int i = 0; i < e->nthreads - 1; i++) SetEvent(e->wake[i]);
            }
            job(ctx, 0, nt);
            while (InterlockedCompareExchange(&e->ack, 0, 0) != e->nthreads - 1)
                YieldProcessor();
            return nt;
        }
    }
#else
    if (e->nthreads > 1) {
        int nt = want;
        if (nt > e->nthreads) nt = e->nthreads;
        if (nt > 1) {
            pthread_mutex_lock(&e->mu);
            e->job = job;
            e->job_ctx = ctx;
            e->active = nt;
            e->ack = 0;
            e->gen++;
            pthread_cond_broadcast(&e->cv_work);
            pthread_mutex_unlock(&e->mu);
            job(ctx, 0, nt);
            pthread_mutex_lock(&e->mu);
            while (e->ack != e->nthreads - 1) pthread_cond_wait(&e->cv_done, &e->mu);
            pthread_mutex_unlock(&e->mu);
            return nt;
        }
    }
#endif
    job(ctx, 0, 1);
    return 1;
}

/* ---- shape helpers ---------------------------------------------------- */

static int vcount(const ValueDef* v)
{
    int n = 1;
    for (int i = 0; i < v->rank; i++) n *= v->dims[i];
    return n;
}

static int vesz(const ValueDef* v)
{
    static const int widths[] = {4, 2, 4, 8, 1, 1};
    return widths[v->dtype];
}

static void istrides(const int* dims, int rank, int* st)
{
    int a = 1;
    for (int i = rank - 1; i >= 0; i--) { st[i] = a; a *= dims[i]; }
}

/* element strides of an operand whose shape broadcasts against orank */
static void ostrides(const ValueDef* v, int orank, int* st)
{
    for (int d = 0; d < orank; d++) {
        int vd = d - (orank - v->rank);
        if (vd < 0) { st[d] = 0; continue; }
        if (v->dims[vd] <= 1) { st[d] = 0; continue; } /* broadcast axis */
        int s = 1;
        for (int k = vd + 1; k < v->rank; k++) s *= v->dims[k];
        st[d] = s;
    }
}

/* ---- elementwise ------------------------------------------------------ */

#ifdef CHOTU_NEON
static inline float32x4_t arith4_neon(float32x4_t a, float32x4_t b, int op)
{
    switch (op) {
    case OP_ADD: return vaddq_f32(a, b);
    case OP_SUB: return vsubq_f32(a, b);
    case OP_MUL: return vmulq_f32(a, b);
    default: return vdivq_f32(a, b);
    }
}

/* One contiguous F32 arithmetic run; sa/sb select scalar broadcast. */
static void arith_neon(const float* A, int sa, const float* B, int sb,
                       float* O, int n, int op)
{
    if (n <= 0) return;
    int i = 0;
    float a0 = A[0], b0 = B[0];
    if (op == OP_POW && !sb && b0 == 2.0f) {
        float32x4_t av = vdupq_n_f32(a0);
        for (; i + 4 <= n; i += 4) {
            float32x4_t a = sa ? vld1q_f32(A + i) : av;
            vst1q_f32(O + i, vmulq_f32(a, a));
        }
        for (; i < n; i++) {
            float a = sa ? A[i] : a0;
            O[i] = a * a;
        }
        return;
    }
    if (op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV) {
        float32x4_t av = vdupq_n_f32(a0), bv = vdupq_n_f32(b0);
        for (; i + 4 <= n; i += 4) {
            float32x4_t a = sa ? vld1q_f32(A + i) : av;
            float32x4_t b = sb ? vld1q_f32(B + i) : bv;
            vst1q_f32(O + i, arith4_neon(a, b, op));
        }
    }
    for (; i < n; i++) {
        float a = sa ? A[i] : a0, b = sb ? B[i] : b0;
        switch (op) {
        case OP_ADD: O[i] = a + b; break;
        case OP_SUB: O[i] = a - b; break;
        case OP_MUL: O[i] = a * b; break;
        case OP_DIV: O[i] = a / b; break;
        case OP_POW: O[i] = powf(a, b); break;
        case OP_MOD: O[i] = fmodf(a, b); break;
        default: abort();
        }
    }
}

typedef struct {
    const float *A, *B;
    float* O;
    int n, op, sa, sb;
} ArithNeonJob;

static void arith_neon_job(void* p, int tid, int nt)
{
    ArithNeonJob* j = (ArithNeonJob*)p;
    int lo = (j->n * tid / nt) & ~3;
    int hi = tid + 1 == nt ? j->n : ((j->n * (tid + 1) / nt) & ~3);
    if (lo >= hi) return;
    arith_neon(j->A + (j->sa ? lo : 0), j->sa,
               j->B + (j->sb ? lo : 0), j->sb,
               j->O + lo, hi - lo, j->op);
}

typedef struct {
    const float *A, *B;
    float* O;
    int last, run, outer, op;
    int sa[6], sb[6], od[6];
} ArithNeonOuterJob;

static void arith_neon_outer_job(void* p, int tid, int nt)
{
    ArithNeonOuterJob* j = (ArithNeonOuterJob*)p;
    int lo = j->outer * tid / nt, hi = j->outer * (tid + 1) / nt;
    if (lo >= hi) return;
    int ia[6] = {0};
    int64_t oa = 0, ob = 0;
    int rem = lo;
    for (int d = j->last - 1; d >= 0; d--) {
        int c = rem % j->od[d];
        rem /= j->od[d];
        ia[d] = c;
        oa += (int64_t)c * j->sa[d];
        ob += (int64_t)c * j->sb[d];
    }
    for (int b = lo; b < hi; b++) {
        arith_neon(j->A + oa, j->sa[j->last] ? 1 : 0,
                   j->B + ob, j->sb[j->last] ? 1 : 0,
                   j->O + (size_t)b * j->run, j->run, j->op);
        for (int d = j->last - 1; d >= 0; d--) {
            ia[d]++;
            oa += j->sa[d];
            ob += j->sb[d];
            if (ia[d] < j->od[d]) break;
            oa -= (int64_t)j->sa[d] * j->od[d];
            ob -= (int64_t)j->sb[d] * j->od[d];
            ia[d] = 0;
        }
    }
}

typedef struct {
    const float *full, *block;
    float* O;
    int nblocks, width, op;
} ArithNeonBlockJob;

static void arith_neon_block_job(void* p, int tid, int nt)
{
    ArithNeonBlockJob* j = (ArithNeonBlockJob*)p;
    int lo = j->nblocks * tid / nt, hi = j->nblocks * (tid + 1) / nt;
    for (int b = lo; b < hi; b++) {
        int i = b * j->width;
        arith_neon(j->full + i, 1, j->block, 1, j->O + i, j->width, j->op);
    }
}
#endif

#ifdef AVX2_FN
static AVX2_FN __m256 arith8(__m256 a, __m256 b, int op)
{
    switch (op) {
    case OP_ADD: return _mm256_add_ps(a, b);
    case OP_SUB: return _mm256_sub_ps(a, b);
    case OP_MUL: return _mm256_mul_ps(a, b);
    default: return _mm256_div_ps(a, b);
    }
}

/* One row of elementwise arithmetic; sa/sb are 1 for a contiguous row
 * or 0 for a broadcast scalar. */
static AVX2_FN void arith_run(const float* A, int sa, const float* B, int sb,
                              float* O, int n, int op)
{
    int i = 0;
    if (op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV) {
        for (; i + 8 <= n; i += 8) {
            __m256 a = sa ? _mm256_loadu_ps(A + i) : _mm256_set1_ps(A[0]);
            __m256 b = sb ? _mm256_loadu_ps(B + i) : _mm256_set1_ps(B[0]);
            _mm256_storeu_ps(O + i, arith8(a, b, op));
        }
    }
    for (; i < n; i++) {
        float a = sa ? A[i] : A[0], b = sb ? B[i] : B[0];
        switch (op) {
        case OP_ADD: O[i] = a + b; break;
        case OP_SUB: O[i] = a - b; break;
        case OP_MUL: O[i] = a * b; break;
        case OP_DIV: O[i] = a / b; break;
        case OP_POW: O[i] = powf(a, b); break;
        case OP_MOD: O[i] = fmodf(a, b); break;
        default: abort();
        }
    }
}

typedef struct {
    const float *A, *B;
    float* O;
    int n, op, sa, sb;
} ArithJob;

static void arith_job(void* p, int tid, int nt)
{
    ArithJob* j = (ArithJob*)p;
    int lo = j->n * tid / nt, hi = j->n * (tid + 1) / nt;
    if (lo < hi)
        arith_run(j->A + (j->sa ? lo : 0), j->sa, j->B + (j->sb ? lo : 0),
                  j->sb, j->O + lo, hi - lo, j->op);
}

typedef struct {
    const float *A, *B;
    float* O;
    int orank, last, run, outer, op;
    int sa[6], sb[6], od[6];
} ArithOuterJob;

static void arith_outer_job(void* p, int tid, int nt)
{
    ArithOuterJob* j = (ArithOuterJob*)p;
    int lo = j->outer * tid / nt, hi = j->outer * (tid + 1) / nt;
    if (lo >= hi) return;
    int ia[6] = {0};
    int64_t oa = 0, ob = 0;
    int rem = lo;
    for (int d = j->last - 1; d >= 0; d--) {
        int c = rem % j->od[d];
        rem /= j->od[d];
        ia[d] = c;
        oa += (int64_t)c * j->sa[d];
        ob += (int64_t)c * j->sb[d];
    }
    for (int b = lo; b < hi; b++) {
        arith_run(j->A + oa, j->sa[j->last] ? 1 : 0,
                  j->B + ob, j->sb[j->last] ? 1 : 0,
                  j->O + (size_t)b * j->run, j->run, j->op);
        for (int d = j->last - 1; d >= 0; d--) {
            ia[d]++;
            oa += j->sa[d];
            ob += j->sb[d];
            if (ia[d] < j->od[d]) break;
            oa -= (int64_t)j->sa[d] * j->od[d];
            ob -= (int64_t)j->sb[d] * j->od[d];
            ia[d] = 0;
        }
    }
}

typedef struct {
    const float *full, *block;
    float* O;
    int nblocks, width, op;
} ArithBlockJob;

static void arith_block_job(void* p, int tid, int nt)
{
    ArithBlockJob* j = (ArithBlockJob*)p;
    int lo = j->nblocks * tid / nt, hi = j->nblocks * (tid + 1) / nt;
    for (int b = lo; b < hi; b++) {
        int i = b * j->width;
        arith_run(j->full + i, 1, j->block, 1, j->O + i, j->width, j->op);
    }
}
#endif

/* Binary arithmetic on F32 / I64 / I32 with numpy broadcasting. */
static void k_arith(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    const ValueDef* va = &e->values[n->in[0]];
    const ValueDef* vb = &e->values[n->in[1]];
    int orank = vo->rank, od[6], sa[6], sb[6];
    for (int i = 0; i < orank; i++) od[i] = vo->dims[i];
    ostrides(va, orank, sa);
    ostrides(vb, orank, sb);

    int no = vcount(vo), nav = vcount(va), nbv = vcount(vb);
    int op = n->op;

    if (vo->dtype == DT_F32) {
        const float* A = D(n->in[0]);
        const float* B = D(n->in[1]);
        float* O = D(n->out[0]);
        /* Biases, masks and rotation tables repeat across leading axes. */
        if (no && (op == OP_ADD || op == OP_MUL) && (nav == no || nbv == no)) {
            const float* full = nav == no ? A : B;
            const float* block = nav == no ? B : A;
            int width = nav == no ? nbv : nav;
            const int* stride = nav == no ? sb : sa;
            int contiguous = 1;
            for (int d = orank - 1; d >= 0 && contiguous < width; d--) {
                if (od[d] != 1 && stride[d] != contiguous) break;
                contiguous *= od[d];
            }
            if (width > 1 && contiguous == width) {
#ifdef AVX2_FN
                if (e->avx2 && no >= 32768) {
                    ArithBlockJob j = {full, block, O, no / width, width, op};
                    int want = (no + 24575) / 24576;
                    eng_parallel(e, arith_block_job, &j, want);
                    return;
                }
#endif
#ifdef CHOTU_NEON
                if (no >= 32768) {
                    ArithNeonBlockJob j = {full, block, O, no / width, width, op};
                    int want = (no + 24575) / 24576;
                    eng_parallel(e, arith_neon_block_job, &j, want);
                    return;
                }
#endif
                for (int i = 0; i < no; i += width) {
#ifdef AVX2_FN
                    if (e->avx2) {
                        arith_run(full + i, 1, block, 1, O + i, width, op);
                        continue;
                    }
#endif
#ifdef CHOTU_NEON
                    arith_neon(full + i, 1, block, 1, O + i, width, op);
                    continue;
#endif
                    if (op == OP_ADD) {
                        for (int j = 0; j < width; j++) O[i+j] = full[i+j] + block[j];
                    } else {
                        for (int j = 0; j < width; j++) O[i+j] = full[i+j] * block[j];
                    }
                }
                return;
            }
        }
#ifdef AVX2_FN
        if (e->avx2 && (op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV)) {
            if (!no) return;
            int want = (no + 24575) / 24576;
            if (nav == 1) {
                if (no >= 32768) {
                    ArithJob j = {A, B, O, no, op, 0, 1};
                    eng_parallel(e, arith_job, &j, want);
                } else {
                    arith_run(A, 0, B, 1, O, no, op);
                }
            } else if (nbv == 1) {
                if (no >= 32768) {
                    ArithJob j = {A, B, O, no, op, 1, 0};
                    eng_parallel(e, arith_job, &j, want);
                } else {
                    arith_run(A, 1, B, 0, O, no, op);
                }
            } else if (nav == no && nbv == no) {
                if (no >= 32768) {
                    ArithJob j = {A, B, O, no, op, 1, 1};
                    eng_parallel(e, arith_job, &j, want);
                } else {
                    arith_run(A, 1, B, 1, O, no, op);
                }
            } else {
                int last = orank - 1, run = od[last], outer = no / run;
#ifdef AVX2_FN
                if (e->avx2 && no >= 32768 && outer >= 4) {
                    ArithOuterJob aj = {A, B, O, orank, last, run, outer, op, {0}, {0}, {0}};
                    for (int d = 0; d < orank; d++) {
                        aj.sa[d] = sa[d];
                        aj.sb[d] = sb[d];
                        aj.od[d] = od[d];
                    }
                    int want = (no + 24575) / 24576;
                    eng_parallel(e, arith_outer_job, &aj, want);
                    return;
                }
#endif
                int64_t ia[6] = {0}, oa = 0, ob = 0;
                for (int blk = 0; blk < outer; blk++) {
                    arith_run(A + oa, sa[last] ? 1 : 0, B + ob, sb[last] ? 1 : 0,
                              O + (size_t)blk * run, run, op);
                    for (int d = last - 1; d >= 0; d--) {
                        ia[d]++; oa += sa[d]; ob += sb[d];
                        if (ia[d] < od[d]) break;
                        oa -= (int64_t)sa[d] * od[d];
                        ob -= (int64_t)sb[d] * od[d];
                        ia[d] = 0;
                    }
                }
            }
            return;
        }
#endif
#ifdef CHOTU_NEON
        if (no > 0) {
            int basic = op == OP_ADD || op == OP_SUB || op == OP_MUL || op == OP_DIV;
            int pow2 = op == OP_POW && nbv == 1 && nav == no && B[0] == 2.0f;
            if (basic || pow2) {
                if ((nav == no && nbv == no) || (nav == 1 && nbv == no) || (nav == no && nbv == 1)) {
                    int va = nav == no, vb = nbv == no;
                    ArithNeonJob j = {A, B, O, no, op, va, vb};
                    if (no >= 32768) {
                        int want = (no + 24575) / 24576;
                        eng_parallel(e, arith_neon_job, &j, want);
                    } else {
                        arith_neon(A, va, B, vb, O, no, op);
                    }
                    return;
                }
                if (basic) {
                    int last = orank - 1;
                    int run = od[last], outer = no / run;
                    if (no >= 32768 && outer >= 2 && run >= 4) {
                        ArithNeonOuterJob j = {A, B, O, last, run, outer, op, {0}, {0}, {0}};
                        for (int d = 0; d < orank; d++) {
                            j.sa[d] = sa[d];
                            j.sb[d] = sb[d];
                            j.od[d] = od[d];
                        }
                        int want = (no + 24575) / 24576;
                        eng_parallel(e, arith_neon_outer_job, &j, want);
                        return;
                    }
                    int64_t ia[6] = {0}, oa = 0, ob = 0;
                    for (int blk = 0; blk < outer; blk++) {
                        arith_neon(A + oa, sa[last] ? 1 : 0, B + ob, sb[last] ? 1 : 0,
                                   O + (size_t)blk * run, run, op);
                        for (int d = last - 1; d >= 0; d--) {
                            ia[d]++; oa += sa[d]; ob += sb[d];
                            if (ia[d] < od[d]) break;
                            oa -= (int64_t)sa[d] * od[d];
                            ob -= (int64_t)sb[d] * od[d];
                            ia[d] = 0;
                        }
                    }
                }
                return;
            }
        }
#endif
        if (nav == 1) {
            float a = A[0];
            for (int i = 0; i < no; i++) {
                float b = B[i];
                switch (op) {
                case OP_ADD: O[i] = a + b; break;
                case OP_SUB: O[i] = a - b; break;
                case OP_MUL: O[i] = a * b; break;
                case OP_DIV: O[i] = a / b; break;
                case OP_POW: O[i] = powf(a, b); break;
                case OP_MOD: O[i] = fmodf(a, b); break;
                default: abort();
                }
            }
        } else if (nbv == 1) {
            float b = B[0];
            if (op == OP_POW && b == 2.0f) {
                for (int i = 0; i < no; i++) O[i] = A[i] * A[i];
                return;
            }
            for (int i = 0; i < no; i++) {
                float a = A[i];
                switch (op) {
                case OP_ADD: O[i] = a + b; break;
                case OP_SUB: O[i] = a - b; break;
                case OP_MUL: O[i] = a * b; break;
                case OP_DIV: O[i] = a / b; break;
                case OP_POW: O[i] = powf(a, b); break;
                case OP_MOD: O[i] = fmodf(a, b); break;
                default: abort();
                }
            }
        } else if (nav == no && nbv == no) {
            for (int i = 0; i < no; i++) {
                float a = A[i], b = B[i];
                switch (op) {
                case OP_ADD: O[i] = a + b; break;
                case OP_SUB: O[i] = a - b; break;
                case OP_MUL: O[i] = a * b; break;
                case OP_DIV: O[i] = a / b; break;
                case OP_POW: O[i] = powf(a, b); break;
                case OP_MOD: O[i] = fmodf(a, b); break;
                default: abort();
                }
            }
        } else {
            int64_t ia[6] = {0}, oa = 0, ob = 0;
            for (int i = 0; i < no; i++) {
                float a = A[oa], b = B[ob];
                switch (op) {
                case OP_ADD: O[i] = a + b; break;
                case OP_SUB: O[i] = a - b; break;
                case OP_MUL: O[i] = a * b; break;
                case OP_DIV: O[i] = a / b; break;
                case OP_POW: O[i] = powf(a, b); break;
                case OP_MOD: O[i] = fmodf(a, b); break;
                default: abort();
                }
                for (int d2 = orank - 1; d2 >= 0; d2--) {
                    ia[d2]++; oa += sa[d2]; ob += sb[d2];
                    if (ia[d2] < od[d2]) break;
                    oa -= (int64_t)sa[d2] * od[d2];
                    ob -= (int64_t)sb[d2] * od[d2];
                    ia[d2] = 0;
                }
            }
        }
    } else if (vo->dtype == DT_I64) {
        const int64_t* A = D(n->in[0]);
        const int64_t* B = D(n->in[1]);
        int64_t* O = D(n->out[0]);
        /* ONNX Mod with fmod=0: the remainder follows the sign of the divisor */
#define IMOD(x, y) ((x) % (y) + ((((x) % (y)) != 0 && (((x) % (y)) < 0) != ((y) < 0)) ? (y) : 0))
        int64_t ia[6] = {0}, oa = 0, ob = 0;
        for (int i = 0; i < no; i++) {
            int64_t a = A[oa], b = B[ob];
            switch (op) {
            case OP_ADD: O[i] = a + b; break;
            case OP_SUB: O[i] = a - b; break;
            case OP_MUL: O[i] = a * b; break;
            case OP_DIV: O[i] = a / b; break;
            case OP_MOD: O[i] = IMOD(a, b); break;
            default: abort();
            }
            for (int d2 = orank - 1; d2 >= 0; d2--) {
                ia[d2]++; oa += sa[d2]; ob += sb[d2];
                if (ia[d2] < od[d2]) break;
                oa -= (int64_t)sa[d2] * od[d2];
                ob -= (int64_t)sb[d2] * od[d2];
                ia[d2] = 0;
            }
        }
#undef IMOD
    } else {
        abort(); /* no other dtypes reach binary arith in this graph */
    }
}

/* comparisons and And -> DT_BOOL */
static void k_cmp(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    const ValueDef* va = &e->values[n->in[0]];
    const ValueDef* vb = &e->values[n->in[1]];
    int orank = vo->rank, od[6], sa[6], sb[6];
    for (int i = 0; i < orank; i++) od[i] = vo->dims[i];
    ostrides(va, orank, sa);
    ostrides(vb, orank, sb);
    int no = vcount(vo), nav = vcount(va), nbv = vcount(vb);
    const int64_t* A = D(n->in[0]);
    const int64_t* B = D(n->in[1]);
    int8_t* O = D(n->out[0]);
    int op = n->op;

/* operands can be F32 (comparisons on activations) or int/bool (masks), so
 * load through the declared dtype instead of assuming int64 */
#define LOADV(v, p, idx)                                                   \
    ((v)->dtype == DT_F32   ? (double)((const float*)(p))[(idx)]           \
     : (v)->dtype == DT_I64 ? (double)((const int64_t*)(p))[(idx)]         \
     : (v)->dtype == DT_I32 ? (double)((const int32_t*)(p))[(idx)]         \
                            : (double)((const uint8_t*)(p))[(idx)])
#define AV(i) LOADV(va, A, i)
#define BV(i) LOADV(vb, B, i)

#define CMP(AV, BV)                                                       \
    (op == OP_GREATER    ? (AV) > (BV)                                    \
     : op == OP_GREATEROREQUAL ? (AV) >= (BV)                             \
     : op == OP_LESSOREQUAL    ? (AV) <= (BV)                             \
     : op == OP_AND            ? ((AV) && (BV))                           \
     : op == OP_EQUAL          ? ((AV) == (BV))                           \
                               : ((AV) < (BV)))

    if (op == OP_AND && orank == 2 && va->dtype == DT_BOOL && vb->dtype == DT_BOOL &&
        sa[1] <= 1 && sb[1] <= 1) {
        int cols = od[1], c1 = sa[1], c2 = sb[1];
        for (int r = 0; r < od[0]; r++) {
            const uint8_t* ar = (const uint8_t*)D(n->in[0]) + (size_t)r * sa[0];
            const uint8_t* br = (const uint8_t*)D(n->in[1]) + (size_t)r * sb[0];
            int8_t* orow = O + (size_t)r * cols;
            if (c1 && c2)
                for (int c = 0; c < cols; c++) orow[c] = (int8_t)(ar[c] && br[c]);
            else if (c1)
                for (int c = 0; c < cols; c++) orow[c] = (int8_t)(ar[c] && br[0]);
            else if (c2)
                for (int c = 0; c < cols; c++) orow[c] = (int8_t)(ar[0] && br[c]);
            else
                memset(orow, (ar[0] && br[0]) ? 1 : 0, (size_t)cols);
        }
        return;
    }
    if (orank == 2 && va->dtype == DT_I64 && vb->dtype == DT_I64 &&
        sa[1] <= 1 && sb[1] <= 1) {
        int cols = od[1], c1 = sa[1], c2 = sb[1];
        const int64_t* A64 = (const int64_t*)D(n->in[0]);
        const int64_t* B64 = (const int64_t*)D(n->in[1]);
        for (int r = 0; r < od[0]; r++) {
            const int64_t* ar = A64 + (size_t)r * sa[0];
            const int64_t* br = B64 + (size_t)r * sb[0];
            int8_t* orow = O + (size_t)r * cols;
            for (int c = 0; c < cols; c++)
                orow[c] = (int8_t)CMP(ar[(size_t)c * c1], br[(size_t)c * c2]);
        }
        return;
    }
    if (nbv == 1) {
        double b = BV(0);
        for (int i = 0; i < no; i++) O[i] = (int8_t)CMP(AV(i), b);
    } else if (nav == 1) {
        double a = AV(0);
        for (int i = 0; i < no; i++) O[i] = (int8_t)CMP(a, BV(i));
    } else if (nav == no && nbv == no) {
        for (int i = 0; i < no; i++) O[i] = (int8_t)CMP(AV(i), BV(i));
    } else {
        int64_t ia[6] = {0}, oa = 0, ob = 0;
        for (int i = 0; i < no; i++) {
            O[i] = (int8_t)CMP(AV(oa), BV(ob));
            for (int d2 = orank - 1; d2 >= 0; d2--) {
                ia[d2]++; oa += sa[d2]; ob += sb[d2];
                if (ia[d2] < od[d2]) break;
                oa -= (int64_t)sa[d2] * od[d2];
                ob -= (int64_t)sb[d2] * od[d2];
                ia[d2] = 0;
            }
        }
    }
#undef CMP
}

/* Polynomial coefficients for float exp and logistic from MLAS (Microsoft,
 * MIT, onnxruntime/core/mlas/lib/{compute,logistic}.cpp). Use the same
 * range reduction for normalization and pitch so quantization stays stable. */
static const float exp_coeff[] = {
    0x1.694000p-10f, 0x1.125edcp-7f, 0x1.555b5ap-5f, 0x1.555450p-3f,
    0x1.fffff6p-2f, 1.0f, 1.0f
};
static const float sigmoid_p[] = {
    4.37031012579801e-11f, 1.15627324459942e-7f, 6.08574864600143e-5f,
    8.51377133304701e-3f, 2.48287947061529e-1f
};
static const float sigmoid_q[] = {
    6.10247389755681e-13f, 5.76102136993427e-9f, 6.29106785017040e-6f,
    1.70198817374094e-3f, 1.16817656904453e-1f, 9.93151921023180e-1f
};

static float poly(float x, const float* c, int n)
{
    float y = c[0];
    for (int j = 1; j < n; j++) y = fmaf(y, x, c[j]);
    return y;
}

static float fast_exp(float x)
{
    if (x < -87.0f || x > 88.0f) return expf(x);
    float k = fmaf(x, 1.44269504088896341f, 12582912.0f) - 12582912.0f;
    x = fmaf(k, -6.93145752e-1f, x);
    x = fmaf(k, -1.42860677e-6f, x);
    return ldexpf(poly(x, exp_coeff, 7), (int)k);
}

/* Same approximation as the AVX2 softmax path, for deltas in (-87.34, -87). */
static float exp_soft(float x)
{
    float k = fmaf(x, 1.44269504088896341f, 12582912.0f) - 12582912.0f;
    x = fmaf(k, -6.93145752e-1f, x);
    x = fmaf(k, -1.42860677e-6f, x);
    return ldexpf(poly(x, exp_coeff, 7), (int)k);
}

static float sigmoid(float x)
{
    x = fminf(fmaxf(x, -18.0f), 18.0f);
    float t = x * x;
    float y = x * poly(t, sigmoid_p, 5) / poly(t, sigmoid_q, 6) + 0.5f;
    return fminf(fmaxf(y, 0.0f), 1.0f);
}

#ifdef CHOTU_NEON
static inline float32x4_t poly4_neon(float32x4_t x, const float* c, int n)
{
    float32x4_t y = vdupq_n_f32(c[0]);
    for (int j = 1; j < n; j++)
        y = vfmaq_f32(vdupq_n_f32(c[j]), y, x);
    return y;
}

/* Same MLAS polynomial/range reduction as exp_soft, four lanes at a time. */
static inline float32x4_t exp4_neon(float32x4_t x)
{
    float32x4_t bias = vdupq_n_f32(12582912.0f);
    float32x4_t k = vsubq_f32(vfmaq_f32(bias, x, vdupq_n_f32(1.44269504088896341f)), bias);
    x = vfmaq_f32(x, k, vdupq_n_f32(-6.93145752e-1f));
    x = vfmaq_f32(x, k, vdupq_n_f32(-1.42860677e-6f));
    int32x4_t e = vaddq_s32(vcvtq_s32_f32(k), vdupq_n_s32(127));
    float32x4_t factor = vreinterpretq_f32_s32(vshlq_n_s32(e, 23));
    return vmulq_f32(poly4_neon(x, exp_coeff, 7), factor);
}

static inline float32x4_t sigmoid4_neon(float32x4_t x)
{
    x = vminq_f32(vmaxq_f32(x, vdupq_n_f32(-18.0f)), vdupq_n_f32(18.0f));
    float32x4_t t = vmulq_f32(x, x);
    float32x4_t top = vmulq_f32(x, poly4_neon(t, sigmoid_p, 5));
    float32x4_t y = vaddq_f32(vdivq_f32(top, poly4_neon(t, sigmoid_q, 6)), vdupq_n_f32(0.5f));
    return vminq_f32(vmaxq_f32(y, vdupq_n_f32(0.0f)), vdupq_n_f32(1.0f));
}

/* In-place row softmax with the same exp approximation and partial-sum
 * layout as the scalar/AVX2 paths. */
static void softmax_neon_row(float* z, int n)
{
    int i = 0;
    float32x4_t m0 = vdupq_n_f32(-INFINITY), m1 = m0;
    for (; i + 8 <= n; i += 8) {
        m0 = vmaxq_f32(m0, vld1q_f32(z + i));
        m1 = vmaxq_f32(m1, vld1q_f32(z + i + 4));
    }
    m0 = vmaxq_f32(m0, m1);
    float mx = vmaxvq_f32(m0);
    for (; i < n; i++) if (z[i] > mx) mx = z[i];

    float partial[8] = {0};
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
    float32x4_t vmx = vdupq_n_f32(mx), zero = vdupq_n_f32(0.0f);
    float32x4_t vcut = vdupq_n_f32(-87.34f);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        float32x4_t d0 = vsubq_f32(vld1q_f32(z + j), vmx);
        float32x4_t d1 = vsubq_f32(vld1q_f32(z + j + 4), vmx);
        uint32x4_t k0 = vcgeq_f32(d0, vcut), k1 = vcgeq_f32(d1, vcut);
        float32x4_t e0 = vbslq_f32(k0, exp4_neon(vbslq_f32(k0, d0, zero)), zero);
        float32x4_t e1 = vbslq_f32(k1, exp4_neon(vbslq_f32(k1, d1, zero)), zero);
        vst1q_f32(z + j, e0);
        vst1q_f32(z + j + 4, e1);
        s0 = vaddq_f32(s0, e0);
        s1 = vaddq_f32(s1, e1);
    }
    vst1q_f32(partial, s0);
    vst1q_f32(partial + 4, s1);
    for (; j < n; j++) {
        float d = z[j] - mx;
        float e = d >= -87.34f ? exp_soft(d) : 0.0f;
        z[j] = e;
        partial[j & 7] += e;
    }
    float lo = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    float hi = (partial[4] + partial[5]) + (partial[6] + partial[7]);
    float r = 1.0f / (lo + hi);
    float32x4_t vr = vdupq_n_f32(r);
    int k = 0;
    for (; k + 4 <= n; k += 4)
        vst1q_f32(z + k, vmulq_f32(vld1q_f32(z + k), vr));
    for (; k < n; k++) z[k] *= r;
}

static inline float32x4_t trig4_neon(float32x4_t angle, int cosine)
{
    float32x4_t q = vrndnq_f32(vmulq_f32(angle, vdupq_n_f32(0.63661977236758134f)));
    float32x4_t x = vsubq_f32(angle, vmulq_f32(q, vdupq_n_f32(1.5703125f)));
    x = vsubq_f32(x, vmulq_f32(q, vdupq_n_f32(0.000483989715576171875f)));
    x = vaddq_f32(x, vmulq_f32(q, vdupq_n_f32(1.628650352358818e-7f)));
    x = vaddq_f32(x, vmulq_f32(q, vdupq_n_f32(5.564431554416771e-11f)));
    float32x4_t t = vmulq_f32(x, x);
    float32x4_t cp = vmulq_f32(vdupq_n_f32(2.43722661252832e-5f), t);
    cp = vsubq_f32(cp, vdupq_n_f32(0.001388652017340064f));
    cp = vmulq_f32(vaddq_f32(vmulq_f32(cp, t),
                             vdupq_n_f32(0.04166661947965622f)), t);
    cp = vsubq_f32(cp, vdupq_n_f32(0.5f));
    cp = vaddq_f32(vmulq_f32(cp, t), vdupq_n_f32(1.0f));
    float32x4_t sp = vmulq_f32(vdupq_n_f32(-0.0001959234114083703f), t);
    sp = vaddq_f32(sp, vdupq_n_f32(0.008332687365561685f));
    sp = vmulq_f32(vaddq_f32(vmulq_f32(sp, t),
                             vdupq_n_f32(-0.16666662039822983f)), t);
    sp = vaddq_f32(vmulq_f32(sp, x), x);
    int32x4_t qi = vcvtq_s32_f32(q);
    int32x4_t quad = vandq_s32(vaddq_s32(qi, vdupq_n_s32(cosine)),
                               vdupq_n_s32(3));
    uint32x4_t use_cos = vceqq_s32(vandq_s32(quad, vdupq_n_s32(1)),
                                   vdupq_n_s32(1));
    float32x4_t y = vbslq_f32(use_cos, cp, sp);
    uint32x4_t sign = vshlq_n_u32(vandq_u32(vreinterpretq_u32_s32(quad),
                                            vdupq_n_u32(2)), 30);
    return vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(y), sign));
}
#endif

#ifdef AVX2_FN
static AVX2_FN __m256 poly8(__m256 x, const float* c, int n)
{
    __m256 y = _mm256_set1_ps(c[0]);
    for (int j = 1; j < n; j++) y = _mm256_fmadd_ps(y, x, _mm256_set1_ps(c[j]));
    return y;
}

/* The reduced argument is within half a log(2). The exponent of 2^k
 * fits in a normal float for the range used by the model. */
static AVX2_FN __m256 exp8(__m256 x)
{
    __m256 bias = _mm256_set1_ps(12582912.0f);
    __m256 k = _mm256_sub_ps(_mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504088896341f), bias), bias);
    x = _mm256_fmadd_ps(k, _mm256_set1_ps(-6.93145752e-1f), x);
    x = _mm256_fmadd_ps(k, _mm256_set1_ps(-1.42860677e-6f), x);
    __m256i exponent = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
    __m256 factor = _mm256_castsi256_ps(_mm256_slli_epi32(exponent, 23));
    return _mm256_mul_ps(poly8(x, exp_coeff, 7), factor);
}

/* Same arithmetic as exp8, interleaved across four independent rows. */
static AVX2_FN void exp8x4(__m256 x0, __m256 x1, __m256 x2, __m256 x3,
                           __m256* y0, __m256* y1, __m256* y2, __m256* y3)
{
    __m256 bias = _mm256_set1_ps(12582912.0f);
    __m256 l2e = _mm256_set1_ps(1.44269504088896341f);
    __m256 k0 = _mm256_sub_ps(_mm256_fmadd_ps(x0, l2e, bias), bias);
    __m256 k1 = _mm256_sub_ps(_mm256_fmadd_ps(x1, l2e, bias), bias);
    __m256 k2 = _mm256_sub_ps(_mm256_fmadd_ps(x2, l2e, bias), bias);
    __m256 k3 = _mm256_sub_ps(_mm256_fmadd_ps(x3, l2e, bias), bias);
    __m256 c1 = _mm256_set1_ps(-6.93145752e-1f);
    __m256 c2 = _mm256_set1_ps(-1.42860677e-6f);
    x0 = _mm256_fmadd_ps(k0, c1, x0); x1 = _mm256_fmadd_ps(k1, c1, x1);
    x2 = _mm256_fmadd_ps(k2, c1, x2); x3 = _mm256_fmadd_ps(k3, c1, x3);
    x0 = _mm256_fmadd_ps(k0, c2, x0); x1 = _mm256_fmadd_ps(k1, c2, x1);
    x2 = _mm256_fmadd_ps(k2, c2, x2); x3 = _mm256_fmadd_ps(k3, c2, x3);
    __m256i bias_i = _mm256_set1_epi32(127);
    __m256i e0 = _mm256_add_epi32(_mm256_cvttps_epi32(k0), bias_i);
    __m256i e1 = _mm256_add_epi32(_mm256_cvttps_epi32(k1), bias_i);
    __m256i e2 = _mm256_add_epi32(_mm256_cvttps_epi32(k2), bias_i);
    __m256i e3 = _mm256_add_epi32(_mm256_cvttps_epi32(k3), bias_i);
    __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(e0, 23));
    __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(e1, 23));
    __m256 f2 = _mm256_castsi256_ps(_mm256_slli_epi32(e2, 23));
    __m256 f3 = _mm256_castsi256_ps(_mm256_slli_epi32(e3, 23));
    __m256 p0 = _mm256_set1_ps(exp_coeff[0]);
    __m256 p1 = p0, p2 = p0, p3 = p0;
#define EXP8X4_STEP(J) do { \
        __m256 c = _mm256_set1_ps(exp_coeff[J]); \
        p0 = _mm256_fmadd_ps(p0, x0, c); p1 = _mm256_fmadd_ps(p1, x1, c); \
        p2 = _mm256_fmadd_ps(p2, x2, c); p3 = _mm256_fmadd_ps(p3, x3, c); \
    } while (0)
    EXP8X4_STEP(1); EXP8X4_STEP(2); EXP8X4_STEP(3);
    EXP8X4_STEP(4); EXP8X4_STEP(5); EXP8X4_STEP(6);
#undef EXP8X4_STEP
    *y0 = _mm256_mul_ps(p0, f0); *y1 = _mm256_mul_ps(p1, f1);
    *y2 = _mm256_mul_ps(p2, f2); *y3 = _mm256_mul_ps(p3, f3);
}

static AVX2_FN void exp8x2(__m256 xa, __m256 xb, __m256* ya, __m256* yb)
{
    __m256 bias = _mm256_set1_ps(12582912.0f);
    __m256 ka = _mm256_sub_ps(_mm256_fmadd_ps(xa, _mm256_set1_ps(1.44269504088896341f), bias), bias);
    __m256 kb = _mm256_sub_ps(_mm256_fmadd_ps(xb, _mm256_set1_ps(1.44269504088896341f), bias), bias);
    xa = _mm256_fmadd_ps(ka, _mm256_set1_ps(-6.93145752e-1f), xa);
    xb = _mm256_fmadd_ps(kb, _mm256_set1_ps(-6.93145752e-1f), xb);
    xa = _mm256_fmadd_ps(ka, _mm256_set1_ps(-1.42860677e-6f), xa);
    xb = _mm256_fmadd_ps(kb, _mm256_set1_ps(-1.42860677e-6f), xb);
    __m256i ea = _mm256_add_epi32(_mm256_cvttps_epi32(ka), _mm256_set1_epi32(127));
    __m256i eb = _mm256_add_epi32(_mm256_cvttps_epi32(kb), _mm256_set1_epi32(127));
    __m256 fa = _mm256_castsi256_ps(_mm256_slli_epi32(ea, 23));
    __m256 fb = _mm256_castsi256_ps(_mm256_slli_epi32(eb, 23));
    __m256 pa = _mm256_set1_ps(exp_coeff[0]);
    __m256 pb = pa;
    for (int j = 1; j < 7; j++) {
        __m256 c = _mm256_set1_ps(exp_coeff[j]);
        pa = _mm256_fmadd_ps(pa, xa, c);
        pb = _mm256_fmadd_ps(pb, xb, c);
    }
    *ya = _mm256_mul_ps(pa, fa);
    *yb = _mm256_mul_ps(pb, fb);
}

static AVX2_FN __m256 sigmoid8_vec(__m256 x)
{
    x = _mm256_max_ps(x, _mm256_set1_ps(-18));
    x = _mm256_min_ps(x, _mm256_set1_ps(18));
    __m256 t = _mm256_mul_ps(x, x);
    __m256 top = _mm256_mul_ps(x, poly8(t, sigmoid_p, 5));
    __m256 ratio = _mm256_div_ps(top, poly8(t, sigmoid_q, 6));
    __m256 y = _mm256_add_ps(ratio, _mm256_set1_ps(0.5f));
    y = _mm256_max_ps(y, _mm256_setzero_ps());
    return _mm256_min_ps(y, _mm256_set1_ps(1));
}

static AVX2_FN int activation8(const float* input, float* output, int count, int op)
{
    int i = 0;
    for (; i + 8 <= count; i += 8) {
        __m256 x = _mm256_loadu_ps(input + i);
        __m256 y;
        if (op == OP_EXP) {
            if (_mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_set1_ps(-87), _CMP_LT_OQ)) ||
                _mm256_movemask_ps(_mm256_cmp_ps(x, _mm256_set1_ps(88), _CMP_GT_OQ))) {
                for (int j = 0; j < 8; j++) output[i+j] = fast_exp(input[i+j]);
                continue;
            }
            y = exp8(x);
        } else {
            y = sigmoid8_vec(x);
        }
        _mm256_storeu_ps(output + i, y);
    }
    return i;
}
#endif

/* Reduce to the nearest quadrant before evaluating on [-pi/4, pi/4].
 * The split pi/2 and polynomial coefficients follow Eigen's float packet
 * sin/cos. Keep these products separately rounded for rotary embeddings. */
static float trig(float angle, int cosine)
{
    if (!(fabsf(angle) < 18838.0f)) return cosine ? cosf(angle) : sinf(angle);
    float q = rintf(angle * 0.63661977236758134f);
    int quadrant = ((int)q + cosine) & 3;
    float x = angle - q * 1.5703125f;
    x -= q * 0.000483989715576171875f;
    x += q * 1.628650352358818e-7f;
    x += q * 5.564431554416771e-11f;
    float t = x * x;
    float y;
    if (quadrant & 1) {
        y = 2.43722661252832e-5f * t - 0.001388652017340064f;
        y = (y * t + 0.04166661947965622f) * t - 0.5f;
        y = y * t + 1.0f;
    } else {
        y = -0.0001959234114083703f * t + 0.008332687365561685f;
        y = (y * t - 0.16666662039822983f) * t;
        y = y * x + x;
    }
    return quadrant & 2 ? -y : y;
}

#ifdef AVX2_FN
static AVX2_FN __m256 trig8(__m256 angle, int cosine)
{
    __m256 q = _mm256_round_ps(_mm256_mul_ps(angle, _mm256_set1_ps(0.63661977236758134f)),
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 x = _mm256_sub_ps(angle, _mm256_mul_ps(q, _mm256_set1_ps(1.5703125f)));
    x = _mm256_sub_ps(x, _mm256_mul_ps(q, _mm256_set1_ps(0.000483989715576171875f)));
    x = _mm256_add_ps(x, _mm256_mul_ps(q, _mm256_set1_ps(1.628650352358818e-7f)));
    x = _mm256_add_ps(x, _mm256_mul_ps(q, _mm256_set1_ps(5.564431554416771e-11f)));
    __m256 t = _mm256_mul_ps(x, x);

    __m256 cp = _mm256_mul_ps(_mm256_set1_ps(2.43722661252832e-5f), t);
    cp = _mm256_sub_ps(cp, _mm256_set1_ps(0.001388652017340064f));
    cp = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(cp, t), _mm256_set1_ps(0.04166661947965622f)), t);
    cp = _mm256_sub_ps(cp, _mm256_set1_ps(0.5f));
    cp = _mm256_add_ps(_mm256_mul_ps(cp, t), _mm256_set1_ps(1.0f));

    __m256 sp = _mm256_mul_ps(_mm256_set1_ps(-0.0001959234114083703f), t);
    sp = _mm256_add_ps(sp, _mm256_set1_ps(0.008332687365561685f));
    sp = _mm256_mul_ps(_mm256_add_ps(_mm256_mul_ps(sp, t), _mm256_set1_ps(-0.16666662039822983f)), t);
    sp = _mm256_add_ps(_mm256_mul_ps(sp, x), x);

    __m256i qi = _mm256_cvttps_epi32(q);
    __m256i quadrant = _mm256_and_si256(
        _mm256_add_epi32(qi, _mm256_set1_epi32(cosine)), _mm256_set1_epi32(3));
    __m256 use_cos = _mm256_castsi256_ps(_mm256_cmpeq_epi32(
        _mm256_and_si256(quadrant, _mm256_set1_epi32(1)), _mm256_set1_epi32(1)));
    __m256 y = _mm256_blendv_ps(sp, cp, use_cos);
    __m256i sign = _mm256_slli_epi32(
        _mm256_and_si256(quadrant, _mm256_set1_epi32(2)), 30);
    return _mm256_xor_ps(y, _mm256_castsi256_ps(sign));
}

static AVX2_FN int trig_vec(const float* A, float* O, int c, int cosine)
{
    int i = 0;
    for (; i + 8 <= c; i += 8) {
        __m256 angle = _mm256_loadu_ps(A + i);
        __m256 abs_angle = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), angle);
        __m256 in_range = _mm256_cmp_ps(abs_angle, _mm256_set1_ps(18838.0f), _CMP_LT_OQ);
        if (_mm256_movemask_ps(in_range) != 0xFF) {
            for (int j = 0; j < 8; j++) O[i + j] = trig(A[i + j], cosine);
            continue;
        }
        _mm256_storeu_ps(O + i, trig8(angle, cosine));
    }
    return i;
}
#endif

static void unary_range(const float* A, float* O, int c, int op, int avx2)
{
    int first = 0;
#ifdef CHOTU_NEON
    if (op == OP_EXP || op == OP_SIGMOID || op == OP_SQRT ||
        op == OP_NEG || op == OP_RECIPROCAL || op == OP_COS || op == OP_SIN) {
        int i = 0;
        for (; i + 4 <= c; i += 4) {
            float32x4_t x = vld1q_f32(A + i);
            float32x4_t y;
            if (op == OP_COS || op == OP_SIN) {
                uint32x4_t in_range = vcltq_f32(vabsq_f32(x), vdupq_n_f32(18838.0f));
                if (vminvq_u32(in_range) != 0xFFFFFFFFu) {
                    for (int j = 0; j < 4; j++) O[i + j] = trig(A[i + j], op == OP_COS);
                    continue;
                }
                y = trig4_neon(x, op == OP_COS);
            } else if (op == OP_EXP) {
                float lo = vminvq_f32(x), hi = vmaxvq_f32(x);
                if (lo < -87.0f || hi > 88.0f) {
                    for (int j = 0; j < 4; j++) O[i + j] = fast_exp(A[i + j]);
                    continue;
                }
                y = exp4_neon(x);
            } else if (op == OP_SIGMOID) {
                y = sigmoid4_neon(x);
            } else if (op == OP_SQRT) {
                y = vsqrtq_f32(x);
            } else if (op == OP_NEG) {
                y = vnegq_f32(x);
            } else {
                y = vdivq_f32(vdupq_n_f32(1.0f), x);
            }
            vst1q_f32(O + i, y);
        }
        first = i;
    }
#endif
#ifdef AVX2_FN
    if (avx2 && (op == OP_EXP || op == OP_SIGMOID))
        first = activation8(A, O, c, op);
    if (avx2 && (op == OP_COS || op == OP_SIN))
        first = trig_vec(A, O, c, op == OP_COS);
#else
    (void)avx2;
#endif
    switch (op) {
    case OP_SQRT:      for (int i = first; i < c; i++) O[i] = sqrtf(A[i]); break;
    case OP_EXP:       for (int i = first; i < c; i++) O[i] = fast_exp(A[i]); break;
    case OP_LOG:       for (int i = 0; i < c; i++) O[i] = logf(A[i]); break;
    case OP_SIGMOID:   for (int i = first; i < c; i++) O[i] = sigmoid(A[i]); break;
    case OP_TANH:      for (int i = 0; i < c; i++) O[i] = tanhf(A[i]); break;
    case OP_COS:       for (int i = first; i < c; i++) O[i] = trig(A[i], 1); break;
    case OP_SIN:       for (int i = first; i < c; i++) O[i] = trig(A[i], 0); break;
    case OP_FLOOR:     for (int i = 0; i < c; i++) O[i] = floorf(A[i]); break;
    case OP_ROUND:     for (int i = 0; i < c; i++) O[i] = rintf(A[i]); break;
    case OP_ERF:       for (int i = 0; i < c; i++) O[i] = erff(A[i]); break;
    case OP_NEG:       for (int i = first; i < c; i++) O[i] = -A[i]; break;
    case OP_RECIPROCAL:for (int i = first; i < c; i++) O[i] = 1.0f / A[i]; break;
    default: abort();
    }
}

typedef struct {
    const float* A;
    float* O;
    int n, op, avx2;
} UnaryJob;

static void unary_job(void* p, int tid, int nt)
{
    UnaryJob* j = (UnaryJob*)p;
    int lo = ((j->n * tid / nt) & ~7);
    int hi = tid + 1 == nt ? j->n : ((j->n * (tid + 1) / nt) & ~7);
    if (lo < hi) unary_range(j->A + lo, j->O + lo, hi - lo, j->op, j->avx2);
}

static void k_unary(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    int c = vcount(vo);
    const float* A = D(n->in[0]);
    float* O = D(n->out[0]);
#ifdef AVX2_FN
    if (e->avx2 && c >= 32768) {
        UnaryJob j = {A, O, c, n->op, 1};
        int want = (c + 24575) / 24576;
        eng_parallel(e, unary_job, &j, want);
        return;
    }
#endif
#ifdef CHOTU_NEON
    if (e->nthreads > 1 && c >= 32768) {
        UnaryJob j = {A, O, c, n->op, 1};
        int want = (c + 24575) / 24576;
        eng_parallel(e, unary_job, &j, want);
        return;
    }
#endif
    unary_range(A, O, c, n->op, e->avx2);
}

#ifdef AVX2_FN
static AVX2_FN int clip_f32_avx2(const float* X, float* O, int c, float lo, float hi)
{
    int i = 0;
    __m256 vlo = _mm256_set1_ps(lo), vhi = _mm256_set1_ps(hi);
    for (; i + 8 <= c; i += 8) {
        __m256 x = _mm256_loadu_ps(X + i);
        __m256 below = _mm256_cmp_ps(x, vlo, _CMP_LT_OQ);
        __m256 above = _mm256_cmp_ps(x, vhi, _CMP_GT_OQ);
        __m256 y = _mm256_blendv_ps(x, vlo, below);
        y = _mm256_blendv_ps(y, vhi, above);
        _mm256_storeu_ps(O + i, y);
    }
    return i;
}
#endif

#ifdef CHOTU_NEON
static void clip_f32_neon(const float* X, float* O, int c, float lo, float hi)
{
    int i = 0;
    float32x4_t vlo = vdupq_n_f32(lo), vhi = vdupq_n_f32(hi);
    for (; i + 4 <= c; i += 4) {
        float32x4_t x = vld1q_f32(X + i);
        x = vbslq_f32(vcltq_f32(x, vlo), vlo, x);
        x = vbslq_f32(vcgtq_f32(x, vhi), vhi, x);
        vst1q_f32(O + i, x);
    }
    for (; i < c; i++) {
        float x = X[i];
        O[i] = x < lo ? lo : (x > hi ? hi : x);
    }
}
#endif

static void k_clip(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    int c = vcount(vx);
    if (vx->dtype == DT_F32) {
        const float* X = D(n->in[0]);
        float* O = D(n->out[0]);
        float lo = n->in[1] >= 0 ? *(const float*)D(n->in[1]) : -INFINITY;
        float hi = n->in[2] >= 0 ? *(const float*)D(n->in[2]) : INFINITY;
#ifdef CHOTU_NEON
        clip_f32_neon(X, O, c, lo, hi);
        return;
#endif
        int i = 0;
#ifdef AVX2_FN
        if (e->avx2) i = clip_f32_avx2(X, O, c, lo, hi);
#endif
        for (; i < c; i++) {
            float x = X[i];
            O[i] = x < lo ? lo : (x > hi ? hi : x);
        }
    } else {
        const int64_t* X = D(n->in[0]);
        int64_t* O = D(n->out[0]);
        int64_t lo = n->in[1] >= 0 ? *(const int64_t*)D(n->in[1]) : INT64_MIN;
        int64_t hi = n->in[2] >= 0 ? *(const int64_t*)D(n->in[2]) : INT64_MAX;
        for (int i = 0; i < c; i++) {
            int64_t x = X[i];
            O[i] = x < lo ? lo : (x > hi ? hi : x);
        }
    }
}

/* ---- quantisation ----------------------------------------------------- */

#ifdef AVX2_FN
static AVX2_FN int dql_minmax8(const float* X, int c, float* lmin, float* lmax)
{
    __m256 mn = _mm256_setzero_ps(), mx = _mm256_setzero_ps();
    __m256 mn1 = _mm256_setzero_ps(), mx1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= c; i += 16) {
        __m256 xa = _mm256_loadu_ps(X + i);
        __m256 xb = _mm256_loadu_ps(X + i + 8);
        mn = _mm256_min_ps(mn, xa);
        mx = _mm256_max_ps(mx, xa);
        mn1 = _mm256_min_ps(mn1, xb);
        mx1 = _mm256_max_ps(mx1, xb);
    }
    mn = _mm256_min_ps(mn, mn1);
    mx = _mm256_max_ps(mx, mx1);
    for (; i + 8 <= c; i += 8) {
        __m256 x = _mm256_loadu_ps(X + i);
        mn = _mm256_min_ps(mn, x);
        mx = _mm256_max_ps(mx, x);
    }
    _mm256_storeu_ps(lmin, mn);
    _mm256_storeu_ps(lmax, mx);
    return i;
}

static AVX2_FN int dql_quant8(const float* X, uint8_t* Y, int c, float s, int z)
{
    __m256 vs = _mm256_set1_ps(s);
    __m256 lo = _mm256_set1_ps(-(float)z);
    __m256 hi = _mm256_set1_ps(255.0f - (float)z);
    __m256 vz = _mm256_set1_ps((float)z);
    int i = 0;
    for (; i + 16 <= c; i += 16) {
        __m256 qa = _mm256_div_ps(_mm256_loadu_ps(X + i), vs);
        __m256 qb = _mm256_div_ps(_mm256_loadu_ps(X + i + 8), vs);
        qa = _mm256_max_ps(qa, lo);
        qb = _mm256_max_ps(qb, lo);
        qa = _mm256_min_ps(qa, hi);
        qb = _mm256_min_ps(qb, hi);
        qa = _mm256_round_ps(qa, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        qb = _mm256_round_ps(qb, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i va = _mm256_cvttps_epi32(_mm256_add_ps(qa, vz));
        __m256i vb = _mm256_cvttps_epi32(_mm256_add_ps(qb, vz));
        __m128i na = _mm_packs_epi32(_mm256_castsi256_si128(va), _mm256_extracti128_si256(va, 1));
        __m128i nb = _mm_packs_epi32(_mm256_castsi256_si128(vb), _mm256_extracti128_si256(vb, 1));
        _mm_storel_epi64((__m128i*)(Y + i), _mm_packus_epi16(na, na));
        _mm_storel_epi64((__m128i*)(Y + i + 8), _mm_packus_epi16(nb, nb));
    }
    for (; i + 8 <= c; i += 8) {
        __m256 q = _mm256_div_ps(_mm256_loadu_ps(X + i), vs);
        q = _mm256_max_ps(q, lo);
        q = _mm256_min_ps(q, hi);
        q = _mm256_round_ps(q, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256i v = _mm256_cvttps_epi32(_mm256_add_ps(q, vz));
        __m128i lo128 = _mm256_castsi256_si128(v);
        __m128i hi128 = _mm256_extracti128_si256(v, 1);
        __m128i p16 = _mm_packs_epi32(lo128, hi128);
        __m128i p8 = _mm_packus_epi16(p16, p16);
        _mm_storel_epi64((__m128i*)(Y + i), p8);
    }
    return i;
}
#endif

#ifdef CHOTU_NEON
static int dql_minmax8_neon(const float* X, int c, float* lmin, float* lmax)
{
    float32x4_t mn0 = vdupq_n_f32(0.0f), mx0 = mn0, mn1 = mn0, mx1 = mn0;
    int i = 0;
    for (; i + 8 <= c; i += 8) {
        float32x4_t x0 = vld1q_f32(X + i), x1 = vld1q_f32(X + i + 4);
        mn0 = vminq_f32(mn0, x0); mx0 = vmaxq_f32(mx0, x0);
        mn1 = vminq_f32(mn1, x1); mx1 = vmaxq_f32(mx1, x1);
    }
    vst1q_f32(lmin, mn0); vst1q_f32(lmin + 4, mn1);
    vst1q_f32(lmax, mx0); vst1q_f32(lmax + 4, mx1);
    return i;
}

static int dql_quant8_neon(const float* X, uint8_t* Y, int c, float s, int z)
{
    float32x4_t vs = vdupq_n_f32(s);
    float32x4_t lo = vdupq_n_f32(-(float)z);
    float32x4_t hi = vdupq_n_f32(255.0f - (float)z);
    float32x4_t vz = vdupq_n_f32((float)z);
    int i = 0;
    for (; i + 8 <= c; i += 8) {
        float32x4_t q0 = vdivq_f32(vld1q_f32(X + i), vs);
        float32x4_t q1 = vdivq_f32(vld1q_f32(X + i + 4), vs);
        q0 = vrndnq_f32(vminq_f32(vmaxq_f32(q0, lo), hi));
        q1 = vrndnq_f32(vminq_f32(vmaxq_f32(q1, lo), hi));
        int32x4_t v0 = vcvtq_s32_f32(vaddq_f32(q0, vz));
        int32x4_t v1 = vcvtq_s32_f32(vaddq_f32(q1, vz));
        uint16x4_t h0 = vmovn_u32(vreinterpretq_u32_s32(v0));
        uint16x4_t h1 = vmovn_u32(vreinterpretq_u32_s32(v1));
        vst1_u8(Y + i, vmovn_u16(vcombine_u16(h0, h1)));
    }
    return i;
}
#endif

#if defined(AVX2_FN) || defined(CHOTU_NEON)
typedef struct {
    const float* X;
    int c;
    float mn[16], mx[16];
} DqlMinJob;

static void dql_min_job(void* p, int tid, int nt)
{
    DqlMinJob* j = (DqlMinJob*)p;
    int lo = (j->c * tid / nt) & ~7;
    int hi = tid + 1 == nt ? j->c : ((j->c * (tid + 1) / nt) & ~7);
    float mn = 0.0f, mx = 0.0f;
    if (lo < hi) {
        float lmin[8], lmax[8];
#ifdef CHOTU_NEON
        int i = dql_minmax8_neon(j->X + lo, hi - lo, lmin, lmax);
#else
        int i = dql_minmax8(j->X + lo, hi - lo, lmin, lmax);
#endif
        for (int k = 0; k < 8; k++) {
            if (lmin[k] < mn) mn = lmin[k];
            if (lmax[k] > mx) mx = lmax[k];
        }
        for (; i < hi - lo; i++) {
            if (j->X[lo + i] < mn) mn = j->X[lo + i];
            if (j->X[lo + i] > mx) mx = j->X[lo + i];
        }
    }
    j->mn[tid] = mn;
    j->mx[tid] = mx;
}

typedef struct {
    const float* X;
    uint8_t* Y;
    int c;
    float s;
    int z;
} DqlQuantJob;

static void dql_quant_job(void* p, int tid, int nt)
{
    DqlQuantJob* j = (DqlQuantJob*)p;
    int lo = (j->c * tid / nt) & ~7;
    int hi = tid + 1 == nt ? j->c : ((j->c * (tid + 1) / nt) & ~7);
    if (lo >= hi) return;
#ifdef CHOTU_NEON
    int i = dql_quant8_neon(j->X + lo, j->Y + lo, hi - lo, j->s, j->z);
#else
    int i = dql_quant8(j->X + lo, j->Y + lo, hi - lo, j->s, j->z);
#endif
    for (; lo + i < hi; i++) {
        float q = j->X[lo + i] / j->s;
        if (q < -(float)j->z) q = -(float)j->z;
        if (q > 255.0f - (float)j->z) q = 255.0f - (float)j->z;
        j->Y[lo + i] = (uint8_t)(rintf(q) + (float)j->z);
    }
}
#endif

static void k_dql(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    int c = vcount(vx);
    const float* X = D(n->in[0]);
    uint8_t* Y = D(n->out[0]);
    float* scale = D(n->out[1]);
    uint8_t* zp = D(n->out[2]);

    float mn = 0.0f, mx = 0.0f;
    int i = 0;
    int par = 0;
#ifdef AVX2_FN
    if (e->avx2 && e->nthreads > 1 && c >= 16384) par = 1;
#endif
#ifdef CHOTU_NEON
    if (e->nthreads > 1 && c >= 16384) par = 1;
#endif
#if defined(AVX2_FN) || defined(CHOTU_NEON)
    if (par) {
        DqlMinJob jm = {X, c, {0}, {0}};
        int want = (c + 24575) / 24576;
        int nt = eng_parallel(e, dql_min_job, &jm, want);
        for (int t = 0; t < nt; t++) {
            if (jm.mn[t] < mn) mn = jm.mn[t];
            if (jm.mx[t] > mx) mx = jm.mx[t];
        }
    }
#ifdef CHOTU_NEON
    else {
        float lmin[8], lmax[8];
        i = dql_minmax8_neon(X, c, lmin, lmax);
        for (int j = 0; j < 8; j++) {
            if (lmin[j] < mn) mn = lmin[j];
            if (lmax[j] > mx) mx = lmax[j];
        }
    }
#else
    else if (e->avx2) {
        float lmin[8], lmax[8];
        i = dql_minmax8(X, c, lmin, lmax);
        for (int j = 0; j < 8; j++) {
            if (lmin[j] < mn) mn = lmin[j];
            if (lmax[j] > mx) mx = lmax[j];
        }
    }
#endif
#endif
    if (!par) {
        for (; i < c; i++) {
            if (X[i] < mn) mn = X[i];
            if (X[i] > mx) mx = X[i];
        }
    }
    float s = (mx - mn) / 255.0f;
    if (!(s > 0.0f)) s = 1.0f;
    int z = (int)lrintf(-mn / s);
    if (z < 0) z = 0;
    if (z > 255) z = 255;
    *scale = s;
    *zp = (uint8_t)z;

    i = 0;
#if defined(AVX2_FN) || defined(CHOTU_NEON)
    if (par) {
        DqlQuantJob jq = {X, Y, c, s, z};
        int want = (c + 24575) / 24576;
        eng_parallel(e, dql_quant_job, &jq, want);
        return;
    }
#ifdef CHOTU_NEON
    i = dql_quant8_neon(X, Y, c, s, z);
#else
    if (e->avx2) i = dql_quant8(X, Y, c, s, z);
#endif
#endif
    for (; i < c; i++) {
        /* ORT rounds before adding the zero point; rounding after it flips
         * the .5 ties (off-by-one on quantized values) */
        float q = X[i] / s;
        if (q < -(float)z) q = -(float)z;
        if (q > 255.0f - (float)z) q = 255.0f - (float)z;
        Y[i] = (uint8_t)(rintf(q) + (float)z);
    }
}

/* ---- matmuls ---------------------------------------------------------- */

#ifdef AVX2_FN
/* Two adjacent uint8 activations become two positive int16 lanes. Accumulate
 * sixteen independent columns while reading one pair of weight rows. */
static AVX2_FN int dot_pairs(const uint8_t* x, int depth, int cols, const int16_t* weights,
                            const int32_t* sums, int zero, int32_t* y)
{
    __m256i z = _mm256_set1_epi32(-zero);
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256i lo = _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j)));
        __m256i hi = _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j + 8)));
        for (int k = 0; k < depth; k += 2) {
            const int16_t* w = weights + k * cols + 2 * j;
            __m256i pair = _mm256_set1_epi32(x[k] | (x[k+1] << 16));
            lo = _mm256_add_epi32(lo, _mm256_madd_epi16(pair, _mm256_loadu_si256((const __m256i*)w)));
            hi = _mm256_add_epi32(hi, _mm256_madd_epi16(pair, _mm256_loadu_si256((const __m256i*)(w + 16))));
        }
        _mm256_storeu_si256((__m256i*)(y + j), lo);
        _mm256_storeu_si256((__m256i*)(y + j + 8), hi);
    }
    if (j + 8 <= cols) {
        __m256i sum = _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j)));
        for (int k = 0; k < depth; k += 2) {
            const int16_t* w = weights + k * cols + 2 * j;
            __m256i pair = _mm256_set1_epi32(x[k] | (x[k+1] << 16));
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pair,
                                      _mm256_loadu_si256((const __m256i*)w)));
        }
        _mm256_storeu_si256((__m256i*)(y + j), sum);
        j += 8;
    }
    return j;
}

/* Four rows share each weight load.  Integer sums are exact, so this keeps
 * the same result as four calls to dot_pairs.  The activation pairs are
 * packed first so the inner loop can broadcast them with one instruction. */
static AVX2_FN int dot_pairs4(const uint8_t* x0, const uint8_t* x1,
                             const uint8_t* x2, const uint8_t* x3,
                             int depth, int cols, const int16_t* weights,
                             const int32_t* sums, int zero,
                             int32_t* y0, int32_t* y1, int32_t* y2, int32_t* y3)
{
    uint32_t pack[4 * 256];
    int pairs = depth / 2;
    const uint8_t* xs[4] = {x0, x1, x2, x3};
    for (int r = 0; r < 4; r++) {
        const uint8_t* x = xs[r];
        uint32_t* xp = pack + r * pairs;
        for (int t = 0; t < pairs; t++)
            xp[t] = x[2 * t] | ((uint32_t)x[2 * t + 1] << 16);
    }
    __m256i z = _mm256_set1_epi32(-zero);
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256i a0l = _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j)));
        __m256i a0h = _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j + 8)));
        __m256i a1l = a0l, a1h = a0h, a2l = a0l, a2h = a0h, a3l = a0l, a3h = a0h;
        const int16_t* w = weights + 2 * j;
        for (int t = 0; t < pairs; t++, w += 2 * cols) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)w);
            __m256i wh = _mm256_loadu_si256((const __m256i*)(w + 16));
            __m256i p = _mm256_set1_epi32(pack[t]);
            a0l = _mm256_add_epi32(a0l, _mm256_madd_epi16(p, wl));
            a0h = _mm256_add_epi32(a0h, _mm256_madd_epi16(p, wh));
            p = _mm256_set1_epi32(pack[pairs + t]);
            a1l = _mm256_add_epi32(a1l, _mm256_madd_epi16(p, wl));
            a1h = _mm256_add_epi32(a1h, _mm256_madd_epi16(p, wh));
            p = _mm256_set1_epi32(pack[2 * pairs + t]);
            a2l = _mm256_add_epi32(a2l, _mm256_madd_epi16(p, wl));
            a2h = _mm256_add_epi32(a2h, _mm256_madd_epi16(p, wh));
            p = _mm256_set1_epi32(pack[3 * pairs + t]);
            a3l = _mm256_add_epi32(a3l, _mm256_madd_epi16(p, wl));
            a3h = _mm256_add_epi32(a3h, _mm256_madd_epi16(p, wh));
        }
        _mm256_storeu_si256((__m256i*)(y0 + j), a0l);
        _mm256_storeu_si256((__m256i*)(y0 + j + 8), a0h);
        _mm256_storeu_si256((__m256i*)(y1 + j), a1l);
        _mm256_storeu_si256((__m256i*)(y1 + j + 8), a1h);
        _mm256_storeu_si256((__m256i*)(y2 + j), a2l);
        _mm256_storeu_si256((__m256i*)(y2 + j + 8), a2h);
        _mm256_storeu_si256((__m256i*)(y3 + j), a3l);
        _mm256_storeu_si256((__m256i*)(y3 + j + 8), a3h);
    }
    for (; j + 8 <= cols; j += 8) {
        __m256i a0 = _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j)));
        __m256i a1 = a0, a2 = a0, a3 = a0;
        const int16_t* w = weights + 2 * j;
        for (int t = 0; t < pairs; t++, w += 2 * cols) {
            __m256i wv = _mm256_loadu_si256((const __m256i*)w);
            __m256i p = _mm256_set1_epi32(pack[t]);
            a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(p, wv));
            p = _mm256_set1_epi32(pack[pairs + t]);
            a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(p, wv));
            p = _mm256_set1_epi32(pack[2 * pairs + t]);
            a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(p, wv));
            p = _mm256_set1_epi32(pack[3 * pairs + t]);
            a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(p, wv));
        }
        _mm256_storeu_si256((__m256i*)(y0 + j), a0);
        _mm256_storeu_si256((__m256i*)(y1 + j), a1);
        _mm256_storeu_si256((__m256i*)(y2 + j), a2);
        _mm256_storeu_si256((__m256i*)(y3 + j), a3);
    }
    return j;
}

#ifdef VNNI_FN
/* Pack centered int16 weights into signed bytes for vpdpbusd.  Each column
 * gets a shift so its whole range fits int8; the shift times the row sum is
 * added back in the kernel, keeping the int32 result unchanged. */
static int vnni_pack(Eng* e, int wid, const ValueDef* b, const int16_t* weights)
{
    if (!e->vnni || !e->vnni_w || wid < 0) return 0;
    if (e->vnni_w[wid]) return 1;
    int depth = b->dims[0], cols = b->dims[1];
    int dpad = (depth + 3) & ~3;
    size_t n = (size_t)dpad * cols;
    signed char* wv = _aligned_malloc(n, 64);
    int32_t* kc = malloc((size_t)cols * sizeof *kc);
    if (!wv || !kc) { _aligned_free(wv); free(kc); return 0; }
    for (int j = 0; j < cols; j++) {
        int mn = INT_MAX, mx = INT_MIN;
        for (int k = 0; k < depth; k++) {
            int v = weights[(size_t)(k >> 1) * cols * 2 + j * 2 + (k & 1)];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        int span = mx - mn;
        if (span > 255) { _aligned_free(wv); free(kc); return 0; }
        int shift = mn + (span + 1) / 2;
        kc[j] = shift;
        for (int k = 0; k < dpad; k++) {
            int v = k < depth
                ? weights[(size_t)(k >> 1) * cols * 2 + j * 2 + (k & 1)] - shift : 0;
            wv[((size_t)(k >> 2) * cols + j) * 4 + (k & 3)] = (signed char)v;
        }
    }
    e->vnni_w[wid] = wv;
    e->vnni_kc[wid] = kc;
    return 1;
}

static VNNI_FN int dot_vnni(const uint8_t* x, int depth, int cols,
                            const signed char* wv, const int32_t* kc,
                            const int32_t* sums, int zero, int32_t* y)
{
    int rs = 0;
    for (int k = 0; k < depth; k++) rs += x[k];
    __m256i z = _mm256_set1_epi32(-zero);
    __m256i r = _mm256_set1_epi32(rs);
    int full = depth & ~3;
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256i lo = _mm256_add_epi32(
            _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j))),
            _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(kc + j)), r));
        __m256i hi = _mm256_add_epi32(
            _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j + 8))),
            _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(kc + j + 8)), r));
        const signed char* wp = wv + (size_t)j * 4;
        const size_t wstep = (size_t)cols * 4;
        for (int k = 0; k < full; k += 4, wp += wstep) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)wp);
            __m256i wh = _mm256_loadu_si256((const __m256i*)(wp + 32));
            uint32_t p;
            memcpy(&p, x + k, 4);
            __m256i a = _mm256_set1_epi32((int)p);
            lo = _mm256_dpbusd_epi32(lo, a, wl);
            hi = _mm256_dpbusd_epi32(hi, a, wh);
        }
        if (depth > full) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)wp);
            __m256i wh = _mm256_loadu_si256((const __m256i*)(wp + 32));
            uint32_t p = 0;
            memcpy(&p, x + full, (size_t)(depth - full));
            __m256i a = _mm256_set1_epi32((int)p);
            lo = _mm256_dpbusd_epi32(lo, a, wl);
            hi = _mm256_dpbusd_epi32(hi, a, wh);
        }
        _mm256_storeu_si256((__m256i*)(y + j), lo);
        _mm256_storeu_si256((__m256i*)(y + j + 8), hi);
    }
    for (; j + 8 <= cols; j += 8) {
        __m256i a0 = _mm256_add_epi32(
            _mm256_mullo_epi32(z, _mm256_loadu_si256((const __m256i*)(sums + j))),
            _mm256_mullo_epi32(_mm256_loadu_si256((const __m256i*)(kc + j)), r));
        const signed char* w8 = wv + (size_t)j * 4;
        const size_t wstep = (size_t)cols * 4;
        for (int k = 0; k < full; k += 4, w8 += wstep) {
            uint32_t p;
            memcpy(&p, x + k, 4);
            a0 = _mm256_dpbusd_epi32(a0, _mm256_set1_epi32((int)p),
                                     _mm256_loadu_si256((const __m256i*)w8));
        }
        if (depth > full) {
            uint32_t p = 0;
            memcpy(&p, x + full, (size_t)(depth - full));
            a0 = _mm256_dpbusd_epi32(a0, _mm256_set1_epi32((int)p),
                                     _mm256_loadu_si256((const __m256i*)w8));
        }
        _mm256_storeu_si256((__m256i*)(y + j), a0);
    }
    return j;
}

static VNNI_FN int dot_vnni4(const uint8_t* x0, const uint8_t* x1,
                             const uint8_t* x2, const uint8_t* x3,
                             int depth, int cols, const signed char* wv,
                             const int32_t* kc, const int32_t* sums, int zero,
                             int32_t* y0, int32_t* y1, int32_t* y2, int32_t* y3)
{
    int rs0 = 0, rs1 = 0, rs2 = 0, rs3 = 0;
    for (int k = 0; k < depth; k++) {
        rs0 += x0[k]; rs1 += x1[k]; rs2 += x2[k]; rs3 += x3[k];
    }
    __m256i z = _mm256_set1_epi32(-zero);
    __m256i r0 = _mm256_set1_epi32(rs0), r1 = _mm256_set1_epi32(rs1);
    __m256i r2 = _mm256_set1_epi32(rs2), r3 = _mm256_set1_epi32(rs3);
    int full = depth & ~3;
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256i sl = _mm256_loadu_si256((const __m256i*)(sums + j));
        __m256i sh = _mm256_loadu_si256((const __m256i*)(sums + j + 8));
        __m256i kl = _mm256_loadu_si256((const __m256i*)(kc + j));
        __m256i kh = _mm256_loadu_si256((const __m256i*)(kc + j + 8));
        __m256i a0l = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r0));
        __m256i a0h = _mm256_add_epi32(_mm256_mullo_epi32(z, sh), _mm256_mullo_epi32(kh, r0));
        __m256i a1l = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r1));
        __m256i a1h = _mm256_add_epi32(_mm256_mullo_epi32(z, sh), _mm256_mullo_epi32(kh, r1));
        __m256i a2l = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r2));
        __m256i a2h = _mm256_add_epi32(_mm256_mullo_epi32(z, sh), _mm256_mullo_epi32(kh, r2));
        __m256i a3l = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r3));
        __m256i a3h = _mm256_add_epi32(_mm256_mullo_epi32(z, sh), _mm256_mullo_epi32(kh, r3));
        const signed char* wp = wv + (size_t)j * 4;
        const size_t wstep = (size_t)cols * 4;
        for (int k = 0; k < full; k += 4, wp += wstep) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)wp);
            __m256i wh = _mm256_loadu_si256((const __m256i*)(wp + 32));
            uint32_t p;
            memcpy(&p, x0 + k, 4);
            __m256i a = _mm256_set1_epi32((int)p);
            a0l = _mm256_dpbusd_epi32(a0l, a, wl); a0h = _mm256_dpbusd_epi32(a0h, a, wh);
            memcpy(&p, x1 + k, 4);
            a = _mm256_set1_epi32((int)p);
            a1l = _mm256_dpbusd_epi32(a1l, a, wl); a1h = _mm256_dpbusd_epi32(a1h, a, wh);
            memcpy(&p, x2 + k, 4);
            a = _mm256_set1_epi32((int)p);
            a2l = _mm256_dpbusd_epi32(a2l, a, wl); a2h = _mm256_dpbusd_epi32(a2h, a, wh);
            memcpy(&p, x3 + k, 4);
            a = _mm256_set1_epi32((int)p);
            a3l = _mm256_dpbusd_epi32(a3l, a, wl); a3h = _mm256_dpbusd_epi32(a3h, a, wh);
        }
        if (depth > full) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)wp);
            __m256i wh = _mm256_loadu_si256((const __m256i*)(wp + 32));
            uint32_t p = 0; __m256i a;
            memcpy(&p, x0 + full, (size_t)(depth - full)); a = _mm256_set1_epi32((int)p);
            a0l = _mm256_dpbusd_epi32(a0l, a, wl); a0h = _mm256_dpbusd_epi32(a0h, a, wh);
            p = 0; memcpy(&p, x1 + full, (size_t)(depth - full)); a = _mm256_set1_epi32((int)p);
            a1l = _mm256_dpbusd_epi32(a1l, a, wl); a1h = _mm256_dpbusd_epi32(a1h, a, wh);
            p = 0; memcpy(&p, x2 + full, (size_t)(depth - full)); a = _mm256_set1_epi32((int)p);
            a2l = _mm256_dpbusd_epi32(a2l, a, wl); a2h = _mm256_dpbusd_epi32(a2h, a, wh);
            p = 0; memcpy(&p, x3 + full, (size_t)(depth - full)); a = _mm256_set1_epi32((int)p);
            a3l = _mm256_dpbusd_epi32(a3l, a, wl); a3h = _mm256_dpbusd_epi32(a3h, a, wh);
        }
        _mm256_storeu_si256((__m256i*)(y0 + j), a0l);
        _mm256_storeu_si256((__m256i*)(y0 + j + 8), a0h);
        _mm256_storeu_si256((__m256i*)(y1 + j), a1l);
        _mm256_storeu_si256((__m256i*)(y1 + j + 8), a1h);
        _mm256_storeu_si256((__m256i*)(y2 + j), a2l);
        _mm256_storeu_si256((__m256i*)(y2 + j + 8), a2h);
        _mm256_storeu_si256((__m256i*)(y3 + j), a3l);
        _mm256_storeu_si256((__m256i*)(y3 + j + 8), a3h);
    }
    for (; j + 8 <= cols; j += 8) {
        __m256i sl = _mm256_loadu_si256((const __m256i*)(sums + j));
        __m256i kl = _mm256_loadu_si256((const __m256i*)(kc + j));
        __m256i a0 = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r0));
        __m256i a1 = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r1));
        __m256i a2 = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r2));
        __m256i a3 = _mm256_add_epi32(_mm256_mullo_epi32(z, sl), _mm256_mullo_epi32(kl, r3));
        const signed char* w8 = wv + (size_t)j * 4;
        const size_t wstep = (size_t)cols * 4;
        for (int k = 0; k < full; k += 4, w8 += wstep) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)w8);
            uint32_t p;
            memcpy(&p, x0 + k, 4); a0 = _mm256_dpbusd_epi32(a0, _mm256_set1_epi32((int)p), wl);
            memcpy(&p, x1 + k, 4); a1 = _mm256_dpbusd_epi32(a1, _mm256_set1_epi32((int)p), wl);
            memcpy(&p, x2 + k, 4); a2 = _mm256_dpbusd_epi32(a2, _mm256_set1_epi32((int)p), wl);
            memcpy(&p, x3 + k, 4); a3 = _mm256_dpbusd_epi32(a3, _mm256_set1_epi32((int)p), wl);
        }
        if (depth > full) {
            __m256i wl = _mm256_loadu_si256((const __m256i*)w8);
            uint32_t p = 0;
            memcpy(&p, x0 + full, (size_t)(depth - full)); a0 = _mm256_dpbusd_epi32(a0, _mm256_set1_epi32((int)p), wl);
            p = 0; memcpy(&p, x1 + full, (size_t)(depth - full)); a1 = _mm256_dpbusd_epi32(a1, _mm256_set1_epi32((int)p), wl);
            p = 0; memcpy(&p, x2 + full, (size_t)(depth - full)); a2 = _mm256_dpbusd_epi32(a2, _mm256_set1_epi32((int)p), wl);
            p = 0; memcpy(&p, x3 + full, (size_t)(depth - full)); a3 = _mm256_dpbusd_epi32(a3, _mm256_set1_epi32((int)p), wl);
        }
        _mm256_storeu_si256((__m256i*)(y0 + j), a0);
        _mm256_storeu_si256((__m256i*)(y1 + j), a1);
        _mm256_storeu_si256((__m256i*)(y2 + j), a2);
        _mm256_storeu_si256((__m256i*)(y3 + j), a3);
    }
    return j;
}
#endif

/* Keep the k summation order identical to the scalar path. */
static AVX2_FN int dot_float(const float* x, const float* b, int depth, int cols, float* y)
{
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256 lo = _mm256_setzero_ps(), hi = _mm256_setzero_ps();
        for (int k = 0; k < depth; k++) {
            const float* w = b + k * cols + j;
            __m256 value = _mm256_set1_ps(x[k]);
            lo = _mm256_fmadd_ps(value, _mm256_loadu_ps(w), lo);
            hi = _mm256_fmadd_ps(value, _mm256_loadu_ps(w + 8), hi);
        }
        _mm256_storeu_ps(y + j, lo);
        _mm256_storeu_ps(y + j + 8, hi);
    }
    if (j + 8 <= cols) {
        __m256 sum = _mm256_setzero_ps();
        for (int k = 0; k < depth; k++)
            sum = _mm256_fmadd_ps(_mm256_set1_ps(x[k]), _mm256_loadu_ps(b + k * cols + j), sum);
        _mm256_storeu_ps(y + j, sum);
        j += 8;
    }
    return j;
}

static AVX2_FN int dot_float4(const float* x0, const float* x1, const float* x2, const float* x3,
                             const float* b, int depth, int cols,
                             float* y0, float* y1, float* y2, float* y3)
{
    int j = 0;
    for (; j + 16 <= cols; j += 16) {
        __m256 lo0 = _mm256_setzero_ps(), hi0 = _mm256_setzero_ps();
        __m256 lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
        for (int k = 0; k < depth; k++) {
            const float* w = b + k * cols + j;
            __m256 wl = _mm256_loadu_ps(w), wh = _mm256_loadu_ps(w + 8);
            __m256 v = _mm256_set1_ps(x0[k]);
            lo0 = _mm256_fmadd_ps(v, wl, lo0);
            hi0 = _mm256_fmadd_ps(v, wh, hi0);
            v = _mm256_set1_ps(x1[k]);
            lo1 = _mm256_fmadd_ps(v, wl, lo1);
            hi1 = _mm256_fmadd_ps(v, wh, hi1);
            v = _mm256_set1_ps(x2[k]);
            lo2 = _mm256_fmadd_ps(v, wl, lo2);
            hi2 = _mm256_fmadd_ps(v, wh, hi2);
            v = _mm256_set1_ps(x3[k]);
            lo3 = _mm256_fmadd_ps(v, wl, lo3);
            hi3 = _mm256_fmadd_ps(v, wh, hi3);
        }
        _mm256_storeu_ps(y0 + j, lo0);
        _mm256_storeu_ps(y0 + j + 8, hi0);
        _mm256_storeu_ps(y1 + j, lo1);
        _mm256_storeu_ps(y1 + j + 8, hi1);
        _mm256_storeu_ps(y2 + j, lo2);
        _mm256_storeu_ps(y2 + j + 8, hi2);
        _mm256_storeu_ps(y3 + j, lo3);
        _mm256_storeu_ps(y3 + j + 8, hi3);
    }
    if (j + 8 <= cols) {
        __m256 lo0 = _mm256_setzero_ps(), lo1 = lo0, lo2 = lo0, lo3 = lo0;
        for (int k = 0; k < depth; k++) {
            const float* w = b + k * cols + j;
            __m256 wv = _mm256_loadu_ps(w);
            lo0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[k]), wv, lo0);
            lo1 = _mm256_fmadd_ps(_mm256_set1_ps(x1[k]), wv, lo1);
            lo2 = _mm256_fmadd_ps(_mm256_set1_ps(x2[k]), wv, lo2);
            lo3 = _mm256_fmadd_ps(_mm256_set1_ps(x3[k]), wv, lo3);
        }
        _mm256_storeu_ps(y0 + j, lo0);
        _mm256_storeu_ps(y1 + j, lo1);
        _mm256_storeu_ps(y2 + j, lo2);
        _mm256_storeu_ps(y3 + j, lo3);
        j += 8;
    }
    return j;
}
static AVX2_FN void matmuli_epilogue(const int32_t* src, const float* bias,
                                   float scale, float* dst, int cols)
{
    __m256 s = _mm256_set1_ps(scale);
    int j = 0;
    for (; j + 8 <= cols; j += 8) {
        __m256 v = _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(src + j)));
        v = _mm256_mul_ps(v, s);
        v = _mm256_add_ps(v, _mm256_loadu_ps(bias + j));
        _mm256_storeu_ps(dst + j, v);
    }
    for (; j < cols; j++) dst[j] = bias[j] + (float)src[j] * scale;
}

static AVX2_FN void matmul_panel16(const float* a, int lda, int M, int depth,
                                  const float* w, int ldb, int N, int j, float* o, int add)
{
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0;
        __m256 lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
        const float* x0 = a + (size_t)i * lda;
        const float* x1 = x0 + lda;
        const float* x2 = x1 + lda;
        const float* x3 = x2 + lda;
        for (int k = 0; k < depth; k++) {
            const float* wk = w + (size_t)k * ldb + j;
            __m256 wl = _mm256_loadu_ps(wk), wh = _mm256_loadu_ps(wk + 8);
            __m256 v = _mm256_set1_ps(x0[k]);
            lo0 = _mm256_fmadd_ps(v, wl, lo0); hi0 = _mm256_fmadd_ps(v, wh, hi0);
            v = _mm256_set1_ps(x1[k]);
            lo1 = _mm256_fmadd_ps(v, wl, lo1); hi1 = _mm256_fmadd_ps(v, wh, hi1);
            v = _mm256_set1_ps(x2[k]);
            lo2 = _mm256_fmadd_ps(v, wl, lo2); hi2 = _mm256_fmadd_ps(v, wh, hi2);
            v = _mm256_set1_ps(x3[k]);
            lo3 = _mm256_fmadd_ps(v, wl, lo3); hi3 = _mm256_fmadd_ps(v, wh, hi3);
        }
        float* y0 = o + (size_t)i * N + j;
        float* y1 = y0 + N;
        float* y2 = y1 + N;
        float* y3 = y2 + N;
        if (add) {
            lo0 = _mm256_add_ps(lo0, _mm256_loadu_ps(y0)); hi0 = _mm256_add_ps(hi0, _mm256_loadu_ps(y0 + 8));
            lo1 = _mm256_add_ps(lo1, _mm256_loadu_ps(y1)); hi1 = _mm256_add_ps(hi1, _mm256_loadu_ps(y1 + 8));
            lo2 = _mm256_add_ps(lo2, _mm256_loadu_ps(y2)); hi2 = _mm256_add_ps(hi2, _mm256_loadu_ps(y2 + 8));
            lo3 = _mm256_add_ps(lo3, _mm256_loadu_ps(y3)); hi3 = _mm256_add_ps(hi3, _mm256_loadu_ps(y3 + 8));
        }
        _mm256_storeu_ps(y0, lo0); _mm256_storeu_ps(y0 + 8, hi0);
        _mm256_storeu_ps(y1, lo1); _mm256_storeu_ps(y1 + 8, hi1);
        _mm256_storeu_ps(y2, lo2); _mm256_storeu_ps(y2 + 8, hi2);
        _mm256_storeu_ps(y3, lo3); _mm256_storeu_ps(y3 + 8, hi3);
    }
    for (; i < M; i++) {
        const float* x = a + (size_t)i * lda;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int k = 0; k < depth; k++) {
            const float* wk = w + (size_t)k * ldb + j;
            __m256 v = _mm256_set1_ps(x[k]);
            lo = _mm256_fmadd_ps(v, _mm256_loadu_ps(wk), lo);
            hi = _mm256_fmadd_ps(v, _mm256_loadu_ps(wk + 8), hi);
        }
        float* y = o + (size_t)i * N + j;
        if (add) {
            lo = _mm256_add_ps(lo, _mm256_loadu_ps(y));
            hi = _mm256_add_ps(hi, _mm256_loadu_ps(y + 8));
        }
        _mm256_storeu_ps(y, lo); _mm256_storeu_ps(y + 8, hi);
    }
}

static AVX2_FN void matmul_panel8(const float* a, int lda, int M, int depth,
                                 const float* w, int ldb, int N, int j, float* o, int add)
{
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        const float* x0 = a + (size_t)i * lda;
        const float* x1 = x0 + lda;
        const float* x2 = x1 + lda;
        const float* x3 = x2 + lda;
        for (int k = 0; k < depth; k++) {
            __m256 wv = _mm256_loadu_ps(w + (size_t)k * ldb + j);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[k]), wv, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(x1[k]), wv, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(x2[k]), wv, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(x3[k]), wv, s3);
        }
        float* y = o + (size_t)i * N + j;
        if (add) {
            s0 = _mm256_add_ps(s0, _mm256_loadu_ps(y));
            s1 = _mm256_add_ps(s1, _mm256_loadu_ps(y + N));
            s2 = _mm256_add_ps(s2, _mm256_loadu_ps(y + 2 * N));
            s3 = _mm256_add_ps(s3, _mm256_loadu_ps(y + 3 * N));
        }
        _mm256_storeu_ps(y, s0);
        _mm256_storeu_ps(y + N, s1);
        _mm256_storeu_ps(y + 2 * N, s2);
        _mm256_storeu_ps(y + 3 * N, s3);
    }
    for (; i < M; i++) {
        const float* x = a + (size_t)i * lda;
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < depth; k++)
            s = _mm256_fmadd_ps(_mm256_set1_ps(x[k]), _mm256_loadu_ps(w + (size_t)k * ldb + j), s);
        float* y = o + (size_t)i * N + j;
        if (add) s = _mm256_add_ps(s, _mm256_loadu_ps(y));
        _mm256_storeu_ps(y, s);
    }
}

static AVX2_FN void matmul_tail(const float* a, int lda, int M, int depth,
                               const float* w, int ldb, int N, int j, float* o, int add)
{
    int tail = N - j;
    __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(tail),
                                      _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    int i = 0;
    for (; i + 4 <= M; i += 4) {
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        const float* x0 = a + (size_t)i * lda;
        const float* x1 = x0 + lda, *x2 = x1 + lda, *x3 = x2 + lda;
        for (int k = 0; k < depth; k++) {
            __m256 wv = _mm256_maskload_ps(w + (size_t)k * ldb + j, mask);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[k]), wv, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(x1[k]), wv, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(x2[k]), wv, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(x3[k]), wv, s3);
        }
        float* y = o + (size_t)i * N + j;
        if (add) {
            s0 = _mm256_add_ps(s0, _mm256_maskload_ps(y, mask));
            s1 = _mm256_add_ps(s1, _mm256_maskload_ps(y + N, mask));
            s2 = _mm256_add_ps(s2, _mm256_maskload_ps(y + 2 * N, mask));
            s3 = _mm256_add_ps(s3, _mm256_maskload_ps(y + 3 * N, mask));
        }
        _mm256_maskstore_ps(y, mask, s0);
        _mm256_maskstore_ps(y + N, mask, s1);
        _mm256_maskstore_ps(y + 2 * N, mask, s2);
        _mm256_maskstore_ps(y + 3 * N, mask, s3);
    }
    for (; i < M; i++) {
        const float* x = a + (size_t)i * lda;
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < depth; k++)
            s = _mm256_fmadd_ps(_mm256_set1_ps(x[k]),
                                _mm256_maskload_ps(w + (size_t)k * ldb + j, mask), s);
        float* y = o + (size_t)i * N + j;
        if (add) s = _mm256_add_ps(s, _mm256_maskload_ps(y, mask));
        _mm256_maskstore_ps(y, mask, s);
    }
}

#endif

/* The weight blob stores column sums followed by pairs of centered int16
 * weights in [K/2,N,2] order. Subtract the activation zero point once per
 * column. Grouping two products into int32 also avoids int16 saturation. */
typedef struct {
    Eng* e;
    int depth, cols, rows, zero;
    const uint8_t* input;
    const int32_t* sums;
    const int16_t* weights;
#ifdef VNNI_FN
    const signed char* vnni_w;
    const int32_t* vnni_kc;
#endif
#ifdef CHOTU_NEON_DOT
    const uint8_t* dot_w;
    const int32_t* dot_kc;
#endif
    const float* bias;
    float scale;
    int32_t* output;
    float* projected;
} MatMulIJob;

#ifdef CHOTU_NEON
static void matmuli_neon4(const uint8_t* x0, const uint8_t* x1,
                          const uint8_t* x2, const uint8_t* x3,
                          int depth, int cols, int zero, const int32_t* sums,
                          const int16_t* weights,
                          int32_t* y0, int32_t* y1, int32_t* y2, int32_t* y3)
{
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        int32x4_t b0 = vmulq_n_s32(vld1q_s32(sums + c), -zero);
        int32x4_t b1 = vmulq_n_s32(vld1q_s32(sums + c + 4), -zero);
        int32x4_t b2 = vmulq_n_s32(vld1q_s32(sums + c + 8), -zero);
        int32x4_t b3 = vmulq_n_s32(vld1q_s32(sums + c + 12), -zero);
        int32x4_t a00 = b0, a01 = b1, a02 = b2, a03 = b3;
        int32x4_t a10 = b0, a11 = b1, a12 = b2, a13 = b3;
        int32x4_t a20 = b0, a21 = b1, a22 = b2, a23 = b3;
        int32x4_t a30 = b0, a31 = b1, a32 = b2, a33 = b3;
        for (int k = 0; k < depth; k += 2) {
            const int16_t* wp = weights + (size_t)k * cols + 2 * c;
            int16x8x2_t wa = vld2q_s16(wp);
            int16x8x2_t wb = vld2q_s16(wp + 16);
            int16x4_t wa0l = vget_low_s16(wa.val[0]), wa0h = vget_high_s16(wa.val[0]);
            int16x4_t wa1l = vget_low_s16(wa.val[1]), wa1h = vget_high_s16(wa.val[1]);
            int16x4_t wb0l = vget_low_s16(wb.val[0]), wb0h = vget_high_s16(wb.val[0]);
            int16x4_t wb1l = vget_low_s16(wb.val[1]), wb1h = vget_high_s16(wb.val[1]);
            #define NEON_ACC_ROW16(a0, a1, a2, a3, xr) do { \
                int16x4_t xa = vdup_n_s16((int16_t)(xr)[k]); \
                int16x4_t xb = vdup_n_s16((int16_t)(xr)[k + 1]); \
                (a0) = vmlal_s16((a0), wa0l, xa); \
                (a1) = vmlal_s16((a1), wa0h, xa); \
                (a2) = vmlal_s16((a2), wb0l, xa); \
                (a3) = vmlal_s16((a3), wb0h, xa); \
                (a0) = vmlal_s16((a0), wa1l, xb); \
                (a1) = vmlal_s16((a1), wa1h, xb); \
                (a2) = vmlal_s16((a2), wb1l, xb); \
                (a3) = vmlal_s16((a3), wb1h, xb); \
            } while (0)
            NEON_ACC_ROW16(a00, a01, a02, a03, x0);
            NEON_ACC_ROW16(a10, a11, a12, a13, x1);
            NEON_ACC_ROW16(a20, a21, a22, a23, x2);
            NEON_ACC_ROW16(a30, a31, a32, a33, x3);
            #undef NEON_ACC_ROW16
        }
        vst1q_s32(y0 + c, a00); vst1q_s32(y0 + c + 4, a01);
        vst1q_s32(y0 + c + 8, a02); vst1q_s32(y0 + c + 12, a03);
        vst1q_s32(y1 + c, a10); vst1q_s32(y1 + c + 4, a11);
        vst1q_s32(y1 + c + 8, a12); vst1q_s32(y1 + c + 12, a13);
        vst1q_s32(y2 + c, a20); vst1q_s32(y2 + c + 4, a21);
        vst1q_s32(y2 + c + 8, a22); vst1q_s32(y2 + c + 12, a23);
        vst1q_s32(y3 + c, a30); vst1q_s32(y3 + c + 4, a31);
        vst1q_s32(y3 + c + 8, a32); vst1q_s32(y3 + c + 12, a33);
    }
    for (; c + 8 <= cols; c += 8) {
        int32x4_t a0l = vmulq_n_s32(vld1q_s32(sums + c), -zero);
        int32x4_t a0h = vmulq_n_s32(vld1q_s32(sums + c + 4), -zero);
        int32x4_t a1l = a0l, a1h = a0h, a2l = a0l, a2h = a0h;
        int32x4_t a3l = a0l, a3h = a0h;
        for (int k = 0; k < depth; k += 2) {
            int16x8x2_t w = vld2q_s16(weights + (size_t)k * cols + 2 * c);
            int16x4_t w0l = vget_low_s16(w.val[0]), w0h = vget_high_s16(w.val[0]);
            int16x4_t w1l = vget_low_s16(w.val[1]), w1h = vget_high_s16(w.val[1]);
            int16x4_t xa = vdup_n_s16((int16_t)x0[k]);
            int16x4_t xb = vdup_n_s16((int16_t)x0[k + 1]);
            a0l = vmlal_s16(a0l, w0l, xa); a0h = vmlal_s16(a0h, w0h, xa);
            a0l = vmlal_s16(a0l, w1l, xb); a0h = vmlal_s16(a0h, w1h, xb);
            xa = vdup_n_s16((int16_t)x1[k]); xb = vdup_n_s16((int16_t)x1[k + 1]);
            a1l = vmlal_s16(a1l, w0l, xa); a1h = vmlal_s16(a1h, w0h, xa);
            a1l = vmlal_s16(a1l, w1l, xb); a1h = vmlal_s16(a1h, w1h, xb);
            xa = vdup_n_s16((int16_t)x2[k]); xb = vdup_n_s16((int16_t)x2[k + 1]);
            a2l = vmlal_s16(a2l, w0l, xa); a2h = vmlal_s16(a2h, w0h, xa);
            a2l = vmlal_s16(a2l, w1l, xb); a2h = vmlal_s16(a2h, w1h, xb);
            xa = vdup_n_s16((int16_t)x3[k]); xb = vdup_n_s16((int16_t)x3[k + 1]);
            a3l = vmlal_s16(a3l, w0l, xa); a3h = vmlal_s16(a3h, w0h, xa);
            a3l = vmlal_s16(a3l, w1l, xb); a3h = vmlal_s16(a3h, w1h, xb);
        }
        vst1q_s32(y0 + c, a0l); vst1q_s32(y0 + c + 4, a0h);
        vst1q_s32(y1 + c, a1l); vst1q_s32(y1 + c + 4, a1h);
        vst1q_s32(y2 + c, a2l); vst1q_s32(y2 + c + 4, a2h);
        vst1q_s32(y3 + c, a3l); vst1q_s32(y3 + c + 4, a3h);
    }
    for (; c < cols; c++) {
        int32_t s0 = -zero * sums[c], s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < depth; k += 2) {
            const int16_t* w = weights + (size_t)k * cols;
            int w0 = w[2 * c], w1 = w[2 * c + 1];
            s0 += x0[k] * w0 + x0[k + 1] * w1;
            s1 += x1[k] * w0 + x1[k + 1] * w1;
            s2 += x2[k] * w0 + x2[k + 1] * w1;
            s3 += x3[k] * w0 + x3[k + 1] * w1;
        }
        y0[c] = s0; y1[c] = s1; y2[c] = s2; y3[c] = s3;
    }
}

#ifdef CHOTU_NEON_DOT
/* Same column-shift packing as AVX-VNNI, but stored as unsigned bytes for
 * UDOT.  shift centers each column so packed = w - shift + 128 fits uint8;
 * the correction (shift - 128) * rowsum is applied at output init. */
static int neon_pack(Eng* e, int wid, const ValueDef* b, const int16_t* weights)
{
    if (!e->dotprod || !e->neon_w || wid < 0) return 0;
    if (e->neon_w[wid]) return 1;
    int depth = b->dims[0], cols = b->dims[1];
    int dpad = (depth + 3) & ~3;
    size_t n = (size_t)dpad * cols;
    uint8_t* wv = _aligned_malloc(n, 64);
    int32_t* kc = malloc((size_t)cols * sizeof *kc);
    if (!wv || !kc) { _aligned_free(wv); free(kc); return 0; }
    for (int j = 0; j < cols; j++) {
        int mn = INT_MAX, mx = INT_MIN;
        for (int k = 0; k < depth; k++) {
            int v = weights[(size_t)(k >> 1) * cols * 2 + j * 2 + (k & 1)];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        int span = mx - mn;
        if (span > 255) { _aligned_free(wv); free(kc); return 0; }
        int shift = mn + (span + 1) / 2;
        kc[j] = shift - 128;
        for (int k = 0; k < dpad; k++) {
            int v = 0;
            if (k < depth)
                v = weights[(size_t)(k >> 1) * cols * 2 + j * 2 + (k & 1)] - shift + 128;
            wv[((size_t)(k >> 2) * cols + j) * 4 + (k & 3)] = (uint8_t)v;
        }
    }
    e->neon_w[wid] = wv;
    e->neon_kc[wid] = kc;
    return 1;
}

static uint32_t neon_row_sum(const uint8_t* x, int depth)
{
    uint16x8_t s = vdupq_n_u16(0);
    int k = 0;
    for (; k + 16 <= depth; k += 16) {
        uint8x16_t v = vld1q_u8(x + k);
        s = vaddw_u8(s, vget_low_u8(v));
        s = vaddw_u8(s, vget_high_u8(v));
    }
    if (k + 8 <= depth) { s = vaddw_u8(s, vld1_u8(x + k)); k += 8; }
    uint32_t r = vaddlvq_u16(s);
    for (; k < depth; k++) r += x[k];
    return r;
}

static inline uint32_t neon_load4(const uint8_t* p)
{
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}

static NEON_DOT_FN void matmuli_dot4(const uint8_t* x0, const uint8_t* x1,
                                     const uint8_t* x2, const uint8_t* x3,
                                     int depth, int cols, int zero,
                                     const int32_t* sums, const int16_t* weights,
                                     const uint8_t* wv, const int32_t* kc,
                                     int32_t* y0, int32_t* y1, int32_t* y2, int32_t* y3)
{
    int32_t rs0 = (int32_t)neon_row_sum(x0, depth);
    int32_t rs1 = (int32_t)neon_row_sum(x1, depth);
    int32_t rs2 = (int32_t)neon_row_sum(x2, depth);
    int32_t rs3 = (int32_t)neon_row_sum(x3, depth);
    int full = depth & ~3;
    size_t wstep = (size_t)cols * 4;
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        int32x4_t k0 = vld1q_s32(kc + c), k1 = vld1q_s32(kc + c + 4);
        int32x4_t k2 = vld1q_s32(kc + c + 8), k3 = vld1q_s32(kc + c + 12);
        int32x4_t s0 = vld1q_s32(sums + c), s1 = vld1q_s32(sums + c + 4);
        int32x4_t s2 = vld1q_s32(sums + c + 8), s3 = vld1q_s32(sums + c + 12);
#define DOT4_INIT(a, k, s, rs) vreinterpretq_u32_s32(vsubq_s32( \
            vmulq_n_s32(k, rs), vmulq_n_s32(s, zero)))
        uint32x4_t a00 = DOT4_INIT(a00, k0, s0, rs0), a01 = DOT4_INIT(a01, k1, s1, rs0);
        uint32x4_t a02 = DOT4_INIT(a02, k2, s2, rs0), a03 = DOT4_INIT(a03, k3, s3, rs0);
        uint32x4_t a10 = DOT4_INIT(a10, k0, s0, rs1), a11 = DOT4_INIT(a11, k1, s1, rs1);
        uint32x4_t a12 = DOT4_INIT(a12, k2, s2, rs1), a13 = DOT4_INIT(a13, k3, s3, rs1);
        uint32x4_t a20 = DOT4_INIT(a20, k0, s0, rs2), a21 = DOT4_INIT(a21, k1, s1, rs2);
        uint32x4_t a22 = DOT4_INIT(a22, k2, s2, rs2), a23 = DOT4_INIT(a23, k3, s3, rs2);
        uint32x4_t a30 = DOT4_INIT(a30, k0, s0, rs3), a31 = DOT4_INIT(a31, k1, s1, rs3);
        uint32x4_t a32 = DOT4_INIT(a32, k2, s2, rs3), a33 = DOT4_INIT(a33, k3, s3, rs3);
        const uint8_t* wp = wv + (size_t)c * 4;
        int kb = 0;
        for (; kb < full; kb += 4, wp += wstep) {
            uint8x16_t w0 = vld1q_u8(wp), w1 = vld1q_u8(wp + 16);
            uint8x16_t w2 = vld1q_u8(wp + 32), w3 = vld1q_u8(wp + 48);
            uint8x16_t xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x0 + kb)));
            a00 = vdotq_u32(a00, xv, w0); a01 = vdotq_u32(a01, xv, w1);
            a02 = vdotq_u32(a02, xv, w2); a03 = vdotq_u32(a03, xv, w3);
            xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x1 + kb)));
            a10 = vdotq_u32(a10, xv, w0); a11 = vdotq_u32(a11, xv, w1);
            a12 = vdotq_u32(a12, xv, w2); a13 = vdotq_u32(a13, xv, w3);
            xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x2 + kb)));
            a20 = vdotq_u32(a20, xv, w0); a21 = vdotq_u32(a21, xv, w1);
            a22 = vdotq_u32(a22, xv, w2); a23 = vdotq_u32(a23, xv, w3);
            xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x3 + kb)));
            a30 = vdotq_u32(a30, xv, w0); a31 = vdotq_u32(a31, xv, w1);
            a32 = vdotq_u32(a32, xv, w2); a33 = vdotq_u32(a33, xv, w3);
        }
        if (full < depth) {
            uint8x16_t w0 = vld1q_u8(wp), w1 = vld1q_u8(wp + 16);
            uint8x16_t w2 = vld1q_u8(wp + 32), w3 = vld1q_u8(wp + 48);
            uint32_t p = 0;
            uint8x16_t xv;
            memcpy(&p, x0 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a00 = vdotq_u32(a00, xv, w0); a01 = vdotq_u32(a01, xv, w1);
            a02 = vdotq_u32(a02, xv, w2); a03 = vdotq_u32(a03, xv, w3);
            p = 0; memcpy(&p, x1 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a10 = vdotq_u32(a10, xv, w0); a11 = vdotq_u32(a11, xv, w1);
            a12 = vdotq_u32(a12, xv, w2); a13 = vdotq_u32(a13, xv, w3);
            p = 0; memcpy(&p, x2 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a20 = vdotq_u32(a20, xv, w0); a21 = vdotq_u32(a21, xv, w1);
            a22 = vdotq_u32(a22, xv, w2); a23 = vdotq_u32(a23, xv, w3);
            p = 0; memcpy(&p, x3 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a30 = vdotq_u32(a30, xv, w0); a31 = vdotq_u32(a31, xv, w1);
            a32 = vdotq_u32(a32, xv, w2); a33 = vdotq_u32(a33, xv, w3);
        }
        vst1q_s32(y0 + c, vreinterpretq_s32_u32(a00)); vst1q_s32(y0 + c + 4, vreinterpretq_s32_u32(a01));
        vst1q_s32(y0 + c + 8, vreinterpretq_s32_u32(a02)); vst1q_s32(y0 + c + 12, vreinterpretq_s32_u32(a03));
        vst1q_s32(y1 + c, vreinterpretq_s32_u32(a10)); vst1q_s32(y1 + c + 4, vreinterpretq_s32_u32(a11));
        vst1q_s32(y1 + c + 8, vreinterpretq_s32_u32(a12)); vst1q_s32(y1 + c + 12, vreinterpretq_s32_u32(a13));
        vst1q_s32(y2 + c, vreinterpretq_s32_u32(a20)); vst1q_s32(y2 + c + 4, vreinterpretq_s32_u32(a21));
        vst1q_s32(y2 + c + 8, vreinterpretq_s32_u32(a22)); vst1q_s32(y2 + c + 12, vreinterpretq_s32_u32(a23));
        vst1q_s32(y3 + c, vreinterpretq_s32_u32(a30)); vst1q_s32(y3 + c + 4, vreinterpretq_s32_u32(a31));
        vst1q_s32(y3 + c + 8, vreinterpretq_s32_u32(a32)); vst1q_s32(y3 + c + 12, vreinterpretq_s32_u32(a33));
    }
    for (; c + 8 <= cols; c += 8) {
        int32x4_t k0 = vld1q_s32(kc + c), k1 = vld1q_s32(kc + c + 4);
        int32x4_t s0 = vld1q_s32(sums + c), s1 = vld1q_s32(sums + c + 4);
        uint32x4_t a00 = DOT4_INIT(a00, k0, s0, rs0), a01 = DOT4_INIT(a01, k1, s1, rs0);
        uint32x4_t a10 = DOT4_INIT(a10, k0, s0, rs1), a11 = DOT4_INIT(a11, k1, s1, rs1);
        uint32x4_t a20 = DOT4_INIT(a20, k0, s0, rs2), a21 = DOT4_INIT(a21, k1, s1, rs2);
        uint32x4_t a30 = DOT4_INIT(a30, k0, s0, rs3), a31 = DOT4_INIT(a31, k1, s1, rs3);
        const uint8_t* wp = wv + (size_t)c * 4;
        int kb = 0;
        for (; kb < full; kb += 4, wp += wstep) {
            uint8x16_t w0 = vld1q_u8(wp), w1 = vld1q_u8(wp + 16);
            uint8x16_t xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x0 + kb)));
            a00 = vdotq_u32(a00, xv, w0); a01 = vdotq_u32(a01, xv, w1);
            xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x1 + kb)));
            a10 = vdotq_u32(a10, xv, w0); a11 = vdotq_u32(a11, xv, w1);
            xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x2 + kb)));
            a20 = vdotq_u32(a20, xv, w0); a21 = vdotq_u32(a21, xv, w1);
            xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x3 + kb)));
            a30 = vdotq_u32(a30, xv, w0); a31 = vdotq_u32(a31, xv, w1);
        }
        if (full < depth) {
            uint8x16_t w0 = vld1q_u8(wp), w1 = vld1q_u8(wp + 16);
            uint32_t p = 0; uint8x16_t xv;
            memcpy(&p, x0 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a00 = vdotq_u32(a00, xv, w0); a01 = vdotq_u32(a01, xv, w1);
            p = 0; memcpy(&p, x1 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a10 = vdotq_u32(a10, xv, w0); a11 = vdotq_u32(a11, xv, w1);
            p = 0; memcpy(&p, x2 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a20 = vdotq_u32(a20, xv, w0); a21 = vdotq_u32(a21, xv, w1);
            p = 0; memcpy(&p, x3 + full, (size_t)(depth - full));
            xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a30 = vdotq_u32(a30, xv, w0); a31 = vdotq_u32(a31, xv, w1);
        }
        vst1q_s32(y0 + c, vreinterpretq_s32_u32(a00)); vst1q_s32(y0 + c + 4, vreinterpretq_s32_u32(a01));
        vst1q_s32(y1 + c, vreinterpretq_s32_u32(a10)); vst1q_s32(y1 + c + 4, vreinterpretq_s32_u32(a11));
        vst1q_s32(y2 + c, vreinterpretq_s32_u32(a20)); vst1q_s32(y2 + c + 4, vreinterpretq_s32_u32(a21));
        vst1q_s32(y3 + c, vreinterpretq_s32_u32(a30)); vst1q_s32(y3 + c + 4, vreinterpretq_s32_u32(a31));
    }
#undef DOT4_INIT
    for (; c < cols; c++) {
        int32_t s0 = -zero * sums[c], s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < depth; k += 2) {
            const int16_t* w = weights + (size_t)k * cols;
            int w0 = w[2 * c], w1 = w[2 * c + 1];
            s0 += x0[k] * w0 + x0[k + 1] * w1;
            s1 += x1[k] * w0 + x1[k + 1] * w1;
            s2 += x2[k] * w0 + x2[k + 1] * w1;
            s3 += x3[k] * w0 + x3[k + 1] * w1;
        }
        y0[c] = s0; y1[c] = s1; y2[c] = s2; y3[c] = s3;
    }
}

static NEON_DOT_FN void matmuli_dot1(const uint8_t* x, int depth, int cols, int zero,
                                     const int32_t* sums, const int16_t* weights,
                                     const uint8_t* wv, const int32_t* kc, int32_t* y)
{
    int32_t rs = (int32_t)neon_row_sum(x, depth);
    int full = depth & ~3;
    size_t wstep = (size_t)cols * 4;
    int c = 0;
    for (; c + 16 <= cols; c += 16) {
        int32x4_t k0 = vld1q_s32(kc + c), k1 = vld1q_s32(kc + c + 4);
        int32x4_t k2 = vld1q_s32(kc + c + 8), k3 = vld1q_s32(kc + c + 12);
        int32x4_t s0 = vld1q_s32(sums + c), s1 = vld1q_s32(sums + c + 4);
        int32x4_t s2 = vld1q_s32(sums + c + 8), s3 = vld1q_s32(sums + c + 12);
        uint32x4_t a0 = vreinterpretq_u32_s32(vsubq_s32(vmulq_n_s32(k0, rs), vmulq_n_s32(s0, zero)));
        uint32x4_t a1 = vreinterpretq_u32_s32(vsubq_s32(vmulq_n_s32(k1, rs), vmulq_n_s32(s1, zero)));
        uint32x4_t a2 = vreinterpretq_u32_s32(vsubq_s32(vmulq_n_s32(k2, rs), vmulq_n_s32(s2, zero)));
        uint32x4_t a3 = vreinterpretq_u32_s32(vsubq_s32(vmulq_n_s32(k3, rs), vmulq_n_s32(s3, zero)));
        const uint8_t* wp = wv + (size_t)c * 4;
        int kb = 0;
        for (; kb < full; kb += 4, wp += wstep) {
            uint8x16_t xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x + kb)));
            a0 = vdotq_u32(a0, xv, vld1q_u8(wp));
            a1 = vdotq_u32(a1, xv, vld1q_u8(wp + 16));
            a2 = vdotq_u32(a2, xv, vld1q_u8(wp + 32));
            a3 = vdotq_u32(a3, xv, vld1q_u8(wp + 48));
        }
        if (full < depth) {
            uint32_t p = 0;
            memcpy(&p, x + full, (size_t)(depth - full));
            uint8x16_t xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a0 = vdotq_u32(a0, xv, vld1q_u8(wp));
            a1 = vdotq_u32(a1, xv, vld1q_u8(wp + 16));
            a2 = vdotq_u32(a2, xv, vld1q_u8(wp + 32));
            a3 = vdotq_u32(a3, xv, vld1q_u8(wp + 48));
        }
        vst1q_s32(y + c, vreinterpretq_s32_u32(a0));
        vst1q_s32(y + c + 4, vreinterpretq_s32_u32(a1));
        vst1q_s32(y + c + 8, vreinterpretq_s32_u32(a2));
        vst1q_s32(y + c + 12, vreinterpretq_s32_u32(a3));
    }
    for (; c + 8 <= cols; c += 8) {
        int32x4_t k0 = vld1q_s32(kc + c), k1 = vld1q_s32(kc + c + 4);
        int32x4_t s0 = vld1q_s32(sums + c), s1 = vld1q_s32(sums + c + 4);
        uint32x4_t a0 = vreinterpretq_u32_s32(vsubq_s32(vmulq_n_s32(k0, rs), vmulq_n_s32(s0, zero)));
        uint32x4_t a1 = vreinterpretq_u32_s32(vsubq_s32(vmulq_n_s32(k1, rs), vmulq_n_s32(s1, zero)));
        const uint8_t* wp = wv + (size_t)c * 4;
        int kb = 0;
        for (; kb < full; kb += 4, wp += wstep) {
            uint8x16_t xv = vreinterpretq_u8_u32(vdupq_n_u32(neon_load4(x + kb)));
            a0 = vdotq_u32(a0, xv, vld1q_u8(wp));
            a1 = vdotq_u32(a1, xv, vld1q_u8(wp + 16));
        }
        if (full < depth) {
            uint32_t p = 0;
            memcpy(&p, x + full, (size_t)(depth - full));
            uint8x16_t xv = vreinterpretq_u8_u32(vdupq_n_u32(p));
            a0 = vdotq_u32(a0, xv, vld1q_u8(wp));
            a1 = vdotq_u32(a1, xv, vld1q_u8(wp + 16));
        }
        vst1q_s32(y + c, vreinterpretq_s32_u32(a0));
        vst1q_s32(y + c + 4, vreinterpretq_s32_u32(a1));
    }
    for (; c < cols; c++) {
        int32_t s = -zero * sums[c];
        for (int k = 0; k < depth; k += 2) {
            const int16_t* w = weights + (size_t)k * cols;
            s += x[k] * w[2 * c] + x[k + 1] * w[2 * c + 1];
        }
        y[c] = s;
    }
}
#endif

static void matmuli_epilogue_neon(const int32_t* src, const float* bias,
                                  float scale, float* dst, int n)
{
    int i = 0;
    float32x4_t vs = vdupq_n_f32(scale);
    for (; i + 4 <= n; i += 4) {
        float32x4_t x = vcvtq_f32_s32(vld1q_s32(src + i));
        float32x4_t b = vld1q_f32(bias + i);
        vst1q_f32(dst + i, vaddq_f32(b, vmulq_f32(x, vs)));
    }
    for (; i < n; i++) dst[i] = bias[i] + (float)src[i] * scale;
}
#endif

static void matmuli_range(void* p, int tid, int nt)
{
    MatMulIJob* j = (MatMulIJob*)p;
    Eng* e = j->e;
    (void)e;
    int depth = j->depth, cols = j->cols, rows = j->rows, zero = j->zero;
    const uint8_t* input = j->input;
    const int32_t* sums = j->sums;
    const int16_t* weights = j->weights;
    const float* bias = j->bias;
    int32_t* output = j->output;
    float* projected = j->projected;
    int groups = rows / 4;
    int end = tid == nt - 1 ? rows : (groups * (tid + 1) / nt) * 4;
    int i = (groups * tid / nt) * 4;
    int32_t scratch[4][1280];
#ifdef VNNI_FN
    const signed char* vnni_w = j->vnni_w;
    const int32_t* vnni_kc = j->vnni_kc;
#endif
#ifdef CHOTU_NEON_DOT
    const uint8_t* dot_w = j->dot_w;
    const int32_t* dot_kc = j->dot_kc;
#endif

    for (; i < end; ) {
#ifdef AVX2_FN
        if (e->avx2 && depth <= 512 && i + 4 <= rows) {
            int32_t* y0 = bias ? scratch[0] : output + i * cols;
            int32_t* y1 = bias ? scratch[1] : output + (i + 1) * cols;
            int32_t* y2 = bias ? scratch[2] : output + (i + 2) * cols;
            int32_t* y3 = bias ? scratch[3] : output + (i + 3) * cols;
            int first;
#ifdef VNNI_FN
            if (vnni_w)
                first = dot_vnni4(input + i * depth, input + (i + 1) * depth,
                                  input + (i + 2) * depth, input + (i + 3) * depth,
                                  depth, cols, vnni_w, vnni_kc, sums, zero,
                                  y0, y1, y2, y3);
            else
#endif
            first = dot_pairs4(input + i * depth, input + (i + 1) * depth,
                                   input + (i + 2) * depth, input + (i + 3) * depth,
                                   depth, cols, weights, sums, zero, y0, y1, y2, y3);
            if (first < cols) {
                int32_t* ys[4] = {y0, y1, y2, y3};
                for (int r = 0; r < 4; r++) {
                    const uint8_t* x = input + (i + r) * depth;
                    int32_t* y = ys[r];
                    for (int j = first; j < cols; j++) y[j] = -zero * sums[j];
                    for (int k = 0; k < depth; k += 2) {
                        const int16_t* w = weights + k * cols;
                        for (int j = first; j < cols; j++)
                            y[j] += x[k] * w[2*j] + x[k+1] * w[2*j+1];
                    }
                }
            }
            if (bias) {
#ifdef AVX2_FN
                if (e->avx2) {
                    for (int r = 0; r < 4; r++)
                        matmuli_epilogue(scratch[r], bias, j->scale,
                                         projected + (size_t)(i + r) * cols, cols);
                } else
#endif
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < cols; c++)
                        projected[(i + r) * cols + c] = bias[c] + (float)scratch[r][c] * j->scale;
            }
            i += 4;
            continue;
        }
#endif
#ifdef CHOTU_NEON_DOT
        if (i + 4 <= rows && dot_w) {
            int32_t* y0 = bias ? scratch[0] : output + (size_t)i * cols;
            int32_t* y1 = bias ? scratch[1] : output + (size_t)(i + 1) * cols;
            int32_t* y2 = bias ? scratch[2] : output + (size_t)(i + 2) * cols;
            int32_t* y3 = bias ? scratch[3] : output + (size_t)(i + 3) * cols;
            matmuli_dot4(input + (size_t)i * depth, input + (size_t)(i + 1) * depth,
                         input + (size_t)(i + 2) * depth, input + (size_t)(i + 3) * depth,
                         depth, cols, zero, sums, weights, dot_w, dot_kc, y0, y1, y2, y3);
            if (bias) {
                for (int r = 0; r < 4; r++)
                    matmuli_epilogue_neon(scratch[r], bias, j->scale,
                                          projected + (size_t)(i + r) * cols, cols);
            }
            i += 4;
            continue;
        }
#endif
#ifdef CHOTU_NEON
        if (i + 4 <= rows) {
            int32_t* y0 = bias ? scratch[0] : output + (size_t)i * cols;
            int32_t* y1 = bias ? scratch[1] : output + (size_t)(i + 1) * cols;
            int32_t* y2 = bias ? scratch[2] : output + (size_t)(i + 2) * cols;
            int32_t* y3 = bias ? scratch[3] : output + (size_t)(i + 3) * cols;
            matmuli_neon4(input + (size_t)i * depth, input + (size_t)(i + 1) * depth,
                          input + (size_t)(i + 2) * depth, input + (size_t)(i + 3) * depth,
                          depth, cols, zero, sums, weights, y0, y1, y2, y3);
            if (bias) {
                for (int r = 0; r < 4; r++)
                    matmuli_epilogue_neon(scratch[r], bias, j->scale,
                                          projected + (size_t)(i + r) * cols, cols);
            }
            i += 4;
            continue;
        }
#endif
        if (i + 4 <= rows) {
            int32_t* ys[4];
            const uint8_t* xr[4];
            for (int r = 0; r < 4; r++) {
                ys[r] = bias ? scratch[r] : output + (i + r) * cols;
                xr[r] = input + (i + r) * depth;
            }
            for (int cb = 0; cb < cols; cb += 64) {
                int cn = cols - cb < 64 ? cols - cb : 64;
                int32_t acc[4][64];
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < cn; c++)
                        acc[r][c] = -zero * sums[cb + c];
                for (int k = 0; k < depth; k += 2) {
                    const int16_t* wp = weights + (size_t)k * cols + 2 * cb;
                    int x0a = xr[0][k], x0b = xr[0][k + 1];
                    int x1a = xr[1][k], x1b = xr[1][k + 1];
                    int x2a = xr[2][k], x2b = xr[2][k + 1];
                    int x3a = xr[3][k], x3b = xr[3][k + 1];
                    for (int c = 0; c < cn; c++) {
                        int w0 = wp[2 * c], w1 = wp[2 * c + 1];
                        acc[0][c] += x0a * w0 + x0b * w1;
                        acc[1][c] += x1a * w0 + x1b * w1;
                        acc[2][c] += x2a * w0 + x2b * w1;
                        acc[3][c] += x3a * w0 + x3b * w1;
                    }
                }
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < cn; c++)
                        ys[r][cb + c] = acc[r][c];
            }
            if (bias) {
                for (int r = 0; r < 4; r++)
                    for (int c = 0; c < cols; c++)
                        projected[(size_t)(i + r) * cols + c] = bias[c] + (float)scratch[r][c] * j->scale;
            }
            i += 4;
            continue;
        }
        const uint8_t* x = input + i * depth;
        int32_t* y = bias ? scratch[0] : output + i * cols;
#ifdef CHOTU_NEON_DOT
        if (dot_w) {
            matmuli_dot1(x, depth, cols, zero, sums, weights, dot_w, dot_kc, y);
            if (bias)
                matmuli_epilogue_neon(scratch[0], bias, j->scale,
                                      projected + (size_t)i * cols, cols);
            i++;
            continue;
        }
#endif
        int first = 0;
#ifdef AVX2_FN
        if (e->avx2) {
#ifdef VNNI_FN
            if (vnni_w)
                first = dot_vnni(x, depth, cols, vnni_w, vnni_kc, sums, zero, y);
            else
#endif
            first = dot_pairs(x, depth, cols, weights, sums, zero, y);
        }
#endif
        if (first < cols) {
            for (int c = first; c < cols; c++) y[c] = -zero * sums[c];
            for (int k = 0; k < depth; k += 2) {
                const int16_t* w = weights + k * cols;
                for (int c = first; c < cols; c++)
                    y[c] += x[k] * w[2*c] + x[k+1] * w[2*c+1];
            }
        }
        if (bias) {
#ifdef AVX2_FN
            if (e->avx2) {
                matmuli_epilogue(y, bias, j->scale, projected + (size_t)i * cols, cols);
            } else
#endif
            for (int c = 0; c < cols; c++)
                projected[i * cols + c] = bias[c] + (float)y[c] * j->scale;
        }
        i++;
    }
}

static void k_matmuli(Eng* e, const NodeDef* n, const float* bias, float scale)
{
    const ValueDef* a = &e->values[n->in[0]];
    const ValueDef* b = &e->values[n->in[1]];
    int depth = b->dims[0], cols = b->dims[1];
    int rows = vcount(a) / depth;
    const uint8_t* input = D(n->in[0]);
    const int32_t* sums = D(n->in[1]);
    const int16_t* weights = (const int16_t*)(sums + cols);
    int zero = *(const uint8_t*)D(n->in[2]);
    /* A fused projection needs only one row of int32 scratch. The widest
     * projection in this model has 1280 columns. */
    int32_t* output = D(n->out[0]);
    float* projected = D(n->out[0]);
    if (bias && cols > 1280) {
        e->error = 1;
        return;
    }
    MatMulIJob j;
    j.e = e;
    j.depth = depth; j.cols = cols; j.rows = rows; j.zero = zero;
    j.input = input; j.sums = sums; j.weights = weights;
    j.bias = bias; j.scale = scale;
    j.output = output; j.projected = projected;
#ifdef VNNI_FN
    j.vnni_w = NULL;
    j.vnni_kc = NULL;
    if (e->avx2 && e->vnni && depth <= 512 &&
        vnni_pack(e, n->in[1], b, weights)) {
        j.vnni_w = e->vnni_w[n->in[1]];
        j.vnni_kc = e->vnni_kc[n->in[1]];
    }
#endif
#ifdef CHOTU_NEON_DOT
    j.dot_w = NULL;
    j.dot_kc = NULL;
    if (e->dotprod && depth <= 512 &&
        neon_pack(e, n->in[1], b, weights)) {
        j.dot_w = e->neon_w[n->in[1]];
        j.dot_kc = e->neon_kc[n->in[1]];
    }
#endif
    if (rows >= 16 && (int64_t)rows * depth * cols >= (1 << 18))
        eng_parallel(e, matmuli_range, &j, (rows + 3) / 4);
    else
        matmuli_range(&j, 0, 1);
}

typedef struct {
    const float* A;
    const float* B;
    float* O;
    int M, K, N, ba, bb, nb, block, ldb, bstride, panels;
    int mtiles, mstep;
#ifdef _WIN32
    volatile eng_atomic_t next_task;
#endif
} MatMulPortableJob;

static void matmul_portable_panel(const float* a, int lda, int M, int depth,
                                  const float* w, int ldb, int N, int j, int jw,
                                  float* o, int add)
{
    int i = 0;
#ifdef CHOTU_NEON
    if (jw == 8) {
        for (; i + 4 <= M; i += 4) {
            float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00;
            float32x4_t a10 = a00, a11 = a00, a20 = a00, a21 = a00, a30 = a00, a31 = a00;
            const float* x0 = a + (size_t)i * lda;
            const float* x1 = x0 + lda, *x2 = x1 + lda, *x3 = x2 + lda;
            for (int k = 0; k < depth; k++) {
                const float* wk = w + (size_t)k * ldb + j;
                float32x4_t w0 = vld1q_f32(wk), w1 = vld1q_f32(wk + 4);
                float32x4_t v0 = vdupq_n_f32(x0[k]), v1 = vdupq_n_f32(x1[k]);
                float32x4_t v2 = vdupq_n_f32(x2[k]), v3 = vdupq_n_f32(x3[k]);
                a00 = vfmaq_f32(a00, v0, w0); a01 = vfmaq_f32(a01, v0, w1);
                a10 = vfmaq_f32(a10, v1, w0); a11 = vfmaq_f32(a11, v1, w1);
                a20 = vfmaq_f32(a20, v2, w0); a21 = vfmaq_f32(a21, v2, w1);
                a30 = vfmaq_f32(a30, v3, w0); a31 = vfmaq_f32(a31, v3, w1);
            }
            float* y0 = o + (size_t)i * N + j;
            float* y1 = y0 + N, *y2 = y1 + N, *y3 = y2 + N;
            if (add) {
                a00 = vaddq_f32(a00, vld1q_f32(y0)); a01 = vaddq_f32(a01, vld1q_f32(y0 + 4));
                a10 = vaddq_f32(a10, vld1q_f32(y1)); a11 = vaddq_f32(a11, vld1q_f32(y1 + 4));
                a20 = vaddq_f32(a20, vld1q_f32(y2)); a21 = vaddq_f32(a21, vld1q_f32(y2 + 4));
                a30 = vaddq_f32(a30, vld1q_f32(y3)); a31 = vaddq_f32(a31, vld1q_f32(y3 + 4));
            }
            vst1q_f32(y0, a00); vst1q_f32(y0 + 4, a01);
            vst1q_f32(y1, a10); vst1q_f32(y1 + 4, a11);
            vst1q_f32(y2, a20); vst1q_f32(y2 + 4, a21);
            vst1q_f32(y3, a30); vst1q_f32(y3 + 4, a31);
        }
        for (; i < M; i++) {
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
            const float* x = a + (size_t)i * lda;
            for (int k = 0; k < depth; k++) {
                const float* wk = w + (size_t)k * ldb + j;
                float32x4_t xv = vdupq_n_f32(x[k]);
                a0 = vfmaq_f32(a0, xv, vld1q_f32(wk));
                a1 = vfmaq_f32(a1, xv, vld1q_f32(wk + 4));
            }
            float* y = o + (size_t)i * N + j;
            if (add) { a0 = vaddq_f32(a0, vld1q_f32(y)); a1 = vaddq_f32(a1, vld1q_f32(y + 4)); }
            vst1q_f32(y, a0); vst1q_f32(y + 4, a1);
        }
        return;
    }
#endif
    for (; jw == 8 && i + 4 <= M; i += 4) {
        float a0[8] = {0}, a1[8] = {0}, a2[8] = {0}, a3[8] = {0};
        const float* x0 = a + (size_t)i * lda;
        const float* x1 = x0 + lda;
        const float* x2 = x1 + lda;
        const float* x3 = x2 + lda;
        for (int k = 0; k < depth; k++) {
            float v0 = x0[k], v1 = x1[k], v2 = x2[k], v3 = x3[k];
            const float* wk = w + (size_t)k * ldb + j;
            for (int c = 0; c < 8; c++) {
                float wv = wk[c];
                a0[c] = fmaf(v0, wv, a0[c]);
                a1[c] = fmaf(v1, wv, a1[c]);
                a2[c] = fmaf(v2, wv, a2[c]);
                a3[c] = fmaf(v3, wv, a3[c]);
            }
        }
        float* y0 = o + (size_t)i * N + j;
        float* y1 = y0 + N;
        float* y2 = y1 + N;
        float* y3 = y2 + N;
        if (add) {
            for (int c = 0; c < 8; c++) {
                y0[c] += a0[c]; y1[c] += a1[c]; y2[c] += a2[c]; y3[c] += a3[c];
            }
        } else {
            for (int c = 0; c < 8; c++) {
                y0[c] = a0[c]; y1[c] = a1[c]; y2[c] = a2[c]; y3[c] = a3[c];
            }
        }
    }
    for (; i < M; i++) {
        const float* x = a + (size_t)i * lda;
        float acc[8] = {0};
        for (int k = 0; k < depth; k++) {
            float xv = x[k];
            const float* wk = w + (size_t)k * ldb + j;
            for (int c = 0; c < jw; c++)
                acc[c] = fmaf(xv, wk[c], acc[c]);
        }
        float* y = o + (size_t)i * N + j;
        if (add) for (int c = 0; c < jw; c++) y[c] += acc[c];
        else for (int c = 0; c < jw; c++) y[c] = acc[c];
    }
}

static void matmul_portable_tasks(void* p, int tid, int nt)
{
    MatMulPortableJob* job = (MatMulPortableJob*)p;
    (void)tid; (void)nt;
    int total = job->nb * job->panels * job->mtiles;
#ifndef _WIN32
    int seq = tid;
#endif
    for (;;) {
#ifdef _WIN32
        int t = (int)InterlockedIncrement(&job->next_task) - 1;
#else
        int t = seq;
        seq += nt;
#endif
        if (t >= total) break;
        int mt = (t / job->panels) % job->mtiles;
        int bi = t / (job->panels * job->mtiles);
        int pi = t % job->panels;
        int m0 = mt * job->mstep;
        int mlen = job->M - m0;
        if (mlen > job->mstep) mlen = job->mstep;
        int j = pi * 8;
        int jw = job->N - j < 8 ? job->N - j : 8;
        const float* a = job->A + (size_t)(job->ba == 1 ? 0 : bi) * job->M * job->K
                         + (size_t)m0 * job->K;
        const float* b = job->B + (size_t)(job->bb == 1 ? 0 : bi) * job->K * job->N;
        float* o = job->O + (size_t)bi * job->M * job->N + (size_t)m0 * job->N;
        for (int base = 0; base < job->K; base += job->block) {
            int depth = job->K - base < job->block ? job->K - base : job->block;
            matmul_portable_panel(a + base, job->K, mlen, depth,
                                  b + (size_t)base * job->N, job->N, job->N,
                                  j, jw, o, base != 0);
        }
    }
}

#ifdef AVX2_FN
typedef struct {
    Eng* e;
    const float* A;
    const float* BP;
    float* O;
    int M, K, N, ba, bb, nb, block, ldb, bstride, panels;
#ifdef _WIN32
    volatile eng_atomic_t next_task;
#endif
} MatMulJob;

static void matmul_tasks(void* p, int tid, int nt)
{
    MatMulJob* job = (MatMulJob*)p;
    (void)tid; (void)nt;
    int n16 = job->N / 16;
    int rem = job->N % 16;
    int has8 = rem >= 8;
    int hasTail = (rem & 7) != 0;
    int total = job->nb * job->panels;
#ifndef _WIN32
    int seq = tid;
#endif
    for (;;) {
#ifdef _WIN32
        int t = (int)InterlockedIncrement(&job->next_task) - 1;
#else
        int t = seq;
        seq += nt;
#endif
        if (t >= total) break;
        int bi = t / job->panels;
        int pi = t - bi * job->panels;
        int j, kind;
        if (pi < n16) { j = pi * 16; kind = 16; }
        else if (has8 && pi == n16) { j = n16 * 16; kind = 8; }
        else { j = n16 * 16 + (has8 ? 8 : 0); kind = 0; }
        (void)hasTail;
        const float* a = job->A + (size_t)(job->ba == 1 ? 0 : bi) * job->M * job->K;
        const float* b = job->BP + (size_t)bi * job->bstride;
        float* o = job->O + (size_t)bi * job->M * job->N;
        for (int base = 0; base < job->K; base += job->block) {
            int depth = job->K - base < job->block ? job->K - base : job->block;
            const float* ap = a + base;
            const float* w = b + (size_t)base * job->ldb;
            if (kind == 16)
                matmul_panel16(ap, job->K, job->M, depth, w, job->ldb, job->N, j, o, base != 0);
            else if (kind == 8)
                matmul_panel8(ap, job->K, job->M, depth, w, job->ldb, job->N, j, o, base != 0);
            else
                matmul_tail(ap, job->K, job->M, depth, w, job->ldb, job->N, j, o, base != 0);
        }
    }
}
#endif

static void k_matmul(Eng* e, const NodeDef* n)
{
    const ValueDef* va = &e->values[n->in[0]];
    const ValueDef* vb = &e->values[n->in[1]];
    int ra = va->rank, rb = vb->rank;
    int M = va->dims[ra - 2], K = va->dims[ra - 1];
    int N = vb->dims[rb - 1];
    int ba = 1, bb = 1;
    for (int i = 0; i < ra - 2; i++) ba *= va->dims[i];
    for (int i = 0; i < rb - 2; i++) bb *= vb->dims[i];
    int nb = ba > bb ? ba : bb;

    if (vb->dims[rb - 2] != K) abort();
    const float* A = D(n->in[0]);
    const float* B = D(n->in[1]);
    float* O = D(n->out[0]);

#ifdef AVX2_FN
    if (e->avx2 && M >= 1 && N >= 8 && K > 0) {
        MatMulJob job;
        job.e = e;
        job.A = A; job.BP = B; job.O = O;
        job.M = M; job.K = K; job.N = N;
        job.ba = ba; job.bb = bb; job.nb = nb;
        /* Decoder attention mixes 40 channels in 256-deep panels. */
        job.block = N == 40 ? 256 : K;
        job.ldb = N;
        job.bstride = bb == 1 ? 0 : (size_t)K * N;
        job.panels = N / 16 + ((N % 16) >= 8) + ((N % 8) != 0);
#ifdef _WIN32
        job.next_task = 0;
#endif
        int64_t ops = (int64_t)M * K * N * nb;
        int want = ops >= (1 << 17) ? job.nb * job.panels : 1;
        eng_parallel(e, matmul_tasks, &job, want);
        return;
    }
#endif

    if (M > 0 && N > 0 && K > 0) {
        MatMulPortableJob job;
        job.A = A; job.B = B; job.O = O;
        job.M = M; job.K = K; job.N = N;
        job.ba = ba; job.bb = bb; job.nb = nb;
        job.block = N == 40 ? 256 : K;
        job.ldb = N;
        job.bstride = 0;
        job.panels = (N + 7) / 8;
        int base_tasks = nb * job.panels;
        int target = e->nthreads * 4;
        int mtiles = 1;
        if (M >= 8 && base_tasks < target) {
            mtiles = (target + base_tasks - 1) / base_tasks;
            int max_tiles = (M + 15) / 16;
            if (mtiles > max_tiles) mtiles = max_tiles;
            if (mtiles < 1) mtiles = 1;
        }
        job.mtiles = mtiles;
        job.mstep = (M + mtiles - 1) / mtiles;
#ifdef _WIN32
        job.next_task = 0;
#endif
        int64_t ops = (int64_t)M * K * N * nb;
        int want = ops >= (1 << 17) ? nb * job.panels * mtiles : 1;
        if (want > 1) eng_parallel(e, matmul_portable_tasks, &job, want);
        else matmul_portable_tasks(&job, 0, 1);
        return;
    }

    for (int bi = 0; bi < nb; bi++) {
        const float* a = A + (size_t)(ba == 1 ? 0 : bi) * M * K;
        const float* b = B + (size_t)(bb == 1 ? 0 : bi) * K * N;
        float* o = O + (size_t)bi * M * N;
        /* Decoder attention mixes 40 channels in 256-deep panels. */
        int block = N == 40 ? 256 : K;
        for (int i = 0; i < M; ) {
#ifdef AVX2_FN
            if (e->avx2 && i + 4 <= M) {
                float tail[4][40];
                float* ys[4] = {o + i * N, o + (i + 1) * N, o + (i + 2) * N, o + (i + 3) * N};
                for (int base = 0; base < K; base += block) {
                    int depth = K - base < block ? K - base : block;
                    const float* w = b + base * N;
                    float* dsts[4];
                    for (int r = 0; r < 4; r++) dsts[r] = base ? tail[r] : ys[r];
                    int first = dot_float4(a + i * K + base, a + (i + 1) * K + base,
                                           a + (i + 2) * K + base, a + (i + 3) * K + base,
                                           w, depth, N, dsts[0], dsts[1], dsts[2], dsts[3]);
                    if (first < N) {
                        for (int r = 0; r < 4; r++) {
                            const float* x = a + (i + r) * K + base;
                            float* dst = dsts[r];
                            for (int j = first; j < N; j++) {
                                float sum = 0.0f;
                                for (int k = 0; k < depth; k++) sum = fmaf(x[k], w[k*N+j], sum);
                                dst[j] = sum;
                            }
                        }
                    }
                    if (base)
                        for (int r = 0; r < 4; r++)
                            for (int j = 0; j < N; j++) ys[r][j] += dsts[r][j];
                }
                i += 4;
                continue;
            }
#endif
            float tail[40];
            float* y = o + i * N;
            for (int base = 0; base < K; base += block) {
                int depth = K - base < block ? K - base : block;
                const float* x = a + i * K + base;
                const float* w = b + base * N;
                float* dst = base ? tail : y;
                int first = 0;
#ifdef AVX2_FN
                if (e->avx2) first = dot_float(x, w, depth, N, dst);
#endif
                for (int j = first; j < N; j++) {
                    float sum = 0.0f;
                    for (int k = 0; k < depth; k++) sum = fmaf(x[k], w[k*N+j], sum);
                    dst[j] = sum;
                }
                if (base) for (int j = 0; j < N; j++) y[j] += dst[j];
            }
            i++;
        }
    }
}

/* ---- normalisation ---------------------------------------------------- */

/* Keep the same tree for widths 24, 40, 96, 120 and 160. Reordering even
 * a small sum can move a later int8 activation across a rounding boundary. */
static float sum8(const float* s)
{
    float even = (s[0] + s[4]) + (s[2] + s[6]);
    float odd = (s[1] + s[5]) + (s[3] + s[7]);
    return even + odd;
}

#ifdef CHOTU_NEON
static void ln_sum4_neon(const float* x, int inner, double* lane)
{
    float64x2_t a0 = vld1q_f64(lane), a1 = vld1q_f64(lane + 2);
    int i = 0;
    for (; i + 4 <= inner; i += 4) {
        float32x4_t v = vld1q_f32(x + i);
        a0 = vaddq_f64(a0, vcvt_f64_f32(vget_low_f32(v)));
        a1 = vaddq_f64(a1, vcvt_f64_f32(vget_high_f32(v)));
    }
    vst1q_f64(lane, a0);
    vst1q_f64(lane + 2, a1);
    for (; i < inner; i++) lane[i & 3] += x[i];
}

static void ln_squares8_neon(const float* x, float mean, float* sq, int inner)
{
    float32x4_t m = vdupq_n_f32(mean);
    float32x4_t a0 = vld1q_f32(sq), a1 = vld1q_f32(sq + 4);
    int i = 0;
    for (; i + 8 <= inner; i += 8) {
        float32x4_t t0 = vsubq_f32(vld1q_f32(x + i), m);
        float32x4_t t1 = vsubq_f32(vld1q_f32(x + i + 4), m);
        a0 = vfmaq_f32(a0, t0, t0);
        a1 = vfmaq_f32(a1, t1, t1);
    }
    vst1q_f32(sq, a0);
    vst1q_f32(sq + 4, a1);
    for (; i < inner; i++) {
        float t = x[i] - mean;
        sq[i % 8] = fmaf(t, t, sq[i % 8]);
    }
}

static void ln_norm4_neon(const float* x, const float* S, const float* B,
                          float mean, float inv, float* y, int inner)
{
    float32x4_t m = vdupq_n_f32(mean), iv = vdupq_n_f32(inv);
    float32x4_t zero = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 4 <= inner; i += 4) {
        float32x4_t t = vmulq_f32(vsubq_f32(vld1q_f32(x + i), m), iv);
        float32x4_t b = B ? vld1q_f32(B + i) : zero;
        vst1q_f32(y + i, vfmaq_f32(b, t, vld1q_f32(S + i)));
    }
    for (; i < inner; i++)
        y[i] = fmaf((x[i] - mean) * inv, S[i], B ? B[i] : 0.0f);
}
#endif

#ifdef AVX2_FN
static AVX2_FN void ln_squares8(const float* x, float mean, float* sq, int inner)
{
    __m256 m = _mm256_set1_ps(mean);
    __m256 acc = _mm256_loadu_ps(sq);
    int i = 0;
    for (; i + 8 <= inner; i += 8) {
        __m256 t = _mm256_sub_ps(_mm256_loadu_ps(x + i), m);
        acc = _mm256_fmadd_ps(t, t, acc);
    }
    _mm256_storeu_ps(sq, acc);
    for (; i < inner; i++) {
        float t = x[i] - mean;
        sq[i % 8] = fmaf(t, t, sq[i % 8]);
    }
}

static AVX2_FN void ln_norm8(const float* x, const float* S, const float* B,
                             float mean, float inv, float* y, int inner)
{
    __m256 m = _mm256_set1_ps(mean), iv = _mm256_set1_ps(inv);
    __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= inner; i += 8) {
        __m256 t = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + i), m), iv);
        __m256 b = B ? _mm256_loadu_ps(B + i) : zero;
        _mm256_storeu_ps(y + i, _mm256_fmadd_ps(t, _mm256_loadu_ps(S + i), b));
    }
    for (; i < inner; i++)
        y[i] = fmaf((x[i] - mean) * inv, S[i], B ? B[i] : 0.0f);
}
#endif

#ifdef AVX2_FN
static AVX2_FN void ln_sum4(const float* x, int inner, double* lane)
{
    __m256d acc = _mm256_loadu_pd(lane);
    int i = 0;
    for (; i + 4 <= inner; i += 4)
        acc = _mm256_add_pd(acc, _mm256_cvtps_pd(_mm_loadu_ps(x + i)));
    _mm256_storeu_pd(lane, acc);
    for (; i < inner; i++) lane[i & 3] += x[i];
}
#endif

typedef struct {
    const float *X, *S, *B;
    float* O;
    int outer, inner, avx2;
    float eps;
} LNJob;

static void ln_rows(void* p, int tid, int nt)
{
    LNJob* j = (LNJob*)p;
    int lo = j->outer * tid / nt, hi = j->outer * (tid + 1) / nt;
    for (int o = lo; o < hi; o++) {
        const float* x = j->X + (size_t)o * j->inner;
        float* y = j->O + (size_t)o * j->inner;
        double lane[4] = {0};
#ifdef CHOTU_NEON
        ln_sum4_neon(x, j->inner, lane);
#else
#ifdef AVX2_FN
        if (j->avx2) ln_sum4(x, j->inner, lane);
        else
#endif
        for (int i = 0; i < j->inner; i++) lane[i & 3] += x[i];
#endif
        double sum = (lane[0] + lane[1]) + (lane[2] + lane[3]);
        float mean = (float)(sum / j->inner);
        float squares[8] = {0};
#ifdef CHOTU_NEON
        ln_squares8_neon(x, mean, squares, j->inner);
#else
#ifdef AVX2_FN
        if (j->avx2) ln_squares8(x, mean, squares, j->inner);
        else
#endif
        for (int i = 0; i < j->inner; i++) {
            float t = x[i] - mean;
            squares[i % 8] = fmaf(t, t, squares[i % 8]);
        }
#endif
        float var = sum8(squares) / (float)j->inner;
        float inv = 1.0f / sqrtf(var + j->eps);
#ifdef CHOTU_NEON
        ln_norm4_neon(x, j->S, j->B, mean, inv, y, j->inner);
        continue;
#elif defined(AVX2_FN)
        if (j->avx2) {
            ln_norm8(x, j->S, j->B, mean, inv, y, j->inner);
            continue;
        }
#endif
        for (int i = 0; i < j->inner; i++)
            y[i] = fmaf((x[i] - mean) * inv, j->S[i], j->B ? j->B[i] : 0.0f);
    }
}

static void k_layernorm(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    int axis = n->ia[0];
    if (axis < 0) axis += vx->rank;
    float eps = n->fa[0];
    int outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= vx->dims[i];
    for (int i = axis; i < vx->rank; i++) inner *= vx->dims[i];

    int use_simd = 0;
#ifdef AVX2_FN
    use_simd = e->avx2;
#endif
#ifdef CHOTU_NEON
    use_simd = 1;
#endif
    LNJob j = {
        D(n->in[0]), D(n->in[1]), n->in[2] >= 0 ? (const float*)D(n->in[2]) : NULL,
        D(n->out[0]), outer, inner, use_simd, eps
    };
    long long total = (long long)outer * inner;
    if (use_simd && e->nthreads > 1 && total >= 16384 && outer >= 8) {
        int want = (int)((total + 8191) / 8192);
        if (want > outer) want = outer;
        eng_parallel(e, ln_rows, &j, want);
        return;
    }
    ln_rows(&j, 0, 1);
}

static float softmax_scale(const float* s)
{
    float lo = (s[0] + s[1]) + (s[2] + s[3]);
    float hi = (s[4] + s[5]) + (s[6] + s[7]);
    return 1.0f / (lo + hi);
}

#ifdef AVX2_FN
static AVX2_FN __m256i softmax_tail_mask(int tail)
{
    return _mm256_cmpgt_epi32(_mm256_set1_epi32(tail),
                              _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

static AVX2_FN void softmax_row(const float* x, float* y, int n)
{
    __m256 peak = _mm256_set1_ps(-INFINITY);
    int end = n - n % 8;
    int tail = n - end;
    __m256i tmask = softmax_tail_mask(tail);
    __m256 tmaskf = _mm256_castsi256_ps(tmask);
    for (int i = 0; i < end; i += 8)
        peak = _mm256_max_ps(peak, _mm256_loadu_ps(x + i));
    if (tail) {
        __m256 tv = _mm256_maskload_ps(x + end, tmask);
        peak = _mm256_max_ps(peak, _mm256_blendv_ps(_mm256_set1_ps(-INFINITY), tv, tmaskf));
    }
    float lanes[8] = {0};
    _mm256_storeu_ps(lanes, peak);
    float mx = lanes[0];
    for (int i = 1; i < 8; i++) if (lanes[i] > mx) mx = lanes[i];

    __m256 sum = _mm256_setzero_ps();
    __m256 cutoff = _mm256_set1_ps(-87.34f);
    int i = 0;
    for (; i + 16 <= end; i += 16) {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(mx));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(x + i + 8), _mm256_set1_ps(mx));
        __m256 k0 = _mm256_cmp_ps(d0, cutoff, _CMP_GE_OQ);
        __m256 k1 = _mm256_cmp_ps(d1, cutoff, _CMP_GE_OQ);
        int m0 = _mm256_movemask_ps(k0), m1 = _mm256_movemask_ps(k1);
        __m256 v0 = _mm256_setzero_ps(), v1 = v0;
        if (m0 && m1) {
            exp8x2(_mm256_and_ps(k0, d0), _mm256_and_ps(k1, d1), &v0, &v1);
            v0 = _mm256_and_ps(k0, v0);
            v1 = _mm256_and_ps(k1, v1);
            sum = _mm256_add_ps(sum, v0);
            sum = _mm256_add_ps(sum, v1);
        } else if (m0) {
            v0 = _mm256_and_ps(k0, exp8(_mm256_and_ps(k0, d0)));
            sum = _mm256_add_ps(sum, v0);
        } else if (m1) {
            v1 = _mm256_and_ps(k1, exp8(_mm256_and_ps(k1, d1)));
            sum = _mm256_add_ps(sum, v1);
        }
        _mm256_storeu_ps(y + i, v0);
        _mm256_storeu_ps(y + i + 8, v1);
    }
    for (; i < end; i += 8) {
        __m256 delta = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(mx));
        __m256 keep = _mm256_cmp_ps(delta, cutoff, _CMP_GE_OQ);
        /* Most attention blocks are fully masked. */
        __m256 v = _mm256_setzero_ps();
        if (_mm256_movemask_ps(keep)) {
            v = _mm256_and_ps(keep, exp8(_mm256_and_ps(keep, delta)));
            sum = _mm256_add_ps(sum, v);
        }
        _mm256_storeu_ps(y + i, v);
    }
    if (tail) {
        __m256 delta = _mm256_sub_ps(_mm256_maskload_ps(x + end, tmask), _mm256_set1_ps(mx));
        __m256 keep = _mm256_and_ps(_mm256_cmp_ps(delta, cutoff, _CMP_GE_OQ), tmaskf);
        __m256 v = _mm256_setzero_ps();
        if (_mm256_movemask_ps(keep)) {
            v = _mm256_and_ps(keep, exp8(_mm256_and_ps(keep, delta)));
            sum = _mm256_add_ps(sum, v);
        }
        _mm256_maskstore_ps(y + end, tmask, v);
    }
    _mm256_storeu_ps(lanes, sum);
    float r = softmax_scale(lanes);
    for (int i = 0; i < end; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_set1_ps(r)));
    if (tail)
        _mm256_maskstore_ps(y + end, tmask,
                            _mm256_mul_ps(_mm256_maskload_ps(y + end, tmask), _mm256_set1_ps(r)));
}
#endif

#ifdef AVX2_FN
typedef struct {
    const float* X;
    float* O;
    int outer, axisn;
    volatile eng_atomic_t next;
} SoftmaxJob;

static void softmax_rows(void* p, int tid, int nt)
{
    SoftmaxJob* j = (SoftmaxJob*)p;
    (void)tid; (void)nt;
#ifndef _WIN32
    int seq = tid * 8;
#endif
    for (;;) {
#ifdef _WIN32
        int lo = (int)InterlockedExchangeAdd(&j->next, 8);
#else
        int lo = seq;
        seq += nt * 8;
#endif
        if (lo >= j->outer) break;
        int hi = lo + 8;
        if (hi > j->outer) hi = j->outer;
        for (int o = lo; o < hi; o++)
            softmax_row(j->X + (size_t)o * j->axisn, j->O + (size_t)o * j->axisn, j->axisn);
    }
}
#endif

#ifdef AVX2_FN
typedef struct {
    const float* X;
    const float* mask;
    float* O;
    int rows, mask_rows, cols;
    float scale;
    volatile eng_atomic_t next;
} AttnJob;

static AVX2_FN void attn_softmax_one(const float* x, const float* m, float* y,
                                     int cols, float scale)
{
    __m256 vs = _mm256_set1_ps(scale);
    int end = cols - cols % 8, tail = cols - end;
    __m256i tmask = softmax_tail_mask(tail);
    __m256 tmaskf = _mm256_castsi256_ps(tmask);
    __m256 peak = _mm256_set1_ps(-INFINITY);
    for (int i = 0; i < end; i += 8) {
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs),
                                 _mm256_loadu_ps(m + i));
        peak = _mm256_max_ps(peak, v);
    }
    if (tail) {
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_maskload_ps(x + end, tmask), vs),
                                 _mm256_maskload_ps(m + end, tmask));
        peak = _mm256_max_ps(peak,
                             _mm256_blendv_ps(_mm256_set1_ps(-INFINITY), v, tmaskf));
    }
    float lanes[8] = {0};
    _mm256_storeu_ps(lanes, peak);
    float mx = lanes[0];
    for (int i = 1; i < 8; i++) if (lanes[i] > mx) mx = lanes[i];

    __m256 sum = _mm256_setzero_ps();
    __m256 mxv = _mm256_set1_ps(mx);
    __m256 cutoff = _mm256_set1_ps(-87.34f);
    int i = 0;
    for (; i + 16 <= end; i += 16) {
        __m256 v0 = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs),
                                   _mm256_loadu_ps(m + i));
        __m256 v1 = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i + 8), vs),
                                   _mm256_loadu_ps(m + i + 8));
        __m256 d0 = _mm256_sub_ps(v0, mxv);
        __m256 d1 = _mm256_sub_ps(v1, mxv);
        __m256 k0 = _mm256_cmp_ps(d0, cutoff, _CMP_GE_OQ);
        __m256 k1 = _mm256_cmp_ps(d1, cutoff, _CMP_GE_OQ);
        int m0 = _mm256_movemask_ps(k0), m1 = _mm256_movemask_ps(k1);
        __m256 e0 = _mm256_setzero_ps(), e1 = e0;
        if (m0 && m1) {
            exp8x2(_mm256_and_ps(k0, d0), _mm256_and_ps(k1, d1), &e0, &e1);
            e0 = _mm256_and_ps(k0, e0);
            e1 = _mm256_and_ps(k1, e1);
            sum = _mm256_add_ps(sum, e0);
            sum = _mm256_add_ps(sum, e1);
        } else if (m0) {
            e0 = _mm256_and_ps(k0, exp8(_mm256_and_ps(k0, d0)));
            sum = _mm256_add_ps(sum, e0);
        } else if (m1) {
            e1 = _mm256_and_ps(k1, exp8(_mm256_and_ps(k1, d1)));
            sum = _mm256_add_ps(sum, e1);
        }
        _mm256_storeu_ps(y + i, e0);
        _mm256_storeu_ps(y + i + 8, e1);
    }
    for (; i < end; i += 8) {
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(x + i), vs),
                                 _mm256_loadu_ps(m + i));
        __m256 delta = _mm256_sub_ps(v, mxv);
        __m256 keep = _mm256_cmp_ps(delta, cutoff, _CMP_GE_OQ);
        __m256 e = _mm256_setzero_ps();
        if (_mm256_movemask_ps(keep)) {
            e = _mm256_and_ps(keep, exp8(_mm256_and_ps(keep, delta)));
            sum = _mm256_add_ps(sum, e);
        }
        _mm256_storeu_ps(y + i, e);
    }
    if (tail) {
        __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_maskload_ps(x + end, tmask), vs),
                                 _mm256_maskload_ps(m + end, tmask));
        __m256 delta = _mm256_sub_ps(v, mxv);
        __m256 keep = _mm256_and_ps(_mm256_cmp_ps(delta, cutoff, _CMP_GE_OQ), tmaskf);
        __m256 e = _mm256_setzero_ps();
        if (_mm256_movemask_ps(keep)) {
            e = _mm256_and_ps(keep, exp8(_mm256_and_ps(keep, delta)));
            sum = _mm256_add_ps(sum, e);
        }
        _mm256_maskstore_ps(y + end, tmask, e);
    }
    _mm256_storeu_ps(lanes, sum);
    float r = softmax_scale(lanes);
    __m256 rv = _mm256_set1_ps(r);
    for (int k = 0; k < end; k += 8)
        _mm256_storeu_ps(y + k, _mm256_mul_ps(_mm256_loadu_ps(y + k), rv));
    if (tail)
        _mm256_maskstore_ps(y + end, tmask,
                            _mm256_mul_ps(_mm256_maskload_ps(y + end, tmask), rv));
}


/* Active 8-column block bitmask and masked-aware softmax.  Columns in a
 * cleared block are masked out for every row of the task, so QK, softmax and
 * PV may all skip them without changing any retained rounding step. */
static AVX2_FN void attn_mask_bits(const float* m, int cols, uint64_t* out)
{
    int nb = (cols + 7) / 8;
    __m256 th = _mm256_set1_ps(-1e8f);
    for (int g = 0; g < nb; g++) {
        int j = g * 8, rem = cols - j;
        __m256 v = rem >= 8 ? _mm256_loadu_ps(m + j)
                            : _mm256_maskload_ps(m + j, softmax_tail_mask(rem));
        int keep = _mm256_movemask_ps(_mm256_cmp_ps(v, th, _CMP_GT_OQ));
        if (rem < 8) keep &= (1 << rem) - 1;
        if (keep) out[g >> 6] |= 1ull << (g & 63);
    }
}

static AVX2_FN void attn_softmax_pre_act(float z[4][1024], int cols, int ng,
                                         const uint64_t* act)
{
    int nb = (cols + 7) / 8;
    __m256 neg = _mm256_set1_ps(-INFINITY);
    __m256 pk[4];
    for (int r = 0; r < ng; r++) pk[r] = neg;
    for (int g = 0; g < nb; g++) {
        if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
        int j = g * 8, rem = cols - j;
        if (rem >= 8) {
            for (int r = 0; r < ng; r++)
                pk[r] = _mm256_max_ps(pk[r], _mm256_loadu_ps(z[r] + j));
        } else {
            __m256i tm = softmax_tail_mask(rem);
            __m256 tf = _mm256_castsi256_ps(tm);
            for (int r = 0; r < ng; r++)
                pk[r] = _mm256_max_ps(pk[r],
                    _mm256_blendv_ps(neg, _mm256_maskload_ps(z[r] + j, tm), tf));
        }
    }
    float lanes[8], mx[4];
    for (int r = 0; r < ng; r++) {
        _mm256_storeu_ps(lanes, pk[r]);
        mx[r] = lanes[0];
        for (int q = 1; q < 8; q++) if (lanes[q] > mx[r]) mx[r] = lanes[q];
    }
    __m256 mxv[4], sum[4];
    __m256 cutoff = _mm256_set1_ps(-87.34f);
    for (int r = 0; r < ng; r++) {
        mxv[r] = _mm256_set1_ps(mx[r]);
        sum[r] = _mm256_setzero_ps();
    }
    for (int g = 0; g < nb; g++) {
        if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
        int j = g * 8, rem = cols - j;
        if (rem >= 8 && ng == 4) {
            __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(z[0] + j), mxv[0]);
            __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(z[1] + j), mxv[1]);
            __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(z[2] + j), mxv[2]);
            __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(z[3] + j), mxv[3]);
            __m256 k0 = _mm256_cmp_ps(d0, cutoff, _CMP_GE_OQ);
            __m256 k1 = _mm256_cmp_ps(d1, cutoff, _CMP_GE_OQ);
            __m256 k2 = _mm256_cmp_ps(d2, cutoff, _CMP_GE_OQ);
            __m256 k3 = _mm256_cmp_ps(d3, cutoff, _CMP_GE_OQ);
            __m256 e0 = _mm256_setzero_ps(), e1 = e0, e2 = e0, e3 = e0;
            if (_mm256_movemask_ps(k0) | _mm256_movemask_ps(k1) |
                _mm256_movemask_ps(k2) | _mm256_movemask_ps(k3)) {
                exp8x4(_mm256_and_ps(k0, d0), _mm256_and_ps(k1, d1),
                       _mm256_and_ps(k2, d2), _mm256_and_ps(k3, d3),
                       &e0, &e1, &e2, &e3);
                e0 = _mm256_and_ps(k0, e0); e1 = _mm256_and_ps(k1, e1);
                e2 = _mm256_and_ps(k2, e2); e3 = _mm256_and_ps(k3, e3);
            }
            sum[0] = _mm256_add_ps(sum[0], e0); sum[1] = _mm256_add_ps(sum[1], e1);
            sum[2] = _mm256_add_ps(sum[2], e2); sum[3] = _mm256_add_ps(sum[3], e3);
            _mm256_storeu_ps(z[0] + j, e0); _mm256_storeu_ps(z[1] + j, e1);
            _mm256_storeu_ps(z[2] + j, e2); _mm256_storeu_ps(z[3] + j, e3);
        } else if (rem >= 8) {
            for (int r = 0; r < ng; r++) {
                __m256 d = _mm256_sub_ps(_mm256_loadu_ps(z[r] + j), mxv[r]);
                __m256 k = _mm256_cmp_ps(d, cutoff, _CMP_GE_OQ);
                __m256 e = _mm256_setzero_ps();
                if (_mm256_movemask_ps(k))
                    e = _mm256_and_ps(k, exp8(_mm256_and_ps(k, d)));
                sum[r] = _mm256_add_ps(sum[r], e);
                _mm256_storeu_ps(z[r] + j, e);
            }
        } else {
            __m256i tm = softmax_tail_mask(rem);
            __m256 tf = _mm256_castsi256_ps(tm);
            for (int r = 0; r < ng; r++) {
                __m256 d = _mm256_sub_ps(_mm256_maskload_ps(z[r] + j, tm), mxv[r]);
                __m256 k = _mm256_and_ps(_mm256_cmp_ps(d, cutoff, _CMP_GE_OQ), tf);
                __m256 e = _mm256_setzero_ps();
                if (_mm256_movemask_ps(k))
                    e = _mm256_and_ps(k, exp8(_mm256_and_ps(k, d)));
                sum[r] = _mm256_add_ps(sum[r], e);
                _mm256_maskstore_ps(z[r] + j, tm, e);
            }
        }
    }
    float rv_s[4];
    for (int r = 0; r < ng; r++) {
        _mm256_storeu_ps(lanes, sum[r]);
        rv_s[r] = softmax_scale(lanes);
    }
    __m256 rv[4];
    for (int r = 0; r < ng; r++) rv[r] = _mm256_set1_ps(rv_s[r]);
    for (int g = 0; g < nb; g++) {
        if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
        int j = g * 8, rem = cols - j;
        if (rem >= 8) {
            for (int r = 0; r < ng; r++)
                _mm256_storeu_ps(z[r] + j,
                    _mm256_mul_ps(_mm256_loadu_ps(z[r] + j), rv[r]));
        } else {
            __m256i tm = softmax_tail_mask(rem);
            for (int r = 0; r < ng; r++)
                _mm256_maskstore_ps(z[r] + j, tm,
                    _mm256_mul_ps(_mm256_maskload_ps(z[r] + j, tm), rv[r]));
        }
    }
}

static AVX2_FN void attn_qk16(const float* a, int lda, int depth,
                              const float* w, int ldb, int j, int ng,
                              const float* const* masks, float* const* zs,
                              float scale)
{
    __m256 vs = _mm256_set1_ps(scale);
    if (ng == 4) {
        const float* x0 = a, *x1 = a + lda, *x2 = a + 2 * lda, *x3 = a + 3 * lda;
        __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0;
        __m256 lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
        for (int k = 0; k < depth; k++) {
            const float* wk = w + (size_t)k * ldb + j;
            __m256 wl = _mm256_loadu_ps(wk), wh = _mm256_loadu_ps(wk + 8), v;
            v = _mm256_set1_ps(x0[k]); lo0 = _mm256_fmadd_ps(v, wl, lo0); hi0 = _mm256_fmadd_ps(v, wh, hi0);
            v = _mm256_set1_ps(x1[k]); lo1 = _mm256_fmadd_ps(v, wl, lo1); hi1 = _mm256_fmadd_ps(v, wh, hi1);
            v = _mm256_set1_ps(x2[k]); lo2 = _mm256_fmadd_ps(v, wl, lo2); hi2 = _mm256_fmadd_ps(v, wh, hi2);
            v = _mm256_set1_ps(x3[k]); lo3 = _mm256_fmadd_ps(v, wl, lo3); hi3 = _mm256_fmadd_ps(v, wh, hi3);
        }
        __m256 l0 = _mm256_add_ps(_mm256_mul_ps(lo0, vs), _mm256_loadu_ps(masks[0] + j));
        __m256 h0 = _mm256_add_ps(_mm256_mul_ps(hi0, vs), _mm256_loadu_ps(masks[0] + j + 8));
        __m256 l1 = _mm256_add_ps(_mm256_mul_ps(lo1, vs), _mm256_loadu_ps(masks[1] + j));
        __m256 h1 = _mm256_add_ps(_mm256_mul_ps(hi1, vs), _mm256_loadu_ps(masks[1] + j + 8));
        __m256 l2 = _mm256_add_ps(_mm256_mul_ps(lo2, vs), _mm256_loadu_ps(masks[2] + j));
        __m256 h2 = _mm256_add_ps(_mm256_mul_ps(hi2, vs), _mm256_loadu_ps(masks[2] + j + 8));
        __m256 l3 = _mm256_add_ps(_mm256_mul_ps(lo3, vs), _mm256_loadu_ps(masks[3] + j));
        __m256 h3 = _mm256_add_ps(_mm256_mul_ps(hi3, vs), _mm256_loadu_ps(masks[3] + j + 8));
        _mm256_storeu_ps(zs[0] + j, l0); _mm256_storeu_ps(zs[0] + j + 8, h0);
        _mm256_storeu_ps(zs[1] + j, l1); _mm256_storeu_ps(zs[1] + j + 8, h1);
        _mm256_storeu_ps(zs[2] + j, l2); _mm256_storeu_ps(zs[2] + j + 8, h2);
        _mm256_storeu_ps(zs[3] + j, l3); _mm256_storeu_ps(zs[3] + j + 8, h3);
        return;
    }
    for (int r = 0; r < ng; r++) {
        const float* x = a + (size_t)r * lda;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int k = 0; k < depth; k++) {
            const float* wk = w + (size_t)k * ldb + j;
            __m256 v = _mm256_set1_ps(x[k]);
            lo = _mm256_fmadd_ps(v, _mm256_loadu_ps(wk), lo);
            hi = _mm256_fmadd_ps(v, _mm256_loadu_ps(wk + 8), hi);
        }
        _mm256_storeu_ps(zs[r] + j, _mm256_add_ps(_mm256_mul_ps(lo, vs), _mm256_loadu_ps(masks[r] + j)));
        _mm256_storeu_ps(zs[r] + j + 8, _mm256_add_ps(_mm256_mul_ps(hi, vs), _mm256_loadu_ps(masks[r] + j + 8)));
    }
}

static AVX2_FN void attn_qk8(const float* a, int lda, int depth,
                             const float* w, int ldb, int j, int ng,
                             const float* const* masks, float* const* zs,
                             float scale)
{
    __m256 vs = _mm256_set1_ps(scale);
    if (ng == 4) {
        const float* x0 = a, *x1 = a + lda, *x2 = a + 2 * lda, *x3 = a + 3 * lda;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < depth; k++) {
            __m256 wv = _mm256_loadu_ps(w + (size_t)k * ldb + j);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[k]), wv, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(x1[k]), wv, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(x2[k]), wv, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(x3[k]), wv, s3);
        }
        _mm256_storeu_ps(zs[0] + j, _mm256_add_ps(_mm256_mul_ps(s0, vs), _mm256_loadu_ps(masks[0] + j)));
        _mm256_storeu_ps(zs[1] + j, _mm256_add_ps(_mm256_mul_ps(s1, vs), _mm256_loadu_ps(masks[1] + j)));
        _mm256_storeu_ps(zs[2] + j, _mm256_add_ps(_mm256_mul_ps(s2, vs), _mm256_loadu_ps(masks[2] + j)));
        _mm256_storeu_ps(zs[3] + j, _mm256_add_ps(_mm256_mul_ps(s3, vs), _mm256_loadu_ps(masks[3] + j)));
        return;
    }
    for (int r = 0; r < ng; r++) {
        const float* x = a + (size_t)r * lda;
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < depth; k++)
            s = _mm256_fmadd_ps(_mm256_set1_ps(x[k]), _mm256_loadu_ps(w + (size_t)k * ldb + j), s);
        _mm256_storeu_ps(zs[r] + j, _mm256_add_ps(_mm256_mul_ps(s, vs), _mm256_loadu_ps(masks[r] + j)));
    }
}

static AVX2_FN void attn_qktail(const float* a, int lda, int depth,
                                const float* w, int ldb, int j, int tail, int ng,
                                const float* const* masks, float* const* zs,
                                float scale)
{
    __m256 vs = _mm256_set1_ps(scale);
    __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(tail),
                                      _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    if (ng == 4) {
        const float* x0 = a, *x1 = a + lda, *x2 = a + 2 * lda, *x3 = a + 3 * lda;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int k = 0; k < depth; k++) {
            __m256 wv = _mm256_maskload_ps(w + (size_t)k * ldb + j, mask);
            s0 = _mm256_fmadd_ps(_mm256_set1_ps(x0[k]), wv, s0);
            s1 = _mm256_fmadd_ps(_mm256_set1_ps(x1[k]), wv, s1);
            s2 = _mm256_fmadd_ps(_mm256_set1_ps(x2[k]), wv, s2);
            s3 = _mm256_fmadd_ps(_mm256_set1_ps(x3[k]), wv, s3);
        }
        __m256 l0 = _mm256_add_ps(_mm256_mul_ps(s0, vs), _mm256_maskload_ps(masks[0] + j, mask));
        __m256 l1 = _mm256_add_ps(_mm256_mul_ps(s1, vs), _mm256_maskload_ps(masks[1] + j, mask));
        __m256 l2 = _mm256_add_ps(_mm256_mul_ps(s2, vs), _mm256_maskload_ps(masks[2] + j, mask));
        __m256 l3 = _mm256_add_ps(_mm256_mul_ps(s3, vs), _mm256_maskload_ps(masks[3] + j, mask));
        _mm256_maskstore_ps(zs[0] + j, mask, l0); _mm256_maskstore_ps(zs[1] + j, mask, l1);
        _mm256_maskstore_ps(zs[2] + j, mask, l2); _mm256_maskstore_ps(zs[3] + j, mask, l3);
        return;
    }
    for (int r = 0; r < ng; r++) {
        const float* x = a + (size_t)r * lda;
        __m256 s = _mm256_setzero_ps();
        for (int k = 0; k < depth; k++)
            s = _mm256_fmadd_ps(_mm256_set1_ps(x[k]), _mm256_maskload_ps(w + (size_t)k * ldb + j, mask), s);
        _mm256_maskstore_ps(zs[r] + j, mask,
                            _mm256_add_ps(_mm256_mul_ps(s, vs), _mm256_maskload_ps(masks[r] + j, mask)));
    }
}


static AVX2_FN int attn_act_any(const uint64_t* act, int k0, int k1)
{
    int g0 = k0 >> 3, g1 = (k1 + 7) >> 3;
    for (int g = g0; g < g1; g++)
        if ((act[g >> 6] >> (g & 63)) & 1ull) return 1;
    return 0;
}

static AVX2_FN void attn_pv16_act(const float* P, int pstride,
                                  const float* V, int ldb, int k0, int k1,
                                  const uint64_t* act, int c, int ng,
                                  float* o, int ldo, int add)
{
    int g0 = k0 >> 3, g1 = (k1 + 7) >> 3;
    if (ng == 4) {
        const float* p0 = P, *p1 = P + pstride, *p2 = P + 2 * pstride, *p3 = P + 3 * pstride;
        __m256 lo0 = _mm256_setzero_ps(), hi0 = lo0;
        __m256 lo1 = lo0, hi1 = lo0, lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
        for (int g = g0; g < g1; g++) {
            if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
            int ks = g * 8; if (ks < k0) ks = k0;
            int ke = g * 8 + 8; if (ke > k1) ke = k1;
            for (int k = ks; k < ke; k++) {
                const float* wk = V + (size_t)k * ldb + c;
                __m256 wl = _mm256_loadu_ps(wk), wh = _mm256_loadu_ps(wk + 8), v;
                v = _mm256_set1_ps(p0[k]); lo0 = _mm256_fmadd_ps(v, wl, lo0); hi0 = _mm256_fmadd_ps(v, wh, hi0);
                v = _mm256_set1_ps(p1[k]); lo1 = _mm256_fmadd_ps(v, wl, lo1); hi1 = _mm256_fmadd_ps(v, wh, hi1);
                v = _mm256_set1_ps(p2[k]); lo2 = _mm256_fmadd_ps(v, wl, lo2); hi2 = _mm256_fmadd_ps(v, wh, hi2);
                v = _mm256_set1_ps(p3[k]); lo3 = _mm256_fmadd_ps(v, wl, lo3); hi3 = _mm256_fmadd_ps(v, wh, hi3);
            }
        }
        if (add) {
            lo0 = _mm256_add_ps(_mm256_loadu_ps(o + c), lo0); hi0 = _mm256_add_ps(_mm256_loadu_ps(o + c + 8), hi0);
            lo1 = _mm256_add_ps(_mm256_loadu_ps(o + ldo + c), lo1); hi1 = _mm256_add_ps(_mm256_loadu_ps(o + ldo + c + 8), hi1);
            lo2 = _mm256_add_ps(_mm256_loadu_ps(o + 2 * ldo + c), lo2); hi2 = _mm256_add_ps(_mm256_loadu_ps(o + 2 * ldo + c + 8), hi2);
            lo3 = _mm256_add_ps(_mm256_loadu_ps(o + 3 * ldo + c), lo3); hi3 = _mm256_add_ps(_mm256_loadu_ps(o + 3 * ldo + c + 8), hi3);
        }
        _mm256_storeu_ps(o + c, lo0); _mm256_storeu_ps(o + c + 8, hi0);
        _mm256_storeu_ps(o + ldo + c, lo1); _mm256_storeu_ps(o + ldo + c + 8, hi1);
        _mm256_storeu_ps(o + 2 * ldo + c, lo2); _mm256_storeu_ps(o + 2 * ldo + c + 8, hi2);
        _mm256_storeu_ps(o + 3 * ldo + c, lo3); _mm256_storeu_ps(o + 3 * ldo + c + 8, hi3);
        return;
    }
    for (int r = 0; r < ng; r++) {
        const float* p = P + (size_t)r * pstride;
        __m256 lo = _mm256_setzero_ps(), hi = lo;
        for (int g = g0; g < g1; g++) {
            if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
            int ks = g * 8; if (ks < k0) ks = k0;
            int ke = g * 8 + 8; if (ke > k1) ke = k1;
            for (int k = ks; k < ke; k++) {
                const float* wk = V + (size_t)k * ldb + c;
                __m256 v = _mm256_set1_ps(p[k]);
                lo = _mm256_fmadd_ps(v, _mm256_loadu_ps(wk), lo);
                hi = _mm256_fmadd_ps(v, _mm256_loadu_ps(wk + 8), hi);
            }
        }
        float* y = o + (size_t)r * ldo + c;
        if (add) {
            lo = _mm256_add_ps(_mm256_loadu_ps(y), lo);
            hi = _mm256_add_ps(_mm256_loadu_ps(y + 8), hi);
        }
        _mm256_storeu_ps(y, lo); _mm256_storeu_ps(y + 8, hi);
    }
}

static AVX2_FN void attn_pv8_act(const float* P, int pstride,
                                 const float* V, int ldb, int k0, int k1,
                                 const uint64_t* act, int c, int ng,
                                 float* o, int ldo, int add)
{
    int g0 = k0 >> 3, g1 = (k1 + 7) >> 3;
    if (ng == 4) {
        const float* p0 = P, *p1 = P + pstride, *p2 = P + 2 * pstride, *p3 = P + 3 * pstride;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int g = g0; g < g1; g++) {
            if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
            int ks = g * 8; if (ks < k0) ks = k0;
            int ke = g * 8 + 8; if (ke > k1) ke = k1;
            for (int k = ks; k < ke; k++) {
                __m256 wv = _mm256_loadu_ps(V + (size_t)k * ldb + c);
                s0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k]), wv, s0);
                s1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k]), wv, s1);
                s2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k]), wv, s2);
                s3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k]), wv, s3);
            }
        }
        if (add) {
            s0 = _mm256_add_ps(_mm256_loadu_ps(o + c), s0);
            s1 = _mm256_add_ps(_mm256_loadu_ps(o + ldo + c), s1);
            s2 = _mm256_add_ps(_mm256_loadu_ps(o + 2 * ldo + c), s2);
            s3 = _mm256_add_ps(_mm256_loadu_ps(o + 3 * ldo + c), s3);
        }
        _mm256_storeu_ps(o + c, s0);
        _mm256_storeu_ps(o + ldo + c, s1);
        _mm256_storeu_ps(o + 2 * ldo + c, s2);
        _mm256_storeu_ps(o + 3 * ldo + c, s3);
        return;
    }
    for (int r = 0; r < ng; r++) {
        const float* p = P + (size_t)r * pstride;
        __m256 s = _mm256_setzero_ps();
        for (int g = g0; g < g1; g++) {
            if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
            int ks = g * 8; if (ks < k0) ks = k0;
            int ke = g * 8 + 8; if (ke > k1) ke = k1;
            for (int k = ks; k < ke; k++)
                s = _mm256_fmadd_ps(_mm256_set1_ps(p[k]),
                                    _mm256_loadu_ps(V + (size_t)k * ldb + c), s);
        }
        float* y = o + (size_t)r * ldo + c;
        if (add) s = _mm256_add_ps(_mm256_loadu_ps(y), s);
        _mm256_storeu_ps(y, s);
    }
}

static AVX2_FN void attn_pvtail_act(const float* P, int pstride,
                                   const float* V, int ldb, int k0, int k1,
                                   const uint64_t* act, int c, int tail, int ng,
                                   float* o, int ldo, int add)
{
    __m256i mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(tail),
                                      _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    int g0 = k0 >> 3, g1 = (k1 + 7) >> 3;
    if (ng == 4) {
        const float* p0 = P, *p1 = P + pstride, *p2 = P + 2 * pstride, *p3 = P + 3 * pstride;
        __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
        for (int g = g0; g < g1; g++) {
            if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
            int ks = g * 8; if (ks < k0) ks = k0;
            int ke = g * 8 + 8; if (ke > k1) ke = k1;
            for (int k = ks; k < ke; k++) {
                __m256 wv = _mm256_maskload_ps(V + (size_t)k * ldb + c, mask);
                s0 = _mm256_fmadd_ps(_mm256_set1_ps(p0[k]), wv, s0);
                s1 = _mm256_fmadd_ps(_mm256_set1_ps(p1[k]), wv, s1);
                s2 = _mm256_fmadd_ps(_mm256_set1_ps(p2[k]), wv, s2);
                s3 = _mm256_fmadd_ps(_mm256_set1_ps(p3[k]), wv, s3);
            }
        }
        if (add) {
            s0 = _mm256_add_ps(_mm256_maskload_ps(o + c, mask), s0);
            s1 = _mm256_add_ps(_mm256_maskload_ps(o + ldo + c, mask), s1);
            s2 = _mm256_add_ps(_mm256_maskload_ps(o + 2 * ldo + c, mask), s2);
            s3 = _mm256_add_ps(_mm256_maskload_ps(o + 3 * ldo + c, mask), s3);
        }
        _mm256_maskstore_ps(o + c, mask, s0);
        _mm256_maskstore_ps(o + ldo + c, mask, s1);
        _mm256_maskstore_ps(o + 2 * ldo + c, mask, s2);
        _mm256_maskstore_ps(o + 3 * ldo + c, mask, s3);
        return;
    }
    for (int r = 0; r < ng; r++) {
        const float* p = P + (size_t)r * pstride;
        __m256 s = _mm256_setzero_ps();
        for (int g = g0; g < g1; g++) {
            if (!((act[g >> 6] >> (g & 63)) & 1ull)) continue;
            int ks = g * 8; if (ks < k0) ks = k0;
            int ke = g * 8 + 8; if (ke > k1) ke = k1;
            for (int k = ks; k < ke; k++)
                s = _mm256_fmadd_ps(_mm256_set1_ps(p[k]),
                                    _mm256_maskload_ps(V + (size_t)k * ldb + c, mask), s);
        }
        float* y = o + (size_t)r * ldo + c;
        if (add) s = _mm256_add_ps(_mm256_maskload_ps(y, mask), s);
        _mm256_maskstore_ps(y, mask, s);
    }
}

typedef struct {
    const float* Q;
    const float* K;
    const float* V;
    const float* mask;
    float* O;
    int H, M, N, Kdim, C, mask_rows;
    float scale;
    const uint64_t* row_bits;
    int bit_words;
    volatile eng_atomic_t next;
} AttnFullJob;

static void attn_full_job(void* p, int tid, int nt)
{
    AttnFullJob* j = (AttnFullJob*)p;
    (void)tid; (void)nt;
    float z[4][1024];
    int groups = (j->M + 3) / 4;
    int total = j->H * groups;
#ifndef _WIN32
    int seq = tid;
#endif
    for (;;) {
#ifdef _WIN32
        int t = (int)InterlockedIncrement(&j->next) - 1;
#else
        int t = seq;
        seq += nt;
#endif
        if (t >= total) break;
        int h = t / groups, g = t - h * groups;
        int r0 = g * 4;
        int ng = j->M - r0 < 4 ? j->M - r0 : 4;
        const float* masks[4];
        float* zs[4];
        uint64_t act[2] = {0, 0};
        for (int r = 0; r < ng; r++) {
            size_t grow = (size_t)h * j->M + r0 + r;
            size_t mr = grow % (size_t)j->mask_rows;
            masks[r] = j->mask + mr * j->N;
            zs[r] = z[r];
            const uint64_t* rb = j->row_bits + mr * j->bit_words;
            for (int w = 0; w < j->bit_words; w++) act[w] |= rb[w];
        }
        const float* Q = j->Q + ((size_t)h * j->M + r0) * j->Kdim;
        const float* K = j->K + (size_t)h * j->Kdim * j->N;
        int n16 = j->N / 16, rem = j->N % 16;
        int has8 = rem >= 8, hasTail = (rem & 7) != 0;
#define ACT_BIT(gg) ((act[(gg) >> 6] >> ((gg) & 63)) & 1ull)
        for (int c = 0; c < n16; c++) {
            int g0 = c * 2;
            uint64_t a0 = ACT_BIT(g0), a1 = ACT_BIT(g0 + 1);
            if (!(a0 | a1)) continue;
            if (a0 && a1)
                attn_qk16(Q, j->Kdim, j->Kdim, K, j->N, c * 16, ng, masks, zs, j->scale);
            else if (a0)
                attn_qk8(Q, j->Kdim, j->Kdim, K, j->N, c * 16, ng, masks, zs, j->scale);
            else
                attn_qk8(Q, j->Kdim, j->Kdim, K, j->N, c * 16 + 8, ng, masks, zs, j->scale);
        }
        if (has8 && ACT_BIT(n16 * 2))
            attn_qk8(Q, j->Kdim, j->Kdim, K, j->N, n16 * 16, ng, masks, zs, j->scale);
        if (hasTail && ACT_BIT(n16 * 2 + (has8 ? 1 : 0)))
            attn_qktail(Q, j->Kdim, j->Kdim, K, j->N,
                        n16 * 16 + (has8 ? 8 : 0), rem & 7, ng, masks, zs, j->scale);
        attn_softmax_pre_act(z, j->N, ng, act);
        const float* V = j->V + (size_t)h * j->N * j->C;
        float* O = j->O + ((size_t)h * j->M + r0) * j->C;
        int c16 = j->C / 16, crem = j->C % 16;
        int chas8 = crem >= 8, chasTail = (crem & 7) != 0;
        /* Match k_matmul's 256-deep split for 40-column outputs. */
        int block = j->C == 40 ? 256 : j->N;
        for (int base = 0; base < j->N; base += block) {
            int depth = j->N - base < block ? j->N - base : block;
            int add = base != 0;
            if (add && !attn_act_any(act, base, base + depth)) continue;
            for (int c = 0; c < c16 * 16; c += 16)
                attn_pv16_act(z[0], 1024, V, j->C, base, base + depth, act,
                              c, ng, O, j->C, add);
            if (chas8)
                attn_pv8_act(z[0], 1024, V, j->C, base, base + depth, act,
                             c16 * 16, ng, O, j->C, add);
            if (chasTail)
                attn_pvtail_act(z[0], 1024, V, j->C, base, base + depth, act,
                                c16 * 16 + (chas8 ? 8 : 0), crem & 7, ng, O, j->C, add);
        }
#undef ACT_BIT
    }
}

static void attn_job(void* p, int tid, int nt)
{
    AttnJob* j = (AttnJob*)p;
    (void)tid; (void)nt;
#ifndef _WIN32
    int seq = tid * 4;
#endif
    for (;;) {
#ifdef _WIN32
        int lo = (int)InterlockedExchangeAdd(&j->next, 4);
#else
        int lo = seq;
        seq += nt * 4;
#endif
        if (lo >= j->rows) break;
        int hi = lo + 4;
        if (hi > j->rows) hi = j->rows;
        for (int r = lo; r < hi; r++) {
            int mr = r % j->mask_rows;
            attn_softmax_one(j->X + (size_t)r * j->cols,
                             j->mask + (size_t)mr * j->cols,
                             j->O + (size_t)r * j->cols, j->cols, j->scale);
        }
    }
}

typedef struct {
    const float* gate;
    const float* up;
    float* O;
    int n, cols, rows;
} SwiJob;

static AVX2_FN void swiglu_range(const float* gate, const float* up, float* O,
                                 int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 s = sigmoid8_vec(g);
        __m256 v = _mm256_mul_ps(_mm256_mul_ps(g, s), _mm256_loadu_ps(up + i));
        _mm256_storeu_ps(O + i, v);
    }
    for (; i < n; i++) {
        float g = gate[i];
        float s = sigmoid(g);
        float v = g * s;
        O[i] = v * up[i];
    }
}

static void swiglu_job(void* p, int tid, int nt)
{
    SwiJob* j = (SwiJob*)p;
    if (j->cols > 0) {
        int lo = j->rows * tid / nt;
        int hi = j->rows * (tid + 1) / nt;
        for (int r = lo; r < hi; r++) {
            const float* g = j->gate + (size_t)r * j->cols * 2;
            swiglu_range(g, g + j->cols, j->O + (size_t)r * j->cols, j->cols);
        }
        return;
    }
    int lo = ((j->n * tid / nt) & ~7);
    int hi = tid + 1 == nt ? j->n : ((j->n * (tid + 1) / nt) & ~7);
    if (lo < hi)
        swiglu_range(j->gate + lo, j->up + lo, j->O + lo, hi - lo);
}
#endif

#ifdef CHOTU_NEON
typedef struct {
    const float* X;
    float* O;
    int outer, axisn;
} SoftmaxNeonJob;

static void softmax_neon_job(void* p, int tid, int nt)
{
    SoftmaxNeonJob* j = (SoftmaxNeonJob*)p;
    int lo = j->outer * tid / nt, hi = j->outer * (tid + 1) / nt;
    for (int o = lo; o < hi; o++) {
        float* y = j->O + (size_t)o * j->axisn;
        memcpy(y, j->X + (size_t)o * j->axisn, (size_t)j->axisn * sizeof(float));
        softmax_neon_row(y, j->axisn);
    }
}
#endif

static void k_softmax(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    int axis = n->ia[0];
    if (axis < 0) axis += vx->rank;
    int outer = 1, axisn = vx->dims[axis], inner = 1;
    for (int i = 0; i < axis; i++) outer *= vx->dims[i];
    for (int i = axis + 1; i < vx->rank; i++) inner *= vx->dims[i];

    const float* X = D(n->in[0]);
    float* O = D(n->out[0]);
#ifdef CHOTU_NEON
    if (inner == 1) {
        if (outer > 1 && (long long)outer * axisn >= 8192) {
            SoftmaxNeonJob j = {X, O, outer, axisn};
            eng_parallel(e, softmax_neon_job, &j, outer);
            return;
        }
        for (int o = 0; o < outer; o++) {
            float* y = O + (size_t)o * axisn;
            memcpy(y, X + (size_t)o * axisn, (size_t)axisn * sizeof(float));
            softmax_neon_row(y, axisn);
        }
        return;
    }
#endif
#ifdef AVX2_FN
    if (e->avx2 && inner == 1) {
        SoftmaxJob j = {X, O, outer, axisn, 0};
        int want = (long long)outer * axisn >= 8192 ? outer : 1;
        eng_parallel(e, softmax_rows, &j, want);
        return;
    }
#endif
    for (int o = 0; o < outer; o++) {
        for (int in = 0; in < inner; in++) {
            const float* x = X + (size_t)o * axisn * inner + in;
            float* y = O + (size_t)o * axisn * inner + in;
            float mx = -INFINITY;
            for (int a = 0; a < axisn; a++) {
                float t = x[(size_t)a * inner];
                if (t > mx) mx = t;
            }
            float partial[8] = {0};
            for (int a = 0; a < axisn; a++) {
                float delta = x[(size_t)a * inner] - mx;
                float t = delta >= -87.34f ? exp_soft(delta) : 0.0f;
                y[(size_t)a * inner] = t;
                partial[a % 8] += t;
            }
            float r = softmax_scale(partial);
            for (int a = 0; a < axisn; a++) y[(size_t)a * inner] *= r;
        }
    }
}

/* ---- data movement ---------------------------------------------------- */

static void k_reshape(Eng* e, const NodeDef* n)
{
    if (g_slots[n->out[0]] >= 0 && g_slots[n->out[0]] == g_slots[n->in[0]]) {
        D(n->out[0]) = D(n->in[0]);
        return;
    }
    if (D(n->out[0]) != D(n->in[0])) {
        size_t bytes = (size_t)e->values[n->out[0]].nbytes;
        memcpy(D(n->out[0]), D(n->in[0]), bytes);
    }
}

/* generic n-d transpose by element size */
#ifdef CHOTU_NEON
static void transpose4_f32_neon(const float* A, int lda, float* O, int ldo)
{
    float32x4_t r0 = vld1q_f32(A), r1 = vld1q_f32(A + lda);
    float32x4_t r2 = vld1q_f32(A + 2 * lda), r3 = vld1q_f32(A + 3 * lda);
    float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
    float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
    vst1q_f32(O, vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)));
    vst1q_f32(O + ldo, vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)));
    vst1q_f32(O + 2 * ldo, vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)));
    vst1q_f32(O + 3 * ldo, vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)));
}

static void transpose_swap_cols(const float* A, float* O, int rows, int cols,
                                int c0, int c1)
{
    int i = 0;
    for (; i + 4 <= rows; i += 4) {
        int j = c0;
        for (; j + 4 <= c1; j += 4)
            transpose4_f32_neon(A + i * cols + j, cols, O + j * rows + i, rows);
        for (; j < c1; j++)
            for (int r = 0; r < 4; r++) O[j * rows + i + r] = A[(i + r) * cols + j];
    }
    for (; i < rows; i++)
        for (int c = c0; c < c1; c++) O[c * rows + i] = A[i * cols + c];
}
#endif

#ifdef AVX2_FN
static AVX2_FN void transpose4_f32(const float* A, int lda, float* O, int ldo)
{
    __m128 r0 = _mm_loadu_ps(A);
    __m128 r1 = _mm_loadu_ps(A + lda);
    __m128 r2 = _mm_loadu_ps(A + 2 * lda);
    __m128 r3 = _mm_loadu_ps(A + 3 * lda);
    _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
    _mm_storeu_ps(O, r0);
    _mm_storeu_ps(O + ldo, r1);
    _mm_storeu_ps(O + 2 * ldo, r2);
    _mm_storeu_ps(O + 3 * ldo, r3);
}

static AVX2_FN void transpose_swap_cols(const float* A, float* O, int rows, int cols,
                                       int c0, int c1)
{
    int i = 0;
    for (; i + 4 <= rows; i += 4) {
        int j = c0;
        for (; j + 4 <= c1; j += 4)
            transpose4_f32(A + i * cols + j, cols, O + j * rows + i, rows);
        for (; j < c1; j++)
            for (int r = 0; r < 4; r++) O[j * rows + i + r] = A[(i + r) * cols + j];
    }
    for (; i < rows; i++)
        for (int c = c0; c < c1; c++) O[c * rows + i] = A[i * cols + c];
}
#endif

#if defined(AVX2_FN) || defined(CHOTU_NEON)
typedef struct {
    const float* A;
    float* O;
    int batch, rows, cols, chunks;
} TransposeJob;

static void transpose_job(void* p, int tid, int nt)
{
    TransposeJob* j = (TransposeJob*)p;
    int tasks = j->batch * j->chunks;
    int lo = tasks * tid / nt, hi = tasks * (tid + 1) / nt;
    for (int t = lo; t < hi; t++) {
        int b = t / j->chunks, g = t % j->chunks;
        int c0 = g * 16;
        int c1 = c0 + 16 < j->cols ? c0 + 16 : j->cols;
        if (c0 >= c1) continue;
        transpose_swap_cols(j->A + (size_t)b * j->rows * j->cols,
                            j->O + (size_t)b * j->rows * j->cols,
                            j->rows, j->cols, c0, c1);
    }
}
#endif

static void k_transpose(Eng* e, const NodeDef* n)
{
    const ValueDef* vi = &e->values[n->in[0]];
    const ValueDef* vo = &e->values[n->out[0]];
    int R = vi->rank;
    int perm[6];
    for (int i = 0; i < R; i++) perm[i] = (int)n->fa[i];
    int is[6], os[6], id[6], od[6], es = vesz(vi);
    istrides(vi->dims, R, is);
    istrides(vo->dims, R, os);
    for (int i = 0; i < R; i++) { id[i] = 0; od[i] = vo->dims[i]; }
    const char* A = D(n->in[0]);
    char* O = D(n->out[0]);
    int total = vcount(vo);

#if defined(AVX2_FN) || defined(CHOTU_NEON)
    int transpose_ok = 0;
#ifdef AVX2_FN
    transpose_ok = e->avx2;
#endif
#ifdef CHOTU_NEON
    transpose_ok = 1;
#endif
    if (transpose_ok && vi->dtype == DT_F32 && R >= 2) {
        int swap = perm[R - 1] == R - 2 && perm[R - 2] == R - 1;
        for (int i = 0; i < R - 2; i++) if (perm[i] != i) swap = 0;
        int rows = vi->dims[R - 2], cols = vi->dims[R - 1];
        if (swap && rows > 0 && cols > 0) {
            int batch = total / (rows * cols);
            if (batch > 0 && total >= 16384) {
                int chunks = (cols + 15) / 16;
                TransposeJob j = {(const float*)A, (float*)O, batch, rows, cols, chunks};
                int want = (int)(((long long)total * 4 + 24575) / 24576);
                eng_parallel(e, transpose_job, &j, want);
                return;
            }
            for (int b = 0; b < batch; b++)
                transpose_swap_cols((const float*)A + (size_t)b * rows * cols,
                                    (float*)O + (size_t)b * rows * cols, rows, cols, 0, cols);
            return;
        }
    }
#endif
    if (R >= 1 && perm[R - 1] == R - 1) {
        /* Last axis stays contiguous: move whole inner blocks. */
        int inner = vi->dims[R - 1];
        int outer = vcount(vo) / (inner ? inner : 1);
        int64_t oa = 0;
        size_t oo = 0;
        for (int c = 0; c < outer; c++) {
            memcpy(O + oo, A + oa * es, (size_t)inner * es);
            oo += (size_t)inner * es;
            for (int d = R - 2; d >= 0; d--) {
                id[d]++;
                oa += is[perm[d]];
                if (id[d] < od[d]) break;
                oa -= (int64_t)is[perm[d]] * od[d];
                id[d] = 0;
            }
        }
        return;
    }
    int64_t oa = 0, oo = 0;
    for (int c = 0; c < total; c++) {
        memcpy(O + oo, A + oa * es, es);
        oo += es;
        for (int d = R - 1; d >= 0; d--) {
            id[d]++;
            oa += is[perm[d]];
            if (id[d] < od[d]) break;
            oa -= (int64_t)is[perm[d]] * od[d];
            id[d] = 0;
        }
    }
}

typedef struct {
    char* O;
    const char* src[8];
    size_t run[8], off[8], stride;
    int outer, nin;
} ConcatJob;

static void concat_job(void* p, int tid, int nt)
{
    ConcatJob* j = (ConcatJob*)p;
    int tasks = j->outer * j->nin;
    int lo = tasks * tid / nt, hi = tasks * (tid + 1) / nt;
    for (int t = lo; t < hi; t++) {
        int o = t / j->nin, k = t % j->nin;
        memcpy(j->O + (size_t)o * j->stride + j->off[k],
               j->src[k] + (size_t)o * j->run[k], j->run[k]);
    }
}

static void k_concat(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    int axis = n->ia[0];
    if (axis < 0) axis += vo->rank;
    int outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= vo->dims[i];
    for (int i = axis + 1; i < vo->rank; i++) inner *= vo->dims[i];
    int es = vesz(vo);

    ConcatJob cj = {D(n->out[0]), {0}, {0}, {0}, 0, outer, n->n_in};
    for (int k = 0; k < n->n_in; k++) {
        const ValueDef* vi = &e->values[n->in[k]];
        size_t run = (size_t)vi->dims[axis] * inner * es;
        cj.src[k] = D(n->in[k]);
        cj.run[k] = run;
        cj.off[k] = cj.stride;
        cj.stride += run;
    }
    size_t bytes = (size_t)outer * cj.stride;
    if (e->nthreads > 1 && bytes >= 262144 && outer * n->n_in >= 2) {
        int tasks = outer * n->n_in;
        int want = (int)((bytes + 65535) / 65536);
        if (want > tasks) want = tasks;
        if (want > 1) {
            eng_parallel(e, concat_job, &cj, want);
            return;
        }
    }
    concat_job(&cj, 0, 1);
}

static void k_expand(Eng* e, const NodeDef* n)
{
    const ValueDef* vi = &e->values[n->in[0]];
    const ValueDef* vo = &e->values[n->out[0]];
    int R = vo->rank;
    int in_stride[6], out_index[6] = {0};
    ostrides(vi, R, in_stride);
    int es = vesz(vi);
    const char* A = D(n->in[0]);
    char* O = D(n->out[0]);
    int total = vcount(vo);
    int64_t source = 0;
    for (int i = 0; i < total; i++) {
        memcpy(O + (size_t)i * es, A + source * es, es);
        for (int d = R - 1; d >= 0; d--) {
            out_index[d]++;
            source += in_stride[d];
            if (out_index[d] < vo->dims[d]) break;
            source -= (int64_t)in_stride[d] * vo->dims[d];
            out_index[d] = 0;
        }
    }
}

static int64_t rd_int(const ValueDef* v, const void* p, int i)
{
    if (v->dtype == DT_I64) return ((const int64_t*)p)[i];
    if (v->dtype == DT_I32) return ((const int32_t*)p)[i];
    return 0;
}

static void slice_limits(Eng* e, const NodeDef* n, int* st, int* sp, int* od)
{
    const ValueDef* vi = &e->values[n->in[0]];
    int R = vi->rank;

    for (int d = 0; d < R; d++) od[d] = vi->dims[d];

    const ValueDef* vs = &e->values[n->in[1]];
    const ValueDef* ve = &e->values[n->in[2]];
    const ValueDef* vax = n->in[3] >= 0 ? &e->values[n->in[3]] : NULL;
    const ValueDef* vst = n->in[4] >= 0 ? &e->values[n->in[4]] : NULL;
    int ns = vcount(vs);
    for (int j = 0; j < ns; j++) {
        int d = vax ? (int)rd_int(vax, D(n->in[3]), j) : j;
        if (d < 0) d += R;
        int64_t s = rd_int(vs, D(n->in[1]), j);
        int64_t en = rd_int(ve, D(n->in[2]), j);
        int64_t step = vst ? rd_int(vst, D(n->in[4]), j) : 1;
        int64_t dim = vi->dims[d];
        if (s < 0) s += dim;
        if (en < 0) en += dim;
        if (s < 0) s = 0;
        if (s > dim) s = dim;
        if (en < 0) en = 0;
        if (en > dim) en = dim;
        int64_t cnt;
        if (step > 0) cnt = en > s ? (en - s + step - 1) / step : 0;
        else cnt = s > en ? (s - en + (-step) - 1) / (-step) : 0;
        st[d] = (int)s;
        sp[d] = (int)step;
        od[d] = (int)cnt;
    }

}

static void k_slice(Eng* e, const NodeDef* n)
{
    const ValueDef* vi = &e->values[n->in[0]];
    int R = vi->rank, es = vesz(vi), is[6];
    int st[6] = {0}, sp[6] = {1, 1, 1, 1, 1, 1}, od[6];
    istrides(vi->dims, R, is);
    slice_limits(e, n, st, sp, od);
    const char* A = D(n->in[0]);
    char* O = D(n->out[0]);
    /* Copy full trailing dimensions as one contiguous run. */
    int run = od[R - 1];
    int64_t step_last = sp[R - 1];
    int outer_dims = R - 1;
    if (step_last == 1 && st[R - 1] == 0 &&
        od[R - 1] == vi->dims[R - 1]) {
        while (outer_dims > 0 && sp[outer_dims - 1] == 1 &&
               st[outer_dims - 1] == 0 &&
               od[outer_dims - 1] == vi->dims[outer_dims - 1]) {
            outer_dims--;
            run *= od[outer_dims];
        }
    }

    int io[6] = {0};
    int64_t oo = 0;
    int total_outer = 1;
    for (int d = 0; d < outer_dims; d++) total_outer *= od[d];

    for (int c = 0; c < total_outer; c++) {
        int64_t oa = (int64_t)st[R - 1] * is[R - 1];
        for (int d = 0; d < outer_dims; d++) oa += (int64_t)(st[d] + io[d] * sp[d]) * is[d];
        if (step_last == 1) {
            memcpy(O + oo, A + oa * es, (size_t)run * es);
            oo += (int64_t)run * es;
        } else {
            for (int r = 0; r < run; r++) {
                memcpy(O + oo, A + (oa + r * step_last * is[R - 1]) * es, es);
                oo += es;
            }
        }
        for (int d = outer_dims - 1; d >= 0; d--) {
            io[d]++;
            if (io[d] < od[d]) break;
            io[d] = 0;
        }
    }
}

typedef struct {
    const char* Dp;
    char* O;
    const int* idx;
    int outer, nk, axn, chunks;
    size_t run;
} GatherCopyJob;

static void gather_copy_job(void* p, int tid, int nt)
{
    GatherCopyJob* j = (GatherCopyJob*)p;
    int tasks = j->outer * j->nk * j->chunks;
    int lo = tasks * tid / nt, hi = tasks * (tid + 1) / nt;
    for (int t = lo; t < hi; t++) {
        int ch = t % j->chunks;
        int seg = t / j->chunks;
        int o = seg / j->nk, k = seg % j->nk;
        size_t off = (size_t)ch * 65536;
        size_t len = j->run > off ? j->run - off : 0;
        if (len > 65536) len = 65536;
        if (len)
            memcpy(j->O + ((size_t)o * j->nk + k) * j->run + off,
                   j->Dp + ((size_t)o * j->axn + j->idx[k]) * j->run + off, len);
    }
}

#ifdef AVX2_FN
static AVX2_FN void gather_row_f32(const char* src, char* dst, const int* idx, int nk)
{
    const float* s = (const float*)src;
    float* d = (float*)dst;
    int k = 0;
    for (; k + 8 <= nk; k += 8) {
        __m256i vi = _mm256_loadu_si256((const __m256i*)(idx + k));
        __m256 v = _mm256_i32gather_ps(s, vi, 4);
        _mm256_storeu_ps(d + k, v);
    }
    for (; k < nk; k++)
        memcpy(dst + (size_t)k * 4, src + (size_t)idx[k] * 4, 4);
}

typedef struct {
    const char* src;
    char* dst;
    const int* idx;
    int outer, nk, axn, window;
} GatherVecJob;

static void gather_vec_job(void* p, int tid, int nt)
{
    GatherVecJob* j = (GatherVecJob*)p;
    int per = (j->nk + j->window - 1) / j->window;
    int tasks = j->outer * per;
    int lo = tasks * tid / nt, hi = tasks * (tid + 1) / nt;
    for (int t = lo; t < hi; t++) {
        int o = t / per, w = t % per;
        int k0 = w * j->window;
        int k1 = k0 + j->window < j->nk ? k0 + j->window : j->nk;
        gather_row_f32(j->src + (size_t)o * j->axn * 4,
                       j->dst + ((size_t)o * j->nk + k0) * 4,
                       j->idx + k0, k1 - k0);
    }
}
#endif

static void k_gather(Eng* e, const NodeDef* n)
{
    const ValueDef* vd = &e->values[n->in[0]];
    const ValueDef* vk = &e->values[n->in[1]];
    int R = vd->rank;
    int axis = n->ia[0];
    if (axis < 0) axis += R;
    int es = vesz(vd);
    int outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= vd->dims[i];
    for (int i = axis + 1; i < R; i++) inner *= vd->dims[i];
    int axn = vd->dims[axis];
    int nk = vcount(vk);

    const char* Dp = D(n->in[0]);
    char* O = D(n->out[0]);
    size_t run = (size_t)inner * es;
    if (g_slots[n->out[0]] >= 0 && g_slots[n->out[0]] == g_slots[n->in[0]]) {
        if (axis != 0 || outer != 1 || nk != 1) { e->error = 1; return; }
        int64_t idx = rd_int(vk, D(n->in[1]), 0);
        if (idx < 0) idx += axn;
        if (idx < 0 || idx >= axn) { e->error = 1; return; }
        D(n->out[0]) = D(n->in[0]) + (size_t)idx * run;
        return;
    }
    int idx_buf[1024];
    if (nk <= 1024) {
        for (int k = 0; k < nk; k++) {
            int64_t idx = rd_int(vk, D(n->in[1]), k);
            if (idx < 0) idx += axn;
            if (idx < 0 || idx >= axn) { e->error = 1; return; }
            idx_buf[k] = (int)idx;
        }
        if (inner == 1 && es == 4) {
#ifdef AVX2_FN
            if (e->avx2) {
                size_t bytes = (size_t)outer * nk * 4;
                if (e->nthreads > 1 && bytes >= 16384 && outer * nk >= 2) {
                    int window = 4096;
                    int per = (nk + window - 1) / window;
                    int tasks = outer * per;
                    int want = (int)((bytes + 8191) / 8192);
                    if (want > tasks) want = tasks;
                    if (want > 1) {
                        GatherVecJob j = {Dp, O, idx_buf, outer, nk, axn, window};
                        eng_parallel(e, gather_vec_job, &j, want);
                        return;
                    }
                }
                for (int o = 0; o < outer; o++)
                    gather_row_f32(Dp + (size_t)o * axn * 4,
                                   O + (size_t)o * nk * 4, idx_buf, nk);
                return;
            }
#endif
            const uint32_t* src = (const uint32_t*)Dp;
            uint32_t* dst = (uint32_t*)O;
            for (int o = 0; o < outer; o++) {
                const uint32_t* s = src + (size_t)o * axn;
                uint32_t* d = dst + (size_t)o * nk;
                for (int k = 0; k < nk; k++) d[k] = s[idx_buf[k]];
            }
            return;
        }
        size_t bytes = (size_t)outer * nk * run;
        if (e->nthreads > 1 && bytes >= 65536 && outer * nk >= 2) {
            int chunks = (int)((run + 65535) / 65536);
            int tasks = outer * nk * chunks;
            int want = (int)((bytes + 65535) / 65536);
            if (want > tasks) want = tasks;
            if (want > 1) {
                GatherCopyJob j = {Dp, O, idx_buf, outer, nk, axn, chunks, run};
                eng_parallel(e, gather_copy_job, &j, want);
                return;
            }
        }
        for (int o = 0; o < outer; o++) {
            for (int k = 0; k < nk; k++) {
                size_t off = ((size_t)o * axn + (size_t)idx_buf[k]) * run;
                memcpy(O + ((size_t)o * nk + k) * run, Dp + off, run);
            }
        }
        return;
    }
    if (inner == 1 && es == 4) {
        const uint32_t* src = (const uint32_t*)Dp;
        uint32_t* dst = (uint32_t*)O;
        for (int o = 0; o < outer; o++) {
            for (int k = 0; k < nk; k++) {
                int64_t idx = rd_int(vk, D(n->in[1]), k);
                if (idx < 0) idx += axn;
                if (idx < 0 || idx >= axn) { e->error = 1; return; }
                dst[(size_t)o * nk + k] = src[(size_t)o * axn + idx];
            }
        }
        return;
    }
    for (int o = 0; o < outer; o++) {
        for (int k = 0; k < nk; k++) {
            int64_t idx = rd_int(vk, D(n->in[1]), k);
            if (idx < 0) idx += axn;
            if (idx < 0 || idx >= axn) { e->error = 1; return; }
            memcpy(O + ((size_t)o * nk + k) * run,
                   Dp + ((size_t)o * axn + idx) * run, run);
        }
    }
}

#ifdef AVX2_FN
static AVX2_FN void fill_u32_f32(float* y, int total, uint32_t bits);
#endif

static void k_pad(Eng* e, const NodeDef* n)
{
    const ValueDef* vi = &e->values[n->in[0]];
    const ValueDef* vo = &e->values[n->out[0]];
    int R = vi->rank;
    int64_t pad[6] = {0};
    for (int d = 0; d < R; d++) pad[d] = rd_int(&e->values[n->in[1]], D(n->in[1]), d);

    int c = vcount(vi), es = vesz(vi);
    const char* A = D(n->in[0]);
    char* O = D(n->out[0]);

    if (n->in[2] >= 0) {
        int fs = vesz(vo);
        const char* fv = D(n->in[2]);
        if (fs == 4) {
            uint32_t bits;
            memcpy(&bits, fv, 4);
            uint32_t* p32 = (uint32_t*)O;
            int total = vcount(vo);
#ifdef AVX2_FN
            if (e->avx2) {
                fill_u32_f32((float*)O, total, bits);
            } else
#endif
            {
                for (int i = 0; i < total; i++) p32[i] = bits;
            }
        } else {
            for (int i = 0; i < vcount(vo); i++) memcpy(O + (size_t)i * fs, fv, fs);
        }
    } else {
        memset(O, 0, (size_t)vo->nbytes);
    }

    int last = vi->dims[R - 1];
    int outer = c / last;
    int os[6];
    ostrides(vo, R, os);
    int oi[6] = {0};
    size_t row_bytes = (size_t)last * es;
    for (int o = 0; o < outer; o++) {
        int64_t dst = (int64_t)pad[R - 1];
        for (int d = 0; d < R - 1; d++) dst += (oi[d] + pad[d]) * os[d];
        memcpy(O + dst * es, A + (size_t)o * row_bytes, row_bytes);
        for (int d = R - 2; d >= 0; d--) {
            oi[d]++;
            if (oi[d] < vi->dims[d]) break;
            oi[d] = 0;
        }
    }
}

/* ---- shape / index ops ------------------------------------------------ */

static void k_shape(Eng* e, const NodeDef* n)
{
    const ValueDef* vi = &e->values[n->in[0]];
    int64_t* O = D(n->out[0]);
    for (int i = 0; i < vi->rank; i++) O[i] = vi->dims[i];
}

static void k_constantofshape(Eng* e, const NodeDef* n)
{
    /* input 0 is the shape; the fill value is the packed ONNX attribute */
    const ValueDef* vo = &e->values[n->out[0]];
    int c = vcount(vo);
    if (n->ia[0]) {
        switch (vo->dtype) {
        case DT_F32: {
            float v = n->fa[0], *O = D(n->out[0]);
            for (int i = 0; i < c; i++) O[i] = v;
            return;
        }
        case DT_I64: {
            int64_t v = (int64_t)n->fa[0], *O = D(n->out[0]);
            for (int i = 0; i < c; i++) O[i] = v;
            return;
        }
        case DT_I32: {
            int32_t v = (int32_t)n->fa[0], *O = D(n->out[0]);
            for (int i = 0; i < c; i++) O[i] = v;
            return;
        }
        default:
            memset(D(n->out[0]), n->fa[0] != 0.0f, (size_t)vo->nbytes);
            return;
        }
    }
    memset(D(n->out[0]), 0, (size_t)vo->nbytes);
}

static void k_range(Eng* e, const NodeDef* n)
{
    const ValueDef* vs = &e->values[n->in[0]];
    const ValueDef* vo = &e->values[n->out[0]];
    int c = vcount(vo);
    if (vo->dtype == DT_I64) {
        int64_t s = *(const int64_t*)D(n->in[0]);
        int64_t l = *(const int64_t*)D(n->in[1]);
        int64_t d = *(const int64_t*)D(n->in[2]);
        int64_t* O = D(n->out[0]);
        for (int i = 0; i < c; i++) O[i] = s + (int64_t)i * d;
        (void)l;
    } else {
        float s = *(const float*)D(n->in[0]);
        float d = *(const float*)D(n->in[2]);
        float* O = D(n->out[0]);
        for (int i = 0; i < c; i++) O[i] = s + (float)i * d;
    }
    (void)vs;
}

static void k_where(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    int orank = vo->rank, od[6], sc[6], sx[6], sy[6];
    for (int i = 0; i < orank; i++) od[i] = vo->dims[i];
    ostrides(&e->values[n->in[0]], orank, sc);
    ostrides(&e->values[n->in[1]], orank, sx);
    ostrides(&e->values[n->in[2]], orank, sy);
    int no = vcount(vo);
    const int8_t* C = D(n->in[0]);
    const char* X = D(n->in[1]);
    const char* Y = D(n->in[2]);
    char* O = D(n->out[0]);
    int width = vesz(vo);
    if (width == 4 && vcount(&e->values[n->in[0]]) == no &&
        vcount(&e->values[n->in[1]]) == 1 && vcount(&e->values[n->in[2]]) == 1) {
        uint32_t xv, yv;
        memcpy(&xv, X, 4);
        memcpy(&yv, Y, 4);
        uint32_t* Ov = (uint32_t*)O;
        for (int k = 0; k < no; k++) Ov[k] = C[k] ? xv : yv;
        return;
    }
    int64_t i[6] = {0}, oc = 0, ox = 0, oy = 0;
    for (int k = 0; k < no; k++) {
        memcpy(O + k * width, C[oc] ? X + ox * width : Y + oy * width, width);
        for (int d = orank - 1; d >= 0; d--) {
            i[d]++; oc += sc[d]; ox += sx[d]; oy += sy[d];
            if (i[d] < od[d]) break;
            oc -= (int64_t)sc[d] * od[d];
            ox -= (int64_t)sx[d] * od[d];
            oy -= (int64_t)sy[d] * od[d];
            i[d] = 0;
        }
    }
}

static void k_cumsum(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    const ValueDef* vax = &e->values[n->in[1]];
    int axis = (int)rd_int(vax, D(n->in[1]), 0);
    if (axis < 0) axis += vx->rank;
    int outer = 1, axn = vx->dims[axis], inner = 1;
    for (int i = 0; i < axis; i++) outer *= vx->dims[i];
    for (int i = axis + 1; i < vx->rank; i++) inner *= vx->dims[i];

    if (vx->dtype == DT_I64) {
        const int64_t* X = D(n->in[0]);
        int64_t* O = D(n->out[0]);
        for (int o = 0; o < outer; o++)
            for (int in = 0; in < inner; in++) {
                int64_t acc = 0;
                for (int a = 0; a < axn; a++) {
                    size_t idx = (size_t)o * axn * inner + (size_t)a * inner + in;
                    acc += X[idx];
                    O[idx] = acc;
                }
            }
    } else {
        const float* X = D(n->in[0]);
        float* O = D(n->out[0]);
        for (int o = 0; o < outer; o++)
            for (int in = 0; in < inner; in++) {
                float acc = 0.0f;
                for (int a = 0; a < axn; a++) {
                    size_t idx = (size_t)o * axn * inner + (size_t)a * inner + in;
                    acc += X[idx];
                    O[idx] = acc;
                }
            }
    }
}

#ifdef AVX2_FN
static AVX2_FN void cast_i32_f32(const int32_t* a, float* o, int n)
{
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(o + i, _mm256_cvtepi32_ps(_mm256_loadu_si256((const __m256i*)(a + i))));
    for (; i < n; i++) o[i] = (float)a[i];
}

typedef struct {
    const int32_t* a;
    float* o;
    int n;
} CastJob;

static void cast_job(void* p, int tid, int nt)
{
    CastJob* j = (CastJob*)p;
    int lo = j->n * tid / nt, hi = j->n * (tid + 1) / nt;
    if (hi > lo) cast_i32_f32(j->a + lo, j->o + lo, hi - lo);
}
#endif

#ifdef CHOTU_NEON
static void cast_i32_f32_neon(const int32_t* a, float* o, int n)
{
    int i = 0;
    for (; i + 4 <= n; i += 4)
        vst1q_f32(o + i, vcvtq_f32_s32(vld1q_s32(a + i)));
    for (; i < n; i++) o[i] = (float)a[i];
}

typedef struct {
    const int32_t* a;
    float* o;
    int n;
} CastNeonJob;

static void cast_neon_job(void* p, int tid, int nt)
{
    CastNeonJob* j = (CastNeonJob*)p;
    int lo = j->n * tid / nt, hi = j->n * (tid + 1) / nt;
    if (hi > lo) cast_i32_f32_neon(j->a + lo, j->o + lo, hi - lo);
}
#endif

static void k_cast(Eng* e, const NodeDef* n)
{
    const ValueDef* vi = &e->values[n->in[0]];
    const ValueDef* vo = &e->values[n->out[0]];
    int c = vcount(vi);
    if (vi->dtype == DT_I32 && vo->dtype == DT_F32) {
        const int32_t* a = (const int32_t*)D(n->in[0]);
        float* o = (float*)D(n->out[0]);
        int i = 0;
#ifdef AVX2_FN
        if (e->avx2) {
            if (e->nthreads > 1 && c >= 32768) {
                CastJob j = {a, o, c};
                int want = (c + 65535) / 65536;
                eng_parallel(e, cast_job, &j, want);
                return;
            }
            cast_i32_f32(a, o, c);
            return;
        }
#endif
#ifdef CHOTU_NEON
        if (e->nthreads > 1 && c >= 32768) {
            CastNeonJob j = {a, o, c};
            int want = (c + 24575) / 24576;
            eng_parallel(e, cast_neon_job, &j, want);
            return;
        }
        cast_i32_f32_neon(a, o, c);
        return;
#endif
        for (; i < c; i++) o[i] = (float)a[i];
        return;
    }
    for (int i = 0; i < c; i++) {
        double v;
        switch (vi->dtype) {
        case DT_F32: v = ((const float*)D(n->in[0]))[i]; break;
        case DT_I64: v = (double)((const int64_t*)D(n->in[0]))[i]; break;
        case DT_I32: v = (double)((const int32_t*)D(n->in[0]))[i]; break;
        case DT_U8:  v = (double)((const uint8_t*)D(n->in[0]))[i]; break;
        case DT_BOOL:v = (double)((const int8_t*)D(n->in[0]))[i]; break;
        case DT_F16: {
            uint16_t h = ((const uint16_t*)D(n->in[0]))[i];
            /* half -> float, exact for the values used here */
            uint32_t sign = (uint32_t)(h & 0x8000) << 16;
            uint32_t exp = (h >> 10) & 0x1f, man = h & 0x3ff;
            uint32_t f;
            if (exp == 0) {
                if (man == 0) f = sign;
                else {
                    exp = 127 - 15 + 1;
                    while (!(man & 0x400)) { man <<= 1; exp--; }
                    man &= 0x3ff;
                    f = sign | (exp << 23) | (man << 13);
                }
            } else if (exp == 31) {
                f = sign | 0x7f800000u | (man << 13);
            } else {
                f = sign | ((exp + 112) << 23) | (man << 13);
            }
            float fv;
            memcpy(&fv, &f, 4);
            v = fv;
            break;
        }
        default: v = 0; break;
        }
        switch (vo->dtype) {
        case DT_F32: ((float*)D(n->out[0]))[i] = (float)v; break;
        case DT_I64: ((int64_t*)D(n->out[0]))[i] = (int64_t)v; break;
        case DT_I32: ((int32_t*)D(n->out[0]))[i] = (int32_t)v; break;
        case DT_U8:  ((uint8_t*)D(n->out[0]))[i] = (uint8_t)v; break;
        case DT_BOOL:((int8_t*)D(n->out[0]))[i] = (int8_t)(v != 0.0); break;
        default: break;
        }
    }
}

/* ---- reductions ------------------------------------------------------- */

#ifdef AVX2_FN
static AVX2_FN float reduce_row8(const float* x, int width)
{
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= width; k += 8)
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(x + k));
    float partial[8];
    _mm256_storeu_ps(partial, acc);
    for (int j = 0; k < width; k++, j++) partial[j] += x[k];
    return sum8(partial);
}

static AVX2_FN void add_rows_f32(const float* x, float* y, int rows, int width)
{
    for (int r = 0; r < rows; r++, x += width) {
        int k = 0;
        for (; k + 8 <= width; k += 8)
            _mm256_storeu_ps(y + k, _mm256_add_ps(_mm256_loadu_ps(y + k),
                                                  _mm256_loadu_ps(x + k)));
        for (; k < width; k++) y[k] += x[k];
    }
}

static AVX2_FN void fill_u32_f32(float* y, int total, uint32_t bits)
{
    uint32_t* p = (uint32_t*)y;
    int i = 0;
    __m256i v = _mm256_set1_epi32((int)bits);
    for (; i + 8 <= total; i += 8) _mm256_storeu_si256((__m256i*)(p + i), v);
    for (; i < total; i++) p[i] = bits;
}
#endif

static void k_reduce(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    const ValueDef* vo = &e->values[n->out[0]];
    int R = vx->rank;
    int keepdims = n->ia[1];
    int red[6] = {0};

    if (n->n_in > 1 && n->in[1] >= 0) {
        const ValueDef* va = &e->values[n->in[1]];
        int na = vcount(va);
        for (int j = 0; j < na; j++) {
            int d = (int)rd_int(va, D(n->in[1]), j);
            if (d < 0) d += R;
            red[d] = 1;
        }
    } else {
        int na = n->ia[0];
        if (!na) for (int d = 0; d < R; d++) red[d] = 1;
        for (int j = 0; j < na; j++) {
            int d = (int)n->fa[j]; /* axes are packed into fa by the converter */
            if (d < 0) d += R;
            red[d] = 1;
        }
    }

    int width = vx->dims[R - 1];
    if (vx->dtype == DT_F32 && red[R - 1] &&
        vcount(vo) * width == vcount(vx)) {
        const float* x = D(n->in[0]);
        float* y = D(n->out[0]);
        int rows = vcount(vo);
        for (int i = 0; i < rows; i++, x += width) {
            float total;
#ifdef AVX2_FN
            if (e->avx2) {
                total = reduce_row8(x, width);
            } else
#endif
            {
                float partial[8] = {0};
                int k = 0;
                for (; k + 8 <= width; k += 8)
                    for (int j = 0; j < 8; j++) partial[j] += x[k+j];
                for (int j = 0; k < width; k++, j++) partial[j] += x[k];
                total = sum8(partial);
            }
            y[i] = n->op == OP_REDUCEMEAN ? total / width : total;
        }
        return;
    }
    {
        if (vx->dtype == DT_F32) {
            int rd = -1, nred = 0;
            for (int d = 0; d < R; d++) if (red[d]) { nred++; rd = d; }
            if (nred == 1 && rd < R - 1 &&
                vcount(vo) * vx->dims[rd] == vcount(vx)) {
                int outer = 1, inner = 1, rows = vx->dims[rd];
                for (int d = 0; d < rd; d++) outer *= vx->dims[d];
                for (int d = rd + 1; d < R; d++) inner *= vx->dims[d];
                const float* X = D(n->in[0]);
                float* Y = D(n->out[0]);
                for (int o = 0; o < outer; o++) {
                    const float* x = X + (size_t)o * rows * inner;
                    float* y = Y + (size_t)o * inner;
                    memset(y, 0, (size_t)inner * sizeof(float));
#ifdef AVX2_FN
                    if (e->avx2) {
                        add_rows_f32(x, y, rows, inner);
                    } else
#endif
                    {
                        for (int r = 0; r < rows; r++, x += inner)
                            for (int k = 0; k < inner; k++) y[k] += x[k];
                    }
                    if (n->op == OP_REDUCEMEAN)
                        for (int k = 0; k < inner; k++) y[k] /= (float)rows;
                }
                return;
            }
        }
        int all_outer = 1;
        for (int d = 0; d < R - 1; d++) if (!red[d]) all_outer = 0;
        if (vx->dtype == DT_F32 && all_outer && !red[R - 1] &&
            vcount(vo) == width) {
            int rows = vcount(vx) / width;
            const float* x = D(n->in[0]);
            float* y = D(n->out[0]);
            memset(y, 0, (size_t)width * sizeof(float));
#ifdef AVX2_FN
            if (e->avx2) {
                add_rows_f32(x, y, rows, width);
            } else
#endif
            {
                for (int r = 0; r < rows; r++, x += width)
                    for (int k = 0; k < width; k++) y[k] += x[k];
            }
            if (n->op == OP_REDUCEMEAN)
                for (int k = 0; k < width; k++) y[k] /= (float)rows;
            return;
        }
    }

    /* output strides with 0 on reduced axes (keepdims collapses them) */
    int ob[6] = {0}, acc = 1;
    if (keepdims) {
        for (int d = R - 1; d >= 0; d--) { ob[d] = red[d] ? 0 : acc; acc = red[d] ? acc : acc * vx->dims[d]; }
    } else {
        int od[6], r = 0;
        for (int d = 0; d < R; d++) if (!red[d]) od[r++] = vx->dims[d];
        (void)od;
        for (int d = 0; d < R; d++) {
            if (red[d]) { ob[d] = 0; continue; }
            int s = 1;
            for (int k = 0; k < R; k++)
                if (!red[k] && k > d) s *= vx->dims[k];
            ob[d] = s;
        }
    }

    int c = vcount(vx);
    int is[6];
    istrides(vx->dims, R, is);
    int64_t nred = 1;
    for (int d = 0; d < R; d++) if (red[d]) nred *= vx->dims[d];

    if (n->op == OP_REDUCESUM) {
        /* the sum keeps the element type of its input: hit both cases */
        int f32 = (vx->dtype == DT_F32);
        const void* X = D(n->in[0]);
        void* O = D(n->out[0]);
        memset(O, 0, (size_t)vo->nbytes);
        int i[6] = {0};
        for (int e2 = 0; e2 < c; e2++) {
            int64_t o = 0;
            for (int d = 0; d < R; d++) o += (int64_t)i[d] * ob[d];
            if (f32) ((float*)O)[o] += ((const float*)X)[e2];
            else     ((int64_t*)O)[o] += ((const int64_t*)X)[e2];
            for (int d = R - 1; d >= 0; d--) {
                i[d]++;
                if (i[d] < vx->dims[d]) break;
                i[d] = 0;
            }
        }
    } else {
        float* O = D(n->out[0]);
        memset(O, 0, vo->nbytes);
        int i[6] = {0};
        const float* X = D(n->in[0]);
        for (int e2 = 0; e2 < c; e2++) {
            int64_t o = 0;
            for (int d = 0; d < R; d++) o += (int64_t)i[d] * ob[d];
            O[o] += X[e2];
            for (int d = R - 1; d >= 0; d--) {
                i[d]++;
                if (i[d] < vx->dims[d]) break;
                i[d] = 0;
            }
        }
        if (n->op == OP_REDUCEMEAN) {
            int no = vcount(vo);
            for (int i2 = 0; i2 < no; i2++) O[i2] /= (float)nred;
        }
    }
}

/* ---- conv ------------------------------------------------------------- */

static void k_conv(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    const ValueDef* vw = &e->values[n->in[1]];
    const ValueDef* vo = &e->values[n->out[0]];
    int group = n->ia[0];
    int ns = n->ia[1];

    /* fa layout: kernel[ns], strides[ns], dilations[ns], pads_begin[ns] */
    int kd[2], st[2], dl[2], pb[2];
    for (int i = 0; i < ns; i++) {
        kd[i] = (int)n->fa[i];
        st[i] = (int)n->fa[ns + i];
        dl[i] = (int)n->fa[2 * ns + i];
        pb[i] = (int)n->fa[3 * ns + i];
    }
    if (ns == 1) { kd[1] = 1; st[1] = 1; dl[1] = 1; pb[1] = 0; }

    int N = vx->dims[0], C = vx->dims[1];
    int sp0 = vx->dims[2];
    int sp1 = ns > 1 ? vx->dims[3] : 1;
    int o0 = vo->dims[2];
    int o1 = ns > 1 ? vo->dims[3] : 1;
    int M = vw->dims[0], Cg = vw->dims[1];
    int cg = C / group;

    const float* X = D(n->in[0]);
    const float* Wt = D(n->in[1]);
    const float* Bs = n->in[2] >= 0 ? (const float*)D(n->in[2]) : NULL;
    float* O = D(n->out[0]);

    /* The four depthwise filters operate on contiguous time series. Group
     * the seven products as 4 + 2 + 1 before bias to match the training
     * model's CPU reference at the next dynamic quantization boundary. */
    if (ns == 1 && group == C && C == M && Cg == 1 && kd[0] == 7 &&
        st[0] == 1 && pb[0] == 0 && sp0 == o0 + 6 * dl[0]) {
        int d = dl[0];
        for (int row = 0; row < N * C; row++) {
            const float* x = X + row * sp0;
            const float* w = Wt + (row % C) * 7;
            float bias = Bs ? Bs[row % C] : 0.0f;
            for (int i = 0; i < o0; i++) {
                float a = x[i] * w[0] + x[i+d] * w[1];
                a += x[i+2*d] * w[2];
                a += x[i+3*d] * w[3];
                float b = x[i+4*d] * w[4] + x[i+5*d] * w[5];
                O[row*o0+i] = (a + b) + x[i+6*d] * w[6] + bias;
            }
        }
        return;
    }

    for (int b = 0; b < N; b++)
        for (int m = 0; m < M; m++) {
            int g = m / (M / group);
            for (int i0 = 0; i0 < o0; i0++)
                for (int i1 = 0; i1 < o1; i1++) {
                    float acc = Bs ? Bs[m] : 0.0f;
                    for (int c = 0; c < Cg; c++) {
                        int ci = g * cg + c;
                        const float* xrow = X + ((size_t)b * C + ci) * sp0 * sp1;
                        for (int a = 0; a < kd[0]; a++) {
                            int ih = i0 * st[0] - pb[0] + a * dl[0];
                            if (ih < 0 || ih >= sp0) continue;
                            for (int bb = 0; bb < kd[1]; bb++) {
                                int iw = i1 * st[1] - pb[1] + bb * dl[1];
                                if (iw < 0 || iw >= sp1) continue;
                                float weight = Wt[(((size_t)m * Cg + c) * kd[0] + a) * kd[1] + bb];
                                acc += xrow[(size_t)ih * sp1 + iw] * weight;
                            }
                        }
                    }
                    O[((size_t)b * M + m) * o0 * o1 + (size_t)i0 * o1 + i1] = acc;
                }
        }
}

/* Slots are shared only by values whose lifetimes do not overlap. Rebind
 * each output on every run because an earlier user may have grown the slot. */
static int value_bytes(const ValueDef* v)
{
    int bytes = vesz(v);
    for (int i = 0; i < v->rank; i++) {
        int dim = v->dims[i];
        if (dim < 0 || (dim && bytes > INT_MAX / dim)) return -1;
        bytes *= dim;
    }
    return bytes;
}

static int bind_slot(Eng* e, int id)
{
    ValueDef* v = &e->values[id];
    int slot = g_slots[id];
    if (slot < 0) return 0;
    int bytes = value_bytes(v);
    if (bytes < 0) return 0;
    v->nbytes = bytes;
    if (bytes > e->capacity[slot]) {
        size_t size = ((size_t)bytes + 63) & ~(size_t)63;
        void* p = _aligned_malloc(size, 64);
        if (!p) return 0;
        _aligned_free(e->overflow[slot]);
        e->overflow[slot] = p;
        e->capacity[slot] = bytes;
    }
    D(id) = e->overflow[slot] ? e->overflow[slot] : e->pool + g_pool_offsets[id];
    return 1;
}

static int broadcast(int* dims, int rank, const ValueDef* x)
{
    if (x->rank > rank) return 0;
    for (int i = 0; i < x->rank; i++) {
        int* d = &dims[rank - x->rank + i];
        if (*d == 1) *d = x->dims[i];
        if (x->dims[i] != 1 && *d != x->dims[i]) return 0;
    }
    return 1;
}

/* Ranks are invariant for this graph. Lengths depend on the current input,
 * the duration predictor and commit_len, including for the last short step. */
static int shape_node(Eng* e, const NodeDef* n, int bind)
{
    const ValueDef* a = &e->values[n->in[0]];
    const ValueDef* b = n->in[1] >= 0 ? &e->values[n->in[1]] : NULL;
    ValueDef* y = &e->values[n->out[0]];
    int* dims = y->dims;
    int rank = y->rank, axis = n->ia[0];
    if (axis < 0) axis += a->rank;
    for (int i = 0; i < 6; i++) dims[i] = 1;
    switch (n->op) {
    case OP_ADD: case OP_MUL: case OP_SUB: case OP_DIV: case OP_MOD: case OP_POW:
    case OP_EQUAL: case OP_GREATER: case OP_GREATEROREQUAL: case OP_LESSOREQUAL:
    case OP_AND: case OP_WHERE:
        for (int i = 0; i < n->n_in; i++)
            if (!broadcast(dims, rank, &e->values[n->in[i]])) return 0;
        break;
    case OP_MATMUL: case OP_MATMULINTEGER: {
        if (a->rank < 2 || b->rank < 2 || rank < 2 ||
            a->dims[a->rank - 1] != b->dims[b->rank - 2]) return 0;
        ValueDef x = *a, w = *b;
        x.rank -= 2;
        w.rank -= 2;
        if (!broadcast(dims, rank - 2, &x) || !broadcast(dims, rank - 2, &w)) return 0;
        dims[rank - 2] = a->dims[x.rank];
        dims[rank - 1] = b->dims[w.rank + 1];
        break;
    }
    case OP_TRANSPOSE:
        for (int i = 0; i < rank; i++) dims[i] = a->dims[(int)n->fa[i]];
        break;
    case OP_SHAPE:
        dims[0] = a->rank;
        break;
    case OP_CONCAT:
        memcpy(dims, a->dims, sizeof y->dims);
        for (int j = 1; j < n->n_in; j++) {
            const ValueDef* x = &e->values[n->in[j]];
            for (int i = 0; i < rank; i++)
                if (i != axis && x->dims[i] != dims[i]) return 0;
            dims[axis] += x->dims[axis];
        }
        break;
    case OP_GATHER: {
        int j = 0;
        for (int i = 0; i < a->rank; i++) {
            if (i == axis) {
                for (int k = 0; k < b->rank; k++) dims[j++] = b->dims[k];
            } else dims[j++] = a->dims[i];
        }
        break;
    }
    case OP_SLICE: {
        int starts[6], steps[6];
        slice_limits(e, n, starts, steps, dims);
        break;
    }
    case OP_RESHAPE: case OP_CONSTANTOFSHAPE: case OP_EXPAND: {
        int spec = n->op == OP_CONSTANTOFSHAPE ? 0 : 1;
        const ValueDef* shape = &e->values[n->in[spec]];
        if (vcount(shape) != rank) return 0;
        int inferred = -1;
        int64_t count = 1;
        for (int i = 0; i < rank; i++) {
            int64_t d = rd_int(shape, D(n->in[spec]), i);
            if (n->op == OP_RESHAPE && !d) d = a->dims[i];
            if (n->op == OP_RESHAPE && d == -1 && inferred == -1) {
                inferred = i;
                continue;
            }
            if (d < 0 || d > INT_MAX || (d && count > INT_MAX / d)) return 0;
            count *= d;
            dims[i] = (int)d;
        }
        if (inferred >= 0) {
            if (!count || vcount(a) % count) return 0;
            dims[inferred] = (int)(vcount(a) / count);
        }
        if (n->op == OP_RESHAPE && vcount(y) != vcount(a)) return 0;
        if (n->op == OP_EXPAND && !broadcast(dims, rank, a)) return 0;
        break;
    }
    case OP_SQUEEZE: case OP_UNSQUEEZE: case OP_REDUCEMEAN: case OP_REDUCESUM: {
        int added = n->op == OP_UNSQUEEZE;
        int axes[6] = {0}, length = added ? rank : a->rank;
        int count = b ? vcount(b) : n->ia[0];
        if (!count) for (int d = 0; d < length; d++) axes[d] = 1;
        for (int i = 0; i < count; i++) {
            int d = b ? (int)rd_int(b, D(n->in[1]), i) : (int)n->fa[i];
            if (d < 0) d += length;
            if (d < 0 || d >= length) return 0;
            axes[d] = 1;
        }
        int src = 0, dst = 0;
        for (int i = 0; i < length; i++) {
            if (axes[i]) {
                if (added || n->ia[1]) dims[dst++] = 1;
                if (!added) src++;
            } else dims[dst++] = a->dims[src++];
        }
        if (dst != rank) return 0;
        break;
    }
    case OP_RANGE:
        /* All four ranges in Chotu are arange(0, limit, 1). */
        dims[0] = (int)rd_int(b, D(n->in[1]), 0);
        break;
    case OP_PAD:
        for (int i = 0; i < rank; i++)
            dims[i] = a->dims[i] + (int)rd_int(b, D(n->in[1]), i)
                                  + (int)rd_int(b, D(n->in[1]), i + rank);
        break;
    case OP_CONV:
        /* All four vocoder convolutions are unpadded, stride-one Conv1d. */
        dims[0] = a->dims[0];
        dims[1] = b->dims[0];
        dims[2] = a->dims[2] - (b->dims[2] - 1) * (int)n->fa[2];
        break;
    default:
        if (rank != a->rank) return 0;
        memcpy(dims, a->dims, sizeof y->dims);
        break;
    }
    for (int i = 0; i < n->n_out; i++) {
        int id = n->out[i];
        if (id < 0) continue;
        if (bind) {
            if (!bind_slot(e, id)) return 0;
        } else {
            int bytes = value_bytes(&e->values[id]);
            if (bytes < 0) return 0;
            e->values[id].nbytes = bytes;
        }
    }
    return 1;
}

/* ---- dispatch --------------------------------------------------------- */

static void run_node(Eng* e, const NodeDef* n)
{
    switch (n->op) {
    case OP_ADD: case OP_SUB: case OP_MUL: case OP_DIV:
    case OP_POW: case OP_MOD:
        k_arith(e, n); break;
    case OP_GREATER: case OP_GREATEROREQUAL: case OP_LESSOREQUAL: case OP_AND: case OP_EQUAL:
        k_cmp(e, n); break;
    case OP_SQRT: case OP_EXP: case OP_LOG: case OP_SIGMOID: case OP_TANH:
    case OP_COS: case OP_SIN: case OP_FLOOR: case OP_ROUND: case OP_ERF:
    case OP_NEG: case OP_RECIPROCAL:
        k_unary(e, n); break;
    case OP_CLIP: k_clip(e, n); break;
    case OP_DYNAMICQUANTIZELINEAR: k_dql(e, n); break;
    case OP_MATMULINTEGER: k_matmuli(e, n, NULL, 0); break;
    case OP_MATMUL: k_matmul(e, n); break;
    case OP_LAYERNORMALIZATION: k_layernorm(e, n); break;
    case OP_SOFTMAX: k_softmax(e, n); break;
    case OP_RESHAPE: case OP_UNSQUEEZE: case OP_SQUEEZE: k_reshape(e, n); break;
    case OP_TRANSPOSE: k_transpose(e, n); break;
    case OP_CONCAT: k_concat(e, n); break;
    case OP_EXPAND: k_expand(e, n); break;
    case OP_SLICE: k_slice(e, n); break;
    case OP_GATHER: k_gather(e, n); break;
    case OP_PAD: k_pad(e, n); break;
    case OP_SHAPE: k_shape(e, n); break;
    case OP_CONSTANTOFSHAPE: k_constantofshape(e, n); break;
    case OP_RANGE: k_range(e, n); break;
    case OP_WHERE: k_where(e, n); break;
    case OP_CUMSUM: k_cumsum(e, n); break;
    case OP_CAST: k_cast(e, n); break;
    case OP_REDUCESUM: case OP_REDUCEMEAN: k_reduce(e, n); break;
    case OP_CONV: k_conv(e, n); break;
    default: abort();
    }
}

/* ---- fused node pairs/triples ---------------------------------------- */

static void softmax_portable_row(float* z, int n)
{
#ifdef CHOTU_NEON
    softmax_neon_row(z, n);
#else
    float mx = -INFINITY;
    for (int i = 0; i < n; i++)
        if (z[i] > mx) mx = z[i];
    float sum[8] = {0};
    for (int i = 0; i < n; i++) {
        float d = z[i] - mx;
        float e = d >= -87.34f ? exp_soft(d) : 0.0f;
        z[i] = e;
        sum[i & 7] += e;
    }
    float r = softmax_scale(sum);
    for (int i = 0; i < n; i++) z[i] *= r;
#endif
}

typedef struct {
    const float* X;
    const float* mask;
    float* O;
    int rows, mask_rows, cols;
    float scale;
} AttnPortableJob;

static void attn_portable_job(void* p, int tid, int nt)
{
    AttnPortableJob* j = (AttnPortableJob*)p;
    for (int r = tid; r < j->rows; r += nt) {
        const float* x = j->X + (size_t)r * j->cols;
        const float* m = j->mask + (size_t)(r % j->mask_rows) * j->cols;
        float* y = j->O + (size_t)r * j->cols;
        int c = 0;
#ifdef CHOTU_NEON
        float32x4_t vs = vdupq_n_f32(j->scale);
        for (; c + 4 <= j->cols; c += 4)
            vst1q_f32(y + c, vaddq_f32(vmulq_f32(vld1q_f32(x + c), vs), vld1q_f32(m + c)));
#endif
        for (; c < j->cols; c++)
            y[c] = x[c] * j->scale + m[c];
        softmax_portable_row(y, j->cols);
    }
}

typedef struct {
    const float* Q;
    const float* K;
    const float* V;
    const float* mask;
    float* O;
    int H, M, N, Kd, C, mask_rows;
    float scale;
} AttnFullPortableJob;

static void attn_full_portable_job(void* p, int tid, int nt)
{
    AttnFullPortableJob* j = (AttnFullPortableJob*)p;
#ifdef CHOTU_NEON
    {
        int groups = (j->M + 3) / 4;
        int total = j->H * groups;
        for (int t = tid; t < total; t += nt) {
            int h = t / groups, g = t - h * groups;
            int r0 = g * 4;
            int ng = j->M - r0 < 4 ? j->M - r0 : 4;
            const float* k = j->K + (size_t)h * j->Kd * j->N;
            const float* v = j->V + (size_t)h * j->N * j->C;
            const float* qs[4];
            const float* ms[4];
            float* os[4];
            float z[4][1024];
            for (int r = 0; r < 4; r++) {
                int rr = r < ng ? r0 + r : r0 + ng - 1;
                int idx = h * j->M + rr;
                qs[r] = j->Q + (size_t)idx * j->Kd;
                ms[r] = j->mask + (size_t)(idx % j->mask_rows) * j->N;
                os[r] = r < ng ? j->O + (size_t)idx * j->C : NULL;
            }
            float scale = j->scale;
            int c = 0;
            for (; c + 8 <= j->N; c += 8) {
                float32x4_t s00 = vdupq_n_f32(0), s01 = s00, s10 = s00, s11 = s00;
                float32x4_t s20 = s00, s21 = s00, s30 = s00, s31 = s00;
                for (int d = 0; d < j->Kd; d++) {
                    const float* kd = k + (size_t)d * j->N + c;
                    float32x4_t w0 = vld1q_f32(kd), w1 = vld1q_f32(kd + 4);
                    float32x4_t q0 = vdupq_n_f32(qs[0][d]);
                    float32x4_t q1 = vdupq_n_f32(qs[1][d]);
                    float32x4_t q2 = vdupq_n_f32(qs[2][d]);
                    float32x4_t q3 = vdupq_n_f32(qs[3][d]);
                    s00 = vfmaq_f32(s00, q0, w0); s01 = vfmaq_f32(s01, q0, w1);
                    s10 = vfmaq_f32(s10, q1, w0); s11 = vfmaq_f32(s11, q1, w1);
                    s20 = vfmaq_f32(s20, q2, w0); s21 = vfmaq_f32(s21, q2, w1);
                    s30 = vfmaq_f32(s30, q3, w0); s31 = vfmaq_f32(s31, q3, w1);
                }
                for (int r = 0; r < 4; r++) {
                    float32x4_t lo = r == 0 ? s00 : r == 1 ? s10 : r == 2 ? s20 : s30;
                    float32x4_t hi = r == 0 ? s01 : r == 1 ? s11 : r == 2 ? s21 : s31;
                    vst1q_f32(z[r] + c, vaddq_f32(vmulq_n_f32(lo, scale), vld1q_f32(ms[r] + c)));
                    vst1q_f32(z[r] + c + 4, vaddq_f32(vmulq_n_f32(hi, scale), vld1q_f32(ms[r] + c + 4)));
                }
            }
            for (; c + 4 <= j->N; c += 4) {
                float32x4_t s0 = vdupq_n_f32(0), s1 = s0, s2 = s0, s3 = s0;
                for (int d = 0; d < j->Kd; d++) {
                    float32x4_t kv = vld1q_f32(k + (size_t)d * j->N + c);
                    s0 = vfmaq_f32(s0, vdupq_n_f32(qs[0][d]), kv);
                    s1 = vfmaq_f32(s1, vdupq_n_f32(qs[1][d]), kv);
                    s2 = vfmaq_f32(s2, vdupq_n_f32(qs[2][d]), kv);
                    s3 = vfmaq_f32(s3, vdupq_n_f32(qs[3][d]), kv);
                }
                vst1q_f32(z[0] + c, vaddq_f32(vmulq_n_f32(s0, scale), vld1q_f32(ms[0] + c)));
                vst1q_f32(z[1] + c, vaddq_f32(vmulq_n_f32(s1, scale), vld1q_f32(ms[1] + c)));
                vst1q_f32(z[2] + c, vaddq_f32(vmulq_n_f32(s2, scale), vld1q_f32(ms[2] + c)));
                vst1q_f32(z[3] + c, vaddq_f32(vmulq_n_f32(s3, scale), vld1q_f32(ms[3] + c)));
            }
            for (; c < j->N; c++) {
                for (int r = 0; r < 4; r++) {
                    float s = 0.0f;
                    for (int d = 0; d < j->Kd; d++)
                        s = fmaf(qs[r][d], k[(size_t)d * j->N + c], s);
                    z[r][c] = s * scale + ms[r][c];
                }
            }
            for (int r = 0; r < ng; r++) softmax_portable_row(z[r], j->N);
            for (int r = ng; r < 4; r++)
                memcpy(z[r], z[ng - 1], (size_t)j->N * sizeof(float));
            int block = j->C == 40 ? 256 : j->N;
            for (int base = 0; base < j->N; base += block) {
                int depth = j->N - base < block ? j->N - base : block;
                int add = base != 0;
                int oc = 0;
                for (; oc + 8 <= j->C; oc += 8) {
                    float32x4_t a00 = vdupq_n_f32(0), a01 = a00, a10 = a00, a11 = a00;
                    float32x4_t a20 = a00, a21 = a00, a30 = a00, a31 = a00;
                    for (int d = 0; d < depth; d++) {
                        const float* vd = v + (size_t)(base + d) * j->C + oc;
                        float32x4_t w0 = vld1q_f32(vd), w1 = vld1q_f32(vd + 4);
                        float32x4_t zv0 = vdupq_n_f32(z[0][base + d]);
                        float32x4_t zv1 = vdupq_n_f32(z[1][base + d]);
                        float32x4_t zv2 = vdupq_n_f32(z[2][base + d]);
                        float32x4_t zv3 = vdupq_n_f32(z[3][base + d]);
                        a00 = vfmaq_f32(a00, zv0, w0); a01 = vfmaq_f32(a01, zv0, w1);
                        a10 = vfmaq_f32(a10, zv1, w0); a11 = vfmaq_f32(a11, zv1, w1);
                        a20 = vfmaq_f32(a20, zv2, w0); a21 = vfmaq_f32(a21, zv2, w1);
                        a30 = vfmaq_f32(a30, zv3, w0); a31 = vfmaq_f32(a31, zv3, w1);
                    }
                    if (add) {
                        a00 = vaddq_f32(a00, vld1q_f32(os[0] + oc)); a01 = vaddq_f32(a01, vld1q_f32(os[0] + oc + 4));
                        if (ng > 1) { a10 = vaddq_f32(a10, vld1q_f32(os[1] + oc)); a11 = vaddq_f32(a11, vld1q_f32(os[1] + oc + 4)); }
                        if (ng > 2) { a20 = vaddq_f32(a20, vld1q_f32(os[2] + oc)); a21 = vaddq_f32(a21, vld1q_f32(os[2] + oc + 4)); }
                        if (ng > 3) { a30 = vaddq_f32(a30, vld1q_f32(os[3] + oc)); a31 = vaddq_f32(a31, vld1q_f32(os[3] + oc + 4)); }
                    }
                    vst1q_f32(os[0] + oc, a00); vst1q_f32(os[0] + oc + 4, a01);
                    if (ng > 1) { vst1q_f32(os[1] + oc, a10); vst1q_f32(os[1] + oc + 4, a11); }
                    if (ng > 2) { vst1q_f32(os[2] + oc, a20); vst1q_f32(os[2] + oc + 4, a21); }
                    if (ng > 3) { vst1q_f32(os[3] + oc, a30); vst1q_f32(os[3] + oc + 4, a31); }
                }
                for (; oc + 4 <= j->C; oc += 4) {
                    float32x4_t a0 = vdupq_n_f32(0), a1 = a0, a2 = a0, a3 = a0;
                    for (int d = 0; d < depth; d++) {
                        float32x4_t w0 = vld1q_f32(v + (size_t)(base + d) * j->C + oc);
                        a0 = vfmaq_f32(a0, vdupq_n_f32(z[0][base + d]), w0);
                        a1 = vfmaq_f32(a1, vdupq_n_f32(z[1][base + d]), w0);
                        a2 = vfmaq_f32(a2, vdupq_n_f32(z[2][base + d]), w0);
                        a3 = vfmaq_f32(a3, vdupq_n_f32(z[3][base + d]), w0);
                    }
                    if (add) {
                        a0 = vaddq_f32(a0, vld1q_f32(os[0] + oc));
                        if (ng > 1) a1 = vaddq_f32(a1, vld1q_f32(os[1] + oc));
                        if (ng > 2) a2 = vaddq_f32(a2, vld1q_f32(os[2] + oc));
                        if (ng > 3) a3 = vaddq_f32(a3, vld1q_f32(os[3] + oc));
                    }
                    vst1q_f32(os[0] + oc, a0);
                    if (ng > 1) vst1q_f32(os[1] + oc, a1);
                    if (ng > 2) vst1q_f32(os[2] + oc, a2);
                    if (ng > 3) vst1q_f32(os[3] + oc, a3);
                }
                for (; oc < j->C; oc++) {
                    for (int r = 0; r < ng; r++) {
                        float s = 0.0f;
                        for (int d = 0; d < depth; d++)
                            s = fmaf(z[r][base + d], v[(size_t)(base + d) * j->C + oc], s);
                        os[r][oc] = add ? os[r][oc] + s : s;
                    }
                }
            }
        }
        return;
    }
#endif
    int total = j->H * j->M;
    for (int idx = tid; idx < total; idx += nt) {
        int h = idx / j->M;
        const float* q = j->Q + (size_t)idx * j->Kd;
        const float* k = j->K + (size_t)h * j->Kd * j->N;
        const float* v = j->V + (size_t)h * j->N * j->C;
        const float* m = j->mask + (size_t)(idx % j->mask_rows) * j->N;
        float* o = j->O + (size_t)idx * j->C;
        float z[1024];
        int c = 0;
#ifdef CHOTU_NEON
        for (; c + 8 <= j->N; c += 8) {
            float32x4_t s0 = vdupq_n_f32(0.0f), s1 = s0;
            for (int d = 0; d < j->Kd; d++) {
                float32x4_t qv = vdupq_n_f32(q[d]);
                const float* kd = k + (size_t)d * j->N + c;
                s0 = vfmaq_f32(s0, qv, vld1q_f32(kd));
                s1 = vfmaq_f32(s1, qv, vld1q_f32(kd + 4));
            }
            vst1q_f32(z + c, vaddq_f32(vmulq_n_f32(s0, j->scale), vld1q_f32(m + c)));
            vst1q_f32(z + c + 4, vaddq_f32(vmulq_n_f32(s1, j->scale), vld1q_f32(m + c + 4)));
        }
        for (; c + 4 <= j->N; c += 4) {
            float32x4_t s0 = vdupq_n_f32(0.0f);
            for (int d = 0; d < j->Kd; d++) {
                float32x4_t qv = vdupq_n_f32(q[d]);
                const float* kd = k + (size_t)d * j->N + c;
                s0 = vfmaq_f32(s0, qv, vld1q_f32(kd));
            }
            vst1q_f32(z + c, vaddq_f32(vmulq_n_f32(s0, j->scale), vld1q_f32(m + c)));
        }
#else
        for (; c + 8 <= j->N; c += 8) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0, s6 = 0, s7 = 0;
            for (int d = 0; d < j->Kd; d++) {
                float qv = q[d];
                const float* kd = k + (size_t)d * j->N + c;
                s0 = fmaf(qv, kd[0], s0); s1 = fmaf(qv, kd[1], s1);
                s2 = fmaf(qv, kd[2], s2); s3 = fmaf(qv, kd[3], s3);
                s4 = fmaf(qv, kd[4], s4); s5 = fmaf(qv, kd[5], s5);
                s6 = fmaf(qv, kd[6], s6); s7 = fmaf(qv, kd[7], s7);
            }
            z[c] = s0 * j->scale + m[c]; z[c+1] = s1 * j->scale + m[c+1];
            z[c+2] = s2 * j->scale + m[c+2]; z[c+3] = s3 * j->scale + m[c+3];
            z[c+4] = s4 * j->scale + m[c+4]; z[c+5] = s5 * j->scale + m[c+5];
            z[c+6] = s6 * j->scale + m[c+6]; z[c+7] = s7 * j->scale + m[c+7];
        }
#endif
        for (; c < j->N; c++) {
            float s = 0;
            for (int d = 0; d < j->Kd; d++)
                s = fmaf(q[d], k[(size_t)d * j->N + c], s);
            z[c] = s * j->scale + m[c];
        }
        softmax_portable_row(z, j->N);
        int block = j->C == 40 ? 256 : j->N;
        for (int base = 0; base < j->N; base += block) {
            int depth = j->N - base < block ? j->N - base : block;
            int add = base != 0;
            int c = 0;
#ifdef CHOTU_NEON
            for (; c + 8 <= j->C; c += 8) {
                float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0;
                for (int d = 0; d < depth; d++) {
                    float32x4_t zv = vdupq_n_f32(z[base + d]);
                    const float* vd = v + (size_t)(base + d) * j->C + c;
                    a0 = vfmaq_f32(a0, zv, vld1q_f32(vd));
                    a1 = vfmaq_f32(a1, zv, vld1q_f32(vd + 4));
                }
                float* oc = o + c;
                if (add) { a0 = vaddq_f32(a0, vld1q_f32(oc)); a1 = vaddq_f32(a1, vld1q_f32(oc + 4)); }
                vst1q_f32(oc, a0); vst1q_f32(oc + 4, a1);
            }
            for (; c + 4 <= j->C; c += 4) {
                float32x4_t a0 = vdupq_n_f32(0.0f);
                for (int d = 0; d < depth; d++) {
                    float32x4_t zv = vdupq_n_f32(z[base + d]);
                    const float* vd = v + (size_t)(base + d) * j->C + c;
                    a0 = vfmaq_f32(a0, zv, vld1q_f32(vd));
                }
                float* oc = o + c;
                if (add) a0 = vaddq_f32(a0, vld1q_f32(oc));
                vst1q_f32(oc, a0);
            }
#else
            for (; c + 8 <= j->C; c += 8) {
                float acc[8] = {0};
                for (int d = 0; d < depth; d++) {
                    float zv = z[base + d];
                    const float* vd = v + (size_t)(base + d) * j->C + c;
                    for (int u = 0; u < 8; u++)
                        acc[u] = fmaf(zv, vd[u], acc[u]);
                }
                float* oc = o + c;
                if (add) for (int u = 0; u < 8; u++) oc[u] += acc[u];
                else for (int u = 0; u < 8; u++) oc[u] = acc[u];
            }
#endif
            for (; c < j->C; c++) {
                float s = 0.0f;
                for (int d = 0; d < depth; d++)
                    s = fmaf(z[base + d], v[(size_t)(base + d) * j->C + c], s);
                o[c] = add ? o[c] + s : s;
            }
        }
    }
}

typedef struct {
    const float* gate;
    const float* up;
    float* O;
    int n, cols, rows;
} SwiPortableJob;

#ifdef CHOTU_NEON
static void swiglu_range_neon(const float* g, const float* u, float* o, int n)
{
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t gv = vld1q_f32(g + i);
        float32x4_t s = sigmoid4_neon(gv);
        vst1q_f32(o + i, vmulq_f32(vmulq_f32(gv, s), vld1q_f32(u + i)));
    }
    for (; i < n; i++) {
        float v = g[i] * sigmoid(g[i]);
        o[i] = v * u[i];
    }
}
#endif

static void swiglu_portable_job(void* p, int tid, int nt)
{
    SwiPortableJob* j = (SwiPortableJob*)p;
    if (j->cols > 0) {
        int lo = j->rows * tid / nt;
        int hi = j->rows * (tid + 1) / nt;
        for (int r = lo; r < hi; r++) {
            const float* g = j->gate + (size_t)r * j->cols * 2;
            const float* u = g + j->cols;
            float* o = j->O + (size_t)r * j->cols;
#ifdef CHOTU_NEON
            swiglu_range_neon(g, u, o, j->cols);
#else
            for (int c = 0; c < j->cols; c++) {
                float v = g[c] * sigmoid(g[c]);
                o[c] = v * u[c];
            }
#endif
        }
        return;
    }
    int lo = (j->n * tid / nt) & ~7;
    int hi = tid + 1 == nt ? j->n : ((j->n * (tid + 1) / nt) & ~7);
#ifdef CHOTU_NEON
    if (lo < hi)
        swiglu_range_neon(j->gate + lo, j->up + lo, j->O + lo, hi - lo);
#else
    for (int i = lo; i < hi; i++) {
        float v = j->gate[i] * sigmoid(j->gate[i]);
        j->O[i] = v * j->up[i];
    }
#endif
}

static int split_swiglu_info(Eng* e, int gate_node, int up_node,
                             int* src_out, int* cols_out)
{
    const NodeDef* sg = &g_nodes[gate_node];
    const NodeDef* su = &g_nodes[up_node];
    if (sg->op != OP_SLICE || su->op != OP_SLICE ||
        sg->n_in < 5 || su->n_in < 5 || sg->in[0] != su->in[0] || sg->in[0] < 0)
        return 0;
    int src = sg->in[0];
    const ValueDef* vs = &e->values[src];
    const ValueDef* vg = &e->values[sg->out[0]];
    const ValueDef* vu = &e->values[su->out[0]];
    int R = vs->rank;
    if (R < 1 || vg->rank != R || vu->rank != R) return 0;
    if (vs->dtype != DT_F32 || vg->dtype != DT_F32 || vu->dtype != DT_F32) return 0;
    int stg[6] = {0}, spg[6] = {1, 1, 1, 1, 1, 1}, odg[6];
    int stu[6] = {0}, spu[6] = {1, 1, 1, 1, 1, 1}, odu[6];
    slice_limits(e, sg, stg, spg, odg);
    slice_limits(e, su, stu, spu, odu);
    int cols = odg[R - 1];
    if (cols <= 0 || vs->dims[R - 1] != 2 * cols || odu[R - 1] != cols) return 0;
    if (stg[R - 1] != 0 || spg[R - 1] != 1 || stu[R - 1] != cols || spu[R - 1] != 1)
        return 0;
    long long rows = 1;
    for (int d = 0; d < R; d++) {
        if (vg->dims[d] != odg[d] || vu->dims[d] != odg[d]) return 0;
        if (d == R - 1) continue;
        if (vs->dims[d] != odg[d] || stg[d] != 0 || spg[d] != 1 ||
            stu[d] != 0 || spu[d] != 1)
            return 0;
        rows *= odg[d];
        if (rows <= 0 || rows > 2147483647LL / cols) return 0;
    }
    *src_out = src;
    *cols_out = cols;
    return 1;
}

static int full_attn_info(Eng* e, const int* prod, const int* cons, const int* uses,
                          int softmax_node, int softmax_out, int xval, int maskval,
                          int* qk_node, int* qv_out, int* kv_out, int* vv_out,
                          int* pv_node, int* pvo_out)
{
    int qi = prod[xval];
    if (qi < 0 || qi >= softmax_node || e->skip[qi] ||
        g_nodes[qi].op != OP_MATMUL || g_nodes[qi].n_in != 2 ||
        g_nodes[qi].n_out < 1 || g_nodes[qi].out[0] != xval || uses[xval] != 1)
        return 0;
    if (uses[softmax_out] != 1) return 0;
    int pvi = cons[softmax_out];
    if (pvi <= softmax_node || pvi >= g_n_nodes || e->skip[pvi] ||
        g_nodes[pvi].op != OP_MATMUL || g_nodes[pvi].n_in != 2 || g_nodes[pvi].n_out < 1)
        return 0;
    const NodeDef* pn = &g_nodes[pvi];
    int vv = pn->in[0] == softmax_out ? pn->in[1] :
             (pn->in[1] == softmax_out ? pn->in[0] : -1);
    if (vv < 0) return 0;
    const NodeDef* qn = &g_nodes[qi];
    int qv = qn->in[0], kv = qn->in[1];
    if (qv < 0 || kv < 0) return 0;
    const ValueDef* va = &g_values[qv];
    const ValueDef* vb = &g_values[kv];
    const ValueDef* vvdef = &g_values[vv];
    if (va->dtype != DT_F32 || vb->dtype != DT_F32 || vvdef->dtype != DT_F32) return 0;
    if (va->rank != 4 || vb->rank != 4 || vvdef->rank != 4) return 0;
    int H0 = va->dims[0], H1 = va->dims[1];
    int M = va->dims[2], Kd = va->dims[3], N = vb->dims[3], C = vvdef->dims[3];
    if (H0 <= 0 || H1 <= 0 || M <= 0 || Kd <= 0 || N <= 0 || C <= 0) return 0;
    if (vb->dims[0] != H0 || vb->dims[1] != H1 || vvdef->dims[0] != H0 || vvdef->dims[1] != H1)
        return 0;
    if (vb->dims[2] != Kd || vvdef->dims[2] != N) return 0;
    if (N < 8 || N > 1024 || C < 8) return 0;
    if (N == 40 && Kd > 256) return 0;
    const ValueDef* vs = &g_values[softmax_out];
    const ValueDef* vp = &g_values[pn->out[0]];
    if (vs->dtype != DT_F32 || vp->dtype != DT_F32 || vs->rank != 4 || vp->rank != 4) return 0;
    if (vs->dims[0] != H0 || vs->dims[1] != H1 || vs->dims[2] != M || vs->dims[3] != N) return 0;
    if (vp->dims[0] != H0 || vp->dims[1] != H1 || vp->dims[2] != M || vp->dims[3] != C) return 0;
    int mp = prod[maskval], vpnode = prod[vv];
    if (mp >= qi || vpnode >= qi) return 0;
    if (e->attn_at && e->attn_at[qi] >= 0) return 0;
    *qk_node = qi; *qv_out = qv; *kv_out = kv; *vv_out = vv;
    *pv_node = pvi; *pvo_out = pn->out[0];
    return 1;
}

static void build_fusions(Eng* e)
{
    if (!e->fuse) return;
    int* prod = malloc(sizeof *prod * g_n_values);
    int* uses = calloc((size_t)g_n_values, sizeof *uses);
    int* cons = malloc(sizeof *cons * g_n_values);
    e->skip = calloc((size_t)g_n_nodes, 1);
    e->attn_at = malloc(sizeof *e->attn_at * g_n_nodes);
    e->swiglu_at = malloc(sizeof *e->swiglu_at * g_n_nodes);
    e->proj_at = malloc(sizeof *e->proj_at * g_n_nodes);
    if (!prod || !uses || !cons || !e->skip || !e->attn_at || !e->swiglu_at || !e->proj_at) {
        free(prod); free(uses); free(cons);
        return;
    }
    for (int i = 0; i < g_n_values; i++) { prod[i] = -1; cons[i] = -1; }
    for (int i = 0; i < g_n_nodes; i++) {
        e->attn_at[i] = -1;
        e->swiglu_at[i] = -1;
        e->proj_at[i] = -1;
        const NodeDef* n = &g_nodes[i];
        for (int k = 0; k < n->n_in; k++)
            if (n->in[k] >= 0) {
                uses[n->in[k]]++;
                if (cons[n->in[k]] < 0) cons[n->in[k]] = i;
            }
        for (int k = 0; k < n->n_out; k++)
            if (n->out[k] >= 0) prod[n->out[k]] = i;
    }

    int no_attn = getenv("CHOTU_NO_ATTN") != NULL;
    int no_swi = getenv("CHOTU_NO_SWI") != NULL;
    for (int i = 0; i < g_n_nodes; i++) {
        const NodeDef* n = &g_nodes[i];
        if (!no_attn && n->op == OP_SOFTMAX && n->n_in == 1 && e->n_attn < 16) {
            int add = prod[n->in[0]];
            if (add < 0 || g_nodes[add].op != OP_ADD || g_nodes[add].n_in != 2) continue;
            const NodeDef* a = &g_nodes[add];
            if (uses[a->out[0]] != 1) continue;
            int found = 0;
            for (int side = 0; side < 2 && !found; side++) {
                int mul = prod[a->in[side]];
                if (mul < 0 || g_nodes[mul].op != OP_MUL) continue;
                const NodeDef* m = &g_nodes[mul];
                if (uses[m->out[0]] != 1) continue;
                int c = -1, xv = -1;
                for (int k = 0; k < 2; k++) {
                    int v = m->in[k], w = m->in[1 - k];
                    if (g_values[v].dtype == DT_F32 && g_values[v].is_const &&
                        vcount(&g_values[v]) == 1 && g_values[w].dtype == DT_F32) {
                        c = v; xv = w; break;
                    }
                }
                if (c < 0) continue;
                int mv = a->in[1 - side];
                const ValueDef* vx = &g_values[xv];
                const ValueDef* vm = &g_values[mv];
                const ValueDef* vo = &g_values[n->out[0]];
                if (vx->dtype != DT_F32 || vm->dtype != DT_F32 || vo->dtype != DT_F32) continue;
                int R = vx->rank;
                if (R < 1 || vm->rank != R || vo->rank != R) continue;
                int cols = vx->dims[R - 1];
                if (cols <= 0 || cols > 1024 || vm->dims[R - 1] != cols) continue;
                int rows = 1, mrows = 1, ok = 1;
                for (int d = 0; d < R - 1; d++) {
                    if (vx->dims[d] <= 0) ok = 0;
                    rows *= vx->dims[d] > 0 ? vx->dims[d] : 1;
                    if (vm->dims[d] != 1 && vm->dims[d] != vx->dims[d]) ok = 0;
                    mrows *= vm->dims[d] > 0 ? vm->dims[d] : 1;
                }
                if (!ok || rows <= 0 || mrows <= 0 || rows % mrows) continue;
                int fqk = -1, fqv = -1, fkv = -1, fvv = -1, fpv = -1, fpvo = -1;
                int full = !e->skip[mul] && !e->skip[add] && !e->skip[i] &&
                    e->attn_at[mul] < 0 &&
                    full_attn_info(e, prod, cons, uses, i, n->out[0], xv, mv,
                                   &fqk, &fqv, &fkv, &fvv, &fpv, &fpvo);
                AttnPlan* p = &e->attn[e->n_attn++];
                p->softmax_node = i; p->mul_node = mul; p->add_node = add;
                p->x_val = xv; p->mask_val = mv; p->out_val = n->out[0];
                p->scale = *(const float*)e->d[c];
                p->full = full; p->qk_node = fqk; p->q_val = fqv; p->k_val = fkv; p->v_val = fvv;
                e->skip[mul] = 1;
                e->skip[add] = 1;
                e->skip[i] = 1;
                if (full) {
                    p->out_val = fpvo;
                    e->skip[fpv] = 1;
                    e->attn_at[fqk] = e->n_attn - 1;
                } else {
                    e->attn_at[mul] = e->n_attn - 1;
                }
                found = 1;
            }
            continue;
        }
        if (!no_swi && n->op == OP_DYNAMICQUANTIZELINEAR && n->n_in >= 1 && e->n_swiglu < 16) {
            int mul2 = prod[n->in[0]];
            if (mul2 < 0 || g_nodes[mul2].op != OP_MUL || g_nodes[mul2].n_in != 2) continue;
            const NodeDef* m2 = &g_nodes[mul2];
            if (uses[m2->out[0]] != 1) continue;
            int found = 0;
            for (int side = 0; side < 2 && !found; side++) {
                int mul1 = prod[m2->in[side]];
                if (mul1 < 0 || g_nodes[mul1].op != OP_MUL || g_nodes[mul1].n_in != 2) continue;
                const NodeDef* m1 = &g_nodes[mul1];
                if (uses[m1->out[0]] != 1) continue;
                for (int k = 0; k < 2 && !found; k++) {
                    int sig = prod[m1->in[k]];
                    if (sig < 0 || g_nodes[sig].op != OP_SIGMOID || g_nodes[sig].n_in != 1) continue;
                    if (uses[g_nodes[sig].out[0]] != 1) continue;
                    int gate = m1->in[1 - k], up = m2->in[1 - side];
                    if (g_nodes[sig].in[0] != gate) continue;
                    if (g_values[gate].dtype != DT_F32 || g_values[up].dtype != DT_F32 ||
                        g_values[m2->out[0]].dtype != DT_F32) continue;
                    int ng = vcount(&g_values[gate]), nu = vcount(&g_values[up]);
                    int no = vcount(&g_values[m2->out[0]]);
                    if (ng <= 0 || ng != nu || ng != no) continue;
                    int split = 0, src = -1, cols = 0;
                    int gate_node = prod[gate], up_node = prod[up];
                    if (gate_node >= 0 && up_node >= 0 &&
                        g_nodes[gate_node].op == OP_SLICE && g_nodes[up_node].op == OP_SLICE) {
                        if (uses[gate] != 2 || uses[up] != 1) continue;
                        if (e->skip[gate_node] || e->skip[up_node] || e->skip[sig] || e->skip[mul1])
                            continue;
                        if (!split_swiglu_info(e, gate_node, up_node, &src, &cols)) continue;
                        split = 1;
                    }
                    SwiPlan* p = &e->swiglu[e->n_swiglu++];
                    p->mul2_node = mul2; p->sig_node = sig; p->mul1_node = mul1;
                    p->gate_val = split ? src : gate;
                    p->up_val = split ? -1 : up;
                    p->out_val = m2->out[0];
                    p->cols = split ? cols : 0;
                    e->skip[sig] = 1;
                    e->skip[mul1] = 1;
                    if (split) {
                        e->skip[gate_node] = 1;
                        e->skip[up_node] = 1;
                    }
                    e->swiglu_at[mul2] = e->n_swiglu - 1;
                    found = 1;
                }
            }
        }
        if (n->op == OP_MATMULINTEGER && !n->ia[0] && e->n_proj < 16) {
            int v = n->out[0];
            int ci = v >= 0 ? cons[v] : -1;
            if (ci <= i || uses[v] != 1) continue;
            const NodeDef* cdef = &g_nodes[ci];
            if (cdef->op != OP_CAST || cdef->n_in != 1 || cdef->in[0] != v) continue;
            int cv = cdef->out[0];
            int mi = cv >= 0 ? cons[cv] : -1;
            if (mi <= i || uses[cv] != 1) continue;
            const NodeDef* mdef = &g_nodes[mi];
            if (mdef->op != OP_MUL || mdef->n_in != 2) continue;
            int mv = mdef->out[0];
            int ai = mv >= 0 ? cons[mv] : -1;
            if (ai <= i || uses[mv] != 1) continue;
            const NodeDef* adef = &g_nodes[ai];
            if (adef->op != OP_ADD || adef->n_in != 2) continue;
            int scale = mdef->in[0] == cv ? mdef->in[1] : (mdef->in[1] == cv ? mdef->in[0] : -1);
            int bias = adef->in[0] == mv ? adef->in[1] : (adef->in[1] == mv ? adef->in[0] : -1);
            if (scale < 0 || bias < 0 || prod[scale] >= i) continue;
            if (g_values[scale].dtype != DT_F32 || vcount(&g_values[scale]) != 1) continue;
            if (g_values[bias].dtype != DT_F32 || !g_values[bias].is_const) continue;
            int cols = g_values[n->in[1]].dims[1];
            if (vcount(&g_values[bias]) != cols || e->skip[ci] || e->skip[mi] || e->skip[ai]) continue;
            ProjPlan* p = &e->proj[e->n_proj++];
            p->cast_node = ci; p->mul_node = mi; p->add_node = ai;
            p->scale_val = scale; p->bias_val = bias; p->out_val = adef->out[0];
            e->skip[ci] = 1;
            e->skip[mi] = 1;
            e->skip[ai] = 1;
            e->proj_at[i] = e->n_proj - 1;
        }
    }
    free(prod);
    free(uses);
    free(cons);
}

static void fused_attention(Eng* e, AttnPlan* p)
{
    if (p->full) {
        const ValueDef* vq = &e->values[p->q_val];
        const ValueDef* vk = &e->values[p->k_val];
        const ValueDef* vv = &e->values[p->v_val];
        const ValueDef* vm = &e->values[p->mask_val];
        ValueDef* vo = &e->values[p->out_val];
        int H0 = vq->dims[0], H1 = vq->dims[1];
        int M = vq->dims[2], Kd = vq->dims[3];
        int N = vk->dims[3], C = vv->dims[3];
        if (vq->rank != 4 || vk->rank != 4 || vv->rank != 4 ||
            H0 <= 0 || H1 <= 0 || M <= 0 || Kd <= 0 || N <= 0 || N > 1024 || C <= 0 ||
            vk->dims[2] != Kd || vv->dims[2] != N) {
            e->error = 1;
            return;
        }
        int mrows = 1;
        for (int d = 0; d < vm->rank - 1; d++) mrows *= vm->dims[d];
        if (mrows <= 0) { e->error = 1; return; }
        int H = H0 * H1;
        vo->rank = 4;
        vo->dims[0] = H0; vo->dims[1] = H1; vo->dims[2] = M; vo->dims[3] = C;
        size_t need = (size_t)H * M * C * sizeof(float);
        if (need > p->out_cap) {
            size_t cap = (need + 63) & ~(size_t)63;
            float* fresh = _aligned_malloc(cap, 64);
            if (!fresh) { e->error = 1; return; }
            _aligned_free(p->out);
            p->out = fresh;
            p->out_cap = cap;
        }
        vo->nbytes = (int)need;
        D(p->out_val) = p->out;
#ifdef AVX2_FN
        if (e->avx2) {
            int bit_words = (N + 511) / 512;
            uint64_t* row_bits = (uint64_t*)calloc((size_t)mrows * bit_words, sizeof(uint64_t));
            if (!row_bits) { e->error = 1; return; }
            const float* mask_base = D(p->mask_val);
            for (int r = 0; r < mrows; r++)
                attn_mask_bits(mask_base + (size_t)r * N, N, row_bits + (size_t)r * bit_words);
            AttnFullJob j = {D(p->q_val), D(p->k_val), D(p->v_val), D(p->mask_val),
                             p->out, H, M, N, Kd, C, mrows, p->scale,
                             row_bits, bit_words, 0};
            int want = (int)(((long long)H * M * N + 4095) / 4096);
            eng_parallel(e, attn_full_job, &j, want);
            free(row_bits);
            return;
        }
#endif
        AttnFullPortableJob pj = {D(p->q_val), D(p->k_val), D(p->v_val), D(p->mask_val),
                                  p->out, H, M, N, Kd, C, mrows, p->scale};
        int want = H * M;
        if (want < 1) want = 1;
        eng_parallel(e, attn_full_portable_job, &pj, want);
        return;
    }
    const ValueDef* vx = &e->values[p->x_val];
    const ValueDef* vm = &e->values[p->mask_val];
    ValueDef* vo = &e->values[p->out_val];
    memcpy(vo->dims, vx->dims, sizeof vo->dims);
    vo->rank = vx->rank;
    int cols = vo->dims[vo->rank - 1];
    int rows = 1, mrows = 1;
    for (int d = 0; d < vo->rank - 1; d++) rows *= vo->dims[d];
    for (int d = 0; d < vm->rank - 1; d++) mrows *= vm->dims[d];
    if (cols <= 0 || cols > 1024 || rows <= 0 || mrows <= 0) { e->error = 1; return; }
    size_t need = (size_t)rows * cols * sizeof(float);
    if (need > p->out_cap) {
        size_t cap = (need + 63) & ~(size_t)63;
        float* fresh = _aligned_malloc(cap, 64);
        if (!fresh) { e->error = 1; return; }
        _aligned_free(p->out);
        p->out = fresh;
        p->out_cap = cap;
    }
    vo->nbytes = (int)need;
    D(p->out_val) = p->out;
#ifdef AVX2_FN
    if (e->avx2) {
        AttnJob j = {D(p->x_val), D(p->mask_val), p->out,
                     rows, mrows, cols, p->scale, 0};
        int want = (int)(((long long)rows * cols + 4095) / 4096);
        eng_parallel(e, attn_job, &j, want);
        return;
    }
#endif
    AttnPortableJob pj = {D(p->x_val), D(p->mask_val), p->out,
                          rows, mrows, cols, p->scale};
    int want = rows;
    if (want < 1) want = 1;
    eng_parallel(e, attn_portable_job, &pj, want);
}

static void fused_swiglu(Eng* e, const SwiPlan* p)
{
    const ValueDef* vg = &e->values[p->gate_val];
    ValueDef* vo = &e->values[p->out_val];
    if (p->cols > 0) {
        memcpy(vo->dims, vg->dims, sizeof vo->dims);
        vo->rank = vg->rank;
        if (vo->rank < 1) { e->error = 1; return; }
        vo->dims[vo->rank - 1] = p->cols;
    } else {
        memcpy(vo->dims, vg->dims, sizeof vo->dims);
        vo->rank = vg->rank;
    }
    if (!bind_slot(e, p->out_val)) { e->error = 1; return; }
    int n = vcount(vo);
    if (p->cols > 0) {
        if (n <= 0 || n % p->cols || vcount(vg) != 2 * n) { e->error = 1; return; }
        int rows = n / p->cols;
#ifdef AVX2_FN
        if (e->avx2) {
            SwiJob j = {D(p->gate_val), NULL, D(p->out_val), n, p->cols, rows};
            int want = (n + 24575) / 24576;
            eng_parallel(e, swiglu_job, &j, want);
            return;
        }
#endif
        SwiPortableJob j = {D(p->gate_val), NULL, D(p->out_val), n, p->cols, rows};
        int want = rows > 1 ? rows : 1;
        eng_parallel(e, swiglu_portable_job, &j, want);
        return;
    }
    if (n != vcount(&e->values[p->up_val])) { e->error = 1; return; }
#ifdef AVX2_FN
    if (e->avx2) {
        SwiJob j = {D(p->gate_val), D(p->up_val), D(p->out_val), n, 0, 0};
        int want = (n + 24575) / 24576;
        eng_parallel(e, swiglu_job, &j, want);
        return;
    }
#endif
    SwiPortableJob j = {D(p->gate_val), D(p->up_val), D(p->out_val), n, 0, 0};
    int want = (n + 4095) / 4096;
    if (want < 1) want = 1;
    eng_parallel(e, swiglu_portable_job, &j, want);
}

/* ---- public ----------------------------------------------------------- */

Eng* eng_open(const void* weights, size_t nbytes)
{
    if (!weights || nbytes != g_weight_size || nbytes < 8 || memcmp(weights, "CHOTU02", 8))
        return NULL;
    Eng* e = (Eng*)calloc(1, sizeof *e);
    if (!e) return NULL;
#ifdef AVX2_FN
    e->avx2 = HAS_AVX2() && !getenv("CHOTU_ENGINE_SCALAR");
#endif
#ifdef VNNI_FN
    e->vnni = e->avx2 && HAS_VNNI() && !getenv("CHOTU_ENGINE_NO_VNNI");
    if (e->vnni) {
        e->vnni_w = calloc((size_t)g_n_values, sizeof *e->vnni_w);
        e->vnni_kc = calloc((size_t)g_n_values, sizeof *e->vnni_kc);
        if (!e->vnni_w || !e->vnni_kc) e->vnni = 0;
    }
#endif
#ifdef CHOTU_NEON_DOT
    e->dotprod = HAS_DOTPROD();
    if (e->dotprod) {
        e->neon_w = calloc((size_t)g_n_values, sizeof *e->neon_w);
        e->neon_kc = calloc((size_t)g_n_values, sizeof *e->neon_kc);
        if (!e->neon_w || !e->neon_kc) e->dotprod = 0;
    }
#endif
    e->fuse = !getenv("CHOTU_ENGINE_NO_FUSE");
    e->d = (void**)calloc((size_t)g_n_values, sizeof(void*));
    e->pool = _aligned_malloc(g_pool_size, 64);
    e->values = malloc(sizeof *e->values * g_n_values);
    e->overflow = calloc(g_n_slots, sizeof *e->overflow);
    e->capacity = malloc(sizeof *e->capacity * g_n_slots);
    if (!e->d || !e->pool || !e->values || !e->overflow || !e->capacity) {
        eng_close(e);
        return NULL;
    }
    memcpy(e->values, g_values, sizeof *e->values * g_n_values);
    memcpy(e->capacity, g_capacity, sizeof *e->capacity * g_n_slots);

    for (int i = 0; i < g_n_values; i++) {
        const ValueDef* v = &g_values[i];
        if (v->is_const) {
            if ((size_t)v->woff + (size_t)v->nbytes > nbytes) { eng_close(e); return NULL; }
            e->d[i] = (void*)((const char*)weights + v->woff);
        } else {
            e->d[i] = e->pool + g_pool_offsets[i];
        }
    }
    build_fusions(e);
    eng_threads_init(e);
    return e;
}

void eng_close(Eng* e)
{
    if (!e) return;
#ifdef CHOTU_PROFILE
    if (prof_on > 0) {
        prof_set_freq();
        for (int i = 0; i < 128; i++) if (prof_n[i]) {
            const char* name = i == 120 ? "FusedSwiGLU" : i == 121 ? "FusedAttention" :
                               i == 122 ? "ProjMatMulI" : eng_op_name(i);
            fprintf(stderr, "prof %-20s calls=%llu ms=%.1f\n", name, prof_n[i], prof_t[i] * 1000.0 / prof_freq);
        }
    }
#endif
    eng_threads_close(e);
#ifdef VNNI_FN
    if (e->vnni_w && e->vnni_kc)
        for (int i = 0; i < g_n_values; i++) {
            _aligned_free(e->vnni_w[i]);
            free(e->vnni_kc[i]);
        }
    free(e->vnni_w);
    free(e->vnni_kc);
#endif
#ifdef CHOTU_NEON_DOT
    if (e->neon_w)
        for (int i = 0; i < g_n_values; i++) _aligned_free(e->neon_w[i]);
    if (e->neon_kc)
        for (int i = 0; i < g_n_values; i++) free(e->neon_kc[i]);
    free(e->neon_w);
    free(e->neon_kc);
#endif
    free(e->d);
    if (e->overflow)
        for (int i = 0; i < g_n_slots; i++) _aligned_free(e->overflow[i]);
    free(e->overflow);
    free(e->values);
    free(e->capacity);
    for (int i = 0; i < e->n_attn; i++) _aligned_free(e->attn[i].out);
    for (int i = 0; i < e->n_proj; i++) _aligned_free(e->proj[i].out);
    free(e->skip);
    free(e->attn_at);
    free(e->swiglu_at);
    free(e->proj_at);
    _aligned_free(e->pad_b);
    _aligned_free(e->pool);
    free(e);
}

int eng_find(const char* name)
{
    for (int i = 0; i < g_n_values; i++)
        if (!strcmp(g_values[i].name, name)) return i;
    return -1;
}

void* eng_data(Eng* e, int id)
{
    return (id >= 0 && id < g_n_values) ? e->d[id] : NULL;
}

void eng_zero(Eng* e, int id)
{
    if (id >= 0 && id < g_n_values && !g_values[id].is_const)
        memset(e->d[id], 0, (size_t)e->values[id].nbytes);
}

int eng_bytes(const Eng* e, int id)
{
    return id >= 0 && id < g_n_values ? e->values[id].nbytes : -1;
}

int eng_prepare(Eng* e, int phonemes)
{
    if (phonemes <= 0 || phonemes > 160) return 0;
    int id = g_fed_values[0];
    e->values[id].dims[1] = phonemes;
    e->error = 0;
    return bind_slot(e, id);
}

int eng_run(Eng* e)
{
    int dbg = getenv("CHOTU_ENGINE_DEBUG") != NULL;
    int fuse = e->fuse && !dbg && e->skip != NULL;
    for (int i = 0; i < g_n_nodes; i++) {
        const NodeDef* n = &g_nodes[i];
#ifdef CHOTU_PROFILE
        if (prof_on < 0) prof_on = getenv("CHOTU_PROFILE") != NULL;
        double pt0 = 0, pt1 = 0;
        if (prof_on > 0) pt0 = prof_now();
        int pkey = n->op;
#endif
        if (dbg) fprintf(stderr, "[%d] %s\n", i, eng_op_name(g_nodes[i].op));
        if (fuse && e->swiglu_at && e->swiglu_at[i] >= 0) {
            fused_swiglu(e, &e->swiglu[e->swiglu_at[i]]);
#ifdef CHOTU_PROFILE
            pkey = 120;
#endif
            if (e->error) return 0;
            goto end_iter;
        }
        if (fuse && e->attn_at && e->attn_at[i] >= 0) {
            fused_attention(e, &e->attn[e->attn_at[i]]);
#ifdef CHOTU_PROFILE
            pkey = 121;
#endif
            if (e->error) return 0;
            goto end_iter;
        }
        if (fuse && e->proj_at && e->proj_at[i] >= 0) {
            ProjPlan* p = &e->proj[e->proj_at[i]];
            NodeDef projection = *n;
            projection.out[0] = p->out_val;
            if (!shape_node(e, &projection, 0)) return 0;
            size_t need = (size_t)e->values[p->out_val].nbytes;
            if (need > p->out_cap) {
                size_t cap = (need + 63) & ~(size_t)63;
                float* fresh = _aligned_malloc(cap, 64);
                if (!fresh) return 0;
                _aligned_free(p->out);
                p->out = fresh;
                p->out_cap = cap;
            }
            D(p->out_val) = p->out;
            k_matmuli(e, &projection, D(p->bias_val), *(const float*)D(p->scale_val));
#ifdef CHOTU_PROFILE
            pkey = 122;
#endif
            if (e->error) return 0;
            goto end_iter;
        }
        if (fuse && e->skip[i]) goto end_iter;
        if (e->fuse && !dbg && n->op == OP_MATMULINTEGER && n->ia[0]) {
            /* onnx2c pins the inputs through Add. Bind just its final float
             * output, skipping the three private intermediate tensors. */
            NodeDef projection = *n;
            projection.out[0] = n[3].out[0];
            if (!shape_node(e, &projection, 1)) return 0;
            k_matmuli(e, &projection, D(n[3].in[0]), *(const float*)D(n[2].in[1]));
#ifdef CHOTU_PROFILE
            pkey = 122;
#endif
            if (e->error) return 0;
            i += 3;
        } else if (!eng_step(e, i)) return 0;
    end_iter: ;
#ifdef CHOTU_PROFILE
        if (prof_on > 0) {
            pt1 = prof_now();
            if (pkey >= 0 && pkey < 128) { prof_t[pkey] += (unsigned long long)(pt1 - pt0); prof_n[pkey]++; }
        }
#endif
    }
    return 1;
}

int eng_step(Eng* e, int i)
{
    if (i < 0 || i >= g_n_nodes || e->error) return 0;
    const NodeDef* n = &g_nodes[i];
    if (!shape_node(e, n, 1)) e->error = 1;
    if (!e->error) run_node(e, n);
    if (e->error) fprintf(stderr, "engine: node %d %s (%s) failed\n", i,
                          eng_op_name(n->op), g_values[n->out[0]].name);
    return !e->error;
}

const char* eng_op_name(int op)
{
    return (op >= 0 && op < g_n_ops) ? g_op_names[op] : "?";
}

const char* eng_kernel(const Eng* e)
{
#ifdef CHOTU_NEON
    (void)e;
    return "neon";
#else
    return e->avx2 ? "avx2" : "scalar";
#endif
}
