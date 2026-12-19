/* Hand-written kernels for the Chotu-TTS graph.  See include/engine.h for the
 * plan ABI and tools/onnx2c.py for how the plan is produced.
 *
 */
#include "engine.h"

#include <limits.h>
#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Keep the rest of the executable runnable on machines without AVX2. */
#if defined(__GNUC__) && (defined(__x86_64__) || defined(__i386__))
#include <immintrin.h>
#define AVX2_FN __attribute__((target("avx2,fma")))
#define HAS_AVX2() (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma"))
#elif defined(_MSC_VER) && defined(_M_X64)
#include <windows.h>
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

struct Eng {
    void** d;      /* per-value pointer: weight blob or pool */
    char* pool;
    ValueDef* values;
    void** overflow;
    int* capacity;
    int avx2;
    int fuse;
    int error;
};

#define D(idx) (e->d[(idx)])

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
                for (int i = 0; i < no; i += width) {
#ifdef AVX2_FN
                    if (e->avx2) {
                        arith_run(full + i, 1, block, 1, O + i, width, op);
                        continue;
                    }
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
            if (nav == 1) {
                arith_run(A, 0, B, 1, O, no, op);
            } else if (nbv == 1) {
                arith_run(A, 1, B, 0, O, no, op);
            } else if (nav == no && nbv == no) {
                arith_run(A, 1, B, 1, O, no, op);
            } else {
                int last = orank - 1, run = od[last], outer = no / run;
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

static float sigmoid(float x)
{
    x = fminf(fmaxf(x, -18.0f), 18.0f);
    float t = x * x;
    float y = x * poly(t, sigmoid_p, 5) / poly(t, sigmoid_q, 6) + 0.5f;
    return fminf(fmaxf(y, 0.0f), 1.0f);
}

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
            x = _mm256_max_ps(x, _mm256_set1_ps(-18));
            x = _mm256_min_ps(x, _mm256_set1_ps(18));
            __m256 t = _mm256_mul_ps(x, x);
            __m256 top = _mm256_mul_ps(x, poly8(t, sigmoid_p, 5));
            __m256 ratio = _mm256_div_ps(top, poly8(t, sigmoid_q, 6));
            y = _mm256_add_ps(ratio, _mm256_set1_ps(0.5f));
            y = _mm256_max_ps(y, _mm256_setzero_ps());
            y = _mm256_min_ps(y, _mm256_set1_ps(1));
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

static void k_unary(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    int c = vcount(vo);
    const float* A = D(n->in[0]);
    float* O = D(n->out[0]);
    int first = 0;
#ifdef AVX2_FN
    if (e->avx2 && (n->op == OP_EXP || n->op == OP_SIGMOID))
        first = activation8(A, O, c, n->op);
    if (e->avx2 && (n->op == OP_COS || n->op == OP_SIN))
        first = trig_vec(A, O, c, n->op == OP_COS);
#endif
    switch (n->op) {
    case OP_SQRT:      for (int i = 0; i < c; i++) O[i] = sqrtf(A[i]); break;
    case OP_EXP:       for (int i = first; i < c; i++) O[i] = fast_exp(A[i]); break;
    case OP_LOG:       for (int i = 0; i < c; i++) O[i] = logf(A[i]); break;
    case OP_SIGMOID:   for (int i = first; i < c; i++) O[i] = sigmoid(A[i]); break;
    case OP_TANH:      for (int i = 0; i < c; i++) O[i] = tanhf(A[i]); break;
    case OP_COS:       for (int i = first; i < c; i++) O[i] = trig(A[i], 1); break;
    case OP_SIN:       for (int i = first; i < c; i++) O[i] = trig(A[i], 0); break;
    case OP_FLOOR:     for (int i = 0; i < c; i++) O[i] = floorf(A[i]); break;
    case OP_ROUND:     for (int i = 0; i < c; i++) O[i] = rintf(A[i]); break;
    case OP_ERF:       for (int i = 0; i < c; i++) O[i] = erff(A[i]); break;
    case OP_NEG:       for (int i = 0; i < c; i++) O[i] = -A[i]; break;
    case OP_RECIPROCAL:for (int i = 0; i < c; i++) O[i] = 1.0f / A[i]; break;
    default: abort();
    }
}

static void k_clip(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    int c = vcount(vx);
    if (vx->dtype == DT_F32) {
        const float* X = D(n->in[0]);
        float* O = D(n->out[0]);
        float lo = n->in[1] >= 0 ? *(const float*)D(n->in[1]) : -INFINITY;
        float hi = n->in[2] >= 0 ? *(const float*)D(n->in[2]) : INFINITY;
        for (int i = 0; i < c; i++) {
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
    int i = 0;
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
#ifdef AVX2_FN
    if (e->avx2) {
        float lmin[8], lmax[8];
        i = dql_minmax8(X, c, lmin, lmax);
        for (int j = 0; j < 8; j++) {
            if (lmin[j] < mn) mn = lmin[j];
            if (lmax[j] > mx) mx = lmax[j];
        }
    }
#endif
    for (; i < c; i++) {
        if (X[i] < mn) mn = X[i];
        if (X[i] > mx) mx = X[i];
    }
    float s = (mx - mn) / 255.0f;
    if (!(s > 0.0f)) s = 1.0f;
    int z = (int)lrintf(-mn / s);
    if (z < 0) z = 0;
    if (z > 255) z = 255;
    *scale = s;
    *zp = (uint8_t)z;

    i = 0;
#ifdef AVX2_FN
    if (e->avx2) i = dql_quant8(X, Y, c, s, z);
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

#endif

/* The weight blob stores column sums followed by pairs of centered int16
 * weights in [K/2,N,2] order. Subtract the activation zero point once per
 * column. Grouping two products into int32 also avoids int16 saturation. */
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
    int32_t scratch[4][1280];
    int32_t* output = D(n->out[0]);
    float* projected = D(n->out[0]);
    if (bias && cols > (int)(sizeof scratch[0] / sizeof scratch[0][0])) {
        e->error = 1;
        return;
    }

    for (int i = 0; i < rows; ) {
#ifdef AVX2_FN
        if (e->avx2 && depth <= 512 && i + 4 <= rows) {
            int32_t* y0 = bias ? scratch[0] : output + i * cols;
            int32_t* y1 = bias ? scratch[1] : output + (i + 1) * cols;
            int32_t* y2 = bias ? scratch[2] : output + (i + 2) * cols;
            int32_t* y3 = bias ? scratch[3] : output + (i + 3) * cols;
            int first = dot_pairs4(input + i * depth, input + (i + 1) * depth,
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
                        matmuli_epilogue(scratch[r], bias, scale,
                                         projected + (size_t)(i + r) * cols, cols);
                } else
#endif
                for (int r = 0; r < 4; r++)
                    for (int j = 0; j < cols; j++)
                        projected[(i + r) * cols + j] = bias[j] + (float)scratch[r][j] * scale;
            }
            i += 4;
            continue;
        }
#endif
        const uint8_t* x = input + i * depth;
        int32_t* y = bias ? scratch[0] : output + i * cols;
        int first = 0;
#ifdef AVX2_FN
        if (e->avx2) first = dot_pairs(x, depth, cols, weights, sums, zero, y);
#endif
        if (first < cols) {
            for (int j = first; j < cols; j++) y[j] = -zero * sums[j];
            for (int k = 0; k < depth; k += 2) {
                const int16_t* w = weights + k * cols;
                for (int j = first; j < cols; j++)
                    y[j] += x[k] * w[2*j] + x[k+1] * w[2*j+1];
            }
        }
        if (bias) {
#ifdef AVX2_FN
            if (e->avx2) {
                matmuli_epilogue(y, bias, scale, projected + (size_t)i * cols, cols);
            } else
#endif
            for (int j = 0; j < cols; j++)
                projected[i * cols + j] = bias[j] + (float)y[j] * scale;
        }
        i++;
    }
}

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

static void k_layernorm(Eng* e, const NodeDef* n)
{
    const ValueDef* vx = &e->values[n->in[0]];
    int axis = n->ia[0];
    if (axis < 0) axis += vx->rank;
    float eps = n->fa[0];
    int outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= vx->dims[i];
    for (int i = axis; i < vx->rank; i++) inner *= vx->dims[i];

    const float* X = D(n->in[0]);
    const float* S = D(n->in[1]);
    const float* B = n->in[2] >= 0 ? (const float*)D(n->in[2]) : NULL;
    float* O = D(n->out[0]);

    for (int o = 0; o < outer; o++) {
        const float* x = X + (size_t)o * inner;
        float* y = O + (size_t)o * inner;
        double sum = 0.0;
        for (int i = 0; i < inner; i++) sum += x[i];
        float mean = (float)(sum / inner);
        float squares[8] = {0};
#ifdef AVX2_FN
        if (e->avx2) ln_squares8(x, mean, squares, inner);
        else
#endif
        for (int i = 0; i < inner; i++) {
            float t = x[i] - mean;
            squares[i % 8] = fmaf(t, t, squares[i % 8]);
        }
        float var = sum8(squares) / (float)inner;
        float inv = 1.0f / sqrtf(var + eps);
#ifdef AVX2_FN
        if (e->avx2) {
            ln_norm8(x, S, B, mean, inv, y, inner);
            continue;
        }
#endif
        for (int i = 0; i < inner; i++)
            y[i] = fmaf((x[i] - mean) * inv, S[i], B ? B[i] : 0.0f);
    }
}

static float softmax_scale(const float* s)
{
    float lo = (s[0] + s[1]) + (s[2] + s[3]);
    float hi = (s[4] + s[5]) + (s[6] + s[7]);
    return 1.0f / (lo + hi);
}

#ifdef AVX2_FN
static AVX2_FN void softmax_row(const float* x, float* y, int n)
{
    __m256 peak = _mm256_set1_ps(-INFINITY);
    int end = n - n % 8;
    for (int i = 0; i < end; i += 8)
        peak = _mm256_max_ps(peak, _mm256_loadu_ps(x + i));
    float lanes[8] = {0};
    _mm256_storeu_ps(lanes, peak);
    float mx = lanes[0];
    for (int i = 1; i < 8; i++) if (lanes[i] > mx) mx = lanes[i];
    for (int i = end; i < n; i++) if (x[i] > mx) mx = x[i];

    __m256 sum = _mm256_setzero_ps();
    __m256 cutoff = _mm256_set1_ps(-87.34f);
    for (int i = 0; i < end; i += 8) {
        __m256 delta = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_set1_ps(mx));
        __m256 keep = _mm256_cmp_ps(delta, cutoff, _CMP_GE_OQ);
        /* Most attention blocks are fully masked. */
        __m256 v = _mm256_setzero_ps();
        if (_mm256_movemask_ps(keep)) {
            v = _mm256_and_ps(keep, exp8(_mm256_max_ps(delta, cutoff)));
            sum = _mm256_add_ps(sum, v);
        }
        _mm256_storeu_ps(y + i, v);
    }
    _mm256_storeu_ps(lanes, sum);
    for (int i = end; i < n; i++) {
        float delta = x[i] - mx;
        y[i] = delta < -87.34f ? 0.0f : fast_exp(delta);
        lanes[i-end] += y[i];
    }
    float r = softmax_scale(lanes);
    for (int i = 0; i < end; i += 8)
        _mm256_storeu_ps(y + i, _mm256_mul_ps(_mm256_loadu_ps(y + i), _mm256_set1_ps(r)));
    for (int i = end; i < n; i++) y[i] *= r;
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
#ifdef AVX2_FN
    if (e->avx2 && inner == 1) {
        for (int o = 0; o < outer; o++) softmax_row(X + o * axisn, O + o * axisn, axisn);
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
                float t = delta < -87.34f ? 0.0f : fast_exp(delta);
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
    memcpy(D(n->out[0]), D(n->in[0]), e->values[n->out[0]].nbytes);
}

/* generic n-d transpose by element size */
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

static AVX2_FN void transpose_swap_f32(const float* A, float* O, int rows, int cols)
{
    int i = 0, j = 0;
    for (; i + 4 <= rows; i += 4) {
        for (j = 0; j + 4 <= cols; j += 4)
            transpose4_f32(A + i * cols + j, cols, O + j * rows + i, rows);
        for (; j < cols; j++)
            for (int r = 0; r < 4; r++) O[j * rows + i + r] = A[(i + r) * cols + j];
    }
    for (; i < rows; i++)
        for (int c = 0; c < cols; c++) O[c * rows + i] = A[i * cols + c];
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

#ifdef AVX2_FN
    if (e->avx2 && vi->dtype == DT_F32 && R >= 2) {
        int swap = perm[R - 1] == R - 2 && perm[R - 2] == R - 1;
        for (int i = 0; i < R - 2; i++) if (perm[i] != i) swap = 0;
        int rows = vi->dims[R - 2], cols = vi->dims[R - 1];
        if (swap && rows > 0 && cols > 0) {
            int batch = total / (rows * cols);
            for (int b = 0; b < batch; b++)
                transpose_swap_f32((const float*)A + (size_t)b * rows * cols,
                                   (float*)O + (size_t)b * rows * cols, rows, cols);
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

static void k_concat(Eng* e, const NodeDef* n)
{
    const ValueDef* vo = &e->values[n->out[0]];
    int axis = n->ia[0];
    if (axis < 0) axis += vo->rank;
    int outer = 1, inner = 1;
    for (int i = 0; i < axis; i++) outer *= vo->dims[i];
    for (int i = axis + 1; i < vo->rank; i++) inner *= vo->dims[i];
    int es = vesz(vo);

    char* O = D(n->out[0]);
    int64_t pos = 0;
    for (int o = 0; o < outer; o++) {
        for (int k = 0; k < n->n_in; k++) {
            const ValueDef* vi = &e->values[n->in[k]];
            size_t run = (size_t)vi->dims[axis] * inner * es;
            memcpy(O + pos, (const char*)D(n->in[k]) + (size_t)o * run, run);
            pos += run;
        }
    }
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
        for (int i = 0; i < vcount(vo); i++) memcpy(O + (size_t)i * fs, fv, fs);
    } else {
        memset(O, 0, (size_t)vo->nbytes);
    }

    int oi[6] = {0};
    int64_t ii[6] = {0};
    for (int t = 0; t < c; t++) {
        int64_t acc = 0;
        for (int d = R - 1, s = 1; d >= 0; d--) {
            acc += (ii[d] + pad[d]) * s;
            s *= vo->dims[d];
        }
        memcpy(O + acc * es, A + (size_t)t * es, es);
        for (int d = R - 1; d >= 0; d--) {
            oi[d]++; ii[d]++;
            if (oi[d] < vi->dims[d]) break;
            oi[d] = 0; ii[d] = 0;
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
            cast_i32_f32(a, o, c);
            return;
        }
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
    for (int k = 0; k < width; k += 8)
        acc = _mm256_add_ps(acc, _mm256_loadu_ps(x + k));
    float partial[8];
    _mm256_storeu_ps(partial, acc);
    return sum8(partial);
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
    if (vx->dtype == DT_F32 && red[R - 1] && width % 8 == 0 &&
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
                for (int k = 0; k < width; k += 8)
                    for (int j = 0; j < 8; j++) partial[j] += x[k+j];
                total = sum8(partial);
            }
            y[i] = n->op == OP_REDUCEMEAN ? total / width : total;
        }
        return;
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
static int bind_slot(Eng* e, int id)
{
    ValueDef* v = &e->values[id];
    int slot = g_slots[id];
    if (slot < 0) return 0;
    int bytes = vesz(v);
    for (int i = 0; i < v->rank; i++) {
        int dim = v->dims[i];
        if (dim < 0 || (dim && bytes > INT_MAX / dim)) return 0;
        bytes *= dim;
    }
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
static int shape_node(Eng* e, const NodeDef* n)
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
    for (int i = 0; i < n->n_out; i++)
        if (n->out[i] >= 0 && !bind_slot(e, n->out[i])) return 0;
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
    return e;
}

void eng_close(Eng* e)
{
    if (!e) return;
    free(e->d);
    if (e->overflow)
        for (int i = 0; i < g_n_slots; i++) _aligned_free(e->overflow[i]);
    free(e->overflow);
    free(e->values);
    free(e->capacity);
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
    for (int i = 0; i < g_n_nodes; i++) {
        if (dbg) fprintf(stderr, "[%d] %s\n", i, eng_op_name(g_nodes[i].op));
        const NodeDef* n = &g_nodes[i];
        if (e->fuse && !dbg && n->op == OP_MATMULINTEGER && n->ia[0]) {
            /* onnx2c pins the inputs through Add. Bind just its final float
             * output, skipping the three private intermediate tensors. */
            NodeDef projection = *n;
            projection.out[0] = n[3].out[0];
            if (!shape_node(e, &projection)) return 0;
            k_matmuli(e, &projection, D(n[3].in[0]), *(const float*)D(n[2].in[1]));
            if (e->error) return 0;
            i += 3;
        } else if (!eng_step(e, i)) return 0;
    }
    return 1;
}

int eng_step(Eng* e, int i)
{
    if (i < 0 || i >= g_n_nodes || e->error) return 0;
    const NodeDef* n = &g_nodes[i];
    if (!shape_node(e, n)) e->error = 1;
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
    return e->avx2 ? "avx2" : "scalar";
}
