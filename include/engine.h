/* Hand-written inference engine for the Chotu-TTS graph.
 *
 * tools/onnx2c.py walks the ONNX graph once and emits a fully static plan
 * (src/model_plan.c) plus a flat weight blob (model.weights).  This header is
 * the ABI between the generated plan and the kernels in src/engine.c.
 *
 * The plan fixes tensor lifetimes. Each instance owns its active dimensions
 * and grows individual slots when the utterance exceeds the initial capacity.
 */
#ifndef ENGINE_H
#define ENGINE_H

#include <stddef.h>
#include <stdint.h>

/* Element types that actually occur in the graph (no int8: the quantizer
 * chose unsigned weights with a zero point). */
enum { DT_F32, DT_F16, DT_I32, DT_I64, DT_U8, DT_BOOL };

typedef struct {
    const char* name;
    int dtype;
    int dims[6];      /* real shape, 1-padded to 6; use rank for the true rank */
    int rank;
    int nbytes;
    int woff;         /* offset into the weight blob when is_const */
    int is_const;
} ValueDef;

/* Attr encoding (see attrs_of() in tools/onnx2c.py):
 *   Conv        ia[0]=group ia[1]=nspatial; fa[]=kernel,strides,dilations,pads
 *   LayerNorm   ia[0]=axis fa[0]=epsilon
 *   Transpose   ia[0]=rank; fa[]=perm
 *   Reduce*     ia[0]=keepdims (axes come from input 1 when n_in>1)
 *   Cast        ia[0]=to dtype
 *   MatMulInteger ia[0]=1 when followed by a private Cast, Mul, Add chain
 *   axis ops    ia[0]=axis (Concat/Gather/Softmax/CumSum)
 */
typedef struct {
    int op;
    int n_in;
    int n_out;
    int in[8];        /* value ids, -1 = absent */
    int out[4];
    int ia[8];
    float fa[24];
} NodeDef;

extern const int g_n_values;
extern const int g_n_nodes;
extern const int g_n_ops;
extern const size_t g_pool_size;
extern const size_t g_weight_size;
extern const ValueDef g_values[];
extern const unsigned g_pool_offsets[];
extern const int g_slots[], g_capacity[], g_outputs[], g_n_slots;
extern const NodeDef g_nodes[];
extern const char* const g_op_names[];
extern const int g_fed_values[]; /* 12 value ids the caller fills in */

/* Opcodes; names are OP_<UPPER(op_type)> as emitted by the converter. */
enum {
    OP_CLIP, OP_GATHER, OP_ADD, OP_LAYERNORMALIZATION, OP_DYNAMICQUANTIZELINEAR,
    OP_MUL, OP_MATMULINTEGER, OP_CAST, OP_RESHAPE, OP_TRANSPOSE, OP_REDUCESUM,
    OP_CONCAT, OP_SLICE, OP_SQRT, OP_DIV, OP_UNSQUEEZE, OP_SUB, OP_MATMUL,
    OP_SOFTMAX, OP_SIGMOID, OP_SQUEEZE, OP_EXP, OP_ROUND, OP_CUMSUM, OP_RANGE,
    OP_GREATEROREQUAL, OP_TANH, OP_LOG, OP_SHAPE, OP_GREATER,
    OP_CONSTANTOFSHAPE, OP_WHERE, OP_LESSOREQUAL, OP_COS, OP_SIN, OP_AND,
    OP_RECIPROCAL, OP_PAD, OP_FLOOR, OP_MOD, OP_REDUCEMEAN, OP_POW, OP_CONV,
    OP_ERF, OP_NEG, OP_EQUAL, OP_EXPAND
};

typedef struct Eng Eng;

Eng*  eng_open(const void* weights, size_t nbytes);
void  eng_close(Eng* e);
int   eng_find(const char* name);      /* value id by name, -1 if unknown */
void* eng_data(Eng* e, int id);        /* storage for that value */
void  eng_zero(Eng* e, int id);        /* clear one value */
int   eng_prepare(Eng* e, int phonemes);
int   eng_bytes(const Eng* e, int id);
int   eng_run(Eng* e);                 /* execute the whole plan */
int   eng_step(Eng* e, int i);         /* execute node i only (debugging) */
const char* eng_op_name(int op);
const char* eng_kernel(const Eng* e);

#endif
