/* Correctness harness for the hand-written engine.
 *
 * tools/onnx2c.py dumps the exact inputs it ran ORT with (_feed.bin) and the
 * resulting outputs (_expect.bin), plus manifests.  Run this from the repo
 * root: it replays one streaming step and reports the per-output divergence
 * so kernels can be bisected.
 */
#include "engine.h"

#include <math.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void binary_stdio(void)
{
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
#endif
}

static void* slurp(const char* path, size_t* n)
{
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "open %s: ", path); perror(""); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    void* p = malloc((size_t)(sz > 0 ? sz : 1));
    if (!p || fread(p, 1, (size_t)sz, f) != (size_t)sz) { perror("read"); exit(1); }
    fclose(f);
    *n = (size_t)sz;
    return p;
}

/* copy `blob` into every value listed in `manifest`, in order */
static long fill(Eng* e, const char* manifest, const unsigned char* blob, size_t blob_n, int verbose)
{
    FILE* f = fopen(manifest, "r");
    if (!f) { fprintf(stderr, "open %s: ", manifest); perror(""); exit(1); }
    char name[256];
    int nb;
    size_t off = 0;
    while (fscanf(f, "%255s %d", name, &nb) == 2) {
        int id = eng_find(name);
        if (id < 0) { fprintf(stderr, "value '%s' not in plan\n", name); exit(1); }
        if (g_values[id].nbytes != nb) {
            fprintf(stderr, "%s: plan says %d bytes, fixture %d\n", name, g_values[id].nbytes, nb);
            exit(1);
        }
        if (off + (size_t)nb > blob_n) { fprintf(stderr, "fixture truncated at %s\n", name); exit(1); }
        memcpy(eng_data(e, id), blob + off, (size_t)nb);
        off += (size_t)nb;
        if (verbose)
            printf("  %-28s id %-5d %d bytes -> first i64 %lld (ptr %p)\n", name, id, nb,
                   (long long)((const int64_t*)eng_data(e, id))[0], eng_data(e, id));
    }
    fclose(f);
    return (long)off;
}

int main(int argc, char** argv)
{
    setbuf(stdout, NULL);
    size_t wn = 0, feed_n = 0, exp_n = 0;
    void* w = slurp("model.weights", &wn);
    Eng* e = eng_open(w, wn);
    if (!e) { fprintf(stderr, "eng_open failed\n"); return 1; }
    fprintf(stderr, "engine: %s\n", eng_kernel(e));
    if (argc == 2 && !strcmp(argv[1], "stream")) {
        binary_stdio();
        int32_t length;
        while (fread(&length, sizeof length, 1, stdin) == 1) {
            if (!eng_prepare(e, length)) return 1;
            for (int j = 0; j < 12; j++) {
                int id = g_fed_values[j];
                if (fread(eng_data(e, id), eng_bytes(e, id), 1, stdin) != 1) return 1;
            }
            if (!eng_run(e)) return 1;
            for (int j = 0; j < 10; j++) {
                int id = g_outputs[j];
                int32_t size = eng_bytes(e, id);
                if (fwrite(&size, 4, 1, stdout) != 1 ||
                    fwrite(eng_data(e, id), size, 1, stdout) != 1) return 1;
            }
        }
        eng_close(e);
        free(w);
        return ferror(stdin) ? 1 : 0;
    }
    unsigned char* feed = slurp("tools/_feed.bin", &feed_n);
    unsigned char* ex = slurp("tools/_expect.bin", &exp_n);

    printf("plan: %d values, %d nodes, pool %.2f MB, weights %.2f MB\n",
           g_n_values, g_n_nodes, (double)g_pool_size / 1e6, (double)wn / 1e6);
    printf("feed:\n");
    fill(e, "tools/_feed.txt", feed, feed_n, 1);
    {
        const long long* p = eng_data(e, 0);
        printf("  phoneme in pool: %lld %lld %lld %lld (id0 ptr=%p)\n",
               p[0], p[1], p[2], p[3], (void*)p);
    }

    /* Feed each node the reference outputs of all of its predecessors.
       This isolates kernel errors from downstream phase and rounding drift. */
    if (argc == 2 && !strcmp(argv[1], "kernels")) {
        binary_stdio();
        int bad = 0;
        for (int i = 0; i < g_n_nodes; i++) {
            if (!eng_step(e, i)) return 1;
            for (int j = 0; j < g_nodes[i].n_out; j++) {
                int id = g_nodes[i].out[j];
                if (id < 0) continue;
                int32_t bytes;
                if (fread(&bytes, 4, 1, stdin) != 1 || bytes != eng_bytes(e, id)) {
                    fprintf(stderr, "wrong size at %d %s\n", i, g_values[id].name);
                    return 1;
                }
                void* actual = eng_data(e, id);
                void* expect = malloc(bytes ? bytes : 1);
                if (!expect || fread(expect, 1, bytes, stdin) != (size_t)bytes) return 1;
                int differs = 0;
                double peak = 0;
                if (g_values[id].dtype == DT_F32) {
                    for (int k = 0; k < bytes / 4; k++) {
                        double value = ((float*)expect)[k];
                        double d = fabs(((float*)actual)[k] - value);
                        if (!(d <= 1e-4 + 1e-5 * fabs(value))) differs++;
                        if (d > peak) peak = d;
                    }
                } else differs = memcmp(actual, expect, bytes) != 0;
                if (differs) {
                    fprintf(stderr, "%d %s %s mismatches=%d max=%g\n", i,
                            eng_op_name(g_nodes[i].op), g_values[id].name, differs, peak);
                    bad++;
                }
                memcpy(actual, expect, bytes);
                free(expect);
            }
        }
        printf("%d nodes, %d mismatched outputs\n", g_n_nodes, bad);
        eng_close(e);
        free(w); free(feed); free(ex);
        return bad ? 2 : 0;
    }

    /* dump mode: replay node by node, writing every node output so the
     * Python side can find the first divergence against _ref.npz. */
    if (argc > 1 && !strcmp(argv[1], "dump")) {
        FILE* df = fopen("_dump.bin", "wb");
        if (!df) { perror("_dump.bin"); return 1; }
        for (int i = 0; i < g_n_nodes; i++) {
            if (!eng_step(e, i)) return 1;
            int32_t idx = i;
            if (fwrite(&idx, 4, 1, df) != 1) return 1;
            for (int j = 0; j < g_nodes[i].n_out; j++) {
                int id = g_nodes[i].out[j];
                if (id < 0) continue;
                if (eng_bytes(e, id) != g_values[id].nbytes) {
                    fprintf(stderr, "dump: size mismatch at %d %s: %d vs %d\n", i,
                            g_values[id].name, eng_bytes(e, id), g_values[id].nbytes);
                    return 1;
                }
                if (fwrite(eng_data(e, id), 1, (size_t)eng_bytes(e, id), df) !=
                    (size_t)eng_bytes(e, id)) return 1;
            }
        }
        fclose(df);
        printf("wrote _dump.bin\n");
        return 0;
    }

    if (!eng_run(e)) return 1;

    printf("outputs:\n");
    /* walk the expectation manifest again, comparing in place */
    FILE* f = fopen("tools/_expect.txt", "r");
    if (!f) { perror("tools/_expect.txt"); return 1; }
    char name[256];
    int nb;
    size_t off = 0;
    int bad = 0;
    while (fscanf(f, "%255s %d", name, &nb) == 2) {
        int id = eng_find(name);
        if (id < 0 || off + (size_t)nb > exp_n) { fprintf(stderr, "bad fixture at %s\n", name); return 1; }
        const ValueDef* v = &g_values[id];
        const void* got = eng_data(e, id);
        const void* want = ex + off;
        off += (size_t)nb;
        /* the fixture is generated from the same plan, so a size mismatch
         * means it is stale; comparing anyway reads a neighbour's bytes and
         * reports garbage errors (e.g. 1e35 on new_enc_kv) */
        if (nb != eng_bytes(e, id)) {
            fprintf(stderr, "STALE FIXTURE: %s expects %d bytes, value has %u\n",
                    name, nb, (unsigned)eng_bytes(e, id));
            return 1;
        }

        if (v->dtype == DT_F32) {
            const float* a = (const float*)got;
            const float* b = (const float*)want;
            int n = nb / 4;
            double mx = 0.0, sum = 0.0;
            int nmis = 0;
            for (int i = 0; i < n; i++) {
                double d = fabs((double)a[i] - (double)b[i]);
                if (!isfinite(d)) d = INFINITY;
                if (d > mx) mx = d;
                sum += d;
                if (a[i] != b[i]) nmis++;
            }
            printf("  %-24s %.6f max abs, %.3e mean, %d/%d inexact\n",
                   name, mx, n ? sum / n : 0.0, nmis, n);
            if (mx > 1e-4) bad++;
        } else {
            int cmpres = memcmp(got, want, (size_t)nb);
            printf("  %-24s %s (%d bytes)\n", name, cmpres ? "DIFFERS" : "exact", nb);
            if (cmpres) bad++;
        }
    }
    fclose(f);
    free(w); free(feed); free(ex); eng_close(e);
    printf(bad ? "RESULT: %d output(s) diverge\n" : "RESULT: all outputs match\n", bad);
    return bad ? 2 : 0;
}
