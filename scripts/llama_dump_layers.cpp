// Dump the "l_out" tensors of a llama.cpp graph for a prompt (debug reference).
// Build (WSL): g++ -O2 -std=c++17 llama_dump_layers.cpp -I include -I ggml/include \
//   -L build/bin -lllama -lggml -lggml-base -lggml-cpu -Wl,-rpath,$PWD/build/bin -o dory2_dump
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <algorithm>
#include <functional>

struct CbData {
    std::string outdir;
    int n_tokens = 0;
    std::map<std::string, int> seen;
    std::vector<std::string> order;
};

static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * d = (CbData *) user_data;
    const bool is = strncmp(t->name, "l_out", 5) == 0;
    if (ask) {
        if (is) {
            auto it = d->seen.find(t->name);
            if (it == d->seen.end()) {
                d->seen[t->name] = (int) d->order.size();
                d->order.push_back(t->name);
            }
        }
        return is;
    }
    if (!is) return true;
    if ((int) t->ne[1] != d->n_tokens) return true;
    const int64_t n = t->ne[0];
    const int64_t nt = t->ne[1];
    std::vector<float> buf((size_t) n * nt);
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(t, buf.data(), 0, buf.size() * sizeof(float));
    } else if (t->type == GGML_TYPE_BF16) {
        std::vector<uint16_t> tmp(buf.size());
        ggml_backend_tensor_get(t, tmp.data(), 0, tmp.size() * 2);
        for (size_t i = 0; i < buf.size(); ++i) {
            uint32_t u = (uint32_t) tmp[i] << 16;
            memcpy(&buf[i], &u, 4);
        }
    } else {
        fprintf(stderr, "unsupported type %d for %s\n", (int) t->type, t->name);
        return true;
    }
    // stats for the last token (and whole tensor)
    double s2 = 0, mx = 0;
    for (size_t i = 0; i < buf.size(); ++i) { s2 += (double) buf[i] * buf[i]; if (fabs(buf[i]) > mx) mx = fabs(buf[i]); }
    fprintf(stderr, "%-14s ne=[%lld,%lld] rms=%.4f max=%.4f\n", t->name, (long long) n, (long long) nt, sqrt(s2 / buf.size()), mx);
    if (!d->outdir.empty()) {
        std::string fn = d->outdir + "/" + t->name + ".bin";
        FILE * f = fopen(fn.c_str(), "wb");
        if (f) {
            int64_t hdr[2] = { n, nt };
            fwrite(hdr, sizeof(int64_t), 2, f);
            fwrite(buf.data(), sizeof(float), buf.size(), f);
            fclose(f);
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.gguf outdir [prompt] [n_predict]\n", argv[0]); return 1; }
    const char * model_path = argv[1];
    CbData data;
    data.outdir = argv[2];
    const char * prompt = argc > 3 ? argv[3] : "The capital of France is";
    int n_predict = argc > 4 ? atoi(argv[4]) : 0;

    llama_backend_init();
    auto mparams = llama_model_default_params();
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "load failed\n"); return 2; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<llama_token> tokens(256);
    int n = llama_tokenize(vocab, prompt, (int) strlen(prompt), tokens.data(), (int) tokens.size(), false, true);
    if (n < 0) { fprintf(stderr, "tokenize failed\n"); return 3; }
    tokens.resize(n);
    fprintf(stderr, "tokens (%d):", n);
    for (auto t : tokens) fprintf(stderr, " %d", (int) t);
    fprintf(stderr, "\n");
    if (n_predict > 0) {
        // append greedy tokens? keep simple: prompt only
    }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 2048;
    cparams.n_batch = 512;
    cparams.n_threads = 8;
    cparams.n_threads_batch = 8;
    cparams.cb_eval = cb_eval;
    cparams.cb_eval_user_data = &data;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "ctx failed\n"); return 4; }
    data.n_tokens = n;
    llama_batch batch = llama_batch_get_one(tokens.data(), n);
    int rc = llama_decode(ctx, batch);
    fprintf(stderr, "decode rc=%d\n", rc);
    // last logits top-8
    const float * logits = llama_get_logits_ith(ctx, n - 1);
    const int nv = llama_vocab_n_tokens(vocab);
    std::vector<std::pair<float,int>> top;
    for (int i = 0; i < nv; ++i) top.push_back({logits[i], i});
    std::partial_sort(top.begin(), top.begin() + 8, top.end(), std::greater<>());
    double mx = -1e30; for (int i = 0; i < nv; ++i) if (logits[i] > mx) mx = logits[i];
    double sum = 0; for (int i = 0; i < nv; ++i) sum += exp(logits[i] - mx);
    fprintf(stderr, "top logits / logprobs (n_vocab=%d):\n", nv);
    for (int k = 0; k < 8; ++k) {
        int id = top[k].second;
        fprintf(stderr, "  %9.5f  %6d\n", (double) logits[id] - mx - log(sum), id);
    }
    if (!data.outdir.empty()) {
        std::string fn = data.outdir + "/logits.bin";
        FILE * f = fopen(fn.c_str(), "wb");
        if (f) { fwrite(logits, sizeof(float), nv, f); fclose(f); }
    }
    return 0;
}
