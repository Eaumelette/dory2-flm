// dory2_cpu.cpp — Dory 2.0 4B CPU reference engine (C++17), reads our Q4NX package
// (Q8_0 body blocks parallel_size=32 + BF16 tensors).  Port of scripts/ref_dory2.py.
// Usage: dory2_cpu model.q4nx tok1,tok2,... [loops=4] [top=8]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
using namespace std;

struct Tensor { string dtype; vector<long long> shape; size_t off; };
struct Model {
    const uint8_t* data = nullptr; size_t datalen = 0;
    unordered_map<string, Tensor> ts;
    size_t base_off = 0;
    void open(const char* path) {
        int fd = ::open(path, O_RDONLY);
        if (fd < 0) { perror("open"); exit(1); }
        struct stat st; fstat(fd, &st); datalen = st.st_size;
        data = (const uint8_t*)mmap(nullptr, datalen, PROT_READ, MAP_PRIVATE, fd, 0);
        if (data == MAP_FAILED) { perror("mmap"); exit(1); }
        uint64_t hlen; memcpy(&hlen, data, 8);
        base_off = 8 + hlen;
        string h((const char*)data + 8, hlen);
        size_t i = 1;
        auto ws = [&]() { while (i < h.size() && (h[i]==' '||h[i]=='\n'||h[i]=='\t'||h[i]=='\r')) i++; };
        auto str = [&]() -> string {
            ws(); if (h[i] != '"') { fprintf(stderr, "json: expected string at %zu\n", i); exit(1); }
            i++; string s; while (h[i] != '"') { if (h[i]=='\\') { i++; s.push_back(h[i]); } else s.push_back(h[i]); i++; } i++; return s;
        };
        while (true) {
            ws(); if (i >= h.size() || h[i] == '}') break;
            string key = str(); ws(); i++; // ':'
            ws(); if (h[i] == '{') {
                i++; Tensor t;
                while (true) {
                    ws(); if (h[i] == '}') { i++; break; }
                    string k = str(); ws(); i++; ws();
                    if (k == "dtype") t.dtype = str();
                    else if (k == "shape") { i++; while (true) { ws(); if (h[i]==']') { i++; break; }
                        long long v = 0; while (h[i]>='0'&&h[i]<='9') { v = v*10 + (h[i]-'0'); i++; } t.shape.push_back(v); ws(); if (h[i]==',') i++; } }
                    else if (k == "data_offsets") { i++; ws(); long long a, b; size_t p = h.find(']', i); string sub = h.substr(i, p - i); i = p + 1;
                        sscanf(sub.c_str(), "%lld , %lld", &a, &b); t.off = (size_t)a; }
                    else { fprintf(stderr, "json: unknown key %s\n", k.c_str()); exit(1); }
                    ws(); if (h[i] == ',') i++;
                }
                if (key != "__metadata__") ts[key] = t;
            } else { // skip metadata value
                if (h[i] == '"') str(); else if (h[i] == '{') { int d=0; do { if (h[i]=='{') d++; else if (h[i]=='}') d--; i++; } while (d>0); }
            }
            ws(); if (i < h.size() && h[i] == ',') i++;
        }
    }
    const uint8_t* ptr(const string& n) const { auto it = ts.find(n); if (it == ts.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); } return data + base_off + it->second.off; }
    const Tensor& meta(const string& n) const { auto it = ts.find(n); if (it == ts.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); } return it->second; }
};
static inline float bf16f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static vector<float> bf16vec(const Model& m, const string& n) {
    const Tensor& t = m.meta(n); size_t cnt = 1; for (auto d : t.shape) cnt *= (size_t)d;
    const uint16_t* p = (const uint16_t*)m.ptr(n); vector<float> v(cnt); for (size_t i = 0; i < cnt; ++i) v[i] = bf16f(p[i]); return v;
}
// y[L,R] = x[L,C] @ W^T, W = Q8_0 32x256 blocks [p=R/32, u=C/256, 8704]
static void linear_q80(const Model& m, const string& name, const float* x, int L, int C, vector<float>& y, int R) {
    const Tensor& t = m.meta(name);
    if (t.dtype != "I8") { fprintf(stderr, "linear_q80: %s dtype %s\n", name.c_str(), t.dtype.c_str()); exit(1); }
    int P = R / 32, U = C / 256;
    const uint8_t* w = m.ptr(name);
    y.assign((size_t)L * R, 0.f);
    #pragma omp parallel for schedule(static)
    for (int p = 0; p < P; ++p) {
        vector<float> acc((size_t)L * 32, 0.f);
        for (int u = 0; u < U; ++u) {
            const uint8_t* blk = w + ((size_t)p * U + u) * 8704;
            const uint16_t* s16 = (const uint16_t*)blk;
            const int8_t* q = (const int8_t*)(blk + 512);
            for (int g = 0; g < 8; ++g) {
                int c0 = u * 256 + g * 32;
                for (int r = 0; r < 32; ++r) {
                    float sc = bf16f(s16[g * 32 + r]);
                    float dot[8] = {0};
                    for (int cc = 0; cc < 32; ++cc) {
                        int c = c0 + cc; float qv = (float)q[(g * 32 + cc) * 32 + r];
                        for (int l = 0; l < L; ++l) dot[l] += x[(size_t)l * C + c] * qv;
                    }
                    for (int l = 0; l < L; ++l) acc[(size_t)l * 32 + r] += dot[l] * sc;
                }
            }
        }
        for (int l = 0; l < L; ++l) for (int r = 0; r < 32; ++r) y[(size_t)l * R + p * 32 + r] = acc[(size_t)l * 32 + r];
    }
}
static void linear_bf16(const Model& m, const string& name, const float* x, int L, int C, vector<float>& y, int R) {
    const uint16_t* w = (const uint16_t*)m.ptr(name);
    y.assign((size_t)L * R, 0.f);
    #pragma omp parallel for schedule(static)
    for (int r = 0; r < R; ++r) {
        const uint16_t* row = w + (size_t)r * C;
        for (int l = 0; l < L; ++l) {
            const float* xr = x + (size_t)l * C; float acc = 0;
            for (int c = 0; c < C; ++c) acc += xr[c] * bf16f(row[c]);
            y[(size_t)l * R + r] = acc;
        }
    }
}
static void linear(const Model& m, const string& name, const vector<float>& x, int L, int C, vector<float>& y, int R) {
    if (m.meta(name).dtype == "I8") linear_q80(m, name, x.data(), L, C, y, R);
    else linear_bf16(m, name, x.data(), L, C, y, R);
}
static void add_bias_vec(const Model& m, const string& bias, vector<float>& y, int L, int R) {
    vector<float> b = bf16vec(m, bias);
    for (int l = 0; l < L; ++l) for (int r = 0; r < R; ++r) y[(size_t)l * R + r] += b[r];
}
// c : [nc] -> linear (rows R, cols nc) + bias
static vector<float> lin1(const Model& m, const vector<float>& c, const string& W, int R, int C) {
    vector<float> y; linear(m, W, c, 1, C, y, R); return y;
}
static vector<float> lin1b(const Model& m, const vector<float>& c, const string& W, const string& B, int R, int C) {
    vector<float> y = lin1(m, c, W, R, C); if (!B.empty()) { vector<float> b = bf16vec(m, B); for (int i = 0; i < R; ++i) y[i] += b[i]; } return y;
}
static void rms_norm(vector<float>& x, int L, int H, const vector<float>& w, float eps) {
    for (int l = 0; l < L; ++l) { float* xr = x.data() + (size_t)l * H; double s = 0; for (int i = 0; i < H; ++i) s += (double)xr[i] * xr[i];
        float r = 1.f / sqrtf((float)(s / H) + eps); for (int i = 0; i < H; ++i) xr[i] = xr[i] * r * w[i]; }
}
static float rmsf(const vector<float>& v) { double s = 0; for (auto x : v) s += (double)x * x; return (float)sqrt(s / (double)v.size()); }
static bool dbg_on() { static int d = -1; if (d < 0) d = getenv("DORY2_DBG") ? 1 : 0; return d == 1; }
static inline float sigmoidf(float x) { return 1.f / (1.f + expf(-x)); }
static inline float siluf(float x) { return x * sigmoidf(x); }
static inline float softplusf(float x) { return x > 20.f ? x : log1pf(expf(x)); }
static void linear_bias(const Model& m, const string& W, const string& B, const vector<float>& x, int L, int C, vector<float>& y, int R) {
    linear(m, W, x, L, C, y, R);
    vector<float> b = bf16vec(m, B); for (int l = 0; l < L; ++l) for (int r = 0; r < R; ++r) y[(size_t)l * R + r] += b[r];
}

struct Cfg { int H = 3072, V = 131072, Lin = 14, Lrec = 24, Lout = 14, maxloops = 4, nc = 256, nh = 24, nkv = 8, hd = 128, hv = 96, sv = 32, hk = 8, sk = 64, m = 3, kd = 512, vd = 3072, cd = 11264, FF = 12288; float eps = 1e-5f; };
static Cfg C;

static vector<float> condition(int progress_idx, int K) {
    // progress = (k+1)/K, budget = 1.0
    Model& m = *(Model*)nullptr; (void)m; return {};
}

struct Ctx { const Model& m; Cfg c; };
static vector<float> make_cond(const Model& m, float progress, float budget) {
    int half = C.nc / 2; float freq[128]; for (int i = 0; i < half; ++i) freq[i] = expf(-logf(100.f) / half * i);
    vector<float> in(2 * C.nc);
    for (int i = 0; i < half; ++i) { float a = 100.f * progress * freq[i]; in[i] = cosf(a); in[half + i] = sinf(a); }
    int o = C.nc;
    for (int i = 0; i < half; ++i) { float a = 100.f * budget * freq[i]; in[o + i] = cosf(a); in[o + half + i] = sinf(a); }
    vector<float> h = lin1b(m, in, "model.loop_conditioner.mlp.0.weight", "model.loop_conditioner.mlp.0.bias", C.nc, 2 * C.nc);
    for (auto& v : h) v = siluf(v);
    return lin1b(m, h, "model.loop_conditioner.mlp.2.weight", "model.loop_conditioner.mlp.2.bias", C.nc, C.nc);
}

static void full_attn(const Model& m, vector<float>& x, int L, int i) {
    int H = C.H; string p = "model.layers." + to_string(i) + ".attn.";
    vector<float> q, k, v, o, scores;
    linear(m, p + "q_proj.weight", x, L, H, q, C.nh * C.hd);
    linear(m, p + "k_proj.weight", x, L, H, k, C.nkv * C.hd);
    linear(m, p + "v_proj.weight", x, L, H, v, C.nkv * C.hd);
    int dh = C.hd, rep = C.nh / C.nkv; float sc = 1.f / sqrtf((float)dh);
    vector<float> att((size_t)L * C.nh * dh, 0.f);
    for (int h = 0; h < C.nh; ++h) {
        int hk = h / rep;
        vector<float> s((size_t)L * L);
        for (int t = 0; t < L; ++t) for (int u = 0; u <= t; ++u) {
            float d = 0; const float* qh = &q[(size_t)t * C.nh * dh + h * dh]; const float* kh = &k[(size_t)u * C.nkv * dh + hk * dh];
            for (int z = 0; z < dh; ++z) d += qh[z] * kh[z]; s[(size_t)t * L + u] = d * sc;
        }
        for (int t = 0; t < L; ++t) {
            float mx = -1e30f; for (int u = 0; u <= t; ++u) mx = max(mx, s[(size_t)t * L + u]);
            float sum = 0; for (int u = 0; u <= t; ++u) { s[(size_t)t * L + u] = expf(s[(size_t)t * L + u] - mx); sum += s[(size_t)t * L + u]; }
            for (int u = 0; u <= t; ++u) s[(size_t)t * L + u] /= sum;
            for (int z = 0; z < dh; ++z) { float a = 0; for (int u = 0; u <= t; ++u) a += s[(size_t)t * L + u] * v[(size_t)u * C.nkv * dh + hk * dh + z]; att[(size_t)t * C.nh * dh + h * dh + z] = a; }
        }
    }
    linear(m, p + "o_proj.weight", att, L, H, o, H);
    x = o;
}

static void gdp(const Model& m, vector<float>& x, int L, int i) {
    int H = C.H; string p = "model.layers." + to_string(i) + ".";
    int kd = C.kd, vd = C.vd, mh = C.m, hk = C.hk, hv = C.hv, sk = C.sk, sv = C.sv, cd = C.cd;
    vector<float> q, k, v, z, convw = bf16vec(m, p + "mixer.conv1d.weight");
    linear(m, p + "attn.q_proj.weight", x, L, H, q, kd);
    linear(m, p + "attn.k_proj.weight", x, L, H, k, mh * kd);
    linear(m, p + "attn.v_proj.weight", x, L, H, v, mh * vd);
    linear(m, p + "attn.z_proj.weight", x, L, H, z, vd);
    // causal depthwise conv1d, kernel 4, zero history, then SiLU
    vector<float> conv((size_t)L * cd);
    for (int t = 0; t < L; ++t) for (int c = 0; c < cd; ++c) {
        float s = 0; for (int j = 0; j < 4; ++j) {
            int u = t - 3 + j; if (u < 0) continue;
            float xv = (c < mh * vd) ? v[(size_t)u * mh * vd + c] : (c < mh * vd + mh * kd) ? k[(size_t)u * mh * kd + c - mh * vd] : q[(size_t)u * kd + c - mh * (vd + kd)];
            s += convw[(size_t)c * 4 + j] * xv;
        }
        conv[(size_t)t * cd + c] = siluf(s);
    }
    // a, g, beta
    vector<float> a, gv, beta;
    linear_bias(m, p + "mixer.a_proj.weight", p + "mixer.dt_bias", x, L, H, a, hv);
    vector<float> ssm_a = bf16vec(m, p + "mixer.ssm_a");
    gv.resize((size_t)L * hv); for (int t = 0; t < L; ++t) for (int h = 0; h < hv; ++h) gv[(size_t)t * hv + h] = softplusf(a[(size_t)t * hv + h]) * ssm_a[h];
    linear(m, p + "mixer.b_proj.weight", x, L, H, beta, mh * hv);
    for (auto& bv : beta) bv = sigmoidf(bv);
    // recurrence
    int ratio = hv / hk; float scale = 1.f / sqrtf((float)sk);
    vector<float> S((size_t)hv * sv * sk, 0.f), out((size_t)L * vd, 0.f);
    vector<float> qn((size_t)L * hv * sk), kn((size_t)L * mh * hv * sk), vv((size_t)L * mh * hv * sv);
    for (int t = 0; t < L; ++t) {
        const float* cq = &conv[(size_t)t * cd + mh * (vd + kd)];
        for (int hk0 = 0; hk0 < hk; ++hk0) {
            const float* qq = cq + hk0 * sk; float s = 0; for (int z = 0; z < sk; ++z) s += qq[z] * qq[z]; float is = 1.f / sqrtf(s + 1e-6f);
            for (int r = 0; r < ratio; ++r) for (int z = 0; z < sk; ++z) qn[((size_t)t * hv + hk0 * ratio + r) * sk + z] = qq[z] * is;
        }
        const float* ck = &conv[(size_t)t * cd + mh * vd];
        for (int hh = 0; hh < mh * hk; ++hh) {
            const float* kk = ck + hh * sk; float s = 0; for (int z = 0; z < sk; ++z) s += kk[z] * kk[z]; float is = 1.f / sqrtf(s + 1e-6f);
            int hk0 = hh % hk, st = hh / hk; (void)st;
            // layout: kn[t][m][hv][sk], head index = st*hv + hk0*ratio + r
            for (int r = 0; r < ratio; ++r) for (int z = 0; z < sk; ++z) kn[(((size_t)t * mh + st) * hv + hk0 * ratio + r) * sk + z] = kk[z] * is;
        }
        const float* cv = &conv[(size_t)t * cd];
        memcpy(&vv[((size_t)t * mh) * hv * sv], cv, sizeof(float) * mh * vd);
    }
    for (int t = 0; t < L; ++t) {
        for (int s = 0; s < mh; ++s) {
            for (int h = 0; h < hv; ++h) {
                float* Sh = &S[(size_t)h * sv * sk];
                if (s == 0) { float dec = expf(gv[(size_t)t * hv + h]); for (int z = 0; z < sv * sk; ++z) Sh[z] *= dec; }
                const float* kh = &kn[(((size_t)t * mh + s) * hv + h) * sk];
                const float* vh = &vv[(((size_t)t * mh + s) * hv + h) * sv];
                float b = beta[((size_t)t * mh + s) * hv + h];
                float delta[64];
                for (int j = 0; j < sv; ++j) { const float* Sj = Sh + (size_t)j * sk; float d = 0; for (int z = 0; z < sk; ++z) d += Sj[z] * kh[z]; delta[j] = (vh[j] - d) * b; }
                for (int j = 0; j < sv; ++j) { float* Sj = Sh + (size_t)j * sk; for (int z = 0; z < sk; ++z) Sj[z] += kh[z] * delta[j]; }
                if (s == mh - 1) { const float* qh = &qn[((size_t)t * hv + h) * sk]; for (int j = 0; j < sv; ++j) { const float* Sj = Sh + (size_t)j * sk; float d = 0; for (int z = 0; z < sk; ++z) d += Sj[z] * qh[z]; out[(size_t)t * vd + h * sv + j] = d * scale; } }
            }
        }
    }
    for (int t = 0; t < L; ++t) for (int zi = 0; zi < vd; ++zi) out[(size_t)t * vd + zi] *= siluf(z[(size_t)t * vd + zi]);
    // RMS norm per group of 384 (vd/hk) then weight mixer.norm
    vector<float> nw = bf16vec(m, p + "mixer.norm.weight");
    int gsz = vd / hk;
    for (int t = 0; t < L; ++t) {
        float* o = &out[(size_t)t * vd];
        for (int g = 0; g < hk; ++g) { float* og = o + g * gsz; double sum = 0; for (int z = 0; z < gsz; ++z) sum += (double)og[z] * og[z]; float r = 1.f / sqrtf((float)(sum / gsz) + C.eps); for (int z = 0; z < gsz; ++z) og[z] *= r * nw[g * gsz + z]; }
    }
    if (dbg_on() && i == 0) fprintf(stderr, "  gdp0: q.rms=%.4f k.rms=%.4f v.rms=%.4f z.rms=%.4f conv.rms=%.4f a.rms=%.4f beta.rms=%.4f outpre.rms=%.4f outnorm.rms=%.4f\n", rmsf(q), rmsf(k), rmsf(v), rmsf(z), rmsf(conv), rmsf(a), rmsf(beta), rmsf(out), rmsf(out));
    vector<float> y; linear(m, p + "mixer.out_proj.weight", out, L, vd, y, H);
    if (dbg_on() && i == 0) fprintf(stderr, "  gdp0: mixout.rms=%.4f\n", rmsf(y));
    x = y;
}

static void mlp(const Model& m, vector<float>& x, int L, int i) {
    string p = "model.layers." + to_string(i) + ".ffn.";
    vector<float> up, y; linear(m, p + "up_proj.weight", x, L, C.H, up, C.FF);
    for (auto& v : up) { v = v > 0 ? v * v : 0.f; }
    linear(m, p + "down_proj.weight", up, L, C.FF, y, C.H);
    x = y;
}

// layer: pattern 'M','-','*'; cond present if cond != nullptr
static void layer(const Model& m, vector<float>& x, int i, char kind, const vector<float>* cond) {
    int L = (int)(x.size() / C.H), H = C.H; string p = "model.layers." + to_string(i) + ".";
    vector<float> residual = x;
    vector<float> cur = x; vector<float> ww = bf16vec(m, p + "input_layernorm.weight"); rms_norm(cur, L, H, ww, C.eps);
    if (dbg_on() && i == 0) { fprintf(stderr, "  layer0: in.rms=%.4f normed.rms=%.4f x0=%.4f cur0=%.4f w0=%.4f w1=%.4f w.rms=%.4f wlen=%zu\n", rmsf(x), rmsf(cur), x[0], cur[0], ww[0], ww[1], rmsf(ww), ww.size()); }
    vector<float> gate;
    if (cond) {
        const vector<float>& c = *cond;
        string lc = p + "loop_conditioning.";
        vector<float> gl = lin1b(m, c, lc + "gamma_head.weight", lc + "gamma_head.bias", H, C.nc);
        vector<float> bt = lin1b(m, c, lc + "beta_head.weight", lc + "beta_head.bias", H, C.nc);
        for (int l = 0; l < L; ++l) for (int z = 0; z < H; ++z) cur[(size_t)l * H + z] = cur[(size_t)l * H + z] * (1.f + gl[z]) + bt[z];
        vector<float> ag = lin1b(m, c, lc + "adapter_gate.weight", lc + "adapter_gate.bias", C.nc, C.nc);
        vector<float> ad; linear(m, lc + "down_proj.weight", cur, L, H, ad, C.nc);
        for (int l = 0; l < L; ++l) for (int z = 0; z < C.nc; ++z) ad[(size_t)l * C.nc + z] *= ag[z];
        vector<float> up; linear(m, lc + "up_proj.weight", ad, L, C.nc, up, H);
        for (size_t z = 0; z < cur.size(); ++z) cur[z] += up[z];
        vector<float> gt = lin1b(m, c, lc + "gate_head.weight", lc + "gate_head.bias", H, C.nc);
        gate.resize(H); for (int z = 0; z < H; ++z) gate[z] = 1.f + gt[z];
    }
    if (kind == '-') mlp(m, cur, L, i);
    else if (kind == '*') full_attn(m, cur, L, i);
    else gdp(m, cur, L, i);
    if (!gate.empty()) for (int l = 0; l < L; ++l) for (int z = 0; z < H; ++z) cur[(size_t)l * H + z] *= gate[z];
    for (size_t z = 0; z < x.size(); ++z) x[z] = residual[z] + cur[z];
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: %s model.q4nx ids [-k loops] [-top n] [-layers] [-dump name]\n", argv[0]); return 1; }
    Model m; m.open(argv[1]);
    int K = 4, topn = 8; bool dump_layers = false;
    vector<int> ids; { stringstream ss(argv[2]); string s; while (getline(ss, s, ',')) ids.push_back(atoi(s.c_str())); }
    for (int a = 3; a < argc; ++a) { string s = argv[a]; if (s == "-k" && a + 1 < argc) K = atoi(argv[++a]); else if (s == "-top" && a + 1 < argc) topn = atoi(argv[++a]); else if (s == "-layers") dump_layers = true; }
    int L = (int)ids.size(), H = C.H;
    // pattern from config layer_types (23 linear=GDP 'M', 23 mlp '-', 6 full-attn '*')
    char pat[52]; for (int i = 0; i < 52; ++i) pat[i] = '-';
    int lin_idx[] = {0,2,4,7,9,11,14,16,18,21,23,25,28,30,32,35,37,39,41,44,46,48,50};
    for (int v : lin_idx) pat[v] = 'M';
    int att_idx[] = {5,12,19,26,33,42}; for (int v : att_idx) pat[v] = '*';
    // embed
    const uint16_t* emb = (const uint16_t*)m.ptr("model.embed_tokens.weight");
    vector<float> x((size_t)L * H);
    for (int l = 0; l < L; ++l) for (int z = 0; z < H; ++z) x[(size_t)l * H + z] = bf16f(emb[(size_t)ids[l] * H + z]);
    for (int i = 0; i < C.Lin; ++i) { layer(m, x, i, pat[i], nullptr); if (dump_layers) fprintf(stderr, "l_out-%d rms=%.4f max=%.3f\n", i, sqrtf([&]{ double s=0; for(auto v:x) s+=(double)v*v; return s; }()/x.size()), [&]{ float mx=0; for(auto v:x) mx=max(mx,fabsf(v)); return mx; }()); }
    vector<float> h_in = x, state = x;
    vector<vector<float>> conds; for (int k = 0; k < K; ++k) conds.push_back(make_cond(m, (float)(k + 1) / K, 1.f));
    vector<float> alpha = bf16vec(m, "model.state_update.base_alpha_raw"); for (auto& v : alpha) v = softplusf(v);
    int il = C.Lin;
    for (int k = 0; k < K; ++k) {
        const vector<float>* c = &conds[k];
        vector<float> loop_input(x.size()); for (size_t z = 0; z < x.size(); ++z) loop_input[z] = state[z] + h_in[z];
        vector<float> cur = loop_input;
        if (k > 0) {
            vector<float> eg = lin1b(m, *c, "model.loop_seam.entry_gamma.weight", "model.loop_seam.entry_gamma.bias", H, C.nc);
            vector<float> eb = lin1b(m, *c, "model.loop_seam.entry_beta.weight", "model.loop_seam.entry_beta.bias", H, C.nc);
            vector<float> im = lin1b(m, *c, "model.loop_seam.input_mix.weight", "model.loop_seam.input_mix.bias", H, C.nc);
            rms_norm(cur, L, H, bf16vec(m, "model.loop_seam.entry_norm.weight"), C.eps);
            for (int l = 0; l < L; ++l) for (int z = 0; z < H; ++z) { size_t idx = (size_t)l * H + z; cur[idx] = cur[idx] * (1.f + eg[z]) + eb[z] + h_in[idx] * im[z]; }
        }
        for (int j = 0; j < C.Lrec; ++j) {
            layer(m, cur, C.Lin + j, pat[C.Lin + j], c);
            if (dump_layers) { double s=0; float mx=0; for (auto v : cur) { s += (double)v*v; mx = max(mx, fabsf(v)); } fprintf(stderr, "l_out-%d rms=%.4f max=%.3f\n", il, sqrtf((float)(s / cur.size())), mx); }
            ++il;
        }
        vector<float> su; linear_bias(m, "model.state_update.proj.weight", "model.state_update.proj.bias", loop_input, L, H, su, H);
        vector<float> ns(x.size()); for (size_t z = 0; z < x.size(); ++z) { float sb = sigmoidf(su[z]) * alpha[z % H]; ns[z] = state[z] + sb * (cur[z] - state[z]); }
        vector<float> egate = lin1b(m, *c, "model.loop_seam.exit_gate.weight", "model.loop_seam.exit_gate.bias", H, C.nc);
        for (int l = 0; l < L; ++l) for (int z = 0; z < H; ++z) { size_t idx = (size_t)l * H + z; float g = egate[z] + (k == 0 ? 1.f : 0.f); state[idx] += g * (ns[idx] - state[idx]); }
        fprintf(stderr, "loop %d/%d done\n", k + 1, K);
    }
    vector<float> cur = state; const vector<float>* c_out = &conds[K - 1];
    for (int j = 0; j < C.Lout; ++j) {
        layer(m, cur, C.Lin + C.Lrec + j, pat[C.Lin + C.Lrec + j], c_out);
        if (dump_layers) { double s=0; float mx=0; for (auto v : cur) { s += (double)v*v; mx = max(mx, fabsf(v)); } fprintf(stderr, "l_out-%d rms=%.4f max=%.3f\n", il, sqrtf((float)(s / cur.size())), mx); }
        ++il;
    }
    rms_norm(cur, L, H, bf16vec(m, "model.norm.weight"), C.eps);
    // last token logits
    vector<float> last(H); memcpy(last.data(), &cur[(size_t)(L - 1) * H], sizeof(float) * H);
    vector<float> logits; linear_q80(m, "lm_head.weight", last.data(), 1, H, logits, C.V);
    double mx = -1e30; for (auto v : logits) mx = max(mx, (double)v); double sum = 0; for (auto v : logits) sum += exp((double)v - mx);
    vector<int> idx(C.V); for (int i = 0; i < C.V; ++i) idx[i] = i;
    partial_sort(idx.begin(), idx.begin() + topn, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    printf("tokens:"); for (int t : ids) printf(" %d", t); printf("\n");
    for (int k = 0; k < topn; ++k) { int id = idx[k]; printf("  %9.5f  %6d\n", (double)logits[id] - mx - log(sum), id); }
    return 0;
}
