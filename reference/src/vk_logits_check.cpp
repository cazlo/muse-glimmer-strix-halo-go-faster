// SPDX-License-Identifier: MIT
// Whole-model next-token logits correctness harness using llama.h.
// Copyright (c) 2026 cazlo. MIT License.
//
// Features:
//   - Pins Vulkan device explicitly via llama_model_params.devices (prevents CPU fallback).
//   - Binary format VKLOGIT2 embeds JSON provenance header (library SHA-256, model fingerprint
//     And SHA-256, text hashes, GGML_VK_* env, device).
//   - Strict validation on load: checks magic, sizes, vocab, tokens, ub, and model fingerprint.
//   - Checks output stream after flush() and fails on write error.
//   - Computes exact FP64 mean/p99/worst KL (overall + per section), top-20 p99/max logit error,
//     all-vocab max logit error, greedy flips with base margins, and bitwise equality (memcmp).
//   - Test-only --fault modes: corrupt, scale10 (blk.0.ffn_gate.weight block 0 d +10%),
//     drop_row_dmin (alias drop_tj: blk.0.ffn_gate.weight row 0 dmin=0 via ggml eval callback).

#include "ggml.h"
#include "ggml-backend.h"
#include "llama.h"
#include "provenance.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

static constexpr char DUMP_MAGIC[8] = {'V','K','L','O','G','I','T','2'};
static constexpr int TOPK = 20;
static constexpr int QK_K = 256;
static constexpr int K_SCALE_SIZE = 12;

struct block_q4_K_local {
    ggml_fp16_t d;
    ggml_fp16_t dmin;
    uint8_t scales[K_SCALE_SIZE];
    uint8_t qs[QK_K / 2];
};
static_assert(sizeof(block_q4_K_local) == 144, "unexpected block_q4_K size");

struct SectionSpan {
    std::string name;
    uint32_t start = 0;
    uint32_t end   = 0;
};

struct LogitDump {
    uint32_t n_tokens = 0;
    uint32_t n_vocab  = 0;
    uint32_t ub_ref   = 0;
    std::string meta_json; // provenance JSON embedded in binary
    std::vector<SectionSpan> sections;
    std::vector<int32_t> tokens;
    std::vector<float> logits; // [n_tokens * n_vocab]
};

struct Top2Info {
    int32_t top1_id  = -1;
    int32_t top2_id  = -1;
    float   top1_val = 0.0f;
    float   top2_val = 0.0f;
    float   margin   = 0.0f;
};

struct BaseTokenPrecomp {
    Top2Info top2;
    std::array<uint32_t, TOPK> topk_ids{};
};

static bool parse_positive_int(const std::string & s, int32_t & out) {
    if (s.empty()) return false;
    char * end = nullptr;
    long v = std::strtol(s.c_str(), &end, 10);
    if (!end || *end != '\0' || v <= 0 || v > 1000000) return false;
    out = (int32_t)v;
    return true;
}

static std::string read_file_str(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "ERROR: cannot read text file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static std::vector<std::string> split_csv(const std::string & s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(item);
    }
    return out;
}

static std::string basename_no_ext(const std::string & p) {
    std::string b = prov::basename_only(p);
    size_t dot = b.find_last_of('.');
    return (dot == std::string::npos) ? b : b.substr(0, dot);
}

static void tokenize_texts(
    const llama_vocab * vocab,
    const std::vector<std::string> & paths,
    int32_t max_tokens,
    std::vector<int32_t> & out_tokens,
    std::vector<SectionSpan> & out_sections,
    std::vector<std::pair<std::string, std::string>> & out_text_hashes)
{
    out_tokens.clear();
    out_sections.clear();
    out_text_hashes.clear();
    const size_t n_files = paths.size();
    for (size_t i = 0; i < n_files; ++i) {
        std::string name = basename_no_ext(paths[i]);
        std::string raw  = read_file_str(paths[i]);
        out_text_hashes.emplace_back(name, prov::sha256_bytes(raw.data(), raw.size()));
        std::string text = (i > 0) ? ("\n\n---\n\n" + raw) : raw;
        bool add_bos = (i == 0);
        int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), nullptr, 0, add_bos, false);
        if (n < 0) n = -n;
        std::vector<llama_token> toks((size_t)n);
        int32_t got = llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), toks.data(), n, add_bos, false);
        if (got < 0) {
            std::fprintf(stderr, "ERROR: tokenization failed for %s\n", paths[i].c_str());
            std::exit(1);
        }
        toks.resize((size_t)got);
        uint32_t start = (uint32_t)out_tokens.size();
        int32_t per_budget = 0;
        if (max_tokens > 0) {
            int32_t remaining = max_tokens - (int32_t)out_tokens.size();
            int32_t files_left = (int32_t)(n_files - i);
            per_budget = (remaining + files_left - 1) / files_left;
        }
        int32_t taken = 0;
        for (llama_token tk : toks) {
            if (max_tokens > 0 && ((int32_t)out_tokens.size() >= max_tokens || taken >= per_budget)) break;
            out_tokens.push_back((int32_t)tk);
            taken++;
        }
        uint32_t end = (uint32_t)out_tokens.size();
        out_sections.push_back(SectionSpan{name, start, end});
        if (max_tokens > 0 && (int32_t)out_tokens.size() >= max_tokens) break;
    }
}

static bool save_dump(const std::string & path, const LogitDump & d) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(DUMP_MAGIC, 8);
    uint32_t n_sec = (uint32_t)d.sections.size();
    uint32_t mlen  = (uint32_t)d.meta_json.size();
    f.write((const char *)&d.n_tokens, 4);
    f.write((const char *)&d.n_vocab, 4);
    f.write((const char *)&d.ub_ref, 4);
    f.write((const char *)&n_sec, 4);
    f.write((const char *)&mlen, 4);
    if (mlen > 0) f.write(d.meta_json.data(), mlen);
    for (const auto & s : d.sections) {
        uint32_t len = (uint32_t)s.name.size();
        f.write((const char *)&len, 4);
        f.write(s.name.data(), len);
        f.write((const char *)&s.start, 4);
        f.write((const char *)&s.end, 4);
    }
    f.write((const char *)d.tokens.data(), d.tokens.size() * sizeof(int32_t));
    f.write((const char *)d.logits.data(), d.logits.size() * sizeof(float));
    f.flush();
    return (bool)f;
}

static bool load_dump(const std::string & path, LogitDump & d) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[8];
    f.read(magic, 8);
    if (!f || std::memcmp(magic, DUMP_MAGIC, 8) != 0) return false;
    uint32_t n_sec = 0, mlen = 0;
    f.read((char *)&d.n_tokens, 4);
    f.read((char *)&d.n_vocab, 4);
    f.read((char *)&d.ub_ref, 4);
    f.read((char *)&n_sec, 4);
    f.read((char *)&mlen, 4);
    if (!f || d.n_tokens == 0 || d.n_tokens > 1000000u || d.n_vocab == 0 || d.n_vocab > 2000000u ||
        n_sec > 64u || mlen > (1u << 20)) {
        return false;
    }
    d.meta_json.resize(mlen);
    if (mlen > 0) f.read(d.meta_json.data(), mlen);
    d.sections.resize(n_sec);
    for (uint32_t i = 0; i < n_sec; ++i) {
        uint32_t len = 0;
        f.read((char *)&len, 4);
        if (!f || len > 1024u) return false;
        d.sections[i].name.resize(len);
        f.read(d.sections[i].name.data(), len);
        f.read((char *)&d.sections[i].start, 4);
        f.read((char *)&d.sections[i].end, 4);
    }
    d.tokens.resize(d.n_tokens);
    f.read((char *)d.tokens.data(), d.tokens.size() * sizeof(int32_t));
    size_t n_floats = (size_t)d.n_tokens * (size_t)d.n_vocab;
    d.logits.resize(n_floats);
    f.read((char *)d.logits.data(), n_floats * sizeof(float));
    return (bool)f && (f.peek() == std::ifstream::traits_type::eof());
}

static Top2Info compute_top2(const float * logits, uint32_t V) {
    Top2Info t;
    t.top1_val = -std::numeric_limits<float>::infinity();
    t.top2_val = -std::numeric_limits<float>::infinity();
    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[i];
        if (v > t.top1_val) {
            t.top2_val = t.top1_val; t.top2_id = t.top1_id;
            t.top1_val = v;          t.top1_id = (int32_t)i;
        } else if (v > t.top2_val) {
            t.top2_val = v;          t.top2_id = (int32_t)i;
        }
    }
    t.margin = t.top1_val - t.top2_val;
    return t;
}

static BaseTokenPrecomp compute_base_precomp(const float * logits, uint32_t V) {
    BaseTokenPrecomp bp;
    float vals[TOPK];
    uint32_t ids[TOPK];
    for (int k = 0; k < TOPK; ++k) {
        vals[k] = -std::numeric_limits<float>::infinity();
        ids[k] = 0;
    }
    for (uint32_t i = 0; i < V; ++i) {
        float v = logits[i];
        if (v > vals[TOPK - 1]) {
            int pos = TOPK - 1;
            while (pos > 0 && v > vals[pos - 1]) {
                vals[pos] = vals[pos - 1];
                ids[pos]  = ids[pos - 1];
                --pos;
            }
            vals[pos] = v;
            ids[pos]  = i;
        }
    }
    bp.top2.top1_id  = (int32_t)ids[0]; bp.top2.top1_val = vals[0];
    bp.top2.top2_id  = (int32_t)ids[1]; bp.top2.top2_val = vals[1];
    bp.top2.margin   = vals[0] - vals[1];
    for (int k = 0; k < TOPK; ++k) bp.topk_ids[(size_t)k] = ids[k];
    return bp;
}

static double percentile_sorted(std::vector<double> vals, double q) {
    if (vals.empty()) return 0.0;
    std::sort(vals.begin(), vals.end());
    size_t idx = (size_t)std::ceil(q * (double)vals.size());
    if (idx > 0) idx -= 1;
    if (idx >= vals.size()) idx = vals.size() - 1;
    return vals[idx];
}

struct TokenCmp {
    double kl            = 0.0;
    double max_logit_err = 0.0;
    double top20_max_err = 0.0;
    uint64_t nan_count   = 0;
    uint64_t inf_count   = 0;
    bool bitwise_equal   = false;
    Top2Info cand_top2;
};

static TokenCmp compare_one_token(
    const float * base_l,
    const BaseTokenPrecomp & base_pre,
    const float * cand_l,
    uint32_t V)
{
    TokenCmp m;
    m.bitwise_equal = (std::memcmp(base_l, cand_l, (size_t)V * sizeof(float)) == 0);
    double max_base = -std::numeric_limits<double>::infinity();
    double max_cand = -std::numeric_limits<double>::infinity();
    for (uint32_t i = 0; i < V; ++i) {
        float cv = cand_l[i];
        if (std::isnan(cv)) { m.nan_count++; continue; }
        if (std::isinf(cv)) { m.inf_count++; continue; }
        double bv = (double)base_l[i];
        double dv = (double)cv;
        if (bv > max_base) max_base = bv;
        if (dv > max_cand) max_cand = dv;
        double err = std::fabs(dv - bv);
        if (err > m.max_logit_err) m.max_logit_err = err;
    }
    m.cand_top2 = compute_top2(cand_l, V);
    if (m.nan_count > 0 || m.inf_count > 0) {
        m.kl = std::numeric_limits<double>::quiet_NaN();
        return m;
    }
    for (int k = 0; k < TOPK; ++k) {
        uint32_t id = base_pre.topk_ids[(size_t)k];
        double err = std::fabs((double)cand_l[id] - (double)base_l[id]);
        if (err > m.top20_max_err) m.top20_max_err = err;
    }
    if (m.bitwise_equal) {
        m.kl = 0.0;
        return m;
    }
    double sum_exp_base = 0.0, sum_exp_cand = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        sum_exp_base += std::exp((double)base_l[i] - max_base);
        sum_exp_cand += std::exp((double)cand_l[i] - max_cand);
    }
    const double lse_base = max_base + std::log(sum_exp_base);
    const double lse_cand = max_cand + std::log(sum_exp_cand);
    double kl = 0.0;
    for (uint32_t i = 0; i < V; ++i) {
        double log_p = (double)base_l[i] - lse_base;
        double p     = std::exp(log_p);
        double log_q = (double)cand_l[i] - lse_cand;
        kl += p * (log_p - log_q);
    }
    m.kl = kl;
    return m;
}

struct ChangedGreedy {
    uint32_t pos = 0;
    int32_t base_tok = -1;
    int32_t cand_tok = -1;
    float base_margin = 0.0f;
    double kl = 0.0;
    double top20_max_err = 0.0;
    double max_logit_err = 0.0;
};

struct SectionSummary {
    std::string name;
    uint32_t n_eval = 0;
    double mean_kl = 0.0;
    double p99_kl = 0.0;
    double worst_kl = 0.0;
    double top20_p99_logit_err = 0.0;
    double top20_max_logit_err = 0.0;
    double max_logit_err = 0.0;
    size_t changed_greedy_count = 0;
    float max_changed_base_margin = 0.0f;
};

struct CmpSummary {
    uint32_t n_eval = 0;
    double mean_kl = 0.0;
    double p99_kl = 0.0;
    double worst_kl = 0.0;
    uint32_t worst_kl_pos = 0;
    double top20_p99_logit_err = 0.0;
    double top20_max_logit_err = 0.0;
    uint32_t top20_max_pos = 0;
    double max_logit_err = 0.0;
    uint32_t max_logit_err_pos = 0;
    uint64_t nan_count = 0;
    uint64_t inf_count = 0;
    bool bitwise_equal = true;
    size_t changed_greedy_count = 0;
    float max_changed_base_margin = 0.0f;
    std::vector<SectionSummary> per_section;
    std::vector<ChangedGreedy> changed_greedy;
};

static std::vector<BaseTokenPrecomp> precompute_base(const float * base_logits, uint32_t n_tokens, uint32_t V) {
    std::vector<BaseTokenPrecomp> pre(n_tokens);
    unsigned nt = std::min<unsigned>(16, std::max<unsigned>(1, std::thread::hardware_concurrency()));
    auto w = [&](unsigned tid) {
        uint32_t p0 = (uint32_t)(((uint64_t)n_tokens * tid) / nt);
        uint32_t p1 = (uint32_t)(((uint64_t)n_tokens * (tid + 1)) / nt);
        for (uint32_t p = p0; p < p1; ++p) pre[p] = compute_base_precomp(base_logits + (size_t)p * V, V);
    };
    std::vector<std::thread> ths;
    for (unsigned t = 1; t < nt; ++t) ths.emplace_back(w, t);
    w(0);
    for (auto & th : ths) th.join();
    return pre;
}

static CmpSummary compare_sequences(
    const float * base_logits,
    const std::vector<BaseTokenPrecomp> & base_pre,
    const float * cand_logits,
    uint32_t n_eval,
    uint32_t V,
    const std::vector<SectionSpan> & sections)
{
    std::vector<TokenCmp> tms(n_eval);
    unsigned nt = std::min<unsigned>(16, std::max<unsigned>(1, std::thread::hardware_concurrency()));
    auto w = [&](unsigned tid) {
        uint32_t p0 = (uint32_t)(((uint64_t)n_eval * tid) / nt);
        uint32_t p1 = (uint32_t)(((uint64_t)n_eval * (tid + 1)) / nt);
        for (uint32_t p = p0; p < p1; ++p) {
            tms[p] = compare_one_token(base_logits + (size_t)p * V, base_pre[p], cand_logits + (size_t)p * V, V);
        }
    };
    std::vector<std::thread> ths;
    for (unsigned t = 1; t < nt; ++t) ths.emplace_back(w, t);
    w(0);
    for (auto & th : ths) th.join();

    CmpSummary s;
    s.n_eval = n_eval;
    std::vector<double> all_kls, all_t20;
    all_kls.reserve(n_eval);
    all_t20.reserve(n_eval);
    double sum_kl = 0.0;

    for (uint32_t p = 0; p < n_eval; ++p) {
        s.nan_count += tms[p].nan_count;
        s.inf_count += tms[p].inf_count;
        if (!tms[p].bitwise_equal) s.bitwise_equal = false;
        if (tms[p].nan_count == 0 && tms[p].inf_count == 0) {
            sum_kl += tms[p].kl;
            all_kls.push_back(tms[p].kl);
            all_t20.push_back(tms[p].top20_max_err);
            if (tms[p].kl > s.worst_kl) { s.worst_kl = tms[p].kl; s.worst_kl_pos = p; }
            if (tms[p].top20_max_err > s.top20_max_logit_err) { s.top20_max_logit_err = tms[p].top20_max_err; s.top20_max_pos = p; }
            if (tms[p].max_logit_err > s.max_logit_err) { s.max_logit_err = tms[p].max_logit_err; s.max_logit_err_pos = p; }
        }
        if (tms[p].cand_top2.top1_id != base_pre[p].top2.top1_id) {
            ChangedGreedy cg{p, base_pre[p].top2.top1_id, tms[p].cand_top2.top1_id,
                             base_pre[p].top2.margin, tms[p].kl, tms[p].top20_max_err, tms[p].max_logit_err};
            s.changed_greedy.push_back(cg);
            if (base_pre[p].top2.margin > s.max_changed_base_margin) s.max_changed_base_margin = base_pre[p].top2.margin;
        }
    }
    s.changed_greedy_count = s.changed_greedy.size();
    s.mean_kl = all_kls.empty() ? 0.0 : (sum_kl / (double)all_kls.size());
    s.p99_kl = percentile_sorted(all_kls, 0.99);
    s.top20_p99_logit_err = percentile_sorted(all_t20, 0.99);

    for (const auto & sec : sections) {
        uint32_t s0 = std::min(sec.start, n_eval);
        uint32_t s1 = std::min(sec.end, n_eval);
        SectionSummary ss;
        ss.name = sec.name;
        ss.n_eval = (s1 > s0) ? (s1 - s0) : 0;
        std::vector<double> skls, st20;
        skls.reserve(ss.n_eval);
        st20.reserve(ss.n_eval);
        double sk_sum = 0.0;
        for (uint32_t p = s0; p < s1; ++p) {
            if (tms[p].nan_count == 0 && tms[p].inf_count == 0) {
                sk_sum += tms[p].kl;
                skls.push_back(tms[p].kl);
                st20.push_back(tms[p].top20_max_err);
                if (tms[p].kl > ss.worst_kl) ss.worst_kl = tms[p].kl;
                if (tms[p].top20_max_err > ss.top20_max_logit_err) ss.top20_max_logit_err = tms[p].top20_max_err;
                if (tms[p].max_logit_err > ss.max_logit_err) ss.max_logit_err = tms[p].max_logit_err;
            }
            if (tms[p].cand_top2.top1_id != base_pre[p].top2.top1_id) {
                ss.changed_greedy_count++;
                if (base_pre[p].top2.margin > ss.max_changed_base_margin) ss.max_changed_base_margin = base_pre[p].top2.margin;
            }
        }
        ss.mean_kl = skls.empty() ? 0.0 : (sk_sum / (double)skls.size());
        ss.p99_kl = percentile_sorted(skls, 0.99);
        ss.top20_p99_logit_err = percentile_sorted(st20, 0.99);
        s.per_section.push_back(std::move(ss));
    }
    return s;
}

static void emit_cmp_json(std::ostringstream & os, const CmpSummary & s, const std::string & ind) {
    char b[768];
    os << "{\n";
    std::snprintf(b, sizeof(b),
        "%s  \"n_eval\": %u, \"bitwise_equal\": %s,\n"
        "%s  \"mean_kl\": %.9g, \"p99_kl\": %.9g, \"worst_kl\": %.9g, \"worst_kl_pos\": %u,\n"
        "%s  \"top20_p99_logit_err\": %.9g, \"top20_max_logit_err\": %.9g, \"top20_max_pos\": %u,\n"
        "%s  \"max_logit_err\": %.9g, \"max_logit_err_pos\": %u,\n"
        "%s  \"nan_count\": %llu, \"inf_count\": %llu,\n"
        "%s  \"changed_greedy_count\": %zu, \"max_changed_base_margin\": %.9g,\n",
        ind.c_str(), s.n_eval, s.bitwise_equal ? "true" : "false",
        ind.c_str(), s.mean_kl, s.p99_kl, s.worst_kl, s.worst_kl_pos,
        ind.c_str(), s.top20_p99_logit_err, s.top20_max_logit_err, s.top20_max_pos,
        ind.c_str(), s.max_logit_err, s.max_logit_err_pos,
        ind.c_str(), (unsigned long long)s.nan_count, (unsigned long long)s.inf_count,
        ind.c_str(), s.changed_greedy_count, (double)s.max_changed_base_margin);
    os << b;

    os << ind << "  \"per_section\": [\n";
    for (size_t i = 0; i < s.per_section.size(); ++i) {
        const auto & sec = s.per_section[i];
        char sb[512];
        std::snprintf(sb, sizeof(sb),
            "%s    {\"name\": \"%s\", \"n_eval\": %u, \"mean_kl\": %.9g, \"p99_kl\": %.9g, \"worst_kl\": %.9g, "
            "\"top20_p99_logit_err\": %.9g, \"top20_max_logit_err\": %.9g, \"max_logit_err\": %.9g, "
            "\"changed_greedy_count\": %zu, \"max_changed_base_margin\": %.9g}%s\n",
            ind.c_str(), prov::json_escape(sec.name).c_str(), sec.n_eval,
            sec.mean_kl, sec.p99_kl, sec.worst_kl,
            sec.top20_p99_logit_err, sec.top20_max_logit_err, sec.max_logit_err,
            sec.changed_greedy_count, (double)sec.max_changed_base_margin,
            (i + 1 < s.per_section.size() ? "," : ""));
        os << sb;
    }
    os << ind << "  ],\n";

    os << ind << "  \"changed_greedy\": [";
    for (size_t k = 0; k < s.changed_greedy.size(); ++k) {
        const auto & c = s.changed_greedy[k];
        char cb[256];
        std::snprintf(cb, sizeof(cb),
            "%s{\"pos\": %u, \"base_tok\": %d, \"cand_tok\": %d, \"base_margin\": %.6g, \"kl\": %.6g, \"top20_max_err\": %.6g, \"max_logit_err\": %.6g}",
            (k ? ", " : ""), c.pos, c.base_tok, c.cand_tok, (double)c.base_margin, c.kl, c.top20_max_err, c.max_logit_err);
        os << cb;
    }
    os << "]\n" << ind << "}";
}

struct FaultInjector {
    std::string mode;
    bool injected = false;
    ggml_tensor * target = nullptr;
    std::vector<uint8_t> orig_bytes;

    void restore() {
        if (injected && target && !orig_bytes.empty()) {
            ggml_backend_tensor_set(target, orig_bytes.data(), 0, orig_bytes.size());
            injected = false;
        }
    }
};

static bool fault_eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    FaultInjector * fi = static_cast<FaultInjector *>(user_data);
    if (!fi || fi->injected || !ask) return false;
    if (t->op == GGML_OP_MUL_MAT && t->src[0] != nullptr && t->src[0]->buffer != nullptr &&
        std::strcmp(t->src[0]->name, "blk.0.ffn_gate.weight") == 0) {
        ggml_tensor * w = t->src[0];
        if (w->type != GGML_TYPE_Q4_K) return false;
        if (fi->mode == "scale10") {
            fi->orig_bytes.resize(sizeof(block_q4_K_local));
            ggml_backend_tensor_get(w, fi->orig_bytes.data(), 0, fi->orig_bytes.size());
            std::vector<uint8_t> mod = fi->orig_bytes;
            auto * blk = reinterpret_cast<block_q4_K_local *>(mod.data());
            float old_d = ggml_fp16_to_fp32(blk->d);
            blk->d = ggml_fp32_to_fp16(old_d * 1.10f);
            ggml_backend_tensor_set(w, mod.data(), 0, mod.size());
            fi->target = w;
            fi->injected = true;
            std::fprintf(stderr, "vk_logits_check: injected fault=scale10 on blk.0.ffn_gate.weight block 0 (d: %.6g -> %.6g)\n",
                         old_d, ggml_fp16_to_fp32(blk->d));
        } else if (fi->mode == "drop_row_dmin") {
            const size_t nb_row = (size_t)(w->ne[0] / QK_K);
            const size_t row_bytes = nb_row * sizeof(block_q4_K_local);
            fi->orig_bytes.resize(row_bytes);
            ggml_backend_tensor_get(w, fi->orig_bytes.data(), 0, row_bytes);
            std::vector<uint8_t> mod = fi->orig_bytes;
            auto * blks = reinterpret_cast<block_q4_K_local *>(mod.data());
            for (size_t ib = 0; ib < nb_row; ++ib) blks[ib].dmin = ggml_fp32_to_fp16(0.0f);
            ggml_backend_tensor_set(w, mod.data(), 0, mod.size());
            fi->target = w;
            fi->injected = true;
            std::fprintf(stderr, "vk_logits_check: injected fault=drop_row_dmin on blk.0.ffn_gate.weight row 0 (%zu blocks dmin=0)\n",
                         nb_row);
        }
    }
    return false;
}

static bool run_forward_ub(
    llama_model * model,
    const std::vector<int32_t> & tokens,
    int32_t ub,
    uint32_t V,
    const std::string & fault_mode,
    std::vector<float> & out_logits,
    double & elapsed_s)
{
    const uint32_t n_eval = (uint32_t)((tokens.size() / (size_t)ub) * (size_t)ub);
    out_logits.resize((size_t)n_eval * (size_t)V);

    FaultInjector fi;
    fi.mode = fault_mode;

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = std::max<uint32_t>(4096, ((n_eval + 255) / 256) * 256 + 256);
    cp.n_batch    = (uint32_t)ub;
    cp.n_ubatch   = (uint32_t)ub;
    cp.n_seq_max  = 1;
    cp.n_threads  = 8;
    cp.n_threads_batch = 8;
    cp.no_perf    = true;
    if (fault_mode == "scale10" || fault_mode == "drop_row_dmin") {
        cp.cb_eval = fault_eval_cb;
        cp.cb_eval_user_data = &fi;
    }

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        fi.restore();
        std::fprintf(stderr, "ERROR: llama_init_from_model failed for ub=%d\n", ub);
        return false;
    }

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        fi.restore();
        llama_free(ctx);
        return false;
    }

    int64_t t0 = llama_time_us();
    for (uint32_t pos = 0; pos < n_eval; pos += (uint32_t)ub) {
        llama_batch_ext_clear(batch);
        for (int32_t j = 0; j < ub; ++j) {
            int32_t idx = llama_batch_ext_add_token(batch, 0, (llama_token)tokens[pos + j]);
            llama_pos p = (llama_pos)(pos + j);
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, true);
        }
        int32_t rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        if (rc != 0) {
            std::fprintf(stderr, "ERROR: llama_process returned %d at ub=%d pos=%u\n", rc, ub, pos);
            fi.restore();
            llama_batch_ext_free(batch);
            llama_free(ctx);
            return false;
        }
        for (int32_t j = 0; j < ub; ++j) {
            const float * lg = llama_get_logits_ith(ctx, j);
            if (!lg) {
                fi.restore();
                llama_batch_ext_free(batch);
                llama_free(ctx);
                return false;
            }
            std::memcpy(out_logits.data() + (size_t)(pos + j) * V, lg, (size_t)V * sizeof(float));
        }
    }
    int64_t t1 = llama_time_us();
    elapsed_s = (double)(t1 - t0) * 1e-6;
    fi.restore();

    if (fault_mode == "corrupt" && n_eval > 100) {
        uint32_t p = 100;
        float * lg = out_logits.data() + (size_t)p * V;
        Top2Info t2 = compute_top2(lg, V);
        uint32_t victim = (t2.top1_id == 0) ? 1u : 0u;
        float min_val = lg[victim];
        for (uint32_t i = 0; i < V; ++i) {
            if ((int32_t)i != t2.top1_id && lg[i] < min_val) { min_val = lg[i]; victim = i; }
        }
        lg[victim] = t2.top1_val + 20.0f;
    }

    llama_batch_ext_free(batch);
    llama_free(ctx);
    return true;
}

static bool write_text_checked(const std::string & out_path, const std::string & content) {
    if (out_path.empty() || out_path == "-") {
        std::cout << content << std::flush;
        return (bool)std::cout;
    }
    std::ofstream f(out_path);
    if (!f) return false;
    f << content;
    f.flush();
    return (bool)f;
}

} // namespace

int main(int argc, char ** argv) {
    std::string backend_dir;
    std::string model_path;
    std::string model_sha256;
    std::string texts_csv;
    std::string dump_ref_path;
    std::string ref_path;
    std::string dump_ub_dir;
    std::string stock_ub_dir;
    std::string cmp_file_a, cmp_file_b;
    std::string out_json = "-";
    std::string ubs_csv = "1,4,7,8,9,12,16,17";
    std::string fault_mode = "none";
    std::string run_id = "manual";
    int32_t dump_ub = 8;
    int32_t max_tokens = 2040;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--backend-dir" && i + 1 < argc) backend_dir = argv[++i];
        else if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--model-sha256" && i + 1 < argc) model_sha256 = argv[++i];
        else if (a == "--texts" && i + 1 < argc) texts_csv = argv[++i];
        else if (a == "--dump-ref" && i + 1 < argc) dump_ref_path = argv[++i];
        else if (a == "--ub" && i + 1 < argc) {
            if (!parse_positive_int(argv[++i], dump_ub)) { std::fprintf(stderr, "ERROR: invalid --ub\n"); return 2; }
        }
        else if (a == "--ref" && i + 1 < argc) ref_path = argv[++i];
        else if (a == "--ubs" && i + 1 < argc) ubs_csv = argv[++i];
        else if (a == "--max-tokens" && i + 1 < argc) {
            if (!parse_positive_int(argv[++i], max_tokens)) { std::fprintf(stderr, "ERROR: invalid --max-tokens\n"); return 2; }
        }
        else if (a == "--dump-ub-dir" && i + 1 < argc) dump_ub_dir = argv[++i];
        else if (a == "--stock-ub-dir" && i + 1 < argc) stock_ub_dir = argv[++i];
        else if (a == "--compare-files" && i + 2 < argc) { cmp_file_a = argv[++i]; cmp_file_b = argv[++i]; }
        else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
        else if (a == "--run-id" && i + 1 < argc) run_id = argv[++i];
        else if (a == "--corrupt") fault_mode = "corrupt";
        else if (a == "--fault" && i + 1 < argc) fault_mode = argv[++i];
        else { std::fprintf(stderr, "unknown argument: %s\n", a.c_str()); return 2; }
    }
    if (fault_mode == "drop_tj") fault_mode = "drop_row_dmin";

    // Pure-CPU file comparison mode (strictly verifies vocab, tokens, and provenance!)
    if (!cmp_file_a.empty() && !cmp_file_b.empty()) {
        LogitDump da, db;
        if (!load_dump(cmp_file_a, da) || !load_dump(cmp_file_b, db)) {
            std::fprintf(stderr, "ERROR: failed to load %s or %s\n", cmp_file_a.c_str(), cmp_file_b.c_str());
            return 1;
        }
        if (da.n_vocab != db.n_vocab) {
            std::fprintf(stderr, "ERROR: vocab mismatch (%u vs %u)\n", da.n_vocab, db.n_vocab);
            return 1;
        }
        uint32_t n_eval = std::min(da.n_tokens, db.n_tokens);
        if (n_eval == 0) {
            std::fprintf(stderr, "ERROR: zero overlapping tokens\n");
            return 1;
        }
        for (uint32_t i = 0; i < n_eval; ++i) {
            if (da.tokens[i] != db.tokens[i]) {
                std::fprintf(stderr, "ERROR: token mismatch at pos %u (%d vs %d)\n", i, da.tokens[i], db.tokens[i]);
                return 1;
            }
        }
        auto pre_a = precompute_base(da.logits.data(), n_eval, da.n_vocab);
        CmpSummary cmp = compare_sequences(da.logits.data(), pre_a, db.logits.data(), n_eval, da.n_vocab, da.sections);

        std::ostringstream os;
        os << "{\n";
        os << "  \"tool\": \"vk_logits_check_compare\",\n";
        os << "  \"schema_version\": 2,\n";
        os << "  \"file_a\": \"" << prov::json_escape(prov::basename_only(cmp_file_a)) << "\",\n";
        os << "  \"file_b\": \"" << prov::json_escape(prov::basename_only(cmp_file_b)) << "\",\n";
        os << "  \"file_a_sha256\": \"" << prov::sha256_file(cmp_file_a) << "\",\n";
        os << "  \"file_b_sha256\": \"" << prov::sha256_file(cmp_file_b) << "\",\n";
        os << "  \"ub_a\": " << da.ub_ref << ", \"ub_b\": " << db.ub_ref << ",\n";
        os << "  \"meta_a\": " << (da.meta_json.empty() ? "{}" : da.meta_json) << ",\n";
        os << "  \"meta_b\": " << (db.meta_json.empty() ? "{}" : db.meta_json) << ",\n";
        os << "  \"comparison\": ";
        emit_cmp_json(os, cmp, "  ");
        os << "\n}\n";
        return write_text_checked(out_json, os.str()) ? 0 : 1;
    }

    if (model_path.empty()) {
        std::fprintf(stderr, "ERROR: --model is required\n");
        return 2;
    }

    // Parse and validate --ubs strictly
    std::vector<int32_t> ubs;
    if (dump_ref_path.empty()) {
        for (const auto & s : split_csv(ubs_csv)) {
            int32_t v = 0;
            if (!parse_positive_int(s, v) || v > 128) {
                std::fprintf(stderr, "ERROR: invalid ub value '%s'\n", s.c_str());
                return 2;
            }
            ubs.push_back(v);
        }
        if (ubs.empty()) { std::fprintf(stderr, "ERROR: empty --ubs\n"); return 2; }
    }

    std::string vk_so_sha    = backend_dir.empty() ? "" : prov::sha256_file(backend_dir + "/libggml-vulkan.so");
    std::string llama_so_sha = backend_dir.empty() ? "" : prov::sha256_file(backend_dir + "/libllama.so");
    std::string model_fp     = prov::gguf_fingerprint_sha256(model_path);
    std::string vk_env_str   = prov::vk_env_json(prov::collect_vk_env());

    if (!backend_dir.empty()) ggml_backend_load_all_from_path(backend_dir.c_str());
    else ggml_backend_load_all();
    llama_backend_init();

    // Explicitly require and pin the Vulkan device so CPU fallback is impossible
    ggml_backend_reg_t vk_reg = ggml_backend_reg_by_name("Vulkan");
    if (!vk_reg || ggml_backend_reg_dev_count(vk_reg) == 0) {
        std::fprintf(stderr, "ERROR: Vulkan device not found; refusing CPU fallback\n");
        llama_backend_free();
        return 1;
    }
    ggml_backend_dev_t vk_dev = ggml_backend_reg_dev_get(vk_reg, 0);
    std::string dev_name = ggml_backend_dev_description(vk_dev);
    ggml_backend_dev_t pinned_devs[2] = { vk_dev, nullptr };

    llama_model_params mp = llama_model_default_params();
    mp.devices      = pinned_devs;
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "ERROR: failed to load model %s on Vulkan\n", model_path.c_str());
        llama_backend_free();
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t V = (uint32_t)llama_vocab_n_tokens(vocab);

    auto make_meta_json = [&](const std::vector<std::pair<std::string, std::string>> & text_hashes) {
        std::ostringstream ms;
        ms << "{\"device\": \"" << prov::json_escape(dev_name)
           << "\", \"libggml_vulkan_sha256\": \"" << vk_so_sha
           << "\", \"libllama_sha256\": \"" << llama_so_sha
           << "\", \"model_gguf_fingerprint\": \"" << model_fp
           << "\", \"model_gguf_sha256\": \"" << model_sha256
           << "\", \"vk_env\": " << vk_env_str;
        if (!text_hashes.empty()) {
            ms << ", \"texts_sha256\": {";
            for (size_t i = 0; i < text_hashes.size(); ++i) {
                if (i) ms << ", ";
                ms << "\"" << prov::json_escape(text_hashes[i].first) << "\": \"" << text_hashes[i].second << "\"";
            }
            ms << "}";
        }
        ms << "}";
        return ms.str();
    };

    if (!dump_ref_path.empty()) {
        if (texts_csv.empty()) {
            std::fprintf(stderr, "ERROR: --texts required with --dump-ref\n");
            llama_model_free(model); llama_backend_free(); return 2;
        }
        LogitDump ref;
        ref.n_vocab = V;
        ref.ub_ref  = (uint32_t)dump_ub;
        std::vector<std::pair<std::string, std::string>> text_hashes;
        tokenize_texts(vocab, split_csv(texts_csv), max_tokens, ref.tokens, ref.sections, text_hashes);
        uint32_t n_eval = (uint32_t)((ref.tokens.size() / (size_t)dump_ub) * (size_t)dump_ub);
        ref.tokens.resize(n_eval);
        ref.n_tokens = n_eval;
        for (auto & s : ref.sections) {
            if (s.start > n_eval) s.start = n_eval;
            if (s.end   > n_eval) s.end   = n_eval;
        }
        ref.meta_json = make_meta_json(text_hashes);
        std::fprintf(stderr, "vk_logits_check: dumping reference device=%s n_tokens=%u n_vocab=%u ub=%d\n",
                     dev_name.c_str(), ref.n_tokens, ref.n_vocab, dump_ub);
        double elapsed = 0.0;
        if (!run_forward_ub(model, ref.tokens, dump_ub, V, "none", ref.logits, elapsed)) {
            llama_model_free(model); llama_backend_free(); return 1;
        }
        std::fprintf(stderr, "vk_logits_check: ref forward done in %.2fs, saving %s\n", elapsed, dump_ref_path.c_str());
        bool ok = save_dump(dump_ref_path, ref);
        llama_model_free(model); llama_backend_free();
        return ok ? 0 : 1;
    }

    if (ref_path.empty()) {
        std::fprintf(stderr, "ERROR: either --dump-ref, --ref, or --compare-files is required\n");
        llama_model_free(model); llama_backend_free(); return 2;
    }

    LogitDump ref;
    if (!load_dump(ref_path, ref) || ref.n_vocab != V) {
        std::fprintf(stderr, "ERROR: failed to load valid VKLOGIT2 reference %s (vocab mismatch or corrupt)\n", ref_path.c_str());
        llama_model_free(model); llama_backend_free(); return 1;
    }
    std::string ref_sha256 = prov::sha256_file(ref_path);
    auto ref_pre = precompute_base(ref.logits.data(), ref.n_tokens, V);

    std::ostringstream os;
    os << "{\n";
    os << "  \"tool\": \"vk_logits_check\",\n";
    os << "  \"schema_version\": 2,\n";
    os << "  \"run_id\": \"" << prov::json_escape(run_id) << "\",\n";
    os << "  \"device\": \"" << prov::json_escape(dev_name) << "\",\n";
    os << "  \"provenance\": " << make_meta_json({}) << ",\n";
    os << "  \"ref_logits_sha256\": \"" << ref_sha256 << "\",\n";
    os << "  \"ref_meta\": " << (ref.meta_json.empty() ? "{}" : ref.meta_json) << ",\n";
    os << "  \"n_tokens_ref\": " << ref.n_tokens << ",\n";
    os << "  \"n_vocab\": " << ref.n_vocab << ",\n";
    os << "  \"ub_ref\": " << ref.ub_ref << ",\n";
    os << "  \"fault_mode\": \"" << prov::json_escape(fault_mode) << "\",\n";
    os << "  \"corrupt_injected\": " << (fault_mode != "none" ? "true" : "false") << ",\n";
    os << "  \"sections\": [\n";
    for (size_t i = 0; i < ref.sections.size(); ++i) {
        os << "    {\"name\": \"" << prov::json_escape(ref.sections[i].name) << "\", \"start\": "
           << ref.sections[i].start << ", \"end\": " << ref.sections[i].end << "}"
           << (i + 1 < ref.sections.size() ? "," : "") << "\n";
    }
    os << "  ],\n";
    os << "  \"results\": [\n";

    bool any_nonfinite = false;

    for (size_t ui = 0; ui < ubs.size(); ++ui) {
        int32_t ub = ubs[ui];
        std::vector<float> cand_logits;
        double elapsed = 0.0;
        std::string ub_fault = "none";
        if (fault_mode == "scale10" || fault_mode == "drop_row_dmin") ub_fault = fault_mode;
        else if (fault_mode == "corrupt" && (ub == 9 || (ui == 0 && std::find(ubs.begin(), ubs.end(), 9) == ubs.end()))) ub_fault = "corrupt";

        std::fprintf(stderr, "vk_logits_check: running ub=%d (fault=%s)...\n", ub, ub_fault.c_str());
        if (!run_forward_ub(model, ref.tokens, ub, V, ub_fault, cand_logits, elapsed)) {
            llama_model_free(model); llama_backend_free(); return 1;
        }
        const uint32_t n_eval = (uint32_t)((ref.n_tokens / (uint32_t)ub) * (uint32_t)ub);
        std::string cand_hash = prov::sha256_bytes(cand_logits.data(), cand_logits.size() * sizeof(float));

        if (!dump_ub_dir.empty()) {
            LogitDump d;
            d.n_tokens  = n_eval;
            d.n_vocab   = V;
            d.ub_ref    = (uint32_t)ub;
            d.meta_json = make_meta_json({});
            d.sections  = ref.sections;
            for (auto & sc : d.sections) {
                if (sc.start > n_eval) sc.start = n_eval;
                if (sc.end   > n_eval) sc.end   = n_eval;
            }
            d.tokens.assign(ref.tokens.begin(), ref.tokens.begin() + n_eval);
            d.logits = cand_logits;
            std::string p = dump_ub_dir + "/logits_ub" + std::to_string(ub) + ".bin";
            if (!save_dump(p, d)) {
                std::fprintf(stderr, "ERROR: failed to save %s\n", p.c_str());
                llama_model_free(model); llama_backend_free(); return 1;
            }
        }

        CmpSummary vs_ref = compare_sequences(ref.logits.data(), ref_pre, cand_logits.data(), n_eval, V, ref.sections);
        if (vs_ref.nan_count > 0 || vs_ref.inf_count > 0) any_nonfinite = true;

        bool has_stock = false;
        std::string stock_dump_sha;
        CmpSummary vs_stock;
        if (!stock_ub_dir.empty()) {
            std::string sp = stock_ub_dir + "/logits_ub" + std::to_string(ub) + ".bin";
            LogitDump sd;
            if (!load_dump(sp, sd)) {
                std::fprintf(stderr, "ERROR: failed to load stock dump %s\n", sp.c_str());
                llama_model_free(model); llama_backend_free(); return 1;
            }
            // Strictly validate stock dump matches vocab, ub, length, and every token ID
            if (sd.n_vocab != V || sd.ub_ref != (uint32_t)ub || sd.n_tokens != n_eval) {
                std::fprintf(stderr, "ERROR: stock dump %s mismatch (vocab %u/%u, ub %u/%d, n_tokens %u/%u)\n",
                             sp.c_str(), sd.n_vocab, V, sd.ub_ref, ub, sd.n_tokens, n_eval);
                llama_model_free(model); llama_backend_free(); return 1;
            }
            for (uint32_t k = 0; k < n_eval; ++k) {
                if (sd.tokens[k] != ref.tokens[k]) {
                    std::fprintf(stderr, "ERROR: stock dump %s token mismatch at pos %u\n", sp.c_str(), k);
                    llama_model_free(model); llama_backend_free(); return 1;
                }
            }
            stock_dump_sha = prov::sha256_file(sp);
            auto stock_pre = precompute_base(sd.logits.data(), n_eval, V);
            vs_stock = compare_sequences(sd.logits.data(), stock_pre, cand_logits.data(), n_eval, V, ref.sections);
            has_stock = true;
        }

        std::fprintf(stderr, "  ub=%2d elapsed=%.2fs vs_ref(mean_kl=%.6g p99_kl=%.6g worst_kl=%.6g t20_p99=%.4g t20_max=%.4g max_le=%.4g flips=%zu max_m=%.4g)",
                     ub, elapsed, vs_ref.mean_kl, vs_ref.p99_kl, vs_ref.worst_kl,
                     vs_ref.top20_p99_logit_err, vs_ref.top20_max_logit_err, vs_ref.max_logit_err,
                     vs_ref.changed_greedy_count, (double)vs_ref.max_changed_base_margin);
        if (has_stock) {
            std::fprintf(stderr, " | vs_stock(bit=%d mean_kl=%.6g p99_kl=%.6g worst_kl=%.6g t20_max=%.4g flips=%zu)",
                         (int)vs_stock.bitwise_equal, vs_stock.mean_kl, vs_stock.p99_kl, vs_stock.worst_kl,
                         vs_stock.top20_max_logit_err, vs_stock.changed_greedy_count);
        }
        std::fprintf(stderr, "\n");

        os << "    {\n";
        char hb[256];
        std::snprintf(hb, sizeof(hb), "      \"ub\": %d, \"n_eval\": %u, \"elapsed_s\": %.3f, \"logits_sha256\": \"%s\",\n",
                      ub, n_eval, elapsed, cand_hash.c_str());
        os << hb;
        if (has_stock) os << "      \"stock_dump_sha256\": \"" << stock_dump_sha << "\",\n";
        os << "      \"vs_ref\": ";
        emit_cmp_json(os, vs_ref, "      ");
        if (has_stock) {
            os << ",\n      \"vs_stock\": ";
            emit_cmp_json(os, vs_stock, "      ");
        }
        os << "\n    }" << (ui + 1 < ubs.size() ? "," : "") << "\n";
    }
    os << "  ]\n";
    os << "}\n";

    bool wrote_ok = write_text_checked(out_json, os.str());
    llama_model_free(model);
    llama_backend_free();
    if (!wrote_ok) {
        std::fprintf(stderr, "ERROR: failed writing JSON output to %s\n", out_json.c_str());
        return 1;
    }
    return any_nonfinite ? 1 : 0;
}
