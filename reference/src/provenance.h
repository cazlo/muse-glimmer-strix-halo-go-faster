// SPDX-License-Identifier: MIT
// Provenance and SHA-256 utilities for the Vulkan prototype correctness harness.
// Copyright (c) 2026 cazlo. MIT License.

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

extern char ** environ;

namespace prov {

class Sha256 {
public:
    Sha256() { reset(); }

    void reset() {
        h_[0] = 0x6a09e667u; h_[1] = 0xbb67ae85u; h_[2] = 0x3c6ef372u; h_[3] = 0xa54ff53au;
        h_[4] = 0x510e527fu; h_[5] = 0x9b05688cu; h_[6] = 0x1f83d9abu; h_[7] = 0x5be0cd19u;
        total_len_ = 0;
        buf_len_ = 0;
    }

    void update(const void * data, size_t len) {
        const uint8_t * p = static_cast<const uint8_t *>(data);
        total_len_ += len;
        if (buf_len_ > 0) {
            size_t take = std::min(len, 64 - buf_len_);
            std::memcpy(buf_ + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64) {
                compress(buf_);
                buf_len_ = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf_, p, len);
            buf_len_ = len;
        }
    }

    std::string hex_digest() {
        uint64_t bit_len = total_len_ * 8;
        uint8_t pad = 0x80;
        update(&pad, 1);
        uint8_t zero = 0x00;
        while (buf_len_ != 56) {
            update(&zero, 1);
        }
        uint8_t len_be[8];
        for (int i = 0; i < 8; ++i) len_be[i] = (uint8_t)((bit_len >> (56 - 8 * i)) & 0xFF);
        update(len_be, 8);

        char out[65];
        for (int i = 0; i < 8; ++i) {
            std::snprintf(out + i * 8, 9, "%08x", h_[i]);
        }
        out[64] = '\0';
        return std::string(out);
    }

private:
    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    void compress(const uint8_t block[64]) {
        static constexpr uint32_t K[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
        };
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)block[i*4] << 24) | ((uint32_t)block[i*4+1] << 16) |
                   ((uint32_t)block[i*4+2] << 8) | ((uint32_t)block[i*4+3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h_[0], b=h_[1], c=h_[2], d=h_[3], e=h_[4], f=h_[5], g=h_[6], h=h_[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h_[0]+=a; h_[1]+=b; h_[2]+=c; h_[3]+=d; h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=h;
    }

    uint32_t h_[8]{};
    uint64_t total_len_ = 0;
    uint8_t buf_[64]{};
    size_t buf_len_ = 0;
};

inline std::string sha256_bytes(const void * data, size_t len) {
    Sha256 s;
    s.update(data, len);
    return s.hex_digest();
}

inline std::string sha256_file(const std::string & path, size_t max_bytes = 0) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return "";
    Sha256 s;
    std::vector<char> buf(1 << 20);
    size_t left = max_bytes;
    while (f) {
        size_t want = buf.size();
        if (max_bytes > 0 && left < want) want = left;
        if (max_bytes > 0 && want == 0) break;
        f.read(buf.data(), (std::streamsize)want);
        std::streamsize got = f.gcount();
        if (got > 0) {
            s.update(buf.data(), (size_t)got);
            if (max_bytes > 0) left -= (size_t)got;
        }
    }
    return s.hex_digest();
}

// Fast cryptographic fingerprint of a huge GGUF (file size + first 8 MiB header/metadata + last 1 MiB)
// used alongside optional full sha256 passed from check.sh.
inline std::string gguf_fingerprint_sha256(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return "";
    uint64_t fsz = (uint64_t)f.tellg();
    Sha256 s;
    s.update(&fsz, sizeof(fsz));
    f.seekg(0, std::ios::beg);
    std::vector<char> buf(1 << 20);
    uint64_t head_rem = std::min<uint64_t>(fsz, 8ULL << 20);
    while (head_rem > 0 && f) {
        size_t want = (size_t)std::min<uint64_t>(head_rem, buf.size());
        f.read(buf.data(), (std::streamsize)want);
        std::streamsize got = f.gcount();
        if (got <= 0) break;
        s.update(buf.data(), (size_t)got);
        head_rem -= (uint64_t)got;
    }
    if (fsz > (8ULL << 20)) {
        uint64_t tail_sz = std::min<uint64_t>(fsz - (8ULL << 20), 1ULL << 20);
        f.seekg((std::streamoff)(fsz - tail_sz), std::ios::beg);
        f.read(buf.data(), (std::streamsize)tail_sz);
        std::streamsize got = f.gcount();
        if (got > 0) s.update(buf.data(), (size_t)got);
    }
    return s.hex_digest();
}

inline std::vector<std::pair<std::string, std::string>> collect_vk_env() {
    std::vector<std::pair<std::string, std::string>> out;
    if (!environ) return out;
    for (char ** ep = environ; *ep != nullptr; ++ep) {
        std::string entry(*ep);
        if (entry.compare(0, 8, "GGML_VK_") == 0) {
            size_t eq = entry.find('=');
            if (eq != std::string::npos) {
                out.emplace_back(entry.substr(0, eq), entry.substr(eq + 1));
            }
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

inline std::string json_escape(const std::string & s) {
    std::string r;
    for (char c : s) {
        if (c == '"' || c == '\\') { r.push_back('\\'); r.push_back(c); }
        else if (c == '\n') r += "\\n";
        else if (c == '\r') r += "\\r";
        else if (c == '\t') r += "\\t";
        else r.push_back(c);
    }
    return r;
}

inline std::string vk_env_json(const std::vector<std::pair<std::string, std::string>> & env) {
    std::ostringstream os;
    os << "{";
    for (size_t i = 0; i < env.size(); ++i) {
        if (i > 0) os << ", ";
        os << "\"" << json_escape(env[i].first) << "\": \"" << json_escape(env[i].second) << "\"";
    }
    os << "}";
    return os.str();
}

inline std::string basename_only(const std::string & p) {
    size_t sl = p.find_last_of('/');
    return (sl == std::string::npos) ? p : p.substr(sl + 1);
}

} // namespace prov
