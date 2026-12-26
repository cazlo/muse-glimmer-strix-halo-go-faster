// SPDX-License-Identifier: MIT
// perpos REF.bin CAND.bin OUT.tsv: KL, changed greedy token and margin of every position of two VKLOGIT2 dumps, with the
// FP64 formulas of vk_logits_check.cpp. Reads the files position by position, 16 threads.
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <unistd.h>

struct dump { int fd = -1; uint32_t n = 0, V = 0; off_t at = 0; std::vector<int32_t> tok; };
[[noreturn]] static void die(const std::string & s) { fprintf(stderr, "error: %s\n", s.c_str()); exit(1); }
static void rd(int fd, void * p, size_t n, off_t at) {
    char * c = (char *) p;
    while (n > 0) { const ssize_t r = pread(fd, c, n, at); if (r <= 0) { die("short read"); } c += r; n -= (size_t) r; at += r; }
}
static dump open_dump(const char * path) {
    dump d; d.fd = open(path, O_RDONLY); if (d.fd < 0) { die(std::string("cannot open ") + path); }
    char magic[8]; uint32_t h[5]; rd(d.fd, magic, 8, 0); rd(d.fd, h, 20, 8);
    if (memcmp(magic, "VKLOGIT2", 8) != 0 || h[0] == 0 || h[0] > 1000000 || h[1] == 0 || h[3] > 64 || h[4] > (1u << 20)) { die("bad header"); }
    d.n = h[0]; d.V = h[1]; d.at = 28 + (off_t) h[4];
    for (uint32_t i = 0; i < h[3]; i++) { uint32_t l; rd(d.fd, &l, 4, d.at); d.at += 4 + (off_t) l + 8; }
    d.tok.resize(d.n); rd(d.fd, d.tok.data(), 4*(size_t) d.n, d.at); d.at += 4*(off_t) d.n;
    return d;
}
int main(int argc, char ** argv) {
    if (argc != 4) { die("usage: perpos REF.bin CAND.bin OUT.tsv"); }
    const dump a = open_dump(argv[1]), b = open_dump(argv[2]);
    if (a.V != b.V || b.n > a.n) { die("the dumps do not fit"); }
    for (uint32_t i = 0; i < b.n; i++) { if (a.tok[i] != b.tok[i]) { die("other tokens"); } }
    struct row { double kl = 0; int flip = 0, bad = 0; float margin = 0; }; std::vector<row> out(b.n);
    std::atomic<uint32_t> next{0}; std::vector<std::thread> th;
    for (int t = 0; t < 16; t++) { th.emplace_back([&]() {
        std::vector<float> x(a.V), y(a.V);
        for (uint32_t i; (i = next++) < b.n;) {
            rd(a.fd, x.data(), 4*(size_t) a.V, a.at + 4*(off_t) i*a.V); rd(b.fd, y.data(), 4*(size_t) a.V, b.at + 4*(off_t) i*a.V);
            row & r = out[i]; float t1 = -std::numeric_limits<float>::infinity(), t2 = t1, u1 = t1; uint32_t it = 0, iu = 0;
            for (uint32_t k = 0; k < a.V; k++) {
                if (!std::isfinite(y[k])) { r.bad = 1; }
                if (x[k] > t1) { t2 = t1; t1 = x[k]; it = k; } else if (x[k] > t2) { t2 = x[k]; }
                if (y[k] > u1) { u1 = y[k]; iu = k; }
            }
            r.flip = it != iu; r.margin = t1 - t2; if (r.bad) { continue; }
            double sx = 0, sy = 0; for (uint32_t k = 0; k < a.V; k++) { sx += std::exp((double) x[k] - t1); sy += std::exp((double) y[k] - u1); }
            const double lx = t1 + std::log(sx), ly = u1 + std::log(sy);
            for (uint32_t k = 0; k < a.V; k++) { const double lp = x[k] - lx; r.kl += std::exp(lp)*(lp - (y[k] - ly)); }
        } }); }
    for (auto & t : th) { t.join(); }
    FILE * f = fopen(argv[3], "w"); if (!f) { die("cannot write"); }
    fprintf(f, "pos\tkl\tflipped\tbad\tmargin\n");
    for (uint32_t i = 0; i < b.n; i++) { fprintf(f, "%u\t%.12g\t%d\t%d\t%.9g\n", i, out[i].kl, out[i].flip, out[i].bad, out[i].margin); }
    return fclose(f) != 0;
}
