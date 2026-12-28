// C++17, CPU. All persisted floats are binary32. No full-precision shadow state.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
using byte = std::uint8_t;

static int width(int n, int bits) {
    return bits == 32 ? 4*n : n*bits/8 + 4;
}

// Per-vector max-abs scale followed by signed symmetric codes. For INT4 the
// first code occupies the low nibble. No negative shifts or unaligned casts.
static void encode(const float *x, int n, int bits, byte *out) {
    if (bits == 32) {
        std::memcpy(out, x, 4*n);
        return;
    }
    float peak = 0;
    for (int i=0; i<n; ++i) peak = std::max(peak, std::fabs(x[i]));
    int lim = (1 << (bits-1)) - 1;
    float scale = peak / float(lim);
    if (!std::isfinite(scale * float(lim))) scale = std::nextafter(scale, 0.f);
    std::memcpy(out, &scale, 4);
    out += 4;
    for (int i=0; i<n; ++i) {
        int q = scale == 0 ? 0 : int(std::nearbyint(x[i]/scale));
        byte c = byte(std::clamp(q, -lim, lim));
        if (bits == 8) out[i] = c;
        else if (i%2 == 0) out[i/2] = c & 15;
        else out[i/2] |= byte(c << 4);
    }
}

static void decode(const byte *in, int n, int bits, float *x) {
    if (bits == 32) {
        std::memcpy(x, in, 4*n);
        return;
    }
    float scale;
    std::memcpy(&scale, in, 4);
    in += 4;
    for (int i=0; i<n; ++i) {
        int c = bits == 8 ? in[i] : (in[i/2] >> (4*(i%2))) & 15;
        if (c >= (1 << (bits-1))) c -= 1 << bits;
        x[i] = float(c)*scale;
    }
}

// Every squared FP32 term is exact in binary64. For at most 32 terms, the
// usual summation error is < 32*2^-53 / (1-32*2^-53). A 2^-46 margin on each
// side also covers the few operations in the allowance and comparison.
// Requires default IEEE nearest rounding, without reassociation or fast math.
static_assert(std::numeric_limits<double>::is_iec559 &&
              std::numeric_limits<double>::digits == 53);
static constexpr double margin = 0x1p-46;

static double energy(const float *x, int n) {
    double total = 0;
    for (int i = 0; i < n; ++i) total += double(x[i]) * x[i];
    return total;
}

// The decoded column, not its pre-rounding approximation, must obey the
// energy budget. Shrink only the scale for integers. Recheck actual FP32
// products so that even subnormal components obey the same bound.
static bool guarded_encode(float *x, int n, int bits, byte *out, double bound) {
    float decoded[32];
    encode(x, n, bits, out);
    if (bits != 32) decode(out, n, bits, decoded);
    double current = energy(bits == 32 ? x : decoded, n);
    for (int attempt = 0; current * (1 + margin) > bound; ++attempt) {
        // Leave rounding headroom on the first projection. If it is too
        // small near underflow, halve. Abort instead of returning bad bytes.
        if (attempt > 160 || !std::isfinite(current)) return false;
        float factor = attempt ? .5f :
            float(std::sqrt(bound/current) * (1.0 - 0x1p-21));
        if (bits == 32) {
            for (int i = 0; i < n; ++i) x[i] *= factor;
            encode(x, n, bits, out);
            current = energy(x, n);
        } else {
            float scale;
            std::memcpy(&scale, out, 4);
            scale *= factor;
            std::memcpy(out, &scale, 4);
            decode(out, n, bits, decoded);
            current = energy(decoded, n);
        }
    }
    return std::isfinite(current);
}

static bool update(const byte *pair, byte *state, int d, int bits, float beta) {
    float key[32], value[16], column[32];
    int step = width(d, bits);
    decode(pair, d, bits, key);
    decode(pair+step, 16, bits, value);
    float norm = 0;
    for (int i=0; i<d; ++i) norm += key[i]*key[i];
    float inv = 1.f/std::sqrt(norm);
    for (int i=0; i<d; ++i) key[i] *= inv;
    const double ratio = double(beta) / (2.0 - beta);
    for (int j=0; j<16; ++j) {
        decode(state + step*j, d, bits, column);
        float pred = 0;
        for (int i=0; i<d; ++i) pred += key[i]*column[i];
        float gain = beta*(value[j]-pred);
        if (gain == 0) continue;
        const double bound = (energy(column, d) +
                              ratio * double(value[j]) * value[j]) * (1 - margin);
        for (int i=0; i<d; ++i) {
            column[i] += gain*key[i];
            // Reserve headroom for the FP32 ridge fit and query products.
            if (!std::isfinite(column[i]) || std::fabs(column[i]) > 1e30f) return false;
        }
        if (!guarded_encode(column, d, bits, state + step*j, bound)) return false;
    }
    return true;
}

// Prefix b of an inside-out Fisher-Yates permutation. Draw j uniformly in
// [0,t]. Identical draws give nested uniform reservoirs for every capacity b.
// keys, values and draws are external input streams. Each is read once, in order.
extern "C" int ingest(int n, int b, int d, int bits, float beta,
                       const float *keys, const float *values,
                       const std::int32_t *draws, byte *buf, int has_state) {
    int step = width(d, bits);
    int pair_size = step+width(16, bits);
    byte *state = buf + b*pair_size;
    if (has_state) std::memset(state, 0, 16*step);
    for (int t=0; t<n; ++t) {
        int j = draws[t];
        byte tmp[192];
        encode(keys+t*d, d, bits, tmp);
        encode(values+t*16, 16, bits, tmp+step);
        if (t<b) {
            if (j<t) std::memcpy(buf+t*pair_size, buf+j*pair_size, pair_size);
        } else if (has_state) {
            if (!update(j<b ? buf+j*pair_size : tmp, state, d, bits, beta)) return t;
        }
        if (j<b) std::memcpy(buf+j*pair_size, tmp, pair_size);
    }
    return -1;
}

extern "C" void expand(int b, int d, int bits, const byte *buf, int has_state,
                       float *keys, float *values, float *columns) {
    int step = width(d, bits);
    for (int i=0; i<b; ++i) {
        decode(buf, d, bits, keys+i*d);
        decode(buf+step, 16, bits, values+i*16);
        buf += step + width(16, bits);
    }
    if (has_state)
        for (int i=0; i<16; ++i) decode(buf+i*step, d, bits, columns+i*d);
}
