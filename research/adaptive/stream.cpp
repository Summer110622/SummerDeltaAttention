// Linux CPU reference. No fast-math or FMA contraction. Use V3's exact codec.
#include "../precision/codec.cpp"

// buf = [reservoir of capacity b-w][ring of length w][optional state].
// The reservoir receives one draw per record that leaves the ring.
extern "C" int stream_extend(int start, int count, int b, int w, int d,
                             int bits, float beta, const float *keys,
                             const float *values, const std::int32_t *draws,
                             byte *buf, int has_state) {
    const int step = width(d, bits), stride = step + width(16, bits);
    const int old_cap = b - w;
    byte *state = buf + b * stride;
    for (int i = 0; i < count; ++i) {
        int t = start + i;
        byte incoming[192];
        encode(keys + i*d, d, bits, incoming);
        encode(values + i*16, 16, bits, incoming + step);
        byte *candidate = w ? buf + (old_cap + t%w)*stride : incoming;
        int a = t - w;
        if (a >= 0) {
            int j = *draws++;
            if (j < 0 || j > a) return t;
            if (a < old_cap) {
                if (j < a) std::memcpy(buf + a*stride, buf + j*stride, stride);
            } else if (has_state && beta != 0.f) {
                const byte *rejected = j < old_cap ? buf + j*stride : candidate;
                if (!update(rejected, state, d, bits, beta)) return t;
            }
            if (j < old_cap) std::memcpy(buf + j*stride, candidate, stride);
        }
        if (w) std::memcpy(candidate, incoming, stride);
    }
    return -1;
}

// One-time conversion on the first K-only overflow. All pairs still exist.
// A prefix of an inside-out permutation is still a uniform reservoir.
// Old surplus slots become delta updates, while the ring keeps its head.
extern "C" int stream_fold(int old_b, int new_b, int w, int d, int bits,
                           float beta, byte *buf) {
    const int step = width(d,bits), stride = step + width(16,bits);
    byte initial[16*32*4] = {};
    for (int i=new_b-w; beta != 0.f && i<old_b-w; ++i)
        if (!update(buf + i*stride, initial, d, bits, beta)) return i;
    if (w) std::memmove(buf + (new_b-w)*stride, buf + (old_b-w)*stride, w*stride);
    std::memcpy(buf + new_b*stride, initial, 16*step);
    return -1;
}
#include <cmath>
#include <cstddef>
// Matrix dimensions have been validated by the Python caller.
extern "C" void ordered_product(int rows, int depth, int width,
                                 const float *left, const float *right,
                                 float *__restrict result) {
    for (int i = 0; i < rows; ++i) {
        float *out = result + std::size_t(i) * width;
        for (int col = 0; col < width; ++col) out[col] = 0.f;
        for (int k = 0; k < depth; ++k) {
            const float scale = left[std::size_t(i) * depth + k];
            const float *rhs = right + std::size_t(k) * width;
            for (int col = 0; col < width; ++col)
                out[col] = std::fma(scale, rhs[col], out[col]);
        }
    }
}
