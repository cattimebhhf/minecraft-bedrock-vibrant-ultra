/*
 * _fastnoise.c - High-performance OpenMP procedural PBR noise & surface engine
 * for Minecraft Bedrock "Vibrant Ultra" Texture & PBR Pack.
 *
 * All 2D and 3D noise fields are mathematically periodic (toroidal) over [0, 1),
 * guaranteeing C2 continuity across tile borders with zero visible seams.
 *
 * Build:
 *   gcc -O3 -march=native -fopenmp -fno-math-errno -funroll-loops -shared -fPIC \
 *       -o _fastnoise.so _fastnoise.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ---------- Fast integer utilities & deterministic hashing ---------- */

static inline int32_t fast_floor(float x) {
    int32_t i = (int32_t)x;
    return (x < (float)i) ? (i - 1) : i;
}

static inline int32_t wrap_mod(int32_t a, int32_t p) {
    int32_t r = a % p;
    return (r < 0) ? (r + p) : r;
}

static inline float fade5(float t) {
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

static inline float lerpf(float a, float b, float t) {
    return a + t * (b - a);
}

static inline float clamp01(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 1.0f) return 1.0f;
    return x;
}

static inline float smoothstepf(float e0, float e1, float x) {
    float t = clamp01((x - e0) / (e1 - e0));
    return t * t * (3.0f - 2.0f * t);
}

static inline uint32_t hash2i(int32_t x, int32_t y, uint32_t seed) {
    uint32_t h = (uint32_t)x * 374761393u + (uint32_t)y * 668265263u + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static inline uint32_t hash3i(int32_t x, int32_t y, int32_t z, uint32_t seed) {
    uint32_t h = (uint32_t)x * 374761393u
               + (uint32_t)y * 668265263u
               + (uint32_t)z * 2147483647u
               + seed * 1442695041u;
    h = (h ^ (h >> 13)) * 1274126177u;
    return h ^ (h >> 16);
}

static inline float hash_to_float01(uint32_t h) {
    return (float)(h & 0x00FFFFFFu) * (1.0f / 16777216.0f);
}

/* 16 isotropic unit gradient vectors in 2D (eliminates axis/diagonal bias) */
static const float GRAD2[16][2] = {
    { 1.0000000f,  0.0000000f}, { 0.9238795f,  0.3826834f},
    { 0.7071068f,  0.7071068f}, { 0.3826834f,  0.9238795f},
    { 0.0000000f,  1.0000000f}, {-0.3826834f,  0.9238795f},
    {-0.7071068f,  0.7071068f}, {-0.9238795f,  0.3826834f},
    {-1.0000000f,  0.0000000f}, {-0.9238795f, -0.3826834f},
    {-0.7071068f, -0.7071068f}, {-0.3826834f, -0.9238795f},
    { 0.0000000f, -1.0000000f}, { 0.3826834f, -0.9238795f},
    { 0.7071068f, -0.7071068f}, { 0.9238795f, -0.3826834f}
};

/* 16 3D gradient vectors (12 classic Perlin edge midpoints + 4 regular repeats) */
static const float GRAD3[16][3] = {
    { 1, 1, 0}, {-1, 1, 0}, { 1,-1, 0}, {-1,-1, 0},
    { 1, 0, 1}, {-1, 0, 1}, { 1, 0,-1}, {-1, 0,-1},
    { 0, 1, 1}, { 0,-1, 1}, { 0, 1,-1}, { 0,-1,-1},
    { 1, 1, 0}, {-1, 1, 0}, { 0,-1, 1}, { 0,-1,-1}
};

static inline float grad2_dot(uint32_t h, float dx, float dy) {
    const float *g = GRAD2[h & 15u];
    return g[0] * dx + g[1] * dy;
}

static inline float grad3_dot(uint32_t h, float dx, float dy, float dz) {
    const float *g = GRAD3[h & 15u];
    return g[0] * dx + g[1] * dy + g[2] * dz;
}

/* ---------- Core periodic scalar noise primitives ---------- */

/* Returns periodic 2D gradient noise in approximately [-1, 1] */
static inline float periodic_grad2(float x, float y, int32_t px, int32_t py, uint32_t seed) {
    int32_t ix = fast_floor(x);
    int32_t iy = fast_floor(y);
    float fx = x - (float)ix;
    float fy = y - (float)iy;

    int32_t x0 = wrap_mod(ix, px);
    int32_t x1 = (x0 + 1 == px) ? 0 : (x0 + 1);
    int32_t y0 = wrap_mod(iy, py);
    int32_t y1 = (y0 + 1 == py) ? 0 : (y0 + 1);

    float u = fade5(fx);
    float v = fade5(fy);

    float n00 = grad2_dot(hash2i(x0, y0, seed), fx,        fy);
    float n10 = grad2_dot(hash2i(x1, y0, seed), fx - 1.0f, fy);
    float n01 = grad2_dot(hash2i(x0, y1, seed), fx,        fy - 1.0f);
    float n11 = grad2_dot(hash2i(x1, y1, seed), fx - 1.0f, fy - 1.0f);

    float nx0 = lerpf(n00, n10, u);
    float nx1 = lerpf(n01, n11, u);
    return lerpf(nx0, nx1, v) * 1.41421356f;
}

/* Returns periodic 2D value noise in [-1, 1] */
static inline float periodic_val2(float x, float y, int32_t px, int32_t py, uint32_t seed) {
    int32_t ix = fast_floor(x);
    int32_t iy = fast_floor(y);
    float fx = x - (float)ix;
    float fy = y - (float)iy;

    int32_t x0 = wrap_mod(ix, px);
    int32_t x1 = (x0 + 1 == px) ? 0 : (x0 + 1);
    int32_t y0 = wrap_mod(iy, py);
    int32_t y1 = (y0 + 1 == py) ? 0 : (y0 + 1);

    float u = fade5(fx);
    float v = fade5(fy);

    float n00 = hash_to_float01(hash2i(x0, y0, seed)) * 2.0f - 1.0f;
    float n10 = hash_to_float01(hash2i(x1, y0, seed)) * 2.0f - 1.0f;
    float n01 = hash_to_float01(hash2i(x0, y1, seed)) * 2.0f - 1.0f;
    float n11 = hash_to_float01(hash2i(x1, y1, seed)) * 2.0f - 1.0f;

    return lerpf(lerpf(n00, n10, u), lerpf(n01, n11, u), v);
}

/* Returns periodic 3D gradient noise in approximately [-1, 1] */
static inline float periodic_grad3(
    float x, float y, float z,
    int32_t px, int32_t py, int32_t pz,
    uint32_t seed
) {
    int32_t ix = fast_floor(x);
    int32_t iy = fast_floor(y);
    int32_t iz = fast_floor(z);
    float fx = x - (float)ix;
    float fy = y - (float)iy;
    float fz = z - (float)iz;

    int32_t x0 = wrap_mod(ix, px);
    int32_t x1 = (x0 + 1 == px) ? 0 : (x0 + 1);
    int32_t y0 = wrap_mod(iy, py);
    int32_t y1 = (y0 + 1 == py) ? 0 : (y0 + 1);
    int32_t z0 = wrap_mod(iz, pz);
    int32_t z1 = (z0 + 1 == pz) ? 0 : (z0 + 1);

    float u = fade5(fx);
    float v = fade5(fy);
    float w = fade5(fz);

    float n000 = grad3_dot(hash3i(x0, y0, z0, seed), fx,        fy,        fz);
    float n100 = grad3_dot(hash3i(x1, y0, z0, seed), fx - 1.0f, fy,        fz);
    float n010 = grad3_dot(hash3i(x0, y1, z0, seed), fx,        fy - 1.0f, fz);
    float n110 = grad3_dot(hash3i(x1, y1, z0, seed), fx - 1.0f, fy - 1.0f, fz);

    float n001 = grad3_dot(hash3i(x0, y0, z1, seed), fx,        fy,        fz - 1.0f);
    float n101 = grad3_dot(hash3i(x1, y0, z1, seed), fx - 1.0f, fy,        fz - 1.0f);
    float n011 = grad3_dot(hash3i(x0, y1, z1, seed), fx,        fy - 1.0f, fz - 1.0f);
    float n111 = grad3_dot(hash3i(x1, y1, z1, seed), fx - 1.0f, fy - 1.0f, fz - 1.0f);

    float nx00 = lerpf(n000, n100, u);
    float nx10 = lerpf(n010, n110, u);
    float nx01 = lerpf(n001, n101, u);
    float nx11 = lerpf(n011, n111, u);

    float nxy0 = lerpf(nx00, nx10, v);
    float nxy1 = lerpf(nx01, nx11, v);
    return lerpf(nxy0, nxy1, w) * 0.9649214f;
}

static inline float periodic_val3(
    float x, float y, float z,
    int32_t px, int32_t py, int32_t pz,
    uint32_t seed
) {
    int32_t ix = fast_floor(x);
    int32_t iy = fast_floor(y);
    int32_t iz = fast_floor(z);
    float fx = x - (float)ix;
    float fy = y - (float)iy;
    float fz = z - (float)iz;

    int32_t x0 = wrap_mod(ix, px);
    int32_t x1 = (x0 + 1 == px) ? 0 : (x0 + 1);
    int32_t y0 = wrap_mod(iy, py);
    int32_t y1 = (y0 + 1 == py) ? 0 : (y0 + 1);
    int32_t z0 = wrap_mod(iz, pz);
    int32_t z1 = (z0 + 1 == pz) ? 0 : (z0 + 1);

    float u = fade5(fx);
    float v = fade5(fy);
    float w = fade5(fz);

    float n000 = hash_to_float01(hash3i(x0, y0, z0, seed)) * 2.0f - 1.0f;
    float n100 = hash_to_float01(hash3i(x1, y0, z0, seed)) * 2.0f - 1.0f;
    float n010 = hash_to_float01(hash3i(x0, y1, z0, seed)) * 2.0f - 1.0f;
    float n110 = hash_to_float01(hash3i(x1, y1, z0, seed)) * 2.0f - 1.0f;

    float n001 = hash_to_float01(hash3i(x0, y0, z1, seed)) * 2.0f - 1.0f;
    float n101 = hash_to_float01(hash3i(x1, y0, z1, seed)) * 2.0f - 1.0f;
    float n011 = hash_to_float01(hash3i(x0, y1, z1, seed)) * 2.0f - 1.0f;
    float n111 = hash_to_float01(hash3i(x1, y1, z1, seed)) * 2.0f - 1.0f;

    float nxy0 = lerpf(lerpf(n000, n100, u), lerpf(n010, n110, u), v);
    float nxy1 = lerpf(lerpf(n001, n101, u), lerpf(n011, n111, u), v);
    return lerpf(nxy0, nxy1, w);
}

/* ---------- Multi-octave 2D periodic helper (inline for domain warp reuse) ---------- */

static inline float eval_fbm2_point(
    float u, float v,
    const int32_t *px_arr, const int32_t *py_arr,
    const float *amp_arr, const uint32_t *seed_arr,
    int octaves, float inv_norm, int mode
) {
    if (mode == 0) {
        /* Standard Perlin fBm mapped to [0, 1] */
        float sum = 0.0f;
        for (int o = 0; o < octaves; ++o) {
            sum += amp_arr[o] * periodic_grad2(
                u * (float)px_arr[o], v * (float)py_arr[o],
                px_arr[o], py_arr[o], seed_arr[o]
            );
        }
        return clamp01(0.5f + 0.5f * (sum * inv_norm));
    } else if (mode == 1) {
        /* Ridged multifractal (Musgrave-style weighted ridges) in [0, 1] */
        float sum = 0.0f;
        float weight = 1.0f;
        for (int o = 0; o < octaves; ++o) {
            float n = periodic_grad2(
                u * (float)px_arr[o], v * (float)py_arr[o],
                px_arr[o], py_arr[o], seed_arr[o]
            );
            float signal = 1.0f - fabsf(n);
            if (signal < 0.0f) signal = 0.0f;
            signal = signal * signal * weight;
            weight = clamp01(signal * 1.8f);
            sum += signal * amp_arr[o];
        }
        return clamp01(sum * inv_norm);
    } else if (mode == 2) {
        /* Turbulence |n| in [0, 1] */
        float sum = 0.0f;
        for (int o = 0; o < octaves; ++o) {
            float n = periodic_grad2(
                u * (float)px_arr[o], v * (float)py_arr[o],
                px_arr[o], py_arr[o], seed_arr[o]
            );
            sum += amp_arr[o] * fabsf(n);
        }
        return clamp01(sum * inv_norm);
    } else {
        /* Periodic value fBm mapped to [0, 1] */
        float sum = 0.0f;
        for (int o = 0; o < octaves; ++o) {
            sum += amp_arr[o] * periodic_val2(
                u * (float)px_arr[o], v * (float)py_arr[o],
                px_arr[o], py_arr[o], seed_arr[o]
            );
        }
        return clamp01(0.5f + 0.5f * (sum * inv_norm));
    }
}

/* Signed [-1, 1] fBm helper used internally for domain warping */
static inline float eval_signed_fbm2_point(
    float u, float v,
    const int32_t *px_arr, const int32_t *py_arr,
    const float *amp_arr, const uint32_t *seed_arr,
    int octaves, float inv_norm
) {
    float sum = 0.0f;
    for (int o = 0; o < octaves; ++o) {
        sum += amp_arr[o] * periodic_grad2(
            u * (float)px_arr[o], v * (float)py_arr[o],
            px_arr[o], py_arr[o], seed_arr[o]
        );
    }
    return sum * inv_norm;
}

static void prepare_octave_tables(
    int period_x, int period_y, int octaves,
    float persistence, float lacunarity, uint32_t seed,
    int32_t *px_arr, int32_t *py_arr, float *amp_arr, uint32_t *seed_arr,
    float *out_inv_norm
) {
    float amp = 1.0f;
    float norm = 0.0f;
    float freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        int32_t px = (int32_t)lroundf((float)period_x * freq);
        int32_t py = (int32_t)lroundf((float)period_y * freq);
        if (px < 1) px = 1;
        if (py < 1) py = 1;
        px_arr[o] = px;
        py_arr[o] = py;
        amp_arr[o] = amp;
        seed_arr[o] = seed + (uint32_t)o * 1013u;
        norm += amp;
        amp *= persistence;
        freq *= lacunarity;
    }
    *out_inv_norm = (norm > 1e-8f) ? (1.0f / norm) : 1.0f;
}

/* ---------- Public API 1: Periodic 2D fBm / Ridged / Turbulence / Value ---------- */

void fn_fbm_2d(
    float *out, int width, int height,
    int period_x, int period_y,
    int octaves, float persistence, float lacunarity,
    uint32_t seed, int mode,
    float phase_x, float phase_y
) {
    if (octaves < 1) octaves = 1;
    if (octaves > 16) octaves = 16;
    if (period_x < 1) period_x = 1;
    if (period_y < 1) period_y = 1;

    int32_t px_arr[16], py_arr[16];
    float amp_arr[16];
    uint32_t seed_arr[16];
    float inv_norm = 1.0f;
    prepare_octave_tables(
        period_x, period_y, octaves, persistence, lacunarity, seed,
        px_arr, py_arr, amp_arr, seed_arr, &inv_norm
    );

    const float inv_w = 1.0f / (float)width;
    const float inv_h = 1.0f / (float)height;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        float v = (float)y * inv_h + phase_y;
        float *row = out + (size_t)y * (size_t)width;
        for (int x = 0; x < width; ++x) {
            float u = (float)x * inv_w + phase_x;
            row[x] = eval_fbm2_point(
                u, v, px_arr, py_arr, amp_arr, seed_arr, octaves, inv_norm, mode
            );
        }
    }
}

/* ---------- Public API 2: Periodic Domain-Warped 2D fBm (1 or 2 levels) ---------- */

void fn_domain_warp_fbm_2d(
    float *out, int width, int height,
    int period_x, int period_y,
    int octaves, float persistence, float lacunarity,
    int warp_px, int warp_py, int warp_octaves, float warp_amp,
    uint32_t seed, int mode, int warp_levels
) {
    if (octaves < 1) octaves = 1;
    if (octaves > 16) octaves = 16;
    if (warp_octaves < 1) warp_octaves = 1;
    if (warp_octaves > 12) warp_octaves = 12;
    if (period_x < 1) period_x = 1;
    if (period_y < 1) period_y = 1;
    if (warp_px < 1) warp_px = 1;
    if (warp_py < 1) warp_py = 1;

    int32_t px_arr[16], py_arr[16];
    float amp_arr[16];
    uint32_t seed_arr[16];
    float inv_norm = 1.0f;
    prepare_octave_tables(
        period_x, period_y, octaves, persistence, lacunarity, seed,
        px_arr, py_arr, amp_arr, seed_arr, &inv_norm
    );

    int32_t wpx[12], wpy[12];
    float wamp[12];
    uint32_t wseed_x[12], wseed_y[12], wseed_x2[12], wseed_y2[12];
    float winv_norm = 1.0f;
    prepare_octave_tables(
        warp_px, warp_py, warp_octaves, 0.5f, 2.0f, seed + 7919u,
        wpx, wpy, wamp, wseed_x, &winv_norm
    );
    for (int o = 0; o < warp_octaves; ++o) {
        wseed_y[o]  = seed + 15485u + (uint32_t)o * 1013u;
        wseed_x2[o] = seed + 31337u + (uint32_t)o * 1013u;
        wseed_y2[o] = seed + 49157u + (uint32_t)o * 1013u;
    }

    const float inv_w = 1.0f / (float)width;
    const float inv_h = 1.0f / (float)height;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        float v0 = (float)y * inv_h;
        float *row = out + (size_t)y * (size_t)width;
        for (int x = 0; x < width; ++x) {
            float u0 = (float)x * inv_w;

            float qx = eval_signed_fbm2_point(u0, v0, wpx, wpy, wamp, wseed_x, warp_octaves, winv_norm);
            float qy = eval_signed_fbm2_point(u0, v0, wpx, wpy, wamp, wseed_y, warp_octaves, winv_norm);

            float uw = u0 + warp_amp * qx;
            float vw = v0 + warp_amp * qy;

            if (warp_levels >= 2) {
                float rx = eval_signed_fbm2_point(uw, vw, wpx, wpy, wamp, wseed_x2, warp_octaves, winv_norm);
                float ry = eval_signed_fbm2_point(uw, vw, wpx, wpy, wamp, wseed_y2, warp_octaves, winv_norm);
                uw = u0 + warp_amp * rx;
                vw = v0 + warp_amp * ry;
            }

            row[x] = eval_fbm2_point(
                uw, vw, px_arr, py_arr, amp_arr, seed_arr, octaves, inv_norm, mode
            );
        }
    }
}

/* ---------- Public API 3: Seamless Periodic 2D Worley / Voronoi ---------- */

static inline float dist_metric_2d(float dx, float dy, int metric) {
    if (metric == 0) {
        return sqrtf(dx * dx + dy * dy);
    } else if (metric == 1) {
        return fabsf(dx) + fabsf(dy);
    } else if (metric == 2) {
        float ax = fabsf(dx);
        float ay = fabsf(dy);
        return (ax > ay) ? ax : ay;
    } else {
        return dx * dx + dy * dy;
    }
}

void fn_worley_2d(
    float *out_f1, float *out_f2, float *out_edge, float *out_cell_id,
    int width, int height,
    int cells_x, int cells_y,
    float jitter, uint32_t seed, int metric,
    const float *warp_x, const float *warp_y, float warp_amp
) {
    if (cells_x < 1) cells_x = 1;
    if (cells_y < 1) cells_y = 1;
    jitter = clamp01(jitter);

    const float inv_w = 1.0f / (float)width;
    const float inv_h = 1.0f / (float)height;
    const float fcx = (float)cells_x;
    const float fcy = (float)cells_y;
    const int has_warp = (warp_x != NULL && warp_y != NULL && warp_amp != 0.0f);
    const int need_exact_edge = (out_edge != NULL && metric == 0);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        float v0 = (float)y * inv_h;
        size_t row_off = (size_t)y * (size_t)width;

        for (int x = 0; x < width; ++x) {
            size_t idx = row_off + (size_t)x;
            float u = (float)x * inv_w;
            float v = v0;

            if (has_warp) {
                u += (warp_x[idx] * 2.0f - 1.0f) * warp_amp;
                v += (warp_y[idx] * 2.0f - 1.0f) * warp_amp;
            }

            float gx = u * fcx;
            float gy = v * fcy;
            int32_t ix = fast_floor(gx);
            int32_t iy = fast_floor(gy);
            float fx = gx - (float)ix;
            float fy = gy - (float)iy;

            float d1 = 1e9f;
            float d2 = 1e9f;
            float mrx = 0.0f, mry = 0.0f;
            int32_t mox = 0, moy = 0;
            uint32_t best_hash = 0u;

            for (int32_t oy = -1; oy <= 1; ++oy) {
                int32_t cy = wrap_mod(iy + oy, cells_y);
                for (int32_t ox = -1; ox <= 1; ++ox) {
                    int32_t cx = wrap_mod(ix + ox, cells_x);
                    uint32_t h1 = hash2i(cx, cy, seed);
                    uint32_t h2 = hash2i(cx, cy, seed ^ 0x9E3779B9u);

                    float px = 0.5f + (hash_to_float01(h1) - 0.5f) * jitter;
                    float py = 0.5f + (hash_to_float01(h2) - 0.5f) * jitter;

                    float rx = (float)ox + px - fx;
                    float ry = (float)oy + py - fy;
                    float d = dist_metric_2d(rx, ry, metric);

                    if (d < d1) {
                        d2 = d1;
                        d1 = d;
                        mrx = rx;
                        mry = ry;
                        mox = ox;
                        moy = oy;
                        best_hash = h1;
                    } else if (d < d2) {
                        d2 = d;
                    }
                }
            }

            if (out_f1) out_f1[idx] = d1;
            if (out_f2) out_f2[idx] = d2;
            if (out_cell_id) out_cell_id[idx] = hash_to_float01(best_hash ^ 0x85EBCA6Bu);

            if (out_edge) {
                if (need_exact_edge) {
                    /* Exact Inigo Quilez perpendicular Voronoi border distance */
                    float min_edge = 1e9f;
                    for (int32_t dy2 = -1; dy2 <= 1; ++dy2) {
                        int32_t oy = moy + dy2;
                        int32_t cy = wrap_mod(iy + oy, cells_y);
                        for (int32_t dx2 = -1; dx2 <= 1; ++dx2) {
                            if (dx2 == 0 && dy2 == 0) continue;
                            int32_t ox = mox + dx2;
                            int32_t cx = wrap_mod(ix + ox, cells_x);
                            uint32_t h1 = hash2i(cx, cy, seed);
                            uint32_t h2 = hash2i(cx, cy, seed ^ 0x9E3779B9u);

                            float px = 0.5f + (hash_to_float01(h1) - 0.5f) * jitter;
                            float py = 0.5f + (hash_to_float01(h2) - 0.5f) * jitter;

                            float rx = (float)ox + px - fx;
                            float ry = (float)oy + py - fy;

                            float diffx = rx - mrx;
                            float diffy = ry - mry;
                            float len = sqrtf(diffx * diffx + diffy * diffy);
                            if (len > 1e-6f) {
                                float midx = 0.5f * (mrx + rx);
                                float midy = 0.5f * (mry + ry);
                                float ed = (midx * diffx + midy * diffy) / len;
                                if (ed < min_edge) min_edge = ed;
                            }
                        }
                    }
                    out_edge[idx] = (min_edge > 0.0f) ? min_edge : 0.0f;
                } else {
                    out_edge[idx] = d2 - d1;
                }
            }
        }
    }
}

/* ---------- Public API 4: 3D Periodic Time-Looping fBm Slice ---------- */

void fn_fbm_3d_slice(
    float *out, int width, int height,
    int period_x, int period_y, int period_z,
    float z_norm,
    int octaves, float persistence, float lacunarity,
    uint32_t seed, int mode
) {
    if (octaves < 1) octaves = 1;
    if (octaves > 12) octaves = 12;
    if (period_x < 1) period_x = 1;
    if (period_y < 1) period_y = 1;
    if (period_z < 1) period_z = 1;

    int32_t px_arr[12], py_arr[12], pz_arr[12];
    float amp_arr[12];
    uint32_t seed_arr[12];
    float amp = 1.0f;
    float norm = 0.0f;
    float freq = 1.0f;
    for (int o = 0; o < octaves; ++o) {
        int32_t px = (int32_t)lroundf((float)period_x * freq);
        int32_t py = (int32_t)lroundf((float)period_y * freq);
        int32_t pz = (int32_t)lroundf((float)period_z * freq);
        if (px < 1) px = 1;
        if (py < 1) py = 1;
        if (pz < 1) pz = 1;
        px_arr[o] = px;
        py_arr[o] = py;
        pz_arr[o] = pz;
        amp_arr[o] = amp;
        seed_arr[o] = seed + (uint32_t)o * 1013u;
        norm += amp;
        amp *= persistence;
        freq *= lacunarity;
    }
    const float inv_norm = (norm > 1e-8f) ? (1.0f / norm) : 1.0f;
    const float inv_w = 1.0f / (float)width;
    const float inv_h = 1.0f / (float)height;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        float v = (float)y * inv_h;
        float *row = out + (size_t)y * (size_t)width;
        for (int x = 0; x < width; ++x) {
            float u = (float)x * inv_w;
            if (mode == 0) {
                float sum = 0.0f;
                for (int o = 0; o < octaves; ++o) {
                    sum += amp_arr[o] * periodic_grad3(
                        u * (float)px_arr[o], v * (float)py_arr[o], z_norm * (float)pz_arr[o],
                        px_arr[o], py_arr[o], pz_arr[o], seed_arr[o]
                    );
                }
                row[x] = clamp01(0.5f + 0.5f * (sum * inv_norm));
            } else if (mode == 1) {
                float sum = 0.0f;
                float weight = 1.0f;
                for (int o = 0; o < octaves; ++o) {
                    float n = periodic_grad3(
                        u * (float)px_arr[o], v * (float)py_arr[o], z_norm * (float)pz_arr[o],
                        px_arr[o], py_arr[o], pz_arr[o], seed_arr[o]
                    );
                    float signal = 1.0f - fabsf(n);
                    if (signal < 0.0f) signal = 0.0f;
                    signal = signal * signal * weight;
                    weight = clamp01(signal * 1.8f);
                    sum += signal * amp_arr[o];
                }
                row[x] = clamp01(sum * inv_norm);
            } else if (mode == 2) {
                float sum = 0.0f;
                for (int o = 0; o < octaves; ++o) {
                    float n = periodic_grad3(
                        u * (float)px_arr[o], v * (float)py_arr[o], z_norm * (float)pz_arr[o],
                        px_arr[o], py_arr[o], pz_arr[o], seed_arr[o]
                    );
                    sum += amp_arr[o] * fabsf(n);
                }
                row[x] = clamp01(sum * inv_norm);
            } else {
                float sum = 0.0f;
                for (int o = 0; o < octaves; ++o) {
                    sum += amp_arr[o] * periodic_val3(
                        u * (float)px_arr[o], v * (float)py_arr[o], z_norm * (float)pz_arr[o],
                        px_arr[o], py_arr[o], pz_arr[o], seed_arr[o]
                    );
                }
                row[x] = clamp01(0.5f + 0.5f * (sum * inv_norm));
            }
        }
    }
}

/* ---------- Public API 5: 3D Periodic Time-Looping Worley Slice ---------- */

void fn_worley_3d_slice(
    float *out_f1, float *out_f2, float *out_edge, float *out_cell_id,
    int width, int height,
    int cells_x, int cells_y, int cells_z,
    float z_norm, float jitter, uint32_t seed, int metric
) {
    if (cells_x < 1) cells_x = 1;
    if (cells_y < 1) cells_y = 1;
    if (cells_z < 1) cells_z = 1;
    jitter = clamp01(jitter);

    const float inv_w = 1.0f / (float)width;
    const float inv_h = 1.0f / (float)height;
    const float fcx = (float)cells_x;
    const float fcy = (float)cells_y;
    const float gz = z_norm * (float)cells_z;
    const int32_t iz = fast_floor(gz);
    const float fz = gz - (float)iz;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        float gy = (float)y * inv_h * fcy;
        int32_t iy = fast_floor(gy);
        float fy = gy - (float)iy;
        size_t row_off = (size_t)y * (size_t)width;

        for (int x = 0; x < width; ++x) {
            size_t idx = row_off + (size_t)x;
            float gx = (float)x * inv_w * fcx;
            int32_t ix = fast_floor(gx);
            float fx = gx - (float)ix;

            float d1 = 1e9f;
            float d2 = 1e9f;
            uint32_t best_hash = 0u;

            for (int32_t oz = -1; oz <= 1; ++oz) {
                int32_t cz = wrap_mod(iz + oz, cells_z);
                for (int32_t oy = -1; oy <= 1; ++oy) {
                    int32_t cy = wrap_mod(iy + oy, cells_y);
                    for (int32_t ox = -1; ox <= 1; ++ox) {
                        int32_t cx = wrap_mod(ix + ox, cells_x);
                        uint32_t h1 = hash3i(cx, cy, cz, seed);
                        uint32_t h2 = hash3i(cx, cy, cz, seed ^ 0x9E3779B9u);
                        uint32_t h3 = hash3i(cx, cy, cz, seed ^ 0x85EBCA6Bu);

                        float px = 0.5f + (hash_to_float01(h1) - 0.5f) * jitter;
                        float py = 0.5f + (hash_to_float01(h2) - 0.5f) * jitter;
                        float pz = 0.5f + (hash_to_float01(h3) - 0.5f) * jitter;

                        float rx = (float)ox + px - fx;
                        float ry = (float)oy + py - fy;
                        float rz = (float)oz + pz - fz;

                        float d;
                        if (metric == 0) {
                            d = sqrtf(rx * rx + ry * ry + rz * rz);
                        } else if (metric == 1) {
                            d = fabsf(rx) + fabsf(ry) + fabsf(rz);
                        } else if (metric == 2) {
                            float a = fabsf(rx);
                            float b = fabsf(ry);
                            float c = fabsf(rz);
                            d = (a > b) ? ((a > c) ? a : c) : ((b > c) ? b : c);
                        } else {
                            d = rx * rx + ry * ry + rz * rz;
                        }

                        if (d < d1) {
                            d2 = d1;
                            d1 = d;
                            best_hash = h1;
                        } else if (d < d2) {
                            d2 = d;
                        }
                    }
                }
            }

            if (out_f1) out_f1[idx] = d1;
            if (out_f2) out_f2[idx] = d2;
            if (out_edge) out_edge[idx] = d2 - d1;
            if (out_cell_id) out_cell_id[idx] = hash_to_float01(best_hash ^ 0xC2B2AE35u);
        }
    }
}

/* ---------- Public API 6: Seamless Masonry / Brick / Plank Grid ---------- */

void fn_masonry_grid(
    float *out_height, float *out_mortar, float *out_bevel,
    float *out_brick_id, float *out_lu, float *out_lv,
    int width, int height,
    int rows, int cols,
    float stagger, float mortar_w, float bevel_w, float jitter,
    uint32_t seed,
    const float *warp_x, const float *warp_y, float warp_amp
) {
    if (rows < 1) rows = 1;
    if (cols < 1) cols = 1;
    const float inv_w = 1.0f / (float)width;
    const float inv_h = 1.0f / (float)height;
    const float rh = 1.0f / (float)rows;
    const float bw = 1.0f / (float)cols;
    const float unit = (rh < bw) ? rh : bw;
    const float m_half = 0.5f * mortar_w * unit;
    const float b_span = (bevel_w > 1e-5f) ? (bevel_w * unit) : 1e-5f;
    const int has_warp = (warp_x != NULL && warp_y != NULL && warp_amp != 0.0f);

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        float v0 = (float)y * inv_h;
        size_t row_off = (size_t)y * (size_t)width;

        for (int x = 0; x < width; ++x) {
            size_t idx = row_off + (size_t)x;
            float u = (float)x * inv_w;
            float v = v0;

            if (has_warp) {
                u += (warp_x[idx] * 2.0f - 1.0f) * warp_amp;
                v += (warp_y[idx] * 2.0f - 1.0f) * warp_amp;
            }

            float vr = v * (float)rows;
            int32_t ir = fast_floor(vr);
            float lv = vr - (float)ir;
            int32_t row_idx = wrap_mod(ir, rows);

            float row_jit = (jitter > 0.0f)
                ? (hash_to_float01(hash2i(row_idx, 17, seed)) - 0.5f) * jitter
                : 0.0f;
            float u_shift = u * (float)cols + (float)row_idx * stagger + row_jit;
            int32_t ic = fast_floor(u_shift);
            float lu = u_shift - (float)ic;
            int32_t col_idx = wrap_mod(ic, cols);

            uint32_t bh = hash2i(col_idx, row_idx, seed ^ 0x517CC1B7u);
            float bid = hash_to_float01(bh);
            float brick_h_jit = 0.88f + 0.12f * hash_to_float01(bh ^ 0xA5A5A5A5u);

            /* Tile-space distance to nearest brick edge (uniform mortar width in X & Y) */
            float dx_tile = ((lu < 1.0f - lu) ? lu : (1.0f - lu)) * bw;
            float dy_tile = ((lv < 1.0f - lv) ? lv : (1.0f - lv)) * rh;
            float d_edge = (dx_tile < dy_tile) ? dx_tile : dy_tile;

            /* Subtle corner rounding inside bevel */
            float cx_dist = dx_tile - (m_half + b_span);
            float cy_dist = dy_tile - (m_half + b_span);
            if (cx_dist < 0.0f && cy_dist < 0.0f) {
                float corner_r = sqrtf(cx_dist * cx_dist + cy_dist * cy_dist);
                float d_corner = (m_half + b_span) - corner_r;
                if (d_corner < d_edge) d_edge = d_corner;
            }

            float mortar_aa = 0.35f * ((inv_w < inv_h) ? inv_w : inv_h);
            float mortar = 1.0f - smoothstepf(m_half - mortar_aa, m_half + mortar_aa, d_edge);
            float bev_t = smoothstepf(m_half, m_half + b_span, d_edge);
            /* Smooth dome-ish bevel curve */
            float profile = sqrtf(clamp01(bev_t));
            float h_val = profile * brick_h_jit;
            float bev_mask = clamp01((1.0f - mortar) * (1.0f - smoothstepf(m_half + b_span * 0.65f, m_half + b_span * 1.15f, d_edge)));

            if (out_height) out_height[idx] = h_val;
            if (out_mortar) out_mortar[idx] = mortar;
            if (out_bevel) out_bevel[idx] = bev_mask;
            if (out_brick_id) out_brick_id[idx] = bid;
            if (out_lu) out_lu[idx] = lu;
            if (out_lv) out_lv[idx] = lv;
        }
    }
}

/* ---------- Public API 7: Scharr 3x3 Heightmap -> Tangent-Space Normal Map ---------- */

void fn_height_to_normal(
    const float *height, uint8_t *out_rgb,
    int width, int height_px,
    float strength, int periodic, int flip_y
) {
    /*
     * Bedrock PBR (RTX & Vibrant Visuals) uses DirectX tangent-space normals:
     *   R (+X right) = -dH/dx
     *   G (-Y down)  = -dH/dy   (flip_y == 0, DirectX default)
     *   G (+Y up)    = +dH/dy   (flip_y != 0, OpenGL)
     *   B (+Z out)   = +1.0 -> normalized, flat surface = (128, 128, 255)
     *
     * Uses 3x3 Scharr operator (3, 10, 3) / 32 for rotational isotropy.
     */
    const float inv32 = 1.0f / 32.0f;
    const float y_sign = (flip_y != 0) ? 1.0f : -1.0f;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height_px; ++y) {
        int ym, yp;
        if (periodic) {
            ym = (y == 0) ? (height_px - 1) : (y - 1);
            yp = (y == height_px - 1) ? 0 : (y + 1);
        } else {
            ym = (y == 0) ? 0 : (y - 1);
            yp = (y == height_px - 1) ? (height_px - 1) : (y + 1);
        }

        const float *row_m = height + (size_t)ym * (size_t)width;
        const float *row_c = height + (size_t)y  * (size_t)width;
        const float *row_p = height + (size_t)yp * (size_t)width;
        uint8_t *dst = out_rgb + (size_t)y * (size_t)width * 3u;

        for (int x = 0; x < width; ++x) {
            int xm, xp;
            if (periodic) {
                xm = (x == 0) ? (width - 1) : (x - 1);
                xp = (x == width - 1) ? 0 : (x + 1);
            } else {
                xm = (x == 0) ? 0 : (x - 1);
                xp = (x == width - 1) ? (width - 1) : (x + 1);
            }

            float h_tl = row_m[xm], h_tc = row_m[x], h_tr = row_m[xp];
            float h_ml = row_c[xm],                  h_mr = row_c[xp];
            float h_bl = row_p[xm], h_bc = row_p[x], h_br = row_p[xp];

            float dx = (3.0f * (h_tr - h_tl) + 10.0f * (h_mr - h_ml) + 3.0f * (h_br - h_bl)) * inv32;
            float dy = (3.0f * (h_bl - h_tl) + 10.0f * (h_bc - h_tc) + 3.0f * (h_br - h_tr)) * inv32;

            float nx = -dx * strength;
            float ny = (y_sign * dy) * strength;
            float nz = 1.0f;

            float inv_len = 1.0f / sqrtf(nx * nx + ny * ny + nz * nz);
            nx *= inv_len;
            ny *= inv_len;
            nz *= inv_len;

            int r = (int)lroundf(nx * 127.5f + 127.5f);
            int g = (int)lroundf(ny * 127.5f + 127.5f);
            int b = (int)lroundf(nz * 127.5f + 127.5f);

            if (r < 0) r = 0; else if (r > 255) r = 255;
            if (g < 0) g = 0; else if (g > 255) g = 255;
            if (b < 128) b = 128; else if (b > 255) b = 255;

            dst[3 * x + 0] = (uint8_t)r;
            dst[3 * x + 1] = (uint8_t)g;
            dst[3 * x + 2] = (uint8_t)b;
        }
    }
}

/* ---------- Public API 8: Re-normalize tangent-space normal map ---------- */

void fn_renormalize_normal(
    const uint8_t *in_rgb, uint8_t *out_rgb,
    int width, int height_px
) {
    const float inv127_5 = 1.0f / 127.5f;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height_px; ++y) {
        const uint8_t *src = in_rgb  + (size_t)y * (size_t)width * 3u;
        uint8_t       *dst = out_rgb + (size_t)y * (size_t)width * 3u;
        for (int x = 0; x < width; ++x) {
            float nx = ((float)src[3 * x + 0] - 127.5f) * inv127_5;
            float ny = ((float)src[3 * x + 1] - 127.5f) * inv127_5;
            float nz = ((float)src[3 * x + 2] - 127.5f) * inv127_5;
            if (nz < 0.05f) nz = 0.05f;

            float len = sqrtf(nx * nx + ny * ny + nz * nz);
            if (len < 1e-6f) {
                dst[3 * x + 0] = 128;
                dst[3 * x + 1] = 128;
                dst[3 * x + 2] = 255;
            } else {
                float inv_l = 1.0f / len;
                int r = (int)lroundf((nx * inv_l) * 127.5f + 127.5f);
                int g = (int)lroundf((ny * inv_l) * 127.5f + 127.5f);
                int b = (int)lroundf((nz * inv_l) * 127.5f + 127.5f);
                if (r < 0) r = 0; else if (r > 255) r = 255;
                if (g < 0) g = 0; else if (g > 255) g = 255;
                if (b < 128) b = 128; else if (b > 255) b = 255;
                dst[3 * x + 0] = (uint8_t)r;
                dst[3 * x + 1] = (uint8_t)g;
                dst[3 * x + 2] = (uint8_t)b;
            }
        }
    }
}

/* ---------- Public API 9: L1-Cache LUT Color Ramp ---------- */

void fn_color_ramp(
    const float *field, uint8_t *out_rgb, int n_pixels,
    const float *stop_pos, const float *stop_rgb, int n_stops, int smooth
) {
    if (n_stops < 2 || n_pixels <= 0) return;

    uint8_t lut[2048][3];
    for (int i = 0; i < 2048; ++i) {
        float x = (float)i * (1.0f / 2047.0f);
        int k = 0;
        while (k < n_stops - 2 && x > stop_pos[k + 1]) {
            ++k;
        }
        float p0 = stop_pos[k];
        float p1 = stop_pos[k + 1];
        float denom = p1 - p0;
        float t = (denom > 1e-6f) ? clamp01((x - p0) / denom) : 0.0f;
        if (smooth) {
            t = t * t * (3.0f - 2.0f * t);
        }
        for (int c = 0; c < 3; ++c) {
            float v = stop_rgb[3 * k + c] + t * (stop_rgb[3 * (k + 1) + c] - stop_rgb[3 * k + c]);
            int iv = (int)lroundf(v);
            if (iv < 0) iv = 0; else if (iv > 255) iv = 255;
            lut[i][c] = (uint8_t)iv;
        }
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_pixels; ++i) {
        float x = clamp01(field[i]);
        int idx = (int)(x * 2047.0f + 0.5f);
        out_rgb[3 * i + 0] = lut[idx][0];
        out_rgb[3 * i + 1] = lut[idx][1];
        out_rgb[3 * i + 2] = lut[idx][2];
    }
}

/* ---------- Public API 10: O(1)-per-pixel Separable Box Blur ---------- */

void fn_box_blur_2d(
    const float *src, float *dst,
    int width, int height, int radius, int periodic
) {
    if (radius <= 0 || width <= 0 || height <= 0) {
        for (size_t i = 0; i < (size_t)width * (size_t)height; ++i) dst[i] = src[i];
        return;
    }
    if (radius >= width) radius = width - 1;
    if (radius >= height) radius = height - 1;

    float *tmp = (float *)malloc((size_t)width * (size_t)height * sizeof(float));
    if (!tmp) return;

    const float inv_k = 1.0f / (float)(2 * radius + 1);

    /* Horizontal pass */
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        const float *srow = src + (size_t)y * (size_t)width;
        float *trow = tmp + (size_t)y * (size_t)width;
        double acc = 0.0;
        for (int dx = -radius; dx <= radius; ++dx) {
            int sx = periodic ? wrap_mod(dx, width) : (dx < 0 ? 0 : (dx >= width ? width - 1 : dx));
            acc += (double)srow[sx];
        }
        trow[0] = (float)(acc * (double)inv_k);
        for (int x = 1; x < width; ++x) {
            int rem = x - 1 - radius;
            int add = x + radius;
            int sr = periodic ? wrap_mod(rem, width) : (rem < 0 ? 0 : (rem >= width ? width - 1 : rem));
            int sa = periodic ? wrap_mod(add, width) : (add < 0 ? 0 : (add >= width ? width - 1 : add));
            acc += (double)srow[sa] - (double)srow[sr];
            trow[x] = (float)(acc * (double)inv_k);
        }
    }

    /* Vertical pass */
    #pragma omp parallel for schedule(static)
    for (int x = 0; x < width; ++x) {
        double acc = 0.0;
        for (int dy = -radius; dy <= radius; ++dy) {
            int sy = periodic ? wrap_mod(dy, height) : (dy < 0 ? 0 : (dy >= height ? height - 1 : dy));
            acc += (double)tmp[(size_t)sy * (size_t)width + (size_t)x];
        }
        dst[x] = (float)(acc * (double)inv_k);
        for (int y = 1; y < height; ++y) {
            int rem = y - 1 - radius;
            int add = y + radius;
            int sr = periodic ? wrap_mod(rem, height) : (rem < 0 ? 0 : (rem >= height ? height - 1 : rem));
            int sa = periodic ? wrap_mod(add, height) : (add < 0 ? 0 : (add >= height ? height - 1 : add));
            acc += (double)tmp[(size_t)sa * (size_t)width + (size_t)x]
                 - (double)tmp[(size_t)sr * (size_t)width + (size_t)x];
            dst[(size_t)y * (size_t)width + (size_t)x] = (float)(acc * (double)inv_k);
        }
    }

    free(tmp);
}

/* ---------- Public API 11: Fused Cavity AO / Edge Catchlight ---------- */

void fn_apply_cavity_edge(
    const uint8_t *in_alb, uint8_t *out_alb,
    const float *height, const float *blur_fine, const float *blur_med,
    int n_pixels, int channels,
    float ao_strength, float edge_strength, int warm_shift
) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_pixels; ++i) {
        size_t off = (size_t)i * (size_t)channels;
        float r = (float)in_alb[off + 0];
        float g = (float)in_alb[off + 1];
        float b = (float)in_alb[off + 2];
        float h = height[i];

        if (ao_strength > 0.0f && blur_fine != NULL && blur_med != NULL) {
            float cf = clamp01((blur_fine[i] - h) * 4.5f);
            float cm = clamp01((blur_med[i] - h) * 3.0f);
            float cav = clamp01(0.55f * cf + 0.45f * cm);
            if (warm_shift) {
                r *= (1.0f - ao_strength * cav * 1.06f);
                g *= (1.0f - ao_strength * cav * 1.00f);
                b *= (1.0f - ao_strength * cav * 0.90f);
            } else {
                float f = 1.0f - ao_strength * cav;
                r *= f; g *= f; b *= f;
            }
        }

        if (edge_strength > 0.0f && blur_fine != NULL) {
            float convex = clamp01((h - blur_fine[i]) * 4.0f);
            float lift = edge_strength * convex;
            r = r + (255.0f - r) * (lift * 0.45f) + r * (lift * 0.35f);
            g = g + (255.0f - g) * (lift * 0.45f) + g * (lift * 0.35f);
            b = b + (255.0f - b) * (lift * 0.45f) + b * (lift * 0.35f);
        }

        int ir = (int)lroundf(r); if (ir < 0) ir = 0; else if (ir > 255) ir = 255;
        int ig = (int)lroundf(g); if (ig < 0) ig = 0; else if (ig > 255) ig = 255;
        int ib = (int)lroundf(b); if (ib < 0) ib = 0; else if (ib > 255) ib = 255;
        out_alb[off + 0] = (uint8_t)ir;
        out_alb[off + 1] = (uint8_t)ig;
        out_alb[off + 2] = (uint8_t)ib;
        if (channels == 4) {
            out_alb[off + 3] = in_alb[off + 3];
        }
    }
}

/* ---------- Public API 12: Single-Pass Vibrant Palette Harmonizer ---------- */

void fn_vibrant_harmonize(
    const uint8_t *in_alb, uint8_t *out_alb,
    int n_pixels, int channels,
    float saturation, float contrast, float brightness, float warmth
) {
    const float inv255 = 1.0f / 255.0f;
    const float w_r = 1.0f + warmth * 0.55f;
    const float w_b = 1.0f - warmth * 0.45f;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_pixels; ++i) {
        size_t off = (size_t)i * (size_t)channels;
        float r = (float)in_alb[off + 0] * inv255;
        float g = (float)in_alb[off + 1] * inv255;
        float b = (float)in_alb[off + 2] * inv255;

        float luma = 0.2126f * r + 0.7152f * g + 0.0722f * b;
        float cmax = (r > g) ? ((r > b) ? r : b) : ((g > b) ? g : b);
        float cmin = (r < g) ? ((r < b) ? r : b) : ((g < b) ? g : b);
        float sat_cur = (cmax > 1e-4f) ? ((cmax - cmin) / cmax) : 0.0f;
        float eff_sat = 1.0f + (saturation - 1.0f) * (1.0f - 0.45f * sat_cur);

        r = ((luma + (r - luma) * eff_sat - 0.5f) * contrast + 0.5f) * brightness;
        g = ((luma + (g - luma) * eff_sat - 0.5f) * contrast + 0.5f) * brightness;
        b = ((luma + (b - luma) * eff_sat - 0.5f) * contrast + 0.5f) * brightness;

        if (warmth != 0.0f) {
            r *= w_r;
            b *= w_b;
        }

        int ir = (int)lroundf(r * 255.0f); if (ir < 0) ir = 0; else if (ir > 255) ir = 255;
        int ig = (int)lroundf(g * 255.0f); if (ig < 0) ig = 0; else if (ig > 255) ig = 255;
        int ib = (int)lroundf(b * 255.0f); if (ib < 0) ib = 0; else if (ib > 255) ib = 255;
        out_alb[off + 0] = (uint8_t)ir;
        out_alb[off + 1] = (uint8_t)ig;
        out_alb[off + 2] = (uint8_t)ib;
        if (channels == 4) {
            out_alb[off + 3] = in_alb[off + 3];
        }
    }
}

/* ---------- Public API 13: Single-Pass MER / MERS Channel Packer ---------- */

void fn_pack_mer(
    const float *met, const float *emi, const float *rgh, const float *sub,
    uint8_t *out, int n_pixels, int enforce_mutex
) {
    if (sub == NULL) {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_pixels; ++i) {
            int m = (int)lroundf(clamp01(met[i]) * 255.0f);
            int e = (int)lroundf(clamp01(emi[i]) * 255.0f);
            int r = (int)lroundf(clamp01(rgh[i]) * 255.0f);
            out[3 * i + 0] = (uint8_t)m;
            out[3 * i + 1] = (uint8_t)e;
            out[3 * i + 2] = (uint8_t)r;
        }
    } else {
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < n_pixels; ++i) {
            float mv = clamp01(met[i]);
            float ev = clamp01(emi[i]);
            float rv = clamp01(rgh[i]);
            float sv = clamp01(sub[i]);
            if (enforce_mutex) {
                if (mv > sv) {
                    sv = 0.0f;
                } else if (sv > 0.0f) {
                    mv = 0.0f;
                }
            }
            out[4 * i + 0] = (uint8_t)lroundf(mv * 255.0f);
            out[4 * i + 1] = (uint8_t)lroundf(ev * 255.0f);
            out[4 * i + 2] = (uint8_t)lroundf(rv * 255.0f);
            out[4 * i + 3] = (uint8_t)lroundf(sv * 255.0f);
        }
    }
}

/* ---------- Public API 14: Single-Pass Micro-Detail Modulator ---------- */

void fn_apply_micro_detail(
    const uint8_t *in_alb, uint8_t *out_alb,
    const float *in_h, float *out_h,
    const float *speckle, const float *brush,
    int n_pixels, int channels,
    float speckle_amp, float brush_amp, float height_amp
) {
    const float s2 = 2.0f * speckle_amp;
    const float b2 = 2.0f * brush_amp;
    const float hs = 1.4f * height_amp;
    const float hb = 1.2f * height_amp;

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < n_pixels; ++i) {
        float ds = speckle[i] - 0.5f;
        float db = brush[i] - 0.5f;
        float factor = 1.0f + ds * s2 + db * b2;

        size_t off = (size_t)i * (size_t)channels;
        int ir = (int)lroundf((float)in_alb[off + 0] * factor);
        int ig = (int)lroundf((float)in_alb[off + 1] * factor);
        int ib = (int)lroundf((float)in_alb[off + 2] * factor);
        if (ir < 0) ir = 0; else if (ir > 255) ir = 255;
        if (ig < 0) ig = 0; else if (ig > 255) ig = 255;
        if (ib < 0) ib = 0; else if (ib > 255) ib = 255;
        out_alb[off + 0] = (uint8_t)ir;
        out_alb[off + 1] = (uint8_t)ig;
        out_alb[off + 2] = (uint8_t)ib;
        if (channels == 4) {
            out_alb[off + 3] = in_alb[off + 3];
        }

        if (in_h != NULL && out_h != NULL) {
            out_h[i] = clamp01(in_h[i] + ds * hs + db * hb);
        }
    }
}

