#include <arm_neon.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

/* AArch64 + dotprod. Buffers are disjoint, with no extra alignment or padding
 * required of the caller. Only the column dimension of the result is tiled
 * exactly; the last activation panel can contain fewer than eight real rows. */
enum { MR = 8, NR = 12, MAX_ROWS = 256 };
enum { BAD_ARGUMENT = -1, NO_MEMORY = -2, NONFINITE = -3, OVERFLOW = -4 };

static inline int supported(int k, int n)
{
    return (k == 384 && (n == 384 || n == 1152 || n == 2304)) ||
           (k == 1152 && n == 384);
}

/* Transpose four rows of four 4-byte dots, without casting byte pointers to
 * wider pointer types. Each output vector holds the same K slice of 4 rows. */
static inline void interleave(int8_t *dst, int stride, int8x16_t a, int8x16_t b,
                              int8x16_t c, int8x16_t d)
{
    int32x4_t x = vreinterpretq_s32_s8(a), y = vreinterpretq_s32_s8(b);
    int32x4_t z = vreinterpretq_s32_s8(c), w = vreinterpretq_s32_s8(d);
    int64x2_t ab0 = vreinterpretq_s64_s32(vzip1q_s32(x, y));
    int64x2_t ab1 = vreinterpretq_s64_s32(vzip2q_s32(x, y));
    int64x2_t cd0 = vreinterpretq_s64_s32(vzip1q_s32(z, w));
    int64x2_t cd1 = vreinterpretq_s64_s32(vzip2q_s32(z, w));
    vst1q_s8(dst,              vreinterpretq_s8_s64(vzip1q_s64(ab0, cd0)));
    vst1q_s8(dst + stride,     vreinterpretq_s8_s64(vzip2q_s64(ab0, cd0)));
    vst1q_s8(dst + 2 * stride, vreinterpretq_s8_s64(vzip1q_s64(ab1, cd1)));
    vst1q_s8(dst + 3 * stride, vreinterpretq_s8_s64(vzip2q_s64(ab1, cd1)));
}

/* [n,k] -> [n/12,k/4,12,4]. Invalid arguments leave packed untouched. */
void pack_w(const int8_t *w, int8_t *packed, int k, int n)
{
    if (!w || !packed || !supported(k, n))
        return;
    for (int j = 0; j < n; j += NR) {
        for (int t = 0; t < k; t += 16) {
            for (int r = 0; r < NR; r += 4) {
                const int8_t *p = w + (j + r) * k + t;
                interleave(packed + j * k + t * NR + r * 4, 4 * NR,
                           vld1q_s8(p), vld1q_s8(p + k),
                           vld1q_s8(p + 2 * k), vld1q_s8(p + 3 * k));
            }
        }
    }
}

/* All supported row lengths are multiples of 16. FMAX and FMAXV propagate
 * NaNs (unlike FMAXNM), so this also checks the entire row for finiteness. */
static inline float absmax(const float *p, int len)
{
    float32x4_t a = vdupq_n_f32(0), b = a, c = a, d = a;
    for (int i = 0; i < len; i += 16) {
        a = vmaxq_f32(a, vabsq_f32(vld1q_f32(p + i)));
        b = vmaxq_f32(b, vabsq_f32(vld1q_f32(p + i + 4)));
        c = vmaxq_f32(c, vabsq_f32(vld1q_f32(p + i + 8)));
        d = vmaxq_f32(d, vabsq_f32(vld1q_f32(p + i + 12)));
    }
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d)));
}

static inline int8x16_t quant16(const float *p, float32x4_t scale)
{
    /* FDIV, not a rounded reciprocal times x: ties must round to even.
     * The scale floor is normal and the largest quotient is at most 127
     * plus FP32 roundoff, strictly below 127.5. Thus after FCVTNS the
     * [-127,127] clamp is already satisfied, even for FLT_MAX inputs. */
    int32x4_t a = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p), scale));
    int32x4_t b = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p + 4), scale));
    int32x4_t c = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p + 8), scale));
    int32x4_t d = vcvtnq_s32_f32(vdivq_f32(vld1q_f32(p + 12), scale));
    int16x8_t ab = vmovn_high_s32(vmovn_s32(a), b);
    int16x8_t cd = vmovn_high_s32(vmovn_s32(c), d);
    return vmovn_high_s16(vmovn_s16(ab), cd);
}

/* Build [k/4,8,4] directly from FP32. Missing rows reuse a valid source;
 * the store loop writes only real rows, even when m == 1. */
static inline int pack_x8(const float *x, int8_t *dst, float *scale, int rows, int k)
{
    const float *p[MR];
    for (int r = 0; r < rows; ++r) {
        p[r] = x + r * k;
        float a = absmax(p[r], k);
        if (!isfinite(a))
            return NONFINITE;
        scale[r] = (a < 1e-12f ? 1e-12f : a) / 127.0f;
    }
    for (int r = rows; r < MR; ++r) {
        p[r] = p[0];
        scale[r] = scale[0];
    }
    for (int r = 0; r < MR; r += 4) {
        float32x4_t a = vdupq_n_f32(scale[r]), b = vdupq_n_f32(scale[r + 1]);
        float32x4_t c = vdupq_n_f32(scale[r + 2]), d = vdupq_n_f32(scale[r + 3]);
        for (int t = 0; t < k; t += 16) {
            interleave(dst + t * MR + r * 4, 4 * MR,
                       quant16(p[r] + t, a), quant16(p[r + 1] + t, b),
                       quant16(p[r + 2] + t, c), quant16(p[r + 3] + t, d));
        }
    }
    return 0;
}

/* v8..v31: 8 rows x 3 groups of 4 columns. Each SDOT broadcasts one
 * 4-byte activation lane to four independent output channels. The bound
 * 1152 * 127 * 128 = 18,726,912 also covers weights containing -128. */
#define DOT(C, W, A, L) "sdot v" #C ".4s, v" #W ".16b, v" #A ".4b[" #L "]\n\t"
#define COL0(W, A, B) \
    DOT(8,W,A,0)  DOT(11,W,A,1) DOT(14,W,A,2) DOT(17,W,A,3) \
    DOT(20,W,B,0) DOT(23,W,B,1) DOT(26,W,B,2) DOT(29,W,B,3)
#define COL1(W, A, B) \
    DOT(9,W,A,0)  DOT(12,W,A,1) DOT(15,W,A,2) DOT(18,W,A,3) \
    DOT(21,W,B,0) DOT(24,W,B,1) DOT(27,W,B,2) DOT(30,W,B,3)
#define COL2(W, A, B) \
    DOT(10,W,A,0) DOT(13,W,A,1) DOT(16,W,A,2) DOT(19,W,A,3) \
    DOT(22,W,B,0) DOT(25,W,B,1) DOT(28,W,B,2) DOT(31,W,B,3)

#define ROWS(OP) \
    OP(8,9,10,0,0)   OP(11,12,13,0,1) OP(14,15,16,0,2) OP(17,18,19,0,3) \
    OP(20,21,22,1,0) OP(23,24,25,1,1) OP(26,27,28,1,2) OP(29,30,31,1,3)
#define ZERO(C) "movi v" #C ".4s, #0\n\t"
#define ZERO_ROW(X,Y,Z,S,L) ZERO(X) ZERO(Y) ZERO(Z)
#define CONVERT(C) "scvtf v" #C ".4s, v" #C ".4s\n\t"
#define CONVERT_ROW(X,Y,Z,S,L) CONVERT(X) CONVERT(Y) CONVERT(Z)
#define SCALE_X(C,S,L) "fmul v" #C ".4s, v" #C ".4s, v" #S ".s[" #L "]\n\t"
#define MUL_X_ROW(X,Y,Z,S,L) SCALE_X(X,S,L) SCALE_X(Y,S,L) SCALE_X(Z,S,L)
#define SCALE_W(C,S) "fmul v" #C ".4s, v" #C ".4s, v" #S ".4s\n\t"
#define MUL_W_ROW(X,Y,Z,S,L) SCALE_W(X,2) SCALE_W(Y,3) SCALE_W(Z,4)
#define STORE_ROW(X,Y,Z,S,L) \
    "stp q" #X ", q" #Y ", [%[out]]\n\t" \
    "str q" #Z ", [%[out], #32]\n\t" \
    "subs %w[h], %w[h], #1\n\t" \
    "b.eq 2f\n\t" \
    "add %[out], %[out], %[stride]\n\t"

static inline __attribute__((always_inline)) void tile(
    const int8_t *a, const int8_t *b, const float *xs, const float *ws,
    float *out, int h, int k, size_t stride)
{
    int loops = k / 16;
    /* For each 16 K values, ping-pong the A pairs (v0:v1, v2:v3) and
     * rotate 12 W vectors through v4..v7. Refill a pair only after its
     * last use. No speculative loads across the panel boundary. */
    __asm__ volatile(
        ROWS(ZERO_ROW)
        ".p2align 5\n\t"
        "1:\n\t"
        "ldp q0, q1, [%[a]]\n\t"
        "ldp q4, q5, [%[b]]\n\t"
        "ldp q6, q7, [%[b], #32]\n\t"
        COL0(4,0,1)
        "ldp q2, q3, [%[a], #32]\n\t"
        COL1(5,0,1)
        "ldp q4, q5, [%[b], #64]\n\t"
        COL2(6,0,1)
        COL0(7,2,3)
        "ldp q6, q7, [%[b], #96]\n\t"
        COL1(4,2,3)
        "ldp q0, q1, [%[a], #64]\n\t"
        COL2(5,2,3)
        "ldp q4, q5, [%[b], #128]\n\t"
        COL0(6,0,1)
        "ldp q2, q3, [%[a], #96]\n\t"
        COL1(7,0,1)
        "ldp q6, q7, [%[b], #160]\n\t"
        COL2(4,0,1)
        "add %[a], %[a], #128\n\t"
        COL0(5,2,3)
        "add %[b], %[b], #192\n\t"
        COL1(6,2,3)
        "subs %w[loops], %w[loops], #1\n\t"
        COL2(7,2,3)
        "b.ne 1b\n\t"
        "ldp q0, q1, [%[xs]]\n\t"
        "ldp q2, q3, [%[ws]]\n\t"
        "ldr q4, [%[ws], #32]\n\t"
        ROWS(CONVERT_ROW)
        ROWS(MUL_X_ROW)
        ROWS(MUL_W_ROW)
        ROWS(STORE_ROW)
        "2:\n\t"
        : [a] "+&r" (a), [b] "+&r" (b), [out] "+&r" (out),
          [loops] "+&r" (loops), [h] "+&r" (h)
        : [xs] "r" (xs), [ws] "r" (ws), [stride] "r" (stride)
        : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7",
          "v8", "v9", "v10", "v11", "v12", "v13", "v14", "v15",
          "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23",
          "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31");
}

/* Keep the packed activation block in L2. Reuse 18 or 27 KiB of weights
 * in L1 across its rows, consuming 4 or 2 adjacent tiles per A panel. */
static __attribute__((noinline)) void project(
    const int8_t *a, const int8_t *b, const float *xs, const float *ws,
    float *y, int rows, int k, int n)
{
    int nc = k == 384 ? 4 * NR : 2 * NR;
    for (int col = 0; col < n; col += nc) {
        for (int r = 0; r < rows; r += MR) {
            int h = rows - r < MR ? rows - r : MR;
            for (int j = col; j < col + nc; j += NR)
                tile(a + r * k, b + j * k, xs + r, ws + j,
                     y + r * n + j, h, k, (size_t)n * sizeof(float));
        }
    }
}

/* x[m,k], packed from pack_w, wscale[n], y[m,n], all contiguous.
 * On any error discard y: earlier blocks may already have been written. */
int linear(const float *x, const int8_t *packed, const float *wscale, float *y,
           int m, int k, int n)
{
    if (!x || !packed || !wscale || !y || m < 1 || !supported(k, n))
        return BAD_ARGUMENT;
    float max_w = absmax(wscale, n);
    if (!isfinite(max_w))
        return NONFINITE;

    int cap = k == 384 ? MAX_ROWS : 96;
    if (m < cap)
        cap = (m + MR - 1) & -MR;
    int8_t *a = aligned_alloc(64, (size_t)cap * k);
    if (!a)
        return NO_MEMORY;
    float scale[MAX_ROWS];
    uint8_t restore[MAX_ROWS];
    int status = 0;
    /* A factor of two covers rounding in conversion and both multiplies.
     * No extra output pass on ordinary model data. */
    double bound = 2.0 * k * 127 * 128 * max_w;
    while (m > 0) {
        int rows = m < cap ? m : cap;
        for (int r = 0; r < rows; r += MR) {
            int h = rows - r < MR ? rows - r : MR;
            status = pack_x8(x + r * k, a + r * k, scale + r, h, k);
            if (status)
                goto done;
        }
        for (int r = 0; r < rows; ++r) {
            /* An extreme row can overflow before multiplication by a tiny
             * channel scale. Move an exact power of two past that multiply.
             * Even the smallest nonzero FP32 channel scale then gives a
             * normal intermediate for any nonzero integer dot. */
            restore[r] = scale[r] > 0x1p102f;
            if (restore[r])
                scale[r] *= 0x1p-25f;
        }
        project(a, packed, scale, wscale, y, rows, k, n);
        for (int r = 0; r < rows; ++r) {
            if (!restore[r] && scale[r] * bound < FLT_MAX)
                continue;
            float *row = y + r * n;
            if (restore[r]) {
                for (int j = 0; j < n; j += 4)
                    vst1q_f32(row + j, vmulq_n_f32(vld1q_f32(row + j), 0x1p25f));
            }
            if (!isfinite(absmax(row, n))) {
                status = OVERFLOW;
                goto done;
            }
        }
        x += rows * k;
        y += rows * n;
        m -= rows;
    }
done:
    free(a);
    return status;
}
