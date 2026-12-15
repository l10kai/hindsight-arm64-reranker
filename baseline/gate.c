#include <arm_neon.h>
#include <stddef.h>

/* glibc AArch64 vector ABI. The container provides libmvec, not the host. */
typedef float32x4_t (*tanh4_fn)(float32x4_t);

/* hs-rerank-1: 1152 activations followed by 1152 gates in each row. */
void gelu_gate(const float *restrict in, float *restrict out, size_t rows, tanh4_fn tanh4) {
    #pragma omp parallel for schedule(static) if(rows >= 64)
    for (size_t row = 0; row < rows; ++row) {
        const float *src = in + row * 2304;
        float *dst = out + row * 1152;
        for (int j = 0; j < 1152; j += 4) {
            float32x4_t x = vld1q_f32(src + j);
            float32x4_t cube = x * x * x;
            float32x4_t arg = 0.7978845608028654f * (x + 0.044715f * cube);
            float32x4_t activated = (x * 0.5f) * (1.0f + tanh4(arg));
            vst1q_f32(dst + j, activated * vld1q_f32(src + 1152 + j));
        }
    }
}
