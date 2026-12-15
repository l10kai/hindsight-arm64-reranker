#include <arm_neon.h>
#include <stddef.h>

// Fresh [batch, length, 3, 6, 64] projection; Q and K only. Match the
// two separate products in ModernBERT (compile with -ffp-contract=off).
void rotary(float *restrict qkv, const float *restrict cos, const float *restrict sin,
            size_t rows, size_t table_rows) {
    #pragma omp parallel for schedule(static) if(rows >= 128)
    for (size_t row = 0; row < rows; ++row) {
        const size_t offset = (row % table_rows) * 64;
        float *dst = qkv + row * 1152;
        for (int head = 0; head < 12; ++head, dst += 64) {
            for (int i = 0; i < 32; i += 4) {
                const float32x4_t a = vld1q_f32(dst + i);
                const float32x4_t b = vld1q_f32(dst + i + 32);
                const float32x4_t x = a * vld1q_f32(cos + offset + i) - b * vld1q_f32(sin + offset + i);
                const float32x4_t y = b * vld1q_f32(cos + offset + i + 32) + a * vld1q_f32(sin + offset + i + 32);
                vst1q_f32(dst + i, x);
                vst1q_f32(dst + i + 32, y);
            }
        }
    }
}
