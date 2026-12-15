#include <stdint.h>
#include <stddef.h>
#include <arm_neon.h>
#include <math.h>
#include <omp.h>

typedef float32x4_t (*exp_fn)(float32x4_t);
typedef void (*gemm_fn)(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);

// Right padding and per-token windows are encoded in the supplied mask. Inspect
// the union over the whole tile to trim only columns masked for every query.
static inline int any_true(const uint8_t *row, int n) {
    uint8x16_t v=vdupq_n_u8(0);
    int j=0;
    for (;j+16<=n;j+=16) v=vorrq_u8(v,vld1q_u8(row+j));
    if(vmaxvq_u8(v)) return 1;
    for(;j<n;j++) if(row[j]) return 1;
    return 0;
}

// As in CPU flash attention, normalize after accumulating values to avoid
// rounding each individual probability before the matrix product.
static inline float softmax_numerator(float *p, const uint8_t *mask, int n, exp_fn exp4) {
    float32x4_t max4=vdupq_n_f32(-INFINITY);
    int i=0;
    for(;i+4<=n;i+=4) {
        float32x4_t x=vld1q_f32(p+i);
        if (mask) {
            uint32_t bytes;__builtin_memcpy(&bytes,mask+i,sizeof(bytes));
            const uint32x4_t keep=vtstq_u32(vdupq_n_u32(bytes),(uint32x4_t){0xff,0xff00,0xff0000,0xff000000});
            x=vbslq_f32(keep,x,vdupq_n_f32(-INFINITY));vst1q_f32(p+i,x);
        }
        max4=vmaxq_f32(max4,x);
    }
    float mx=vmaxvq_f32(max4);
    for(;i<n;i++){if(mask && !mask[i])p[i]=-INFINITY;if(p[i]>mx)mx=p[i];}
    if(mx==-INFINITY){__builtin_memset(p,0,n*sizeof(float));return 0.f;}
    float32x4_t lo=vdupq_n_f32(0),hi=vdupq_n_f32(0);
    for(i=0;i+8<=n;i+=8){
        float32x4_t a=exp4(vld1q_f32(p+i)-mx), b=exp4(vld1q_f32(p+i+4)-mx);
        vst1q_f32(p+i,a);vst1q_f32(p+i+4,b);
        lo+=a;hi+=b;
    }
    float sum=vaddvq_f32(lo+hi);
    for(;i<n;i++){p[i]=expf(p[i]-mx);sum+=p[i];}
    return 1.f/sum;
}

void attention(const float *qkv, const uint8_t *mask, float *out, float *scratch,
               int batch, int n, int tile, int radius, long sb, long sr, int threads,
               gemm_fn gemm, exp_fn exp4) {
    const int tiles=(n+tile-1)/tile;
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int task=0;task<batch*tiles*6;task++) {
        const int b=task/(tiles*6), h=task%6, start=(task/6%tiles)*tile;
        const int rows=n-start<tile?n-start:tile;
        const uint8_t *m=mask?mask+b*sb+start*sr:NULL;
        int left=0,right=n;
        if(m && radius>0) {
            left=start<radius?0:start-radius;
            right=start+rows+radius<n?start+rows+radius:n;
            for(int i=0;i<rows;i++) {
                const uint8_t *r=m+i*sr;
                if(left && any_true(r,left))left=0;
                if(right<n && any_true(r+right,n-right))right=n;
            }
        }
        const int width=right-left;
        const float *x=qkv+(size_t)b*n*1152+h*64;
        float *p=scratch+(size_t)omp_get_thread_num()*tile*n;
        gemm(101,111,112,rows,width,64,0.125f,x+start*1152,1152,x+left*1152+384,1152,0.f,p,width);
        float inv[tile];
        for(int i=0;i<rows;i++)inv[i]=softmax_numerator(p+i*width,m?m+i*sr+left:NULL,width,exp4);
        float *dst=out+((size_t)b*n+start)*384+h*64;
        gemm(101,111,111,rows,64,width,1.f,p,width,x+left*1152+768,1152,0.f,dst,384);
        for(int i=0;i<rows;i++,dst+=384)
            for(int j=0;j<64;j+=4)vst1q_f32(dst+j,vld1q_f32(dst+j)*inv[i]);
    }
}
