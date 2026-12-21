/* Auto-translated from OpenCL to CUDA (Mako kept intact). */
#ifndef YAPOCIS_CUDA_SHIMS_H
#define YAPOCIS_CUDA_SHIMS_H
#define __kernel __global__
#define __local  __shared__
#define __constant __constant__
// nvcc gets `uint` and M_PI from the host headers; NVRTC (the Rust runtime)
// has no host headers, so provide them here. Both are harmless under nvcc:
// a typedef may be repeated with the same type, and M_PI is guarded.
typedef unsigned int uint;
#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif
#define barrier(x) __syncthreads()
__device__ __forceinline__ int get_global_id_x(){return blockIdx.x*blockDim.x+threadIdx.x;}
__device__ __forceinline__ int get_global_id_y(){return blockIdx.y*blockDim.y+threadIdx.y;}
__device__ __forceinline__ int get_global_id_z(){return blockIdx.z*blockDim.z+threadIdx.z;}
#define get_global_id(N) ( (N)==0 ? get_global_id_x() : ( (N)==1 ? get_global_id_y() : get_global_id_z() ) )
// The launcher rounds the grid up to whole blocks, so threads can run past the
// end of the arrays. A kernel whose parameter list ends with GLOBAL_SIZE_PARAM
// is passed the real global size (see cu/kernel.py) and should start with
// RETURN_IF_OUTSIDE(get_global_id(0)).
#define GLOBAL_SIZE_PARAM , unsigned long long yapocis_global_size
#define RETURN_IF_OUTSIDE(i) if ((unsigned long long)(i) >= yapocis_global_size) return;
__device__ __forceinline__ int clampi(int v,int lo,int hi){return max(lo,min(hi,v));}
__device__ __forceinline__ float clampf(float v,float lo,float hi){return fminf(hi,fmaxf(lo,v));}
__device__ __forceinline__ float clamp(float v,float lo,float hi){return fminf(hi,fmaxf(lo,v));}
__device__ __forceinline__ float2 clamp(float2 v,float lo,float hi){return make_float2(clamp(v.x,lo,hi),clamp(v.y,lo,hi));}
__device__ __forceinline__ float3 clamp(float3 v,float lo,float hi){return make_float3(clamp(v.x,lo,hi),clamp(v.y,lo,hi),clamp(v.z,lo,hi));}
__device__ __forceinline__ float4 clamp(float4 v,float lo,float hi){return make_float4(clamp(v.x,lo,hi),clamp(v.y,lo,hi),clamp(v.z,lo,hi),clamp(v.w,lo,hi));}
template<typename V> __device__ __forceinline__ V  vload(int off, const void* base){return reinterpret_cast<const V*>(base)[off];}
template<typename V> __device__ __forceinline__ void vstore(V v, int off, void* base){reinterpret_cast<V*>(base)[off]=v;}
#define vload4(OFF,PTR)       vload<float4>((OFF),(const void*)(PTR))
#define vstore4(VAL,OFF,PTR)  vstore<float4>((VAL),(OFF),(void*)(PTR))

// Atomic operations (OpenCL to CUDA translation)
__device__ __forceinline__ int atomic_inc(int* addr) { return atomicAdd(addr, 1); }
__device__ __forceinline__ unsigned int atomic_inc(unsigned int* addr) { return atomicAdd(addr, 1u); }

// Math function mappings (OpenCL to CUDA)
__device__ __forceinline__ float atan2pi_scalar(float y, float x) { return atan2f(y, x) / M_PI; }
#define atan2pi atan2pi_scalar
#define sign(x) (((x) > 0) - ((x) < 0))
#define signf(x) (((x) > 0.0f) - ((x) < 0.0f))

// Vector math function overloads
__device__ __forceinline__ float2 sqrt(float2 a) { return make_float2(sqrtf(a.x), sqrtf(a.y)); }
__device__ __forceinline__ float3 sqrt(float3 a) { return make_float3(sqrtf(a.x), sqrtf(a.y), sqrtf(a.z)); }
__device__ __forceinline__ float4 sqrt(float4 a) { return make_float4(sqrtf(a.x), sqrtf(a.y), sqrtf(a.z), sqrtf(a.w)); }

__device__ __forceinline__ bool isnan(float2 a) { return isnan(a.x) || isnan(a.y); }
__device__ __forceinline__ bool isnan(float3 a) { return isnan(a.x) || isnan(a.y) || isnan(a.z); }
__device__ __forceinline__ bool isnan(float4 a) { return isnan(a.x) || isnan(a.y) || isnan(a.z) || isnan(a.w); }

__device__ __forceinline__ float2 atan2pi(float2 y, float2 x) { return make_float2(atan2pi_scalar(y.x, x.x), atan2pi_scalar(y.y, x.y)); }
__device__ __forceinline__ float3 atan2pi(float3 y, float3 x) { return make_float3(atan2pi_scalar(y.x, x.x), atan2pi_scalar(y.y, x.y), atan2pi_scalar(y.z, x.z)); }
__device__ __forceinline__ float4 atan2pi(float4 y, float4 x) { return make_float4(atan2pi_scalar(y.x, x.x), atan2pi_scalar(y.y, x.y), atan2pi_scalar(y.z, x.z), atan2pi_scalar(y.w, x.w)); }

// fract() - fractional part (OpenCL compatibility)
__device__ __forceinline__ float fract(float x, float* iptr) { *iptr = floorf(x); return x - *iptr; }
__device__ __forceinline__ float2 fract(float2 x, float2* iptr) {
    return make_float2(fract(x.x, &iptr->x), fract(x.y, &iptr->y));
}
__device__ __forceinline__ float3 fract(float3 x, float3* iptr) {
    return make_float3(fract(x.x, &iptr->x), fract(x.y, &iptr->y), fract(x.z, &iptr->z));
}
__device__ __forceinline__ float4 fract(float4 x, float4* iptr) {
    return make_float4(fract(x.x, &iptr->x), fract(x.y, &iptr->y), fract(x.z, &iptr->z), fract(x.w, &iptr->w));
}

// mix() - linear interpolation (OpenCL compatibility)
__device__ __forceinline__ float mix(float a, float b, float t) { return a + t * (b - a); }
__device__ __forceinline__ float2 mix(float2 a, float2 b, float t) {
    return make_float2(mix(a.x, b.x, t), mix(a.y, b.y, t));
}
__device__ __forceinline__ float3 mix(float3 a, float3 b, float t) {
    return make_float3(mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t));
}
__device__ __forceinline__ float4 mix(float4 a, float4 b, float t) {
    return make_float4(mix(a.x, b.x, t), mix(a.y, b.y, t), mix(a.z, b.z, t), mix(a.w, b.w, t));
}

// floor() for vectors
__device__ __forceinline__ float2 floor(float2 a) { return make_float2(floorf(a.x), floorf(a.y)); }
__device__ __forceinline__ float3 floor(float3 a) { return make_float3(floorf(a.x), floorf(a.y), floorf(a.z)); }
__device__ __forceinline__ float4 floor(float4 a) { return make_float4(floorf(a.x), floorf(a.y), floorf(a.z), floorf(a.w)); }

// fabs() for vectors
__device__ __forceinline__ float2 fabs(float2 a) { return make_float2(fabsf(a.x), fabsf(a.y)); }
__device__ __forceinline__ float3 fabs(float3 a) { return make_float3(fabsf(a.x), fabsf(a.y), fabsf(a.z)); }
__device__ __forceinline__ float4 fabs(float4 a) { return make_float4(fabsf(a.x), fabsf(a.y), fabsf(a.z), fabsf(a.w)); }

// OpenCL native_powr compatibility (fast power function)
#define native_powr(x, y) powf((x), (y))

#endif



// Define memory usage constants (empty for CUDA)
#define READONLY
#define READWRITE

// Vector type definitions
#define FLOAT float
#define FLOAT2 float2
#define FLOAT3 float3
#define FLOAT4 float4

// Vector constants
#define ZERO 0.0f
#define ZERO2 make_float2(ZERO,ZERO)
#define ZERO3 make_float3(ZERO,ZERO,ZERO)
#define ZERO4 make_float4(ZERO,ZERO,ZERO,ZERO)
#define ONE 1.0f
#define ONE2 make_float2(ONE,ONE)
#define ONE3 make_float3(ONE,ONE,ONE)
#define ONE4 make_float4(ONE,ONE,ONE,ONE)

// Scalar broadcast helpers
__device__ __forceinline__ float2 make_float2_broadcast(float x) { return make_float2(x, x); }
__device__ __forceinline__ float3 make_float3_broadcast(float x) { return make_float3(x, x, x); }
__device__ __forceinline__ float4 make_float4_broadcast(float x) { return make_float4(x, x, x, x); }

// Vector arithmetic operators
__device__ __forceinline__ float2 operator/(float a, float2 b) { return make_float2(a/b.x, a/b.y); }
__device__ __forceinline__ float3 operator/(float a, float3 b) { return make_float3(a/b.x, a/b.y, a/b.z); }
__device__ __forceinline__ float4 operator/(float a, float4 b) { return make_float4(a/b.x, a/b.y, a/b.z, a/b.w); }
__device__ __forceinline__ float2 operator/(float2 a, float b) { return make_float2(a.x/b, a.y/b); }
__device__ __forceinline__ float3 operator/(float3 a, float b) { return make_float3(a.x/b, a.y/b, a.z/b); }
__device__ __forceinline__ float4 operator/(float4 a, float b) { return make_float4(a.x/b, a.y/b, a.z/b, a.w/b); }

__device__ __forceinline__ float2 operator*(float a, float2 b) { return make_float2(a*b.x, a*b.y); }
__device__ __forceinline__ float3 operator*(float a, float3 b) { return make_float3(a*b.x, a*b.y, a*b.z); }
__device__ __forceinline__ float4 operator*(float a, float4 b) { return make_float4(a*b.x, a*b.y, a*b.z, a*b.w); }
__device__ __forceinline__ float2 operator*(float2 a, float b) { return make_float2(a.x*b, a.y*b); }
__device__ __forceinline__ float3 operator*(float3 a, float b) { return make_float3(a.x*b, a.y*b, a.z*b); }
__device__ __forceinline__ float4 operator*(float4 a, float b) { return make_float4(a.x*b, a.y*b, a.z*b, a.w*b); }

__device__ __forceinline__ float2 operator+(float2 a, float2 b) { return make_float2(a.x+b.x, a.y+b.y); }
__device__ __forceinline__ float3 operator+(float3 a, float3 b) { return make_float3(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ __forceinline__ float4 operator+(float4 a, float4 b) { return make_float4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w); }

__device__ __forceinline__ float2 operator-(float2 a, float2 b) { return make_float2(a.x-b.x, a.y-b.y); }
__device__ __forceinline__ float3 operator-(float3 a, float3 b) { return make_float3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ __forceinline__ float4 operator-(float4 a, float4 b) { return make_float4(a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w); }

__device__ __forceinline__ float2 operator*(float2 a, float2 b) { return make_float2(a.x*b.x, a.y*b.y); }
__device__ __forceinline__ float3 operator*(float3 a, float3 b) { return make_float3(a.x*b.x, a.y*b.y, a.z*b.z); }
__device__ __forceinline__ float4 operator*(float4 a, float4 b) { return make_float4(a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w); }

__device__ __forceinline__ float2 operator/(float2 a, float2 b) { return make_float2(a.x/b.x, a.y/b.y); }
__device__ __forceinline__ float3 operator/(float3 a, float3 b) { return make_float3(a.x/b.x, a.y/b.y, a.z/b.z); }
__device__ __forceinline__ float4 operator/(float4 a, float4 b) { return make_float4(a.x/b.x, a.y/b.y, a.z/b.z, a.w/b.w); }

// Compound assignment operators
__device__ __forceinline__ void operator+=(float2& a, float2 b) { a = a + b; }
__device__ __forceinline__ void operator+=(float3& a, float3 b) { a = a + b; }
__device__ __forceinline__ void operator+=(float4& a, float4 b) { a = a + b; }

__device__ __forceinline__ void operator-=(float2& a, float2 b) { a = a - b; }
__device__ __forceinline__ void operator-=(float3& a, float3 b) { a = a - b; }
__device__ __forceinline__ void operator-=(float4& a, float4 b) { a = a - b; }

__device__ __forceinline__ void operator*=(float2& a, float b) { a = a * b; }
__device__ __forceinline__ void operator*=(float3& a, float b) { a = a * b; }
__device__ __forceinline__ void operator*=(float4& a, float b) { a = a * b; }

__device__ __forceinline__ void operator/=(float2& a, float b) { a = a / b; }
__device__ __forceinline__ void operator/=(float3& a, float b) { a = a / b; }
__device__ __forceinline__ void operator/=(float4& a, float b) { a = a / b; }

__device__ __forceinline__ void operator/=(float2& a, float2 b) { a = a / b; }
__device__ __forceinline__ void operator/=(float3& a, float3 b) { a = a / b; }
__device__ __forceinline__ void operator/=(float4& a, float4 b) { a = a / b; }

// Integer vector arithmetic operators
__device__ __forceinline__ int2 operator+(int2 a, int2 b) { return make_int2(a.x+b.x, a.y+b.y); }
__device__ __forceinline__ int3 operator+(int3 a, int3 b) { return make_int3(a.x+b.x, a.y+b.y, a.z+b.z); }
__device__ __forceinline__ int4 operator+(int4 a, int4 b) { return make_int4(a.x+b.x, a.y+b.y, a.z+b.z, a.w+b.w); }

__device__ __forceinline__ int2 operator-(int2 a, int2 b) { return make_int2(a.x-b.x, a.y-b.y); }
__device__ __forceinline__ int3 operator-(int3 a, int3 b) { return make_int3(a.x-b.x, a.y-b.y, a.z-b.z); }
__device__ __forceinline__ int4 operator-(int4 a, int4 b) { return make_int4(a.x-b.x, a.y-b.y, a.z-b.z, a.w-b.w); }

__device__ __forceinline__ int2 operator*(int2 a, int2 b) { return make_int2(a.x*b.x, a.y*b.y); }
__device__ __forceinline__ int3 operator*(int3 a, int3 b) { return make_int3(a.x*b.x, a.y*b.y, a.z*b.z); }
__device__ __forceinline__ int4 operator*(int4 a, int4 b) { return make_int4(a.x*b.x, a.y*b.y, a.z*b.z, a.w*b.w); }

#define eps 1.0e-10f


// Standard colour spaces to and from sRGB-encoded RGB (CUDA): HLS, CIE L*a*b*,
// CIE L*u*v*, YCrCb, and the sRGB transfer curve. See docs/library/colorspace.md and
// kernels/ocl/colorspace.mako; the maths is in colorspace_math.mako.

#define CS_F3(x, y, z) make_float3((x), (y), (z))
#define CS_POW(x, y) powf((x), (y))
#define CS_CBRT(x) cbrtf(x)
#define CS_MAX(x, y) fmaxf((x), (y))
#define CS_MIN(x, y) fminf((x), (y))
#define CS_FLOOR(x) floorf(x)
#define CS_ABS(x) fabsf(x)
#define CS_INLINE static __device__ __inline__

// Colour space maths shared by the OpenCL, Metal and CUDA colorspace templates: the three
// copies of this file are identical (tests/lib/processing/test_colorspace.py checks).
// The including template defines CS_INLINE, CS_F3, CS_POW, CS_CBRT, CS_MAX, CS_MIN,
// CS_FLOOR and CS_ABS for its language. Scalars only, single precision throughout.

// ---- sRGB transfer curve (IEC 61966-2-1); negative values are treated as 0 ----

CS_INLINE float cs_srgb_decode(float v) {
    v = CS_MAX(v, 0.0f);
    return v <= 0.04045f ? v / 12.92f : CS_POW((v + 0.055f) / 1.055f, 2.4f);
}

CS_INLINE float cs_srgb_encode(float v) {
    v = CS_MAX(v, 0.0f);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * CS_POW(v, 0.416666667f) - 0.055f;
}

// ---- HLS: hue in turns [0, 1) from red through yellow and green, lightness, saturation ----

CS_INLINE float3 cs_rgb2hls(float r, float g, float b) {
    float mx = CS_MAX(r, CS_MAX(g, b));
    float mn = CS_MIN(r, CS_MIN(g, b));
    float sum = mx + mn;
    float d = mx - mn;
    float h = 0.0f;
    float s = 0.0f;
    if (d > 0.0f) {
        s = d / (sum <= 1.0f ? sum : 2.0f - sum);
        if (mx == r) {
            h = (g - b) / d;
        } else if (mx == g) {
            h = 2.0f + (b - r) / d;
        } else {
            h = 4.0f + (r - g) / d;
        }
        h = h / 6.0f;
        if (h < 0.0f) {
            h = h + 1.0f;
        }
        if (h >= 1.0f) {
            h = h - 1.0f;
        }
    }
    return CS_F3(h, 0.5f * sum, s);
}

// 1 at hue 0, falling to 0 between 1/6 and 1/3 of a turn, and back between 2/3 and 5/6.
CS_INLINE float cs_hue_ramp(float h) {
    float t = h - CS_FLOOR(h);
    return CS_MIN(CS_MAX(CS_ABS(t * 6.0f - 3.0f) - 1.0f, 0.0f), 1.0f);
}

CS_INLINE float3 cs_hls2rgb(float h, float l, float s) {
    float c = (1.0f - CS_ABS(2.0f * l - 1.0f)) * s;
    return CS_F3(l + c * (cs_hue_ramp(h) - 0.5f),
                 l + c * (cs_hue_ramp(h + 0.666666667f) - 0.5f),
                 l + c * (cs_hue_ramp(h + 0.333333333f) - 0.5f));
}

// ---- CIE XYZ (D65) to and from sRGB-encoded RGB ----

#define CS_XN 0.95047f
#define CS_YN 1.0000001f
#define CS_ZN 1.08883f
#define CS_INV_XN 1.05211106f
#define CS_INV_YN 0.9999999f
#define CS_INV_ZN 0.918417016f

CS_INLINE float3 cs_rgb2xyz(float r, float g, float b) {
    r = cs_srgb_decode(r);
    g = cs_srgb_decode(g);
    b = cs_srgb_decode(b);
    return CS_F3(0.4124564f * r + 0.3575761f * g + 0.1804375f * b,
                 0.2126729f * r + 0.7151522f * g + 0.0721750f * b,
                 0.0193339f * r + 0.1191920f * g + 0.9503041f * b);
}

CS_INLINE float3 cs_xyz2rgb(float x, float y, float z) {
    return CS_F3(cs_srgb_encode(3.24045484f * x - 1.53713885f * y - 0.498531547f * z),
                 cs_srgb_encode(-0.96926639f * x + 1.87601093f * y + 0.0415560823f * z),
                 cs_srgb_encode(0.0556434196f * x - 0.204025854f * y + 1.05722516f * z));
}

// ---- CIE L*a*b* and L*u*v* (D65): L 0-100 ----

#define CS_LAB_EPS 0.00885645168f    // 216/24389
#define CS_LAB_KAPPA 903.296296f     // 24389/27
#define CS_LAB_DELTA 0.206896552f    // 6/29, the cube root of CS_LAB_EPS
#define CS_UN 0.197839809f           // u', v' of the white point
#define CS_VN 0.468336313f

CS_INLINE float cs_lab_f(float t) {
    return t > CS_LAB_EPS ? CS_CBRT(t) : (CS_LAB_KAPPA * t + 16.0f) / 116.0f;
}

// L* from Y/Yn and f(Y/Yn). Below the knee 116 f - 16 is kappa t, written that way so that
// black is exactly 0.
CS_INLINE float cs_lab_l(float t, float f) {
    return t > CS_LAB_EPS ? 116.0f * f - 16.0f : CS_LAB_KAPPA * t;
}

// The inverse of cs_lab_f. `linear` is 116 f - 16 worked out without the cancellation.
CS_INLINE float cs_lab_finv(float f, float linear) {
    return f > CS_LAB_DELTA ? f * f * f : linear / CS_LAB_KAPPA;
}

CS_INLINE float3 cs_rgb2lab(float r, float g, float b) {
    float3 xyz = cs_rgb2xyz(r, g, b);
    float yr = xyz.y * CS_INV_YN;
    float fx = cs_lab_f(xyz.x * CS_INV_XN);
    float fy = cs_lab_f(yr);
    float fz = cs_lab_f(xyz.z * CS_INV_ZN);
    return CS_F3(cs_lab_l(yr, fy), 500.0f * (fx - fy), 200.0f * (fy - fz));
}

CS_INLINE float3 cs_lab2rgb(float l, float a, float b) {
    float fy = (l + 16.0f) / 116.0f;
    float fx = fy + a / 500.0f;
    float fz = fy - b / 200.0f;
    return cs_xyz2rgb(cs_lab_finv(fx, l + 0.232f * a) * CS_XN,
                      cs_lab_finv(fy, l) * CS_YN,
                      cs_lab_finv(fz, l - 0.58f * b) * CS_ZN);
}

CS_INLINE float3 cs_rgb2luv(float r, float g, float b) {
    float3 xyz = cs_rgb2xyz(r, g, b);
    float yr = xyz.y * CS_INV_YN;
    float l = cs_lab_l(yr, cs_lab_f(yr));
    float d = xyz.x + 15.0f * xyz.y + 3.0f * xyz.z;
    float u = 0.0f;
    float v = 0.0f;
    if (d > 0.0f) {
        u = 13.0f * l * (4.0f * xyz.x / d - CS_UN);
        v = 13.0f * l * (9.0f * xyz.y / d - CS_VN);
    }
    return CS_F3(l, u, v);
}

CS_INLINE float3 cs_luv2rgb(float l, float u, float v) {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    if (l > 0.0f) {
        float up = u / (13.0f * l) + CS_UN;
        float vp = v / (13.0f * l) + CS_VN;
        y = cs_lab_finv((l + 16.0f) / 116.0f, l) * CS_YN;
        if (vp != 0.0f) {
            x = y * 9.0f * up / (4.0f * vp);
            z = y * (12.0f - 3.0f * up - 20.0f * vp) / (4.0f * vp);
        }
    }
    return cs_xyz2rgb(x, y, z);
}

// ---- YCrCb: BT.601 luma and full-range chroma centred on 0.5 (JFIF), in the order Y, Cr, Cb ----

CS_INLINE float3 cs_rgb2ycrcb(float r, float g, float b) {
    float y = 0.299f * r + 0.587f * g + 0.114f * b;
    return CS_F3(y, (r - y) * 0.713266762f + 0.5f, (b - y) * 0.564334086f + 0.5f);
}

CS_INLINE float3 cs_ycrcb2rgb(float y, float cr, float cb) {
    cr = cr - 0.5f;
    cb = cb - 0.5f;
    return CS_F3(y + 1.402f * cr, y - 0.714136286f * cr - 0.344136286f * cb, y + 1.772f * cb);
}




extern "C" __kernel
void rgb2hls(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_rgb2hls(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void rgb2hls3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_rgb2hls(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void hls2rgb(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_hls2rgb(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void hls2rgb3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_hls2rgb(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void rgb2lab(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_rgb2lab(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void rgb2lab3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_rgb2lab(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void lab2rgb(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_lab2rgb(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void lab2rgb3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_lab2rgb(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void rgb2luv(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_rgb2luv(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void rgb2luv3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_rgb2luv(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void luv2rgb(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_luv2rgb(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void luv2rgb3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_luv2rgb(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void rgb2ycrcb(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_rgb2ycrcb(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void rgb2ycrcb3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_rgb2ycrcb(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void ycrcb2rgb(float *a0, float *a1, float *a2, float *o0, float *o1, float *o2 GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    float3 v = cs_ycrcb2rgb(a0[i], a1[i], a2[i]);
    o0[i] = v.x;
    o1[i] = v.y;
    o2[i] = v.z;
}

extern "C" __kernel
void ycrcb2rgb3(int depth, float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0) * depth;
    float3 v = cs_ycrcb2rgb(input[i], input[i+1], input[i+2]);
    output[i] = v.x;
    output[i+1] = v.y;
    output[i+2] = v.z;
    if (depth > 3) {
        output[i+3] = input[i+3];  // Copy alpha channel through
    }
}


extern "C" __kernel
void srgb_decode(float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    output[i] = cs_srgb_decode(input[i]);
}

extern "C" __kernel
void srgb_encode(float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0);
    output[i] = cs_srgb_encode(input[i]);
}
