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

#ifndef YAPOCIS_CUDA_HELPERS_H
#define YAPOCIS_CUDA_HELPERS_H

/* Helpful macros and in-line functions */

// Address macros
#define ADDRESS(xx,yy) (((yy)*height)+(xx))

#define X(addr) ((addr)%height)
#define Y(addr) ((addr)/height)

#define SWAPINT(xxx,yyy) {int tmp = xxx; xxx=yyy; yyy=tmp;}
#define SWAPFLOAT(xxx,yyy) {float tmp = xxx; xxx=yyy; yyy=tmp;}

#define ABS(x) (((x) < 0) ? -(x) : (x))

#ifdef DXDY2
static __device__ __inline__ float dxdy2(float2 a, float2 b) {
    float2 dxdy =  (a-b)*(a-b);
    return dxdy.x + dxdy.y;
}
#endif

#ifdef DOT3
static __device__ __inline__ float dot3(float3 a, float3 b) {
   return (float) (a.x*b.x + a.y*b.y + a.z*b.z);
}
#endif

#ifdef VXM3
static __device__ __inline__ float3 vxm3(float3 v, float3 a, float3 b, float3 c) {
    float3 result = make_float3(dot3(v,a), dot3(v,b), dot3(v,c));
    return result;
}
#endif

#ifdef DEBUG
static __inline void p3(__constant char *s, float3 v) {
    printf("%s %.5f %.5f %.5f\n", s, v.x, v.y, v.z);
}

static __inline void p4(__constant char *s, float4 v) {
    printf("%s %.5f %.5f %.5f %.5f\n", s, v.x, v.y, v.z, v.w);
}
#endif

#define ANYISLESS(a,b) (a.x < b.x || a.y < b.y)
#define ANYISGTE(a,b) (a.x >= b.x || a.y >= b.y)

// Anti-aliasing helper functions
static __device__ __inline__ float smoothstep(float edge0, float edge1, float x) {
    float t = fminf(fmaxf((x - edge0) / (edge1 - edge0), 0.0f), 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// Note: mix() functions are defined in constants.mako

static __device__ __inline__ float dot(float2 a, float2 b) {
    return a.x * b.x + a.y * b.y;
}

static __device__ __inline__ float length(float2 v) {
    return sqrtf(v.x * v.x + v.y * v.y);
}


#endif


/* Multiple one-dimensional convolutions given names and kernels at compile time */


extern "C" __kernel
void hamming5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.035714287f;
       sum = sum + a[i+(-1)] * 0.24107143f;
       sum = sum + a[i+(0)] * 0.44642857f;
       sum = sum + a[i+(1)] * 0.24107143f;
       sum = sum + a[i+(2)] * 0.035714287f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hamming9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * 0.018181818f;
       sum = sum + a[i+(-3)] * 0.048802473f;
       sum = sum + a[i+(-2)] * 0.122727275f;
       sum = sum + a[i+(-1)] * 0.19665207f;
       sum = sum + a[i+(0)] * 0.22727273f;
       sum = sum + a[i+(1)] * 0.19665207f;
       sum = sum + a[i+(2)] * 0.122727275f;
       sum = sum + a[i+(3)] * 0.048802473f;
       sum = sum + a[i+(4)] * 0.018181818f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hamming13(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-6;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 6) &&  (i < right)) {
       sum = sum + a[i+(-6)] * 0.0121951215f;
       sum = sum + a[i+(-5)] * 0.021589682f;
       sum = sum + a[i+(-4)] * 0.047256097f;
       sum = sum + a[i+(-3)] * 0.08231708f;
       sum = sum + a[i+(-2)] * 0.11737805f;
       sum = sum + a[i+(-1)] * 0.14304446f;
       sum = sum + a[i+(0)] * 0.15243903f;
       sum = sum + a[i+(1)] * 0.14304446f;
       sum = sum + a[i+(2)] * 0.11737805f;
       sum = sum + a[i+(3)] * 0.08231708f;
       sum = sum + a[i+(4)] * 0.047256097f;
       sum = sum + a[i+(5)] * 0.021589682f;
       sum = sum + a[i+(6)] * 0.0121951215f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hamming17(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-8;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 8) &&  (i < right)) {
       sum = sum + a[i+(-8)] * 0.0091743115f;
       sum = sum + a[i+(-7)] * 0.013189841f;
       sum = sum + a[i+(-6)] * 0.0246251f;
       sum = sum + a[i+(-5)] * 0.041739177f;
       sum = sum + a[i+(-4)] * 0.061926607f;
       sum = sum + a[i+(-3)] * 0.08211403f;
       sum = sum + a[i+(-2)] * 0.09922811f;
       sum = sum + a[i+(-1)] * 0.11066337f;
       sum = sum + a[i+(0)] * 0.1146789f;
       sum = sum + a[i+(1)] * 0.11066337f;
       sum = sum + a[i+(2)] * 0.09922811f;
       sum = sum + a[i+(3)] * 0.08211403f;
       sum = sum + a[i+(4)] * 0.061926607f;
       sum = sum + a[i+(5)] * 0.041739177f;
       sum = sum + a[i+(6)] * 0.0246251f;
       sum = sum + a[i+(7)] * 0.013189841f;
       sum = sum + a[i+(8)] * 0.0091743115f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hamming25(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-12;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 12) &&  (i < right)) {
       sum = sum + a[i+(-12)] * 0.006134969f;
       sum = sum + a[i+(-11)] * 0.0073369723f;
       sum = sum + a[i+(-10)] * 0.010861067f;
       sum = sum + a[i+(-9)] * 0.016467093f;
       sum = sum + a[i+(-8)] * 0.023773005f;
       sum = sum + a[i+(-7)] * 0.032280922f;
       sum = sum + a[i+(-6)] * 0.041411042f;
       sum = sum + a[i+(-5)] * 0.050541162f;
       sum = sum + a[i+(-4)] * 0.05904908f;
       sum = sum + a[i+(-3)] * 0.066355f;
       sum = sum + a[i+(-2)] * 0.071961015f;
       sum = sum + a[i+(-1)] * 0.07548511f;
       sum = sum + a[i+(0)] * 0.07668712f;
       sum = sum + a[i+(1)] * 0.07548511f;
       sum = sum + a[i+(2)] * 0.071961015f;
       sum = sum + a[i+(3)] * 0.066355f;
       sum = sum + a[i+(4)] * 0.05904908f;
       sum = sum + a[i+(5)] * 0.050541162f;
       sum = sum + a[i+(6)] * 0.041411042f;
       sum = sum + a[i+(7)] * 0.032280922f;
       sum = sum + a[i+(8)] * 0.023773005f;
       sum = sum + a[i+(9)] * 0.016467093f;
       sum = sum + a[i+(10)] * 0.010861067f;
       sum = sum + a[i+(11)] * 0.0073369723f;
       sum = sum + a[i+(12)] * 0.006134969f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hann5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.0f;
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.5f;
       sum = sum + a[i+(1)] * 0.25f;
       sum = sum + a[i+(2)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hann9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * 0.0f;
       sum = sum + a[i+(-3)] * 0.036611654f;
       sum = sum + a[i+(-2)] * 0.125f;
       sum = sum + a[i+(-1)] * 0.21338835f;
       sum = sum + a[i+(0)] * 0.25f;
       sum = sum + a[i+(1)] * 0.21338835f;
       sum = sum + a[i+(2)] * 0.125f;
       sum = sum + a[i+(3)] * 0.036611654f;
       sum = sum + a[i+(4)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hann13(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-6;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 6) &&  (i < right)) {
       sum = sum + a[i+(-6)] * 0.0f;
       sum = sum + a[i+(-5)] * 0.01116455f;
       sum = sum + a[i+(-4)] * 0.041666668f;
       sum = sum + a[i+(-3)] * 0.083333336f;
       sum = sum + a[i+(-2)] * 0.125f;
       sum = sum + a[i+(-1)] * 0.15550211f;
       sum = sum + a[i+(0)] * 0.16666667f;
       sum = sum + a[i+(1)] * 0.15550211f;
       sum = sum + a[i+(2)] * 0.125f;
       sum = sum + a[i+(3)] * 0.083333336f;
       sum = sum + a[i+(4)] * 0.041666668f;
       sum = sum + a[i+(5)] * 0.01116455f;
       sum = sum + a[i+(6)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hann17(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-8;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 8) &&  (i < right)) {
       sum = sum + a[i+(-8)] * 0.0f;
       sum = sum + a[i+(-7)] * 0.004757529f;
       sum = sum + a[i+(-6)] * 0.018305827f;
       sum = sum + a[i+(-5)] * 0.038582284f;
       sum = sum + a[i+(-4)] * 0.0625f;
       sum = sum + a[i+(-3)] * 0.08641771f;
       sum = sum + a[i+(-2)] * 0.10669418f;
       sum = sum + a[i+(-1)] * 0.12024247f;
       sum = sum + a[i+(0)] * 0.125f;
       sum = sum + a[i+(1)] * 0.12024247f;
       sum = sum + a[i+(2)] * 0.10669418f;
       sum = sum + a[i+(3)] * 0.08641771f;
       sum = sum + a[i+(4)] * 0.0625f;
       sum = sum + a[i+(5)] * 0.038582284f;
       sum = sum + a[i+(6)] * 0.018305827f;
       sum = sum + a[i+(7)] * 0.004757529f;
       sum = sum + a[i+(8)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void hann25(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-12;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 12) &&  (i < right)) {
       sum = sum + a[i+(-12)] * 0.0f;
       sum = sum + a[i+(-11)] * 0.0014197573f;
       sum = sum + a[i+(-10)] * 0.005582275f;
       sum = sum + a[i+(-9)] * 0.012203884f;
       sum = sum + a[i+(-8)] * 0.020833334f;
       sum = sum + a[i+(-7)] * 0.03088254f;
       sum = sum + a[i+(-6)] * 0.041666668f;
       sum = sum + a[i+(-5)] * 0.052450795f;
       sum = sum + a[i+(-4)] * 0.0625f;
       sum = sum + a[i+(-3)] * 0.07112945f;
       sum = sum + a[i+(-2)] * 0.077751055f;
       sum = sum + a[i+(-1)] * 0.081913576f;
       sum = sum + a[i+(0)] * 0.083333336f;
       sum = sum + a[i+(1)] * 0.081913576f;
       sum = sum + a[i+(2)] * 0.077751055f;
       sum = sum + a[i+(3)] * 0.07112945f;
       sum = sum + a[i+(4)] * 0.0625f;
       sum = sum + a[i+(5)] * 0.052450795f;
       sum = sum + a[i+(6)] * 0.041666668f;
       sum = sum + a[i+(7)] * 0.03088254f;
       sum = sum + a[i+(8)] * 0.020833334f;
       sum = sum + a[i+(9)] * 0.012203884f;
       sum = sum + a[i+(10)] * 0.005582275f;
       sum = sum + a[i+(11)] * 0.0014197573f;
       sum = sum + a[i+(12)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void blackman7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * -5.5070587e-18f;
       sum = sum + a[i+(-2)] * 0.051587302f;
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.3968254f;
       sum = sum + a[i+(1)] * 0.25f;
       sum = sum + a[i+(2)] * 0.051587302f;
       sum = sum + a[i+(3)] * -5.5070587e-18f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void blackman11(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 5) &&  (i < right)) {
       sum = sum + a[i+(-5)] * -3.3042352e-18f;
       sum = sum + a[i+(-4)] * 0.009574491f;
       sum = sum + a[i+(-3)] * 0.047802415f;
       sum = sum + a[i+(-2)] * 0.12137789f;
       sum = sum + a[i+(-1)] * 0.20219758f;
       sum = sum + a[i+(0)] * 0.23809524f;
       sum = sum + a[i+(1)] * 0.20219758f;
       sum = sum + a[i+(2)] * 0.12137789f;
       sum = sum + a[i+(3)] * 0.047802415f;
       sum = sum + a[i+(4)] * 0.009574491f;
       sum = sum + a[i+(5)] * -3.3042352e-18f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void blackman15(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-7;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 7) &&  (i < right)) {
       sum = sum + a[i+(-7)] * -2.360168e-18f;
       sum = sum + a[i+(-6)] * 0.003298427f;
       sum = sum + a[i+(-5)] * 0.015383235f;
       sum = sum + a[i+(-4)] * 0.040248644f;
       sum = sum + a[i+(-3)] * 0.07809234f;
       sum = sum + a[i+(-2)] * 0.121418916f;
       sum = sum + a[i+(-1)] * 0.15652442f;
       sum = sum + a[i+(0)] * 0.17006803f;
       sum = sum + a[i+(1)] * 0.15652442f;
       sum = sum + a[i+(2)] * 0.121418916f;
       sum = sum + a[i+(3)] * 0.07809234f;
       sum = sum + a[i+(4)] * 0.040248644f;
       sum = sum + a[i+(5)] * 0.015383235f;
       sum = sum + a[i+(6)] * 0.003298427f;
       sum = sum + a[i+(7)] * -2.360168e-18f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void blackman21(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-10;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 10) &&  (i < right)) {
       sum = sum + a[i+(-10)] * -1.6521176e-18f;
       sum = sum + a[i+(-9)] * 0.0010944168f;
       sum = sum + a[i+(-8)] * 0.0047872453f;
       sum = sum + a[i+(-7)] * 0.012069764f;
       sum = sum + a[i+(-6)] * 0.023901207f;
       sum = sum + a[i+(-5)] * 0.04047619f;
       sum = sum + a[i+(-4)] * 0.060688946f;
       sum = sum + a[i+(-3)] * 0.0820442f;
       sum = sum + a[i+(-2)] * 0.10109879f;
       sum = sum + a[i+(-1)] * 0.11431543f;
       sum = sum + a[i+(0)] * 0.11904762f;
       sum = sum + a[i+(1)] * 0.11431543f;
       sum = sum + a[i+(2)] * 0.10109879f;
       sum = sum + a[i+(3)] * 0.0820442f;
       sum = sum + a[i+(4)] * 0.060688946f;
       sum = sum + a[i+(5)] * 0.04047619f;
       sum = sum + a[i+(6)] * 0.023901207f;
       sum = sum + a[i+(7)] * 0.012069764f;
       sum = sum + a[i+(8)] * 0.0047872453f;
       sum = sum + a[i+(9)] * 0.0010944168f;
       sum = sum + a[i+(10)] * -1.6521176e-18f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void bartlett5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.0f;
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.5f;
       sum = sum + a[i+(1)] * 0.25f;
       sum = sum + a[i+(2)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void bartlett9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * 0.0f;
       sum = sum + a[i+(-3)] * 0.0625f;
       sum = sum + a[i+(-2)] * 0.125f;
       sum = sum + a[i+(-1)] * 0.1875f;
       sum = sum + a[i+(0)] * 0.25f;
       sum = sum + a[i+(1)] * 0.1875f;
       sum = sum + a[i+(2)] * 0.125f;
       sum = sum + a[i+(3)] * 0.0625f;
       sum = sum + a[i+(4)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void bartlett13(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-6;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 6) &&  (i < right)) {
       sum = sum + a[i+(-6)] * 0.0f;
       sum = sum + a[i+(-5)] * 0.027777778f;
       sum = sum + a[i+(-4)] * 0.055555556f;
       sum = sum + a[i+(-3)] * 0.083333336f;
       sum = sum + a[i+(-2)] * 0.11111111f;
       sum = sum + a[i+(-1)] * 0.1388889f;
       sum = sum + a[i+(0)] * 0.16666667f;
       sum = sum + a[i+(1)] * 0.1388889f;
       sum = sum + a[i+(2)] * 0.11111111f;
       sum = sum + a[i+(3)] * 0.083333336f;
       sum = sum + a[i+(4)] * 0.055555556f;
       sum = sum + a[i+(5)] * 0.027777778f;
       sum = sum + a[i+(6)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void bartlett17(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-8;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 8) &&  (i < right)) {
       sum = sum + a[i+(-8)] * 0.0f;
       sum = sum + a[i+(-7)] * 0.015625f;
       sum = sum + a[i+(-6)] * 0.03125f;
       sum = sum + a[i+(-5)] * 0.046875f;
       sum = sum + a[i+(-4)] * 0.0625f;
       sum = sum + a[i+(-3)] * 0.078125f;
       sum = sum + a[i+(-2)] * 0.09375f;
       sum = sum + a[i+(-1)] * 0.109375f;
       sum = sum + a[i+(0)] * 0.125f;
       sum = sum + a[i+(1)] * 0.109375f;
       sum = sum + a[i+(2)] * 0.09375f;
       sum = sum + a[i+(3)] * 0.078125f;
       sum = sum + a[i+(4)] * 0.0625f;
       sum = sum + a[i+(5)] * 0.046875f;
       sum = sum + a[i+(6)] * 0.03125f;
       sum = sum + a[i+(7)] * 0.015625f;
       sum = sum + a[i+(8)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 0.33333334f;
       sum = sum + a[i+(0)] * 0.33333334f;
       sum = sum + a[i+(1)] * 0.33333334f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.2f;
       sum = sum + a[i+(-1)] * 0.2f;
       sum = sum + a[i+(0)] * 0.2f;
       sum = sum + a[i+(1)] * 0.2f;
       sum = sum + a[i+(2)] * 0.2f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * 0.14285715f;
       sum = sum + a[i+(-2)] * 0.14285715f;
       sum = sum + a[i+(-1)] * 0.14285715f;
       sum = sum + a[i+(0)] * 0.14285715f;
       sum = sum + a[i+(1)] * 0.14285715f;
       sum = sum + a[i+(2)] * 0.14285715f;
       sum = sum + a[i+(3)] * 0.14285715f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * 0.11111111f;
       sum = sum + a[i+(-3)] * 0.11111111f;
       sum = sum + a[i+(-2)] * 0.11111111f;
       sum = sum + a[i+(-1)] * 0.11111111f;
       sum = sum + a[i+(0)] * 0.11111111f;
       sum = sum + a[i+(1)] * 0.11111111f;
       sum = sum + a[i+(2)] * 0.11111111f;
       sum = sum + a[i+(3)] * 0.11111111f;
       sum = sum + a[i+(4)] * 0.11111111f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box11(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 5) &&  (i < right)) {
       sum = sum + a[i+(-5)] * 0.09090909f;
       sum = sum + a[i+(-4)] * 0.09090909f;
       sum = sum + a[i+(-3)] * 0.09090909f;
       sum = sum + a[i+(-2)] * 0.09090909f;
       sum = sum + a[i+(-1)] * 0.09090909f;
       sum = sum + a[i+(0)] * 0.09090909f;
       sum = sum + a[i+(1)] * 0.09090909f;
       sum = sum + a[i+(2)] * 0.09090909f;
       sum = sum + a[i+(3)] * 0.09090909f;
       sum = sum + a[i+(4)] * 0.09090909f;
       sum = sum + a[i+(5)] * 0.09090909f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box15(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-7;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 7) &&  (i < right)) {
       sum = sum + a[i+(-7)] * 0.06666667f;
       sum = sum + a[i+(-6)] * 0.06666667f;
       sum = sum + a[i+(-5)] * 0.06666667f;
       sum = sum + a[i+(-4)] * 0.06666667f;
       sum = sum + a[i+(-3)] * 0.06666667f;
       sum = sum + a[i+(-2)] * 0.06666667f;
       sum = sum + a[i+(-1)] * 0.06666667f;
       sum = sum + a[i+(0)] * 0.06666667f;
       sum = sum + a[i+(1)] * 0.06666667f;
       sum = sum + a[i+(2)] * 0.06666667f;
       sum = sum + a[i+(3)] * 0.06666667f;
       sum = sum + a[i+(4)] * 0.06666667f;
       sum = sum + a[i+(5)] * 0.06666667f;
       sum = sum + a[i+(6)] * 0.06666667f;
       sum = sum + a[i+(7)] * 0.06666667f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void box21(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-10;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 10) &&  (i < right)) {
       sum = sum + a[i+(-10)] * 0.04761905f;
       sum = sum + a[i+(-9)] * 0.04761905f;
       sum = sum + a[i+(-8)] * 0.04761905f;
       sum = sum + a[i+(-7)] * 0.04761905f;
       sum = sum + a[i+(-6)] * 0.04761905f;
       sum = sum + a[i+(-5)] * 0.04761905f;
       sum = sum + a[i+(-4)] * 0.04761905f;
       sum = sum + a[i+(-3)] * 0.04761905f;
       sum = sum + a[i+(-2)] * 0.04761905f;
       sum = sum + a[i+(-1)] * 0.04761905f;
       sum = sum + a[i+(0)] * 0.04761905f;
       sum = sum + a[i+(1)] * 0.04761905f;
       sum = sum + a[i+(2)] * 0.04761905f;
       sum = sum + a[i+(3)] * 0.04761905f;
       sum = sum + a[i+(4)] * 0.04761905f;
       sum = sum + a[i+(5)] * 0.04761905f;
       sum = sum + a[i+(6)] * 0.04761905f;
       sum = sum + a[i+(7)] * 0.04761905f;
       sum = sum + a[i+(8)] * 0.04761905f;
       sum = sum + a[i+(9)] * 0.04761905f;
       sum = sum + a[i+(10)] * 0.04761905f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void triangle3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 0.0f;
       sum = sum + a[i+(0)] * 1.0f;
       sum = sum + a[i+(1)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void triangle5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.0f;
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.5f;
       sum = sum + a[i+(1)] * 0.25f;
       sum = sum + a[i+(2)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void triangle7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * 0.0f;
       sum = sum + a[i+(-2)] * 0.11111111f;
       sum = sum + a[i+(-1)] * 0.22222222f;
       sum = sum + a[i+(0)] * 0.33333334f;
       sum = sum + a[i+(1)] * 0.22222222f;
       sum = sum + a[i+(2)] * 0.11111111f;
       sum = sum + a[i+(3)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void triangle9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * 0.0f;
       sum = sum + a[i+(-3)] * 0.0625f;
       sum = sum + a[i+(-2)] * 0.125f;
       sum = sum + a[i+(-1)] * 0.1875f;
       sum = sum + a[i+(0)] * 0.25f;
       sum = sum + a[i+(1)] * 0.1875f;
       sum = sum + a[i+(2)] * 0.125f;
       sum = sum + a[i+(3)] * 0.0625f;
       sum = sum + a[i+(4)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void triangle11(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 5) &&  (i < right)) {
       sum = sum + a[i+(-5)] * 0.0f;
       sum = sum + a[i+(-4)] * 0.04f;
       sum = sum + a[i+(-3)] * 0.08f;
       sum = sum + a[i+(-2)] * 0.12f;
       sum = sum + a[i+(-1)] * 0.16f;
       sum = sum + a[i+(0)] * 0.2f;
       sum = sum + a[i+(1)] * 0.16f;
       sum = sum + a[i+(2)] * 0.12f;
       sum = sum + a[i+(3)] * 0.08f;
       sum = sum + a[i+(4)] * 0.04f;
       sum = sum + a[i+(5)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void binomial3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.5f;
       sum = sum + a[i+(1)] * 0.25f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void binomial5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.0625f;
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.375f;
       sum = sum + a[i+(1)] * 0.25f;
       sum = sum + a[i+(2)] * 0.0625f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void binomial7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * 0.015625f;
       sum = sum + a[i+(-2)] * 0.09375f;
       sum = sum + a[i+(-1)] * 0.234375f;
       sum = sum + a[i+(0)] * 0.3125f;
       sum = sum + a[i+(1)] * 0.234375f;
       sum = sum + a[i+(2)] * 0.09375f;
       sum = sum + a[i+(3)] * 0.015625f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void binomial9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * 0.00390625f;
       sum = sum + a[i+(-3)] * 0.03125f;
       sum = sum + a[i+(-2)] * 0.109375f;
       sum = sum + a[i+(-1)] * 0.21875f;
       sum = sum + a[i+(0)] * 0.2734375f;
       sum = sum + a[i+(1)] * 0.21875f;
       sum = sum + a[i+(2)] * 0.109375f;
       sum = sum + a[i+(3)] * 0.03125f;
       sum = sum + a[i+(4)] * 0.00390625f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void deriv13(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -0.5f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 0.5f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void deriv15(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * 0.083333336f;
       sum = sum + a[i+(-1)] * -0.6666667f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 0.6666667f;
       sum = sum + a[i+(2)] * -0.083333336f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void deriv17(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * -0.016666668f;
       sum = sum + a[i+(-2)] * 0.15f;
       sum = sum + a[i+(-1)] * -0.75f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 0.75f;
       sum = sum + a[i+(2)] * -0.15f;
       sum = sum + a[i+(3)] * 0.016666668f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void deriv23(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 1.0f;
       sum = sum + a[i+(0)] * -2.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void deriv25(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * -0.083333336f;
       sum = sum + a[i+(-1)] * 1.3333334f;
       sum = sum + a[i+(0)] * -2.5f;
       sum = sum + a[i+(1)] * 1.3333334f;
       sum = sum + a[i+(2)] * -0.083333336f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void deriv27(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * 0.011111111f;
       sum = sum + a[i+(-2)] * -0.15f;
       sum = sum + a[i+(-1)] * 1.5f;
       sum = sum + a[i+(0)] * -2.7222223f;
       sum = sum + a[i+(1)] * 1.5f;
       sum = sum + a[i+(2)] * -0.15f;
       sum = sum + a[i+(3)] * 0.011111111f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void sobel3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void prewitt3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void sharpen3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 3.0f;
       sum = sum + a[i+(1)] * -1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void sharpen5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * -1.0f;
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 5.0f;
       sum = sum + a[i+(1)] * -1.0f;
       sum = sum + a[i+(2)] * -1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void unsharp3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -0.33333334f;
       sum = sum + a[i+(0)] * 1.6666666f;
       sum = sum + a[i+(1)] * -0.33333334f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void unsharp5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * -0.2f;
       sum = sum + a[i+(-1)] * -0.2f;
       sum = sum + a[i+(0)] * 1.8f;
       sum = sum + a[i+(1)] * -0.2f;
       sum = sum + a[i+(2)] * -0.2f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void unsharp7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * -0.14285715f;
       sum = sum + a[i+(-2)] * -0.14285715f;
       sum = sum + a[i+(-1)] * -0.14285715f;
       sum = sum + a[i+(0)] * 1.8571428f;
       sum = sum + a[i+(1)] * -0.14285715f;
       sum = sum + a[i+(2)] * -0.14285715f;
       sum = sum + a[i+(3)] * -0.14285715f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void dog5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * -0.25f;
       sum = sum + a[i+(-1)] * -0.25f;
       sum = sum + a[i+(0)] * 1.0f;
       sum = sum + a[i+(1)] * -0.25f;
       sum = sum + a[i+(2)] * -0.25f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void dog7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * -0.16666667f;
       sum = sum + a[i+(-2)] * -0.16666667f;
       sum = sum + a[i+(-1)] * -0.16666667f;
       sum = sum + a[i+(0)] * 1.0f;
       sum = sum + a[i+(1)] * -0.16666667f;
       sum = sum + a[i+(2)] * -0.16666667f;
       sum = sum + a[i+(3)] * -0.16666667f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void dog9(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 4) &&  (i < right)) {
       sum = sum + a[i+(-4)] * -0.125f;
       sum = sum + a[i+(-3)] * -0.125f;
       sum = sum + a[i+(-2)] * -0.125f;
       sum = sum + a[i+(-1)] * -0.125f;
       sum = sum + a[i+(0)] * 1.0f;
       sum = sum + a[i+(1)] * -0.125f;
       sum = sum + a[i+(2)] * -0.125f;
       sum = sum + a[i+(3)] * -0.125f;
       sum = sum + a[i+(4)] * -0.125f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void dog11(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 5) &&  (i < right)) {
       sum = sum + a[i+(-5)] * -0.1f;
       sum = sum + a[i+(-4)] * -0.1f;
       sum = sum + a[i+(-3)] * -0.1f;
       sum = sum + a[i+(-2)] * -0.1f;
       sum = sum + a[i+(-1)] * -0.1f;
       sum = sum + a[i+(0)] * 1.0f;
       sum = sum + a[i+(1)] * -0.1f;
       sum = sum + a[i+(2)] * -0.1f;
       sum = sum + a[i+(3)] * -0.1f;
       sum = sum + a[i+(4)] * -0.1f;
       sum = sum + a[i+(5)] * -0.1f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void edge3(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void edge5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * -1.0f;
       sum = sum + a[i+(-1)] * -0.5f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 0.5f;
       sum = sum + a[i+(2)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void savgol5(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 2) &&  (i < right)) {
       sum = sum + a[i+(-2)] * -0.06382979f;
       sum = sum + a[i+(-1)] * 0.25531915f;
       sum = sum + a[i+(0)] * 0.3617021f;
       sum = sum + a[i+(1)] * 0.25531915f;
       sum = sum + a[i+(2)] * -0.06382979f;
    }
    ret[i] = sum;
    return;
}

extern "C" __kernel
void savgol7(int width, float* a, float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
    if (i >= (size_t)width) return;
    sum = 0.0f;
    if ((i > 3) &&  (i < right)) {
       sum = sum + a[i+(-3)] * -0.06896552f;
       sum = sum + a[i+(-2)] * 0.10344828f;
       sum = sum + a[i+(-1)] * 0.20689656f;
       sum = sum + a[i+(0)] * 0.2413793f;
       sum = sum + a[i+(1)] * 0.20689656f;
       sum = sum + a[i+(2)] * 0.10344828f;
       sum = sum + a[i+(3)] * -0.06896552f;
    }
    ret[i] = sum;
    return;
}
