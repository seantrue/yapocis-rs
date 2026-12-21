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


/* Separable convolution kernels for OpenCL, with kernel names and constants determined at compile time */

extern "C" __kernel
void gauss9(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(4*height) < i) && (i < (n-4*height))){
       // Horizontal convolution
		sum = sum + a[i+(-4*height)] * 0.00013383062461474178f;
		sum = sum + a[i+(-3*height)] * 0.004431861620031266f;
		sum = sum + a[i+(-2*height)] * 0.053991127420704416f;
		sum = sum + a[i+(-1*height)] * 0.24197144565660075f;
		sum = sum + a[i+(0*height)] * 0.39894346935609776f;
		sum = sum + a[i+(1*height)] * 0.24197144565660075f;
		sum = sum + a[i+(2*height)] * 0.053991127420704416f;
		sum = sum + a[i+(3*height)] * 0.004431861620031266f;
		sum = sum + a[i+(4*height)] * 0.00013383062461474178f;
    }
    if (vertical && (4 < i) && (i < (n-4))) {
       // Vertical convolution
		sum = sum + a[i+(-4)] * 0.00013383062461474178f;
		sum = sum + a[i+(-3)] * 0.004431861620031266f;
		sum = sum + a[i+(-2)] * 0.053991127420704416f;
		sum = sum + a[i+(-1)] * 0.24197144565660075f;
		sum = sum + a[i+(0)] * 0.39894346935609776f;
		sum = sum + a[i+(1)] * 0.24197144565660075f;
		sum = sum + a[i+(2)] * 0.053991127420704416f;
		sum = sum + a[i+(3)] * 0.004431861620031266f;
		sum = sum + a[i+(4)] * 0.00013383062461474178f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss9_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 4) && (x<height-4) && (y >= 4) && (y < width-4);
    //int inside = (((size_t)(4*height) < i) && (i < (n-4*height)));
    sum += inside ? a[i+(-4*height)] * 0.00013383062461474178f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.004431861620031266f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.053991127420704416f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.24197144565660075f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.39894346935609776f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.24197144565660075f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.053991127420704416f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.004431861620031266f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.00013383062461474178f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss9_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 4) && (x<height-4) && (y >= 4) && (y < width-4);
    //int inside = (4 < i) && (i < (n-4));
    sum +=  inside ?  a[i+(-4)] * 0.00013383062461474178f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.004431861620031266f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.053991127420704416f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.24197144565660075f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.39894346935609776f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.24197144565660075f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.053991127420704416f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.004431861620031266f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.00013383062461474178f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss13(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(6*height) < i) && (i < (n-6*height))){
       // Horizontal convolution
		sum = sum + a[i+(-6*height)] * 0.00022038039379869594f;
		sum = sum + a[i+(-5*height)] * 0.0018889806349479833f;
		sum = sum + a[i+(-4*height)] * 0.010955590095311843f;
		sum = sum + a[i+(-3*height)] * 0.04299300108511958f;
		sum = sum + a[i+(-2*height)] * 0.11415987029318388f;
		sum = sum + a[i+(-1*height)] * 0.20510813686914908f;
		sum = sum + a[i+(0*height)] * 0.24934808125697794f;
		sum = sum + a[i+(1*height)] * 0.20510813686914908f;
		sum = sum + a[i+(2*height)] * 0.11415987029318388f;
		sum = sum + a[i+(3*height)] * 0.04299300108511958f;
		sum = sum + a[i+(4*height)] * 0.010955590095311843f;
		sum = sum + a[i+(5*height)] * 0.0018889806349479833f;
		sum = sum + a[i+(6*height)] * 0.00022038039379869594f;
    }
    if (vertical && (6 < i) && (i < (n-6))) {
       // Vertical convolution
		sum = sum + a[i+(-6)] * 0.00022038039379869594f;
		sum = sum + a[i+(-5)] * 0.0018889806349479833f;
		sum = sum + a[i+(-4)] * 0.010955590095311843f;
		sum = sum + a[i+(-3)] * 0.04299300108511958f;
		sum = sum + a[i+(-2)] * 0.11415987029318388f;
		sum = sum + a[i+(-1)] * 0.20510813686914908f;
		sum = sum + a[i+(0)] * 0.24934808125697794f;
		sum = sum + a[i+(1)] * 0.20510813686914908f;
		sum = sum + a[i+(2)] * 0.11415987029318388f;
		sum = sum + a[i+(3)] * 0.04299300108511958f;
		sum = sum + a[i+(4)] * 0.010955590095311843f;
		sum = sum + a[i+(5)] * 0.0018889806349479833f;
		sum = sum + a[i+(6)] * 0.00022038039379869594f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss13_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 6) && (x<height-6) && (y >= 6) && (y < width-6);
    //int inside = (((size_t)(6*height) < i) && (i < (n-6*height)));
    sum += inside ? a[i+(-6*height)] * 0.00022038039379869594f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.0018889806349479833f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.010955590095311843f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.04299300108511958f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.11415987029318388f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.20510813686914908f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.24934808125697794f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.20510813686914908f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.11415987029318388f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.04299300108511958f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.010955590095311843f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.0018889806349479833f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.00022038039379869594f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss13_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 6) && (x<height-6) && (y >= 6) && (y < width-6);
    //int inside = (6 < i) && (i < (n-6));
    sum +=  inside ?  a[i+(-6)] * 0.00022038039379869594f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.0018889806349479833f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.010955590095311843f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.04299300108511958f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.11415987029318388f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.20510813686914908f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.24934808125697794f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.20510813686914908f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.11415987029318388f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.04299300108511958f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.010955590095311843f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.0018889806349479833f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.00022038039379869594f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss19(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(9*height) < i) && (i < (n-9*height))){
       // Horizontal convolution
		sum = sum + a[i+(-9*height)] * 0.0003227710854991425f;
		sum = sum + a[i+(-8*height)] * 0.0011807917046821662f;
		sum = sum + a[i+(-7*height)] * 0.0037083770547489477f;
		sum = sum + a[i+(-6*height)] * 0.009998305397878104f;
		sum = sum + a[i+(-5*height)] * 0.02314199695463347f;
		sum = sum + a[i+(-4*height)] * 0.045984046663448144f;
		sum = sum + a[i+(-3*height)] * 0.0784414229561743f;
		sum = sum + a[i+(-2*height)] * 0.1148723909594504f;
		sum = sum + a[i+(-1*height)] * 0.14441682038843295f;
		sum = sum + a[i+(0*height)] * 0.15586615367010456f;
		sum = sum + a[i+(1*height)] * 0.14441682038843295f;
		sum = sum + a[i+(2*height)] * 0.1148723909594504f;
		sum = sum + a[i+(3*height)] * 0.0784414229561743f;
		sum = sum + a[i+(4*height)] * 0.045984046663448144f;
		sum = sum + a[i+(5*height)] * 0.02314199695463347f;
		sum = sum + a[i+(6*height)] * 0.009998305397878104f;
		sum = sum + a[i+(7*height)] * 0.0037083770547489477f;
		sum = sum + a[i+(8*height)] * 0.0011807917046821662f;
		sum = sum + a[i+(9*height)] * 0.0003227710854991425f;
    }
    if (vertical && (9 < i) && (i < (n-9))) {
       // Vertical convolution
		sum = sum + a[i+(-9)] * 0.0003227710854991425f;
		sum = sum + a[i+(-8)] * 0.0011807917046821662f;
		sum = sum + a[i+(-7)] * 0.0037083770547489477f;
		sum = sum + a[i+(-6)] * 0.009998305397878104f;
		sum = sum + a[i+(-5)] * 0.02314199695463347f;
		sum = sum + a[i+(-4)] * 0.045984046663448144f;
		sum = sum + a[i+(-3)] * 0.0784414229561743f;
		sum = sum + a[i+(-2)] * 0.1148723909594504f;
		sum = sum + a[i+(-1)] * 0.14441682038843295f;
		sum = sum + a[i+(0)] * 0.15586615367010456f;
		sum = sum + a[i+(1)] * 0.14441682038843295f;
		sum = sum + a[i+(2)] * 0.1148723909594504f;
		sum = sum + a[i+(3)] * 0.0784414229561743f;
		sum = sum + a[i+(4)] * 0.045984046663448144f;
		sum = sum + a[i+(5)] * 0.02314199695463347f;
		sum = sum + a[i+(6)] * 0.009998305397878104f;
		sum = sum + a[i+(7)] * 0.0037083770547489477f;
		sum = sum + a[i+(8)] * 0.0011807917046821662f;
		sum = sum + a[i+(9)] * 0.0003227710854991425f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss19_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 9) && (x<height-9) && (y >= 9) && (y < width-9);
    //int inside = (((size_t)(9*height) < i) && (i < (n-9*height)));
    sum += inside ? a[i+(-9*height)] * 0.0003227710854991425f : 0.0f;
    sum += inside ? a[i+(-8*height)] * 0.0011807917046821662f : 0.0f;
    sum += inside ? a[i+(-7*height)] * 0.0037083770547489477f : 0.0f;
    sum += inside ? a[i+(-6*height)] * 0.009998305397878104f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.02314199695463347f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.045984046663448144f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.0784414229561743f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.1148723909594504f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.14441682038843295f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.15586615367010456f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.14441682038843295f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.1148723909594504f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.0784414229561743f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.045984046663448144f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.02314199695463347f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.009998305397878104f : 0.0f;
    sum += inside ? a[i+(7*height)] * 0.0037083770547489477f : 0.0f;
    sum += inside ? a[i+(8*height)] * 0.0011807917046821662f : 0.0f;
    sum += inside ? a[i+(9*height)] * 0.0003227710854991425f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss19_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 9) && (x<height-9) && (y >= 9) && (y < width-9);
    //int inside = (9 < i) && (i < (n-9));
    sum +=  inside ?  a[i+(-9)] * 0.0003227710854991425f : 0.0f;
    sum +=  inside ?  a[i+(-8)] * 0.0011807917046821662f : 0.0f;
    sum +=  inside ?  a[i+(-7)] * 0.0037083770547489477f : 0.0f;
    sum +=  inside ?  a[i+(-6)] * 0.009998305397878104f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.02314199695463347f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.045984046663448144f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.0784414229561743f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.1148723909594504f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.14441682038843295f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.15586615367010456f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.14441682038843295f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.1148723909594504f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.0784414229561743f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.045984046663448144f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.02314199695463347f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.009998305397878104f : 0.0f;
    sum +=  inside ?  a[i+(7)] * 0.0037083770547489477f : 0.0f;
    sum +=  inside ?  a[i+(8)] * 0.0011807917046821662f : 0.0f;
    sum +=  inside ?  a[i+(9)] * 0.0003227710854991425f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss27(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(13*height) < i) && (i < (n-13*height))){
       // Horizontal convolution
		sum = sum + a[i+(-13*height)] * 0.0006332859052814378f;
		sum = sum + a[i+(-12*height)] * 0.0013340571237718665f;
		sum = sum + a[i+(-11*height)] * 0.0026476651678995567f;
		sum = sum + a[i+(-10*height)] * 0.004950689961621483f;
		sum = sum + a[i+(-9*height)] * 0.008721324149676133f;
		sum = sum + a[i+(-8*height)] * 0.01447481957823061f;
		sum = sum + a[i+(-7*height)] * 0.022633823326070935f;
		sum = sum + a[i+(-6*height)] * 0.0333439246338091f;
		sum = sum + a[i+(-5*height)] * 0.04627959411715879f;
		sum = sum + a[i+(-4*height)] * 0.06051686179859002f;
		sum = sum + a[i+(-3*height)] * 0.0745550881457432f;
		sum = sum + a[i+(-2*height)] * 0.0865350818530791f;
		sum = sum + a[i+(-1*height)] * 0.09462832685372734f;
		sum = sum + a[i+(0*height)] * 0.09749091477068102f;
		sum = sum + a[i+(1*height)] * 0.09462832685372734f;
		sum = sum + a[i+(2*height)] * 0.0865350818530791f;
		sum = sum + a[i+(3*height)] * 0.0745550881457432f;
		sum = sum + a[i+(4*height)] * 0.06051686179859002f;
		sum = sum + a[i+(5*height)] * 0.04627959411715879f;
		sum = sum + a[i+(6*height)] * 0.0333439246338091f;
		sum = sum + a[i+(7*height)] * 0.022633823326070935f;
		sum = sum + a[i+(8*height)] * 0.01447481957823061f;
		sum = sum + a[i+(9*height)] * 0.008721324149676133f;
		sum = sum + a[i+(10*height)] * 0.004950689961621483f;
		sum = sum + a[i+(11*height)] * 0.0026476651678995567f;
		sum = sum + a[i+(12*height)] * 0.0013340571237718665f;
		sum = sum + a[i+(13*height)] * 0.0006332859052814378f;
    }
    if (vertical && (13 < i) && (i < (n-13))) {
       // Vertical convolution
		sum = sum + a[i+(-13)] * 0.0006332859052814378f;
		sum = sum + a[i+(-12)] * 0.0013340571237718665f;
		sum = sum + a[i+(-11)] * 0.0026476651678995567f;
		sum = sum + a[i+(-10)] * 0.004950689961621483f;
		sum = sum + a[i+(-9)] * 0.008721324149676133f;
		sum = sum + a[i+(-8)] * 0.01447481957823061f;
		sum = sum + a[i+(-7)] * 0.022633823326070935f;
		sum = sum + a[i+(-6)] * 0.0333439246338091f;
		sum = sum + a[i+(-5)] * 0.04627959411715879f;
		sum = sum + a[i+(-4)] * 0.06051686179859002f;
		sum = sum + a[i+(-3)] * 0.0745550881457432f;
		sum = sum + a[i+(-2)] * 0.0865350818530791f;
		sum = sum + a[i+(-1)] * 0.09462832685372734f;
		sum = sum + a[i+(0)] * 0.09749091477068102f;
		sum = sum + a[i+(1)] * 0.09462832685372734f;
		sum = sum + a[i+(2)] * 0.0865350818530791f;
		sum = sum + a[i+(3)] * 0.0745550881457432f;
		sum = sum + a[i+(4)] * 0.06051686179859002f;
		sum = sum + a[i+(5)] * 0.04627959411715879f;
		sum = sum + a[i+(6)] * 0.0333439246338091f;
		sum = sum + a[i+(7)] * 0.022633823326070935f;
		sum = sum + a[i+(8)] * 0.01447481957823061f;
		sum = sum + a[i+(9)] * 0.008721324149676133f;
		sum = sum + a[i+(10)] * 0.004950689961621483f;
		sum = sum + a[i+(11)] * 0.0026476651678995567f;
		sum = sum + a[i+(12)] * 0.0013340571237718665f;
		sum = sum + a[i+(13)] * 0.0006332859052814378f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss27_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 13) && (x<height-13) && (y >= 13) && (y < width-13);
    //int inside = (((size_t)(13*height) < i) && (i < (n-13*height)));
    sum += inside ? a[i+(-13*height)] * 0.0006332859052814378f : 0.0f;
    sum += inside ? a[i+(-12*height)] * 0.0013340571237718665f : 0.0f;
    sum += inside ? a[i+(-11*height)] * 0.0026476651678995567f : 0.0f;
    sum += inside ? a[i+(-10*height)] * 0.004950689961621483f : 0.0f;
    sum += inside ? a[i+(-9*height)] * 0.008721324149676133f : 0.0f;
    sum += inside ? a[i+(-8*height)] * 0.01447481957823061f : 0.0f;
    sum += inside ? a[i+(-7*height)] * 0.022633823326070935f : 0.0f;
    sum += inside ? a[i+(-6*height)] * 0.0333439246338091f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.04627959411715879f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.06051686179859002f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.0745550881457432f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.0865350818530791f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.09462832685372734f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.09749091477068102f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.09462832685372734f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.0865350818530791f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.0745550881457432f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.06051686179859002f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.04627959411715879f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.0333439246338091f : 0.0f;
    sum += inside ? a[i+(7*height)] * 0.022633823326070935f : 0.0f;
    sum += inside ? a[i+(8*height)] * 0.01447481957823061f : 0.0f;
    sum += inside ? a[i+(9*height)] * 0.008721324149676133f : 0.0f;
    sum += inside ? a[i+(10*height)] * 0.004950689961621483f : 0.0f;
    sum += inside ? a[i+(11*height)] * 0.0026476651678995567f : 0.0f;
    sum += inside ? a[i+(12*height)] * 0.0013340571237718665f : 0.0f;
    sum += inside ? a[i+(13*height)] * 0.0006332859052814378f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss27_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 13) && (x<height-13) && (y >= 13) && (y < width-13);
    //int inside = (13 < i) && (i < (n-13));
    sum +=  inside ?  a[i+(-13)] * 0.0006332859052814378f : 0.0f;
    sum +=  inside ?  a[i+(-12)] * 0.0013340571237718665f : 0.0f;
    sum +=  inside ?  a[i+(-11)] * 0.0026476651678995567f : 0.0f;
    sum +=  inside ?  a[i+(-10)] * 0.004950689961621483f : 0.0f;
    sum +=  inside ?  a[i+(-9)] * 0.008721324149676133f : 0.0f;
    sum +=  inside ?  a[i+(-8)] * 0.01447481957823061f : 0.0f;
    sum +=  inside ?  a[i+(-7)] * 0.022633823326070935f : 0.0f;
    sum +=  inside ?  a[i+(-6)] * 0.0333439246338091f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.04627959411715879f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.06051686179859002f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.0745550881457432f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.0865350818530791f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.09462832685372734f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.09749091477068102f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.09462832685372734f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.0865350818530791f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.0745550881457432f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.06051686179859002f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.04627959411715879f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.0333439246338091f : 0.0f;
    sum +=  inside ?  a[i+(7)] * 0.022633823326070935f : 0.0f;
    sum +=  inside ?  a[i+(8)] * 0.01447481957823061f : 0.0f;
    sum +=  inside ?  a[i+(9)] * 0.008721324149676133f : 0.0f;
    sum +=  inside ?  a[i+(10)] * 0.004950689961621483f : 0.0f;
    sum +=  inside ?  a[i+(11)] * 0.0026476651678995567f : 0.0f;
    sum +=  inside ?  a[i+(12)] * 0.0013340571237718665f : 0.0f;
    sum +=  inside ?  a[i+(13)] * 0.0006332859052814378f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss39(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(19*height) < i) && (i < (n-19*height))){
       // Horizontal convolution
		sum = sum + a[i+(-19*height)] * 0.000913119384660958f;
		sum = sum + a[i+(-18*height)] * 0.0014047341175216514f;
		sum = sum + a[i+(-17*height)] * 0.002111295354219901f;
		sum = sum + a[i+(-16*height)] * 0.003100217384617136f;
		sum = sum + a[i+(-15*height)] * 0.004447578233139086f;
		sum = sum + a[i+(-14*height)] * 0.00623366326536526f;
		sum = sum + a[i+(-13*height)] * 0.008535940410370202f;
		sum = sum + a[i+(-12*height)] * 0.011419516182950293f;
		sum = sum + a[i+(-11*height)] * 0.014925618183728262f;
		sum = sum + a[i+(-10*height)] * 0.019059225329222967f;
		sum = sum + a[i+(-9*height)] * 0.023777514497134777f;
		sum = sum + a[i+(-8*height)] * 0.028981172997560947f;
		sum = sum + a[i+(-7*height)] * 0.03451069910411127f;
		sum = sum + a[i+(-6*height)] * 0.04014947295048908f;
		sum = sum + a[i+(-5*height)] * 0.045634598474731086f;
		sum = sum + a[i+(-4*height)] * 0.05067536813549639f;
		sum = sum + a[i+(-3*height)] * 0.054977866789386806f;
		sum = sum + a[i+(-2*height)] * 0.05827296963061248f;
		sum = sum + a[i+(-1*height)] * 0.06034408551584046f;
		sum = sum + a[i+(0*height)] * 0.06105068811768207f;
		sum = sum + a[i+(1*height)] * 0.06034408551584046f;
		sum = sum + a[i+(2*height)] * 0.05827296963061248f;
		sum = sum + a[i+(3*height)] * 0.054977866789386806f;
		sum = sum + a[i+(4*height)] * 0.05067536813549639f;
		sum = sum + a[i+(5*height)] * 0.045634598474731086f;
		sum = sum + a[i+(6*height)] * 0.04014947295048908f;
		sum = sum + a[i+(7*height)] * 0.03451069910411127f;
		sum = sum + a[i+(8*height)] * 0.028981172997560947f;
		sum = sum + a[i+(9*height)] * 0.023777514497134777f;
		sum = sum + a[i+(10*height)] * 0.019059225329222967f;
		sum = sum + a[i+(11*height)] * 0.014925618183728262f;
		sum = sum + a[i+(12*height)] * 0.011419516182950293f;
		sum = sum + a[i+(13*height)] * 0.008535940410370202f;
		sum = sum + a[i+(14*height)] * 0.00623366326536526f;
		sum = sum + a[i+(15*height)] * 0.004447578233139086f;
		sum = sum + a[i+(16*height)] * 0.003100217384617136f;
		sum = sum + a[i+(17*height)] * 0.002111295354219901f;
		sum = sum + a[i+(18*height)] * 0.0014047341175216514f;
		sum = sum + a[i+(19*height)] * 0.000913119384660958f;
    }
    if (vertical && (19 < i) && (i < (n-19))) {
       // Vertical convolution
		sum = sum + a[i+(-19)] * 0.000913119384660958f;
		sum = sum + a[i+(-18)] * 0.0014047341175216514f;
		sum = sum + a[i+(-17)] * 0.002111295354219901f;
		sum = sum + a[i+(-16)] * 0.003100217384617136f;
		sum = sum + a[i+(-15)] * 0.004447578233139086f;
		sum = sum + a[i+(-14)] * 0.00623366326536526f;
		sum = sum + a[i+(-13)] * 0.008535940410370202f;
		sum = sum + a[i+(-12)] * 0.011419516182950293f;
		sum = sum + a[i+(-11)] * 0.014925618183728262f;
		sum = sum + a[i+(-10)] * 0.019059225329222967f;
		sum = sum + a[i+(-9)] * 0.023777514497134777f;
		sum = sum + a[i+(-8)] * 0.028981172997560947f;
		sum = sum + a[i+(-7)] * 0.03451069910411127f;
		sum = sum + a[i+(-6)] * 0.04014947295048908f;
		sum = sum + a[i+(-5)] * 0.045634598474731086f;
		sum = sum + a[i+(-4)] * 0.05067536813549639f;
		sum = sum + a[i+(-3)] * 0.054977866789386806f;
		sum = sum + a[i+(-2)] * 0.05827296963061248f;
		sum = sum + a[i+(-1)] * 0.06034408551584046f;
		sum = sum + a[i+(0)] * 0.06105068811768207f;
		sum = sum + a[i+(1)] * 0.06034408551584046f;
		sum = sum + a[i+(2)] * 0.05827296963061248f;
		sum = sum + a[i+(3)] * 0.054977866789386806f;
		sum = sum + a[i+(4)] * 0.05067536813549639f;
		sum = sum + a[i+(5)] * 0.045634598474731086f;
		sum = sum + a[i+(6)] * 0.04014947295048908f;
		sum = sum + a[i+(7)] * 0.03451069910411127f;
		sum = sum + a[i+(8)] * 0.028981172997560947f;
		sum = sum + a[i+(9)] * 0.023777514497134777f;
		sum = sum + a[i+(10)] * 0.019059225329222967f;
		sum = sum + a[i+(11)] * 0.014925618183728262f;
		sum = sum + a[i+(12)] * 0.011419516182950293f;
		sum = sum + a[i+(13)] * 0.008535940410370202f;
		sum = sum + a[i+(14)] * 0.00623366326536526f;
		sum = sum + a[i+(15)] * 0.004447578233139086f;
		sum = sum + a[i+(16)] * 0.003100217384617136f;
		sum = sum + a[i+(17)] * 0.002111295354219901f;
		sum = sum + a[i+(18)] * 0.0014047341175216514f;
		sum = sum + a[i+(19)] * 0.000913119384660958f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss39_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 19) && (x<height-19) && (y >= 19) && (y < width-19);
    //int inside = (((size_t)(19*height) < i) && (i < (n-19*height)));
    sum += inside ? a[i+(-19*height)] * 0.000913119384660958f : 0.0f;
    sum += inside ? a[i+(-18*height)] * 0.0014047341175216514f : 0.0f;
    sum += inside ? a[i+(-17*height)] * 0.002111295354219901f : 0.0f;
    sum += inside ? a[i+(-16*height)] * 0.003100217384617136f : 0.0f;
    sum += inside ? a[i+(-15*height)] * 0.004447578233139086f : 0.0f;
    sum += inside ? a[i+(-14*height)] * 0.00623366326536526f : 0.0f;
    sum += inside ? a[i+(-13*height)] * 0.008535940410370202f : 0.0f;
    sum += inside ? a[i+(-12*height)] * 0.011419516182950293f : 0.0f;
    sum += inside ? a[i+(-11*height)] * 0.014925618183728262f : 0.0f;
    sum += inside ? a[i+(-10*height)] * 0.019059225329222967f : 0.0f;
    sum += inside ? a[i+(-9*height)] * 0.023777514497134777f : 0.0f;
    sum += inside ? a[i+(-8*height)] * 0.028981172997560947f : 0.0f;
    sum += inside ? a[i+(-7*height)] * 0.03451069910411127f : 0.0f;
    sum += inside ? a[i+(-6*height)] * 0.04014947295048908f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.045634598474731086f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.05067536813549639f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.054977866789386806f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.05827296963061248f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.06034408551584046f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.06105068811768207f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.06034408551584046f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.05827296963061248f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.054977866789386806f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.05067536813549639f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.045634598474731086f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.04014947295048908f : 0.0f;
    sum += inside ? a[i+(7*height)] * 0.03451069910411127f : 0.0f;
    sum += inside ? a[i+(8*height)] * 0.028981172997560947f : 0.0f;
    sum += inside ? a[i+(9*height)] * 0.023777514497134777f : 0.0f;
    sum += inside ? a[i+(10*height)] * 0.019059225329222967f : 0.0f;
    sum += inside ? a[i+(11*height)] * 0.014925618183728262f : 0.0f;
    sum += inside ? a[i+(12*height)] * 0.011419516182950293f : 0.0f;
    sum += inside ? a[i+(13*height)] * 0.008535940410370202f : 0.0f;
    sum += inside ? a[i+(14*height)] * 0.00623366326536526f : 0.0f;
    sum += inside ? a[i+(15*height)] * 0.004447578233139086f : 0.0f;
    sum += inside ? a[i+(16*height)] * 0.003100217384617136f : 0.0f;
    sum += inside ? a[i+(17*height)] * 0.002111295354219901f : 0.0f;
    sum += inside ? a[i+(18*height)] * 0.0014047341175216514f : 0.0f;
    sum += inside ? a[i+(19*height)] * 0.000913119384660958f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss39_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 19) && (x<height-19) && (y >= 19) && (y < width-19);
    //int inside = (19 < i) && (i < (n-19));
    sum +=  inside ?  a[i+(-19)] * 0.000913119384660958f : 0.0f;
    sum +=  inside ?  a[i+(-18)] * 0.0014047341175216514f : 0.0f;
    sum +=  inside ?  a[i+(-17)] * 0.002111295354219901f : 0.0f;
    sum +=  inside ?  a[i+(-16)] * 0.003100217384617136f : 0.0f;
    sum +=  inside ?  a[i+(-15)] * 0.004447578233139086f : 0.0f;
    sum +=  inside ?  a[i+(-14)] * 0.00623366326536526f : 0.0f;
    sum +=  inside ?  a[i+(-13)] * 0.008535940410370202f : 0.0f;
    sum +=  inside ?  a[i+(-12)] * 0.011419516182950293f : 0.0f;
    sum +=  inside ?  a[i+(-11)] * 0.014925618183728262f : 0.0f;
    sum +=  inside ?  a[i+(-10)] * 0.019059225329222967f : 0.0f;
    sum +=  inside ?  a[i+(-9)] * 0.023777514497134777f : 0.0f;
    sum +=  inside ?  a[i+(-8)] * 0.028981172997560947f : 0.0f;
    sum +=  inside ?  a[i+(-7)] * 0.03451069910411127f : 0.0f;
    sum +=  inside ?  a[i+(-6)] * 0.04014947295048908f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.045634598474731086f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.05067536813549639f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.054977866789386806f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.05827296963061248f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.06034408551584046f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.06105068811768207f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.06034408551584046f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.05827296963061248f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.054977866789386806f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.05067536813549639f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.045634598474731086f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.04014947295048908f : 0.0f;
    sum +=  inside ?  a[i+(7)] * 0.03451069910411127f : 0.0f;
    sum +=  inside ?  a[i+(8)] * 0.028981172997560947f : 0.0f;
    sum +=  inside ?  a[i+(9)] * 0.023777514497134777f : 0.0f;
    sum +=  inside ?  a[i+(10)] * 0.019059225329222967f : 0.0f;
    sum +=  inside ?  a[i+(11)] * 0.014925618183728262f : 0.0f;
    sum +=  inside ?  a[i+(12)] * 0.011419516182950293f : 0.0f;
    sum +=  inside ?  a[i+(13)] * 0.008535940410370202f : 0.0f;
    sum +=  inside ?  a[i+(14)] * 0.00623366326536526f : 0.0f;
    sum +=  inside ?  a[i+(15)] * 0.004447578233139086f : 0.0f;
    sum +=  inside ?  a[i+(16)] * 0.003100217384617136f : 0.0f;
    sum +=  inside ?  a[i+(17)] * 0.002111295354219901f : 0.0f;
    sum +=  inside ?  a[i+(18)] * 0.0014047341175216514f : 0.0f;
    sum +=  inside ?  a[i+(19)] * 0.000913119384660958f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss59(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(29*height) < i) && (i < (n-29*height))){
       // Horizontal convolution
		sum = sum + a[i+(-29*height)] * 0.0008346624486312882f;
		sum = sum + a[i+(-28*height)] * 0.0010816396680817678f;
		sum = sum + a[i+(-27*height)] * 0.0013890070564446745f;
		sum = sum + a[i+(-26*height)] * 0.0017675691480281148f;
		sum = sum + a[i+(-25*height)] * 0.0022289405634180093f;
		sum = sum + a[i+(-24*height)] * 0.002785291653424543f;
		sum = sum + a[i+(-23*height)] * 0.0034489983162374906f;
		sum = sum + a[i+(-22*height)] * 0.004232192387321655f;
		sum = sum + a[i+(-21*height)] * 0.005146215110828653f;
		sum = sum + a[i+(-20*height)] * 0.006200983623439666f;
		sum = sum + a[i+(-19*height)] * 0.007404288765658636f;
		sum = sum + a[i+(-18*height)] * 0.00876105135186714f;
		sum = sum + a[i+(-17*height)] * 0.010272572586954246f;
		sum = sum + a[i+(-16*height)] * 0.011935821799531288f;
		sum = sum + a[i+(-15*height)] * 0.013742810195200031f;
		sum = sum + a[i+(-14*height)] * 0.015680102066087814f;
		sum = sum + a[i+(-13*height)] * 0.01772851409095386f;
		sum = sum + a[i+(-12*height)] * 0.019863048506856777f;
		sum = sum + a[i+(-11*height)] * 0.022053096819998785f;
		sum = sum + a[i+(-10*height)] * 0.024262937519266066f;
		sum = sum + a[i+(-9*height)] * 0.026452534545430947f;
		sum = sum + a[i+(-8*height)] * 0.028578624045773795f;
		sum = sum + a[i+(-7*height)] * 0.030596056558636356f;
		sum = sum + a[i+(-6*height)] * 0.032459341833099106f;
		sum = sum + a[i+(-5*height)] * 0.03412432572152615f;
		sum = sum + a[i+(-4*height)] * 0.03554991466461278f;
		sum = sum + a[i+(-3*height)] * 0.0366997546728828f;
		sum = sum + a[i+(-2*height)] * 0.03754376945906495f;
		sum = sum + a[i+(-1*height)] * 0.038059467033509466f;
		sum = sum + a[i+(0*height)] * 0.03823293557446616f;
		sum = sum + a[i+(1*height)] * 0.038059467033509466f;
		sum = sum + a[i+(2*height)] * 0.03754376945906495f;
		sum = sum + a[i+(3*height)] * 0.0366997546728828f;
		sum = sum + a[i+(4*height)] * 0.03554991466461278f;
		sum = sum + a[i+(5*height)] * 0.03412432572152615f;
		sum = sum + a[i+(6*height)] * 0.032459341833099106f;
		sum = sum + a[i+(7*height)] * 0.030596056558636356f;
		sum = sum + a[i+(8*height)] * 0.028578624045773795f;
		sum = sum + a[i+(9*height)] * 0.026452534545430947f;
		sum = sum + a[i+(10*height)] * 0.024262937519266066f;
		sum = sum + a[i+(11*height)] * 0.022053096819998785f;
		sum = sum + a[i+(12*height)] * 0.019863048506856777f;
		sum = sum + a[i+(13*height)] * 0.01772851409095386f;
		sum = sum + a[i+(14*height)] * 0.015680102066087814f;
		sum = sum + a[i+(15*height)] * 0.013742810195200031f;
		sum = sum + a[i+(16*height)] * 0.011935821799531288f;
		sum = sum + a[i+(17*height)] * 0.010272572586954246f;
		sum = sum + a[i+(18*height)] * 0.00876105135186714f;
		sum = sum + a[i+(19*height)] * 0.007404288765658636f;
		sum = sum + a[i+(20*height)] * 0.006200983623439666f;
		sum = sum + a[i+(21*height)] * 0.005146215110828653f;
		sum = sum + a[i+(22*height)] * 0.004232192387321655f;
		sum = sum + a[i+(23*height)] * 0.0034489983162374906f;
		sum = sum + a[i+(24*height)] * 0.002785291653424543f;
		sum = sum + a[i+(25*height)] * 0.0022289405634180093f;
		sum = sum + a[i+(26*height)] * 0.0017675691480281148f;
		sum = sum + a[i+(27*height)] * 0.0013890070564446745f;
		sum = sum + a[i+(28*height)] * 0.0010816396680817678f;
		sum = sum + a[i+(29*height)] * 0.0008346624486312882f;
    }
    if (vertical && (29 < i) && (i < (n-29))) {
       // Vertical convolution
		sum = sum + a[i+(-29)] * 0.0008346624486312882f;
		sum = sum + a[i+(-28)] * 0.0010816396680817678f;
		sum = sum + a[i+(-27)] * 0.0013890070564446745f;
		sum = sum + a[i+(-26)] * 0.0017675691480281148f;
		sum = sum + a[i+(-25)] * 0.0022289405634180093f;
		sum = sum + a[i+(-24)] * 0.002785291653424543f;
		sum = sum + a[i+(-23)] * 0.0034489983162374906f;
		sum = sum + a[i+(-22)] * 0.004232192387321655f;
		sum = sum + a[i+(-21)] * 0.005146215110828653f;
		sum = sum + a[i+(-20)] * 0.006200983623439666f;
		sum = sum + a[i+(-19)] * 0.007404288765658636f;
		sum = sum + a[i+(-18)] * 0.00876105135186714f;
		sum = sum + a[i+(-17)] * 0.010272572586954246f;
		sum = sum + a[i+(-16)] * 0.011935821799531288f;
		sum = sum + a[i+(-15)] * 0.013742810195200031f;
		sum = sum + a[i+(-14)] * 0.015680102066087814f;
		sum = sum + a[i+(-13)] * 0.01772851409095386f;
		sum = sum + a[i+(-12)] * 0.019863048506856777f;
		sum = sum + a[i+(-11)] * 0.022053096819998785f;
		sum = sum + a[i+(-10)] * 0.024262937519266066f;
		sum = sum + a[i+(-9)] * 0.026452534545430947f;
		sum = sum + a[i+(-8)] * 0.028578624045773795f;
		sum = sum + a[i+(-7)] * 0.030596056558636356f;
		sum = sum + a[i+(-6)] * 0.032459341833099106f;
		sum = sum + a[i+(-5)] * 0.03412432572152615f;
		sum = sum + a[i+(-4)] * 0.03554991466461278f;
		sum = sum + a[i+(-3)] * 0.0366997546728828f;
		sum = sum + a[i+(-2)] * 0.03754376945906495f;
		sum = sum + a[i+(-1)] * 0.038059467033509466f;
		sum = sum + a[i+(0)] * 0.03823293557446616f;
		sum = sum + a[i+(1)] * 0.038059467033509466f;
		sum = sum + a[i+(2)] * 0.03754376945906495f;
		sum = sum + a[i+(3)] * 0.0366997546728828f;
		sum = sum + a[i+(4)] * 0.03554991466461278f;
		sum = sum + a[i+(5)] * 0.03412432572152615f;
		sum = sum + a[i+(6)] * 0.032459341833099106f;
		sum = sum + a[i+(7)] * 0.030596056558636356f;
		sum = sum + a[i+(8)] * 0.028578624045773795f;
		sum = sum + a[i+(9)] * 0.026452534545430947f;
		sum = sum + a[i+(10)] * 0.024262937519266066f;
		sum = sum + a[i+(11)] * 0.022053096819998785f;
		sum = sum + a[i+(12)] * 0.019863048506856777f;
		sum = sum + a[i+(13)] * 0.01772851409095386f;
		sum = sum + a[i+(14)] * 0.015680102066087814f;
		sum = sum + a[i+(15)] * 0.013742810195200031f;
		sum = sum + a[i+(16)] * 0.011935821799531288f;
		sum = sum + a[i+(17)] * 0.010272572586954246f;
		sum = sum + a[i+(18)] * 0.00876105135186714f;
		sum = sum + a[i+(19)] * 0.007404288765658636f;
		sum = sum + a[i+(20)] * 0.006200983623439666f;
		sum = sum + a[i+(21)] * 0.005146215110828653f;
		sum = sum + a[i+(22)] * 0.004232192387321655f;
		sum = sum + a[i+(23)] * 0.0034489983162374906f;
		sum = sum + a[i+(24)] * 0.002785291653424543f;
		sum = sum + a[i+(25)] * 0.0022289405634180093f;
		sum = sum + a[i+(26)] * 0.0017675691480281148f;
		sum = sum + a[i+(27)] * 0.0013890070564446745f;
		sum = sum + a[i+(28)] * 0.0010816396680817678f;
		sum = sum + a[i+(29)] * 0.0008346624486312882f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss59_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 29) && (x<height-29) && (y >= 29) && (y < width-29);
    //int inside = (((size_t)(29*height) < i) && (i < (n-29*height)));
    sum += inside ? a[i+(-29*height)] * 0.0008346624486312882f : 0.0f;
    sum += inside ? a[i+(-28*height)] * 0.0010816396680817678f : 0.0f;
    sum += inside ? a[i+(-27*height)] * 0.0013890070564446745f : 0.0f;
    sum += inside ? a[i+(-26*height)] * 0.0017675691480281148f : 0.0f;
    sum += inside ? a[i+(-25*height)] * 0.0022289405634180093f : 0.0f;
    sum += inside ? a[i+(-24*height)] * 0.002785291653424543f : 0.0f;
    sum += inside ? a[i+(-23*height)] * 0.0034489983162374906f : 0.0f;
    sum += inside ? a[i+(-22*height)] * 0.004232192387321655f : 0.0f;
    sum += inside ? a[i+(-21*height)] * 0.005146215110828653f : 0.0f;
    sum += inside ? a[i+(-20*height)] * 0.006200983623439666f : 0.0f;
    sum += inside ? a[i+(-19*height)] * 0.007404288765658636f : 0.0f;
    sum += inside ? a[i+(-18*height)] * 0.00876105135186714f : 0.0f;
    sum += inside ? a[i+(-17*height)] * 0.010272572586954246f : 0.0f;
    sum += inside ? a[i+(-16*height)] * 0.011935821799531288f : 0.0f;
    sum += inside ? a[i+(-15*height)] * 0.013742810195200031f : 0.0f;
    sum += inside ? a[i+(-14*height)] * 0.015680102066087814f : 0.0f;
    sum += inside ? a[i+(-13*height)] * 0.01772851409095386f : 0.0f;
    sum += inside ? a[i+(-12*height)] * 0.019863048506856777f : 0.0f;
    sum += inside ? a[i+(-11*height)] * 0.022053096819998785f : 0.0f;
    sum += inside ? a[i+(-10*height)] * 0.024262937519266066f : 0.0f;
    sum += inside ? a[i+(-9*height)] * 0.026452534545430947f : 0.0f;
    sum += inside ? a[i+(-8*height)] * 0.028578624045773795f : 0.0f;
    sum += inside ? a[i+(-7*height)] * 0.030596056558636356f : 0.0f;
    sum += inside ? a[i+(-6*height)] * 0.032459341833099106f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.03412432572152615f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.03554991466461278f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.0366997546728828f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.03754376945906495f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.038059467033509466f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.03823293557446616f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.038059467033509466f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.03754376945906495f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.0366997546728828f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.03554991466461278f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.03412432572152615f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.032459341833099106f : 0.0f;
    sum += inside ? a[i+(7*height)] * 0.030596056558636356f : 0.0f;
    sum += inside ? a[i+(8*height)] * 0.028578624045773795f : 0.0f;
    sum += inside ? a[i+(9*height)] * 0.026452534545430947f : 0.0f;
    sum += inside ? a[i+(10*height)] * 0.024262937519266066f : 0.0f;
    sum += inside ? a[i+(11*height)] * 0.022053096819998785f : 0.0f;
    sum += inside ? a[i+(12*height)] * 0.019863048506856777f : 0.0f;
    sum += inside ? a[i+(13*height)] * 0.01772851409095386f : 0.0f;
    sum += inside ? a[i+(14*height)] * 0.015680102066087814f : 0.0f;
    sum += inside ? a[i+(15*height)] * 0.013742810195200031f : 0.0f;
    sum += inside ? a[i+(16*height)] * 0.011935821799531288f : 0.0f;
    sum += inside ? a[i+(17*height)] * 0.010272572586954246f : 0.0f;
    sum += inside ? a[i+(18*height)] * 0.00876105135186714f : 0.0f;
    sum += inside ? a[i+(19*height)] * 0.007404288765658636f : 0.0f;
    sum += inside ? a[i+(20*height)] * 0.006200983623439666f : 0.0f;
    sum += inside ? a[i+(21*height)] * 0.005146215110828653f : 0.0f;
    sum += inside ? a[i+(22*height)] * 0.004232192387321655f : 0.0f;
    sum += inside ? a[i+(23*height)] * 0.0034489983162374906f : 0.0f;
    sum += inside ? a[i+(24*height)] * 0.002785291653424543f : 0.0f;
    sum += inside ? a[i+(25*height)] * 0.0022289405634180093f : 0.0f;
    sum += inside ? a[i+(26*height)] * 0.0017675691480281148f : 0.0f;
    sum += inside ? a[i+(27*height)] * 0.0013890070564446745f : 0.0f;
    sum += inside ? a[i+(28*height)] * 0.0010816396680817678f : 0.0f;
    sum += inside ? a[i+(29*height)] * 0.0008346624486312882f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss59_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 29) && (x<height-29) && (y >= 29) && (y < width-29);
    //int inside = (29 < i) && (i < (n-29));
    sum +=  inside ?  a[i+(-29)] * 0.0008346624486312882f : 0.0f;
    sum +=  inside ?  a[i+(-28)] * 0.0010816396680817678f : 0.0f;
    sum +=  inside ?  a[i+(-27)] * 0.0013890070564446745f : 0.0f;
    sum +=  inside ?  a[i+(-26)] * 0.0017675691480281148f : 0.0f;
    sum +=  inside ?  a[i+(-25)] * 0.0022289405634180093f : 0.0f;
    sum +=  inside ?  a[i+(-24)] * 0.002785291653424543f : 0.0f;
    sum +=  inside ?  a[i+(-23)] * 0.0034489983162374906f : 0.0f;
    sum +=  inside ?  a[i+(-22)] * 0.004232192387321655f : 0.0f;
    sum +=  inside ?  a[i+(-21)] * 0.005146215110828653f : 0.0f;
    sum +=  inside ?  a[i+(-20)] * 0.006200983623439666f : 0.0f;
    sum +=  inside ?  a[i+(-19)] * 0.007404288765658636f : 0.0f;
    sum +=  inside ?  a[i+(-18)] * 0.00876105135186714f : 0.0f;
    sum +=  inside ?  a[i+(-17)] * 0.010272572586954246f : 0.0f;
    sum +=  inside ?  a[i+(-16)] * 0.011935821799531288f : 0.0f;
    sum +=  inside ?  a[i+(-15)] * 0.013742810195200031f : 0.0f;
    sum +=  inside ?  a[i+(-14)] * 0.015680102066087814f : 0.0f;
    sum +=  inside ?  a[i+(-13)] * 0.01772851409095386f : 0.0f;
    sum +=  inside ?  a[i+(-12)] * 0.019863048506856777f : 0.0f;
    sum +=  inside ?  a[i+(-11)] * 0.022053096819998785f : 0.0f;
    sum +=  inside ?  a[i+(-10)] * 0.024262937519266066f : 0.0f;
    sum +=  inside ?  a[i+(-9)] * 0.026452534545430947f : 0.0f;
    sum +=  inside ?  a[i+(-8)] * 0.028578624045773795f : 0.0f;
    sum +=  inside ?  a[i+(-7)] * 0.030596056558636356f : 0.0f;
    sum +=  inside ?  a[i+(-6)] * 0.032459341833099106f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.03412432572152615f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.03554991466461278f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.0366997546728828f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.03754376945906495f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.038059467033509466f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.03823293557446616f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.038059467033509466f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.03754376945906495f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.0366997546728828f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.03554991466461278f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.03412432572152615f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.032459341833099106f : 0.0f;
    sum +=  inside ?  a[i+(7)] * 0.030596056558636356f : 0.0f;
    sum +=  inside ?  a[i+(8)] * 0.028578624045773795f : 0.0f;
    sum +=  inside ?  a[i+(9)] * 0.026452534545430947f : 0.0f;
    sum +=  inside ?  a[i+(10)] * 0.024262937519266066f : 0.0f;
    sum +=  inside ?  a[i+(11)] * 0.022053096819998785f : 0.0f;
    sum +=  inside ?  a[i+(12)] * 0.019863048506856777f : 0.0f;
    sum +=  inside ?  a[i+(13)] * 0.01772851409095386f : 0.0f;
    sum +=  inside ?  a[i+(14)] * 0.015680102066087814f : 0.0f;
    sum +=  inside ?  a[i+(15)] * 0.013742810195200031f : 0.0f;
    sum +=  inside ?  a[i+(16)] * 0.011935821799531288f : 0.0f;
    sum +=  inside ?  a[i+(17)] * 0.010272572586954246f : 0.0f;
    sum +=  inside ?  a[i+(18)] * 0.00876105135186714f : 0.0f;
    sum +=  inside ?  a[i+(19)] * 0.007404288765658636f : 0.0f;
    sum +=  inside ?  a[i+(20)] * 0.006200983623439666f : 0.0f;
    sum +=  inside ?  a[i+(21)] * 0.005146215110828653f : 0.0f;
    sum +=  inside ?  a[i+(22)] * 0.004232192387321655f : 0.0f;
    sum +=  inside ?  a[i+(23)] * 0.0034489983162374906f : 0.0f;
    sum +=  inside ?  a[i+(24)] * 0.002785291653424543f : 0.0f;
    sum +=  inside ?  a[i+(25)] * 0.0022289405634180093f : 0.0f;
    sum +=  inside ?  a[i+(26)] * 0.0017675691480281148f : 0.0f;
    sum +=  inside ?  a[i+(27)] * 0.0013890070564446745f : 0.0f;
    sum +=  inside ?  a[i+(28)] * 0.0010816396680817678f : 0.0f;
    sum +=  inside ?  a[i+(29)] * 0.0008346624486312882f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss87(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(43*height) < i) && (i < (n-43*height))){
       // Horizontal convolution
		sum = sum + a[i+(-43*height)] * 0.0008993039625709468f;
		sum = sum + a[i+(-42*height)] * 0.0010458773907974057f;
		sum = sum + a[i+(-41*height)] * 0.001212026508650259f;
		sum = sum + a[i+(-40*height)] * 0.0013995890575663427f;
		sum = sum + a[i+(-39*height)] * 0.0016104455076356643f;
		sum = sum + a[i+(-38*height)] * 0.0018464969991795126f;
		sum = sum + a[i+(-37*height)] * 0.002109639528087963f;
		sum = sum + a[i+(-36*height)] * 0.0024017343985059617f;
		sum = sum + a[i+(-35*height)] * 0.0027245750690657517f;
		sum = sum + a[i+(-34*height)] * 0.0030798506326501626f;
		sum = sum + a[i+(-33*height)] * 0.003469106292374379f;
		sum = sum + a[i+(-32*height)] * 0.0038937013251737576f;
		sum = sum + a[i+(-31*height)] * 0.004354765155533271f;
		sum = sum + a[i+(-30*height)] * 0.00485315229137409f;
		sum = sum + a[i+(-29*height)] * 0.0053893969973359f;
		sum = sum + a[i+(-28*height)] * 0.00596366869272753f;
		sum = sum + a[i+(-27*height)] * 0.0065757291571481155f;
		sum = sum + a[i+(-26*height)] * 0.007224892701095954f;
		sum = sum + a[i+(-25*height)] * 0.007909990506887891f;
		sum = sum + a[i+(-24*height)] * 0.008629340362453617f;
		sum = sum + a[i+(-23*height)] * 0.009380722993261873f;
		sum = sum + a[i+(-22*height)] * 0.010161366142887922f;
		sum = sum + a[i+(-21*height)] * 0.010967937458754493f;
		sum = sum + a[i+(-20*height)] * 0.011796547105862186f;
		sum = sum + a[i+(-19*height)] * 0.01264276085878075f;
		sum = sum + a[i+(-18*height)] * 0.013501624213218474f;
		sum = sum + a[i+(-17*height)] * 0.014367697817081183f;
		sum = sum + a[i+(-16*height)] * 0.015235104252536422f;
		sum = sum + a[i+(-15*height)] * 0.016097585912073973f;
		sum = sum + a[i+(-14*height)] * 0.016948573410988158f;
		sum = sum + a[i+(-13*height)] * 0.017781263675176226f;
		sum = sum + a[i+(-12*height)] * 0.018588706546412734f;
		sum = sum + a[i+(-11*height)] * 0.0193638984674273f;
		sum = sum + a[i+(-10*height)] * 0.02009988155624177f;
		sum = sum + a[i+(-9*height)] * 0.020789846162928012f;
		sum = sum + a[i+(-8*height)] * 0.02142723483099038f;
		sum = sum + a[i+(-7*height)] * 0.02200584546748023f;
		sum = sum + a[i+(-6*height)] * 0.022519931466643595f;
		sum = sum + a[i+(-5*height)] * 0.022964296535426684f;
		sum = sum + a[i+(-4*height)] * 0.02333438203744017f;
		sum = sum + a[i+(-3*height)] * 0.023626344804671157f;
		sum = sum + a[i+(-2*height)] * 0.02383712356067809f;
		sum = sum + a[i+(-1*height)] * 0.023964492350286193f;
		sum = sum + a[i+(0*height)] * 0.024007099671875188f;
		sum = sum + a[i+(1*height)] * 0.023964492350286193f;
		sum = sum + a[i+(2*height)] * 0.02383712356067809f;
		sum = sum + a[i+(3*height)] * 0.023626344804671157f;
		sum = sum + a[i+(4*height)] * 0.02333438203744017f;
		sum = sum + a[i+(5*height)] * 0.022964296535426684f;
		sum = sum + a[i+(6*height)] * 0.022519931466643595f;
		sum = sum + a[i+(7*height)] * 0.02200584546748023f;
		sum = sum + a[i+(8*height)] * 0.02142723483099038f;
		sum = sum + a[i+(9*height)] * 0.020789846162928012f;
		sum = sum + a[i+(10*height)] * 0.02009988155624177f;
		sum = sum + a[i+(11*height)] * 0.0193638984674273f;
		sum = sum + a[i+(12*height)] * 0.018588706546412734f;
		sum = sum + a[i+(13*height)] * 0.017781263675176226f;
		sum = sum + a[i+(14*height)] * 0.016948573410988158f;
		sum = sum + a[i+(15*height)] * 0.016097585912073973f;
		sum = sum + a[i+(16*height)] * 0.015235104252536422f;
		sum = sum + a[i+(17*height)] * 0.014367697817081183f;
		sum = sum + a[i+(18*height)] * 0.013501624213218474f;
		sum = sum + a[i+(19*height)] * 0.01264276085878075f;
		sum = sum + a[i+(20*height)] * 0.011796547105862186f;
		sum = sum + a[i+(21*height)] * 0.010967937458754493f;
		sum = sum + a[i+(22*height)] * 0.010161366142887922f;
		sum = sum + a[i+(23*height)] * 0.009380722993261873f;
		sum = sum + a[i+(24*height)] * 0.008629340362453617f;
		sum = sum + a[i+(25*height)] * 0.007909990506887891f;
		sum = sum + a[i+(26*height)] * 0.007224892701095954f;
		sum = sum + a[i+(27*height)] * 0.0065757291571481155f;
		sum = sum + a[i+(28*height)] * 0.00596366869272753f;
		sum = sum + a[i+(29*height)] * 0.0053893969973359f;
		sum = sum + a[i+(30*height)] * 0.00485315229137409f;
		sum = sum + a[i+(31*height)] * 0.004354765155533271f;
		sum = sum + a[i+(32*height)] * 0.0038937013251737576f;
		sum = sum + a[i+(33*height)] * 0.003469106292374379f;
		sum = sum + a[i+(34*height)] * 0.0030798506326501626f;
		sum = sum + a[i+(35*height)] * 0.0027245750690657517f;
		sum = sum + a[i+(36*height)] * 0.0024017343985059617f;
		sum = sum + a[i+(37*height)] * 0.002109639528087963f;
		sum = sum + a[i+(38*height)] * 0.0018464969991795126f;
		sum = sum + a[i+(39*height)] * 0.0016104455076356643f;
		sum = sum + a[i+(40*height)] * 0.0013995890575663427f;
		sum = sum + a[i+(41*height)] * 0.001212026508650259f;
		sum = sum + a[i+(42*height)] * 0.0010458773907974057f;
		sum = sum + a[i+(43*height)] * 0.0008993039625709468f;
    }
    if (vertical && (43 < i) && (i < (n-43))) {
       // Vertical convolution
		sum = sum + a[i+(-43)] * 0.0008993039625709468f;
		sum = sum + a[i+(-42)] * 0.0010458773907974057f;
		sum = sum + a[i+(-41)] * 0.001212026508650259f;
		sum = sum + a[i+(-40)] * 0.0013995890575663427f;
		sum = sum + a[i+(-39)] * 0.0016104455076356643f;
		sum = sum + a[i+(-38)] * 0.0018464969991795126f;
		sum = sum + a[i+(-37)] * 0.002109639528087963f;
		sum = sum + a[i+(-36)] * 0.0024017343985059617f;
		sum = sum + a[i+(-35)] * 0.0027245750690657517f;
		sum = sum + a[i+(-34)] * 0.0030798506326501626f;
		sum = sum + a[i+(-33)] * 0.003469106292374379f;
		sum = sum + a[i+(-32)] * 0.0038937013251737576f;
		sum = sum + a[i+(-31)] * 0.004354765155533271f;
		sum = sum + a[i+(-30)] * 0.00485315229137409f;
		sum = sum + a[i+(-29)] * 0.0053893969973359f;
		sum = sum + a[i+(-28)] * 0.00596366869272753f;
		sum = sum + a[i+(-27)] * 0.0065757291571481155f;
		sum = sum + a[i+(-26)] * 0.007224892701095954f;
		sum = sum + a[i+(-25)] * 0.007909990506887891f;
		sum = sum + a[i+(-24)] * 0.008629340362453617f;
		sum = sum + a[i+(-23)] * 0.009380722993261873f;
		sum = sum + a[i+(-22)] * 0.010161366142887922f;
		sum = sum + a[i+(-21)] * 0.010967937458754493f;
		sum = sum + a[i+(-20)] * 0.011796547105862186f;
		sum = sum + a[i+(-19)] * 0.01264276085878075f;
		sum = sum + a[i+(-18)] * 0.013501624213218474f;
		sum = sum + a[i+(-17)] * 0.014367697817081183f;
		sum = sum + a[i+(-16)] * 0.015235104252536422f;
		sum = sum + a[i+(-15)] * 0.016097585912073973f;
		sum = sum + a[i+(-14)] * 0.016948573410988158f;
		sum = sum + a[i+(-13)] * 0.017781263675176226f;
		sum = sum + a[i+(-12)] * 0.018588706546412734f;
		sum = sum + a[i+(-11)] * 0.0193638984674273f;
		sum = sum + a[i+(-10)] * 0.02009988155624177f;
		sum = sum + a[i+(-9)] * 0.020789846162928012f;
		sum = sum + a[i+(-8)] * 0.02142723483099038f;
		sum = sum + a[i+(-7)] * 0.02200584546748023f;
		sum = sum + a[i+(-6)] * 0.022519931466643595f;
		sum = sum + a[i+(-5)] * 0.022964296535426684f;
		sum = sum + a[i+(-4)] * 0.02333438203744017f;
		sum = sum + a[i+(-3)] * 0.023626344804671157f;
		sum = sum + a[i+(-2)] * 0.02383712356067809f;
		sum = sum + a[i+(-1)] * 0.023964492350286193f;
		sum = sum + a[i+(0)] * 0.024007099671875188f;
		sum = sum + a[i+(1)] * 0.023964492350286193f;
		sum = sum + a[i+(2)] * 0.02383712356067809f;
		sum = sum + a[i+(3)] * 0.023626344804671157f;
		sum = sum + a[i+(4)] * 0.02333438203744017f;
		sum = sum + a[i+(5)] * 0.022964296535426684f;
		sum = sum + a[i+(6)] * 0.022519931466643595f;
		sum = sum + a[i+(7)] * 0.02200584546748023f;
		sum = sum + a[i+(8)] * 0.02142723483099038f;
		sum = sum + a[i+(9)] * 0.020789846162928012f;
		sum = sum + a[i+(10)] * 0.02009988155624177f;
		sum = sum + a[i+(11)] * 0.0193638984674273f;
		sum = sum + a[i+(12)] * 0.018588706546412734f;
		sum = sum + a[i+(13)] * 0.017781263675176226f;
		sum = sum + a[i+(14)] * 0.016948573410988158f;
		sum = sum + a[i+(15)] * 0.016097585912073973f;
		sum = sum + a[i+(16)] * 0.015235104252536422f;
		sum = sum + a[i+(17)] * 0.014367697817081183f;
		sum = sum + a[i+(18)] * 0.013501624213218474f;
		sum = sum + a[i+(19)] * 0.01264276085878075f;
		sum = sum + a[i+(20)] * 0.011796547105862186f;
		sum = sum + a[i+(21)] * 0.010967937458754493f;
		sum = sum + a[i+(22)] * 0.010161366142887922f;
		sum = sum + a[i+(23)] * 0.009380722993261873f;
		sum = sum + a[i+(24)] * 0.008629340362453617f;
		sum = sum + a[i+(25)] * 0.007909990506887891f;
		sum = sum + a[i+(26)] * 0.007224892701095954f;
		sum = sum + a[i+(27)] * 0.0065757291571481155f;
		sum = sum + a[i+(28)] * 0.00596366869272753f;
		sum = sum + a[i+(29)] * 0.0053893969973359f;
		sum = sum + a[i+(30)] * 0.00485315229137409f;
		sum = sum + a[i+(31)] * 0.004354765155533271f;
		sum = sum + a[i+(32)] * 0.0038937013251737576f;
		sum = sum + a[i+(33)] * 0.003469106292374379f;
		sum = sum + a[i+(34)] * 0.0030798506326501626f;
		sum = sum + a[i+(35)] * 0.0027245750690657517f;
		sum = sum + a[i+(36)] * 0.0024017343985059617f;
		sum = sum + a[i+(37)] * 0.002109639528087963f;
		sum = sum + a[i+(38)] * 0.0018464969991795126f;
		sum = sum + a[i+(39)] * 0.0016104455076356643f;
		sum = sum + a[i+(40)] * 0.0013995890575663427f;
		sum = sum + a[i+(41)] * 0.001212026508650259f;
		sum = sum + a[i+(42)] * 0.0010458773907974057f;
		sum = sum + a[i+(43)] * 0.0008993039625709468f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss87_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 43) && (x<height-43) && (y >= 43) && (y < width-43);
    //int inside = (((size_t)(43*height) < i) && (i < (n-43*height)));
    sum += inside ? a[i+(-43*height)] * 0.0008993039625709468f : 0.0f;
    sum += inside ? a[i+(-42*height)] * 0.0010458773907974057f : 0.0f;
    sum += inside ? a[i+(-41*height)] * 0.001212026508650259f : 0.0f;
    sum += inside ? a[i+(-40*height)] * 0.0013995890575663427f : 0.0f;
    sum += inside ? a[i+(-39*height)] * 0.0016104455076356643f : 0.0f;
    sum += inside ? a[i+(-38*height)] * 0.0018464969991795126f : 0.0f;
    sum += inside ? a[i+(-37*height)] * 0.002109639528087963f : 0.0f;
    sum += inside ? a[i+(-36*height)] * 0.0024017343985059617f : 0.0f;
    sum += inside ? a[i+(-35*height)] * 0.0027245750690657517f : 0.0f;
    sum += inside ? a[i+(-34*height)] * 0.0030798506326501626f : 0.0f;
    sum += inside ? a[i+(-33*height)] * 0.003469106292374379f : 0.0f;
    sum += inside ? a[i+(-32*height)] * 0.0038937013251737576f : 0.0f;
    sum += inside ? a[i+(-31*height)] * 0.004354765155533271f : 0.0f;
    sum += inside ? a[i+(-30*height)] * 0.00485315229137409f : 0.0f;
    sum += inside ? a[i+(-29*height)] * 0.0053893969973359f : 0.0f;
    sum += inside ? a[i+(-28*height)] * 0.00596366869272753f : 0.0f;
    sum += inside ? a[i+(-27*height)] * 0.0065757291571481155f : 0.0f;
    sum += inside ? a[i+(-26*height)] * 0.007224892701095954f : 0.0f;
    sum += inside ? a[i+(-25*height)] * 0.007909990506887891f : 0.0f;
    sum += inside ? a[i+(-24*height)] * 0.008629340362453617f : 0.0f;
    sum += inside ? a[i+(-23*height)] * 0.009380722993261873f : 0.0f;
    sum += inside ? a[i+(-22*height)] * 0.010161366142887922f : 0.0f;
    sum += inside ? a[i+(-21*height)] * 0.010967937458754493f : 0.0f;
    sum += inside ? a[i+(-20*height)] * 0.011796547105862186f : 0.0f;
    sum += inside ? a[i+(-19*height)] * 0.01264276085878075f : 0.0f;
    sum += inside ? a[i+(-18*height)] * 0.013501624213218474f : 0.0f;
    sum += inside ? a[i+(-17*height)] * 0.014367697817081183f : 0.0f;
    sum += inside ? a[i+(-16*height)] * 0.015235104252536422f : 0.0f;
    sum += inside ? a[i+(-15*height)] * 0.016097585912073973f : 0.0f;
    sum += inside ? a[i+(-14*height)] * 0.016948573410988158f : 0.0f;
    sum += inside ? a[i+(-13*height)] * 0.017781263675176226f : 0.0f;
    sum += inside ? a[i+(-12*height)] * 0.018588706546412734f : 0.0f;
    sum += inside ? a[i+(-11*height)] * 0.0193638984674273f : 0.0f;
    sum += inside ? a[i+(-10*height)] * 0.02009988155624177f : 0.0f;
    sum += inside ? a[i+(-9*height)] * 0.020789846162928012f : 0.0f;
    sum += inside ? a[i+(-8*height)] * 0.02142723483099038f : 0.0f;
    sum += inside ? a[i+(-7*height)] * 0.02200584546748023f : 0.0f;
    sum += inside ? a[i+(-6*height)] * 0.022519931466643595f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.022964296535426684f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.02333438203744017f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.023626344804671157f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.02383712356067809f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.023964492350286193f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.024007099671875188f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.023964492350286193f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.02383712356067809f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.023626344804671157f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.02333438203744017f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.022964296535426684f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.022519931466643595f : 0.0f;
    sum += inside ? a[i+(7*height)] * 0.02200584546748023f : 0.0f;
    sum += inside ? a[i+(8*height)] * 0.02142723483099038f : 0.0f;
    sum += inside ? a[i+(9*height)] * 0.020789846162928012f : 0.0f;
    sum += inside ? a[i+(10*height)] * 0.02009988155624177f : 0.0f;
    sum += inside ? a[i+(11*height)] * 0.0193638984674273f : 0.0f;
    sum += inside ? a[i+(12*height)] * 0.018588706546412734f : 0.0f;
    sum += inside ? a[i+(13*height)] * 0.017781263675176226f : 0.0f;
    sum += inside ? a[i+(14*height)] * 0.016948573410988158f : 0.0f;
    sum += inside ? a[i+(15*height)] * 0.016097585912073973f : 0.0f;
    sum += inside ? a[i+(16*height)] * 0.015235104252536422f : 0.0f;
    sum += inside ? a[i+(17*height)] * 0.014367697817081183f : 0.0f;
    sum += inside ? a[i+(18*height)] * 0.013501624213218474f : 0.0f;
    sum += inside ? a[i+(19*height)] * 0.01264276085878075f : 0.0f;
    sum += inside ? a[i+(20*height)] * 0.011796547105862186f : 0.0f;
    sum += inside ? a[i+(21*height)] * 0.010967937458754493f : 0.0f;
    sum += inside ? a[i+(22*height)] * 0.010161366142887922f : 0.0f;
    sum += inside ? a[i+(23*height)] * 0.009380722993261873f : 0.0f;
    sum += inside ? a[i+(24*height)] * 0.008629340362453617f : 0.0f;
    sum += inside ? a[i+(25*height)] * 0.007909990506887891f : 0.0f;
    sum += inside ? a[i+(26*height)] * 0.007224892701095954f : 0.0f;
    sum += inside ? a[i+(27*height)] * 0.0065757291571481155f : 0.0f;
    sum += inside ? a[i+(28*height)] * 0.00596366869272753f : 0.0f;
    sum += inside ? a[i+(29*height)] * 0.0053893969973359f : 0.0f;
    sum += inside ? a[i+(30*height)] * 0.00485315229137409f : 0.0f;
    sum += inside ? a[i+(31*height)] * 0.004354765155533271f : 0.0f;
    sum += inside ? a[i+(32*height)] * 0.0038937013251737576f : 0.0f;
    sum += inside ? a[i+(33*height)] * 0.003469106292374379f : 0.0f;
    sum += inside ? a[i+(34*height)] * 0.0030798506326501626f : 0.0f;
    sum += inside ? a[i+(35*height)] * 0.0027245750690657517f : 0.0f;
    sum += inside ? a[i+(36*height)] * 0.0024017343985059617f : 0.0f;
    sum += inside ? a[i+(37*height)] * 0.002109639528087963f : 0.0f;
    sum += inside ? a[i+(38*height)] * 0.0018464969991795126f : 0.0f;
    sum += inside ? a[i+(39*height)] * 0.0016104455076356643f : 0.0f;
    sum += inside ? a[i+(40*height)] * 0.0013995890575663427f : 0.0f;
    sum += inside ? a[i+(41*height)] * 0.001212026508650259f : 0.0f;
    sum += inside ? a[i+(42*height)] * 0.0010458773907974057f : 0.0f;
    sum += inside ? a[i+(43*height)] * 0.0008993039625709468f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss87_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 43) && (x<height-43) && (y >= 43) && (y < width-43);
    //int inside = (43 < i) && (i < (n-43));
    sum +=  inside ?  a[i+(-43)] * 0.0008993039625709468f : 0.0f;
    sum +=  inside ?  a[i+(-42)] * 0.0010458773907974057f : 0.0f;
    sum +=  inside ?  a[i+(-41)] * 0.001212026508650259f : 0.0f;
    sum +=  inside ?  a[i+(-40)] * 0.0013995890575663427f : 0.0f;
    sum +=  inside ?  a[i+(-39)] * 0.0016104455076356643f : 0.0f;
    sum +=  inside ?  a[i+(-38)] * 0.0018464969991795126f : 0.0f;
    sum +=  inside ?  a[i+(-37)] * 0.002109639528087963f : 0.0f;
    sum +=  inside ?  a[i+(-36)] * 0.0024017343985059617f : 0.0f;
    sum +=  inside ?  a[i+(-35)] * 0.0027245750690657517f : 0.0f;
    sum +=  inside ?  a[i+(-34)] * 0.0030798506326501626f : 0.0f;
    sum +=  inside ?  a[i+(-33)] * 0.003469106292374379f : 0.0f;
    sum +=  inside ?  a[i+(-32)] * 0.0038937013251737576f : 0.0f;
    sum +=  inside ?  a[i+(-31)] * 0.004354765155533271f : 0.0f;
    sum +=  inside ?  a[i+(-30)] * 0.00485315229137409f : 0.0f;
    sum +=  inside ?  a[i+(-29)] * 0.0053893969973359f : 0.0f;
    sum +=  inside ?  a[i+(-28)] * 0.00596366869272753f : 0.0f;
    sum +=  inside ?  a[i+(-27)] * 0.0065757291571481155f : 0.0f;
    sum +=  inside ?  a[i+(-26)] * 0.007224892701095954f : 0.0f;
    sum +=  inside ?  a[i+(-25)] * 0.007909990506887891f : 0.0f;
    sum +=  inside ?  a[i+(-24)] * 0.008629340362453617f : 0.0f;
    sum +=  inside ?  a[i+(-23)] * 0.009380722993261873f : 0.0f;
    sum +=  inside ?  a[i+(-22)] * 0.010161366142887922f : 0.0f;
    sum +=  inside ?  a[i+(-21)] * 0.010967937458754493f : 0.0f;
    sum +=  inside ?  a[i+(-20)] * 0.011796547105862186f : 0.0f;
    sum +=  inside ?  a[i+(-19)] * 0.01264276085878075f : 0.0f;
    sum +=  inside ?  a[i+(-18)] * 0.013501624213218474f : 0.0f;
    sum +=  inside ?  a[i+(-17)] * 0.014367697817081183f : 0.0f;
    sum +=  inside ?  a[i+(-16)] * 0.015235104252536422f : 0.0f;
    sum +=  inside ?  a[i+(-15)] * 0.016097585912073973f : 0.0f;
    sum +=  inside ?  a[i+(-14)] * 0.016948573410988158f : 0.0f;
    sum +=  inside ?  a[i+(-13)] * 0.017781263675176226f : 0.0f;
    sum +=  inside ?  a[i+(-12)] * 0.018588706546412734f : 0.0f;
    sum +=  inside ?  a[i+(-11)] * 0.0193638984674273f : 0.0f;
    sum +=  inside ?  a[i+(-10)] * 0.02009988155624177f : 0.0f;
    sum +=  inside ?  a[i+(-9)] * 0.020789846162928012f : 0.0f;
    sum +=  inside ?  a[i+(-8)] * 0.02142723483099038f : 0.0f;
    sum +=  inside ?  a[i+(-7)] * 0.02200584546748023f : 0.0f;
    sum +=  inside ?  a[i+(-6)] * 0.022519931466643595f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.022964296535426684f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.02333438203744017f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.023626344804671157f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.02383712356067809f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.023964492350286193f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.024007099671875188f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.023964492350286193f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.02383712356067809f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.023626344804671157f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.02333438203744017f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.022964296535426684f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.022519931466643595f : 0.0f;
    sum +=  inside ?  a[i+(7)] * 0.02200584546748023f : 0.0f;
    sum +=  inside ?  a[i+(8)] * 0.02142723483099038f : 0.0f;
    sum +=  inside ?  a[i+(9)] * 0.020789846162928012f : 0.0f;
    sum +=  inside ?  a[i+(10)] * 0.02009988155624177f : 0.0f;
    sum +=  inside ?  a[i+(11)] * 0.0193638984674273f : 0.0f;
    sum +=  inside ?  a[i+(12)] * 0.018588706546412734f : 0.0f;
    sum +=  inside ?  a[i+(13)] * 0.017781263675176226f : 0.0f;
    sum +=  inside ?  a[i+(14)] * 0.016948573410988158f : 0.0f;
    sum +=  inside ?  a[i+(15)] * 0.016097585912073973f : 0.0f;
    sum +=  inside ?  a[i+(16)] * 0.015235104252536422f : 0.0f;
    sum +=  inside ?  a[i+(17)] * 0.014367697817081183f : 0.0f;
    sum +=  inside ?  a[i+(18)] * 0.013501624213218474f : 0.0f;
    sum +=  inside ?  a[i+(19)] * 0.01264276085878075f : 0.0f;
    sum +=  inside ?  a[i+(20)] * 0.011796547105862186f : 0.0f;
    sum +=  inside ?  a[i+(21)] * 0.010967937458754493f : 0.0f;
    sum +=  inside ?  a[i+(22)] * 0.010161366142887922f : 0.0f;
    sum +=  inside ?  a[i+(23)] * 0.009380722993261873f : 0.0f;
    sum +=  inside ?  a[i+(24)] * 0.008629340362453617f : 0.0f;
    sum +=  inside ?  a[i+(25)] * 0.007909990506887891f : 0.0f;
    sum +=  inside ?  a[i+(26)] * 0.007224892701095954f : 0.0f;
    sum +=  inside ?  a[i+(27)] * 0.0065757291571481155f : 0.0f;
    sum +=  inside ?  a[i+(28)] * 0.00596366869272753f : 0.0f;
    sum +=  inside ?  a[i+(29)] * 0.0053893969973359f : 0.0f;
    sum +=  inside ?  a[i+(30)] * 0.00485315229137409f : 0.0f;
    sum +=  inside ?  a[i+(31)] * 0.004354765155533271f : 0.0f;
    sum +=  inside ?  a[i+(32)] * 0.0038937013251737576f : 0.0f;
    sum +=  inside ?  a[i+(33)] * 0.003469106292374379f : 0.0f;
    sum +=  inside ?  a[i+(34)] * 0.0030798506326501626f : 0.0f;
    sum +=  inside ?  a[i+(35)] * 0.0027245750690657517f : 0.0f;
    sum +=  inside ?  a[i+(36)] * 0.0024017343985059617f : 0.0f;
    sum +=  inside ?  a[i+(37)] * 0.002109639528087963f : 0.0f;
    sum +=  inside ?  a[i+(38)] * 0.0018464969991795126f : 0.0f;
    sum +=  inside ?  a[i+(39)] * 0.0016104455076356643f : 0.0f;
    sum +=  inside ?  a[i+(40)] * 0.0013995890575663427f : 0.0f;
    sum +=  inside ?  a[i+(41)] * 0.001212026508650259f : 0.0f;
    sum +=  inside ?  a[i+(42)] * 0.0010458773907974057f : 0.0f;
    sum +=  inside ?  a[i+(43)] * 0.0008993039625709468f : 0.0f;

    ret[i] = sum;
    return;
}

extern "C" __kernel
void gauss127(int vertical, int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    if (!vertical && ((size_t)(63*height) < i) && (i < (n-63*height))){
       // Horizontal convolution
		sum = sum + a[i+(-63*height)] * 0.0009635840700714965f;
		sum = sum + a[i+(-62*height)] * 0.0010508933728874807f;
		sum = sum + a[i+(-61*height)] * 0.00114452422742914f;
		sum = sum + a[i+(-60*height)] * 0.0012447685947797947f;
		sum = sum + a[i+(-59*height)] * 0.001351915509170473f;
		sum = sum + a[i+(-58*height)] * 0.0014662491497820617f;
		sum = sum + a[i+(-57*height)] * 0.0015880467803052096f;
		sum = sum + a[i+(-56*height)] * 0.0017175765627405672f;
		sum = sum + a[i+(-55*height)] * 0.0018550952537454528f;
		sum = sum + a[i+(-54*height)] * 0.00200084579371474f;
		sum = sum + a[i+(-53*height)] * 0.0021550548007040924f;
		sum = sum + a[i+(-52*height)] * 0.0023179299832409824f;
		sum = sum + a[i+(-51*height)] * 0.0024896574879993603f;
		sum = sum + a[i+(-50*height)] * 0.0026703992002119785f;
		sum = sum + a[i+(-49*height)] * 0.0028602900165330338f;
		sum = sum + a[i+(-48*height)] * 0.0030594351118147342f;
		sum = sum + a[i+(-47*height)] * 0.0032679072228954287f;
		sum = sum + a[i+(-46*height)] * 0.0034857439739843137f;
		sum = sum + a[i+(-45*height)] * 0.003712945269538897f;
		sum = sum + a[i+(-44*height)] * 0.00394947078163683f;
		sum = sum + a[i+(-43*height)] * 0.00419523755971528f;
		sum = sum + a[i+(-42*height)] * 0.004450117791161477f;
		sum = sum + a[i+(-41*height)] * 0.004713936741562557f;
		sum = sum + a[i+(-40*height)] * 0.004986470903438759f;
		sum = sum + a[i+(-39*height)] * 0.005267446381971586f;
		sum = sum + a[i+(-38*height)] * 0.005556537545581941f;
		sum = sum + a[i+(-37*height)] * 0.00585336596819982f;
		sum = sum + a[i+(-36*height)] * 0.006157499688689468f;
		sum = sum + a[i+(-35*height)] * 0.006468452811148505f;
		sum = sum + a[i+(-34*height)] * 0.006785685467688546f;
		sum = sum + a[i+(-33*height)] * 0.0071086041628354345f;
		sum = sum + a[i+(-32*height)] * 0.00743656251587208f;
		sum = sum + a[i+(-31*height)] * 0.007768862414304341f;
		sum = sum + a[i+(-30*height)] * 0.008104755588184343f;
		sum = sum + a[i+(-29*height)] * 0.008443445611305217f;
		sum = sum + a[i+(-28*height)] * 0.00878409033132127f;
		sum = sum + a[i+(-27*height)] * 0.00912580472668759f;
		sum = sum + a[i+(-26*height)] * 0.009467664183997209f;
		sum = sum + a[i+(-25*height)] * 0.009808708184870377f;
		sum = sum + a[i+(-24*height)] * 0.010147944387071587f;
		sum = sum + a[i+(-23*height)] * 0.010484353080049538f;
		sum = sum + a[i+(-22*height)] * 0.010816891990671151f;
		sum = sum + a[i+(-21*height)] * 0.011144501410610371f;
		sum = sum + a[i+(-20*height)] * 0.011466109612714988f;
		sum = sum + a[i+(-19*height)] * 0.011780638519768178f;
		sum = sum + a[i+(-18*height)] * 0.012087009585442916f;
		sum = sum + a[i+(-17*height)] * 0.0123841498439715f;
		sum = sum + a[i+(-16*height)] * 0.0126709980821707f;
		sum = sum + a[i+(-15*height)] * 0.012946511085023192f;
		sum = sum + a[i+(-14*height)] * 0.01320966990406012f;
		sum = sum + a[i+(-13*height)] * 0.013459486096355404f;
		sum = sum + a[i+(-12*height)] * 0.01369500788105957f;
		sum = sum + a[i+(-11*height)] * 0.013915326160093642f;
		sum = sum + a[i+(-10*height)] * 0.014119580349907273f;
		sum = sum + a[i+(-9*height)] * 0.014306963972088468f;
		sum = sum + a[i+(-8*height)] * 0.014476729952094189f;
		sum = sum + a[i+(-7*height)] * 0.014628195577443737f;
		sum = sum + a[i+(-6*height)] * 0.014760747069362649f;
		sum = sum + a[i+(-5*height)] * 0.01487384372505926f;
		sum = sum + a[i+(-4*height)] * 0.014967021591525414f;
		sum = sum + a[i+(-3*height)] * 0.015039896635936488f;
		sum = sum + a[i+(-2*height)] * 0.015092167382336447f;
		sum = sum + a[i+(-1*height)] * 0.015123616989276317f;
		sum = sum + a[i+(0*height)] * 0.01513411474837013f;
		sum = sum + a[i+(1*height)] * 0.015123616989276317f;
		sum = sum + a[i+(2*height)] * 0.015092167382336447f;
		sum = sum + a[i+(3*height)] * 0.015039896635936488f;
		sum = sum + a[i+(4*height)] * 0.014967021591525414f;
		sum = sum + a[i+(5*height)] * 0.01487384372505926f;
		sum = sum + a[i+(6*height)] * 0.014760747069362649f;
		sum = sum + a[i+(7*height)] * 0.014628195577443737f;
		sum = sum + a[i+(8*height)] * 0.014476729952094189f;
		sum = sum + a[i+(9*height)] * 0.014306963972088468f;
		sum = sum + a[i+(10*height)] * 0.014119580349907273f;
		sum = sum + a[i+(11*height)] * 0.013915326160093642f;
		sum = sum + a[i+(12*height)] * 0.01369500788105957f;
		sum = sum + a[i+(13*height)] * 0.013459486096355404f;
		sum = sum + a[i+(14*height)] * 0.01320966990406012f;
		sum = sum + a[i+(15*height)] * 0.012946511085023192f;
		sum = sum + a[i+(16*height)] * 0.0126709980821707f;
		sum = sum + a[i+(17*height)] * 0.0123841498439715f;
		sum = sum + a[i+(18*height)] * 0.012087009585442916f;
		sum = sum + a[i+(19*height)] * 0.011780638519768178f;
		sum = sum + a[i+(20*height)] * 0.011466109612714988f;
		sum = sum + a[i+(21*height)] * 0.011144501410610371f;
		sum = sum + a[i+(22*height)] * 0.010816891990671151f;
		sum = sum + a[i+(23*height)] * 0.010484353080049538f;
		sum = sum + a[i+(24*height)] * 0.010147944387071587f;
		sum = sum + a[i+(25*height)] * 0.009808708184870377f;
		sum = sum + a[i+(26*height)] * 0.009467664183997209f;
		sum = sum + a[i+(27*height)] * 0.00912580472668759f;
		sum = sum + a[i+(28*height)] * 0.00878409033132127f;
		sum = sum + a[i+(29*height)] * 0.008443445611305217f;
		sum = sum + a[i+(30*height)] * 0.008104755588184343f;
		sum = sum + a[i+(31*height)] * 0.007768862414304341f;
		sum = sum + a[i+(32*height)] * 0.00743656251587208f;
		sum = sum + a[i+(33*height)] * 0.0071086041628354345f;
		sum = sum + a[i+(34*height)] * 0.006785685467688546f;
		sum = sum + a[i+(35*height)] * 0.006468452811148505f;
		sum = sum + a[i+(36*height)] * 0.006157499688689468f;
		sum = sum + a[i+(37*height)] * 0.00585336596819982f;
		sum = sum + a[i+(38*height)] * 0.005556537545581941f;
		sum = sum + a[i+(39*height)] * 0.005267446381971586f;
		sum = sum + a[i+(40*height)] * 0.004986470903438759f;
		sum = sum + a[i+(41*height)] * 0.004713936741562557f;
		sum = sum + a[i+(42*height)] * 0.004450117791161477f;
		sum = sum + a[i+(43*height)] * 0.00419523755971528f;
		sum = sum + a[i+(44*height)] * 0.00394947078163683f;
		sum = sum + a[i+(45*height)] * 0.003712945269538897f;
		sum = sum + a[i+(46*height)] * 0.0034857439739843137f;
		sum = sum + a[i+(47*height)] * 0.0032679072228954287f;
		sum = sum + a[i+(48*height)] * 0.0030594351118147342f;
		sum = sum + a[i+(49*height)] * 0.0028602900165330338f;
		sum = sum + a[i+(50*height)] * 0.0026703992002119785f;
		sum = sum + a[i+(51*height)] * 0.0024896574879993603f;
		sum = sum + a[i+(52*height)] * 0.0023179299832409824f;
		sum = sum + a[i+(53*height)] * 0.0021550548007040924f;
		sum = sum + a[i+(54*height)] * 0.00200084579371474f;
		sum = sum + a[i+(55*height)] * 0.0018550952537454528f;
		sum = sum + a[i+(56*height)] * 0.0017175765627405672f;
		sum = sum + a[i+(57*height)] * 0.0015880467803052096f;
		sum = sum + a[i+(58*height)] * 0.0014662491497820617f;
		sum = sum + a[i+(59*height)] * 0.001351915509170473f;
		sum = sum + a[i+(60*height)] * 0.0012447685947797947f;
		sum = sum + a[i+(61*height)] * 0.00114452422742914f;
		sum = sum + a[i+(62*height)] * 0.0010508933728874807f;
		sum = sum + a[i+(63*height)] * 0.0009635840700714965f;
    }
    if (vertical && (63 < i) && (i < (n-63))) {
       // Vertical convolution
		sum = sum + a[i+(-63)] * 0.0009635840700714965f;
		sum = sum + a[i+(-62)] * 0.0010508933728874807f;
		sum = sum + a[i+(-61)] * 0.00114452422742914f;
		sum = sum + a[i+(-60)] * 0.0012447685947797947f;
		sum = sum + a[i+(-59)] * 0.001351915509170473f;
		sum = sum + a[i+(-58)] * 0.0014662491497820617f;
		sum = sum + a[i+(-57)] * 0.0015880467803052096f;
		sum = sum + a[i+(-56)] * 0.0017175765627405672f;
		sum = sum + a[i+(-55)] * 0.0018550952537454528f;
		sum = sum + a[i+(-54)] * 0.00200084579371474f;
		sum = sum + a[i+(-53)] * 0.0021550548007040924f;
		sum = sum + a[i+(-52)] * 0.0023179299832409824f;
		sum = sum + a[i+(-51)] * 0.0024896574879993603f;
		sum = sum + a[i+(-50)] * 0.0026703992002119785f;
		sum = sum + a[i+(-49)] * 0.0028602900165330338f;
		sum = sum + a[i+(-48)] * 0.0030594351118147342f;
		sum = sum + a[i+(-47)] * 0.0032679072228954287f;
		sum = sum + a[i+(-46)] * 0.0034857439739843137f;
		sum = sum + a[i+(-45)] * 0.003712945269538897f;
		sum = sum + a[i+(-44)] * 0.00394947078163683f;
		sum = sum + a[i+(-43)] * 0.00419523755971528f;
		sum = sum + a[i+(-42)] * 0.004450117791161477f;
		sum = sum + a[i+(-41)] * 0.004713936741562557f;
		sum = sum + a[i+(-40)] * 0.004986470903438759f;
		sum = sum + a[i+(-39)] * 0.005267446381971586f;
		sum = sum + a[i+(-38)] * 0.005556537545581941f;
		sum = sum + a[i+(-37)] * 0.00585336596819982f;
		sum = sum + a[i+(-36)] * 0.006157499688689468f;
		sum = sum + a[i+(-35)] * 0.006468452811148505f;
		sum = sum + a[i+(-34)] * 0.006785685467688546f;
		sum = sum + a[i+(-33)] * 0.0071086041628354345f;
		sum = sum + a[i+(-32)] * 0.00743656251587208f;
		sum = sum + a[i+(-31)] * 0.007768862414304341f;
		sum = sum + a[i+(-30)] * 0.008104755588184343f;
		sum = sum + a[i+(-29)] * 0.008443445611305217f;
		sum = sum + a[i+(-28)] * 0.00878409033132127f;
		sum = sum + a[i+(-27)] * 0.00912580472668759f;
		sum = sum + a[i+(-26)] * 0.009467664183997209f;
		sum = sum + a[i+(-25)] * 0.009808708184870377f;
		sum = sum + a[i+(-24)] * 0.010147944387071587f;
		sum = sum + a[i+(-23)] * 0.010484353080049538f;
		sum = sum + a[i+(-22)] * 0.010816891990671151f;
		sum = sum + a[i+(-21)] * 0.011144501410610371f;
		sum = sum + a[i+(-20)] * 0.011466109612714988f;
		sum = sum + a[i+(-19)] * 0.011780638519768178f;
		sum = sum + a[i+(-18)] * 0.012087009585442916f;
		sum = sum + a[i+(-17)] * 0.0123841498439715f;
		sum = sum + a[i+(-16)] * 0.0126709980821707f;
		sum = sum + a[i+(-15)] * 0.012946511085023192f;
		sum = sum + a[i+(-14)] * 0.01320966990406012f;
		sum = sum + a[i+(-13)] * 0.013459486096355404f;
		sum = sum + a[i+(-12)] * 0.01369500788105957f;
		sum = sum + a[i+(-11)] * 0.013915326160093642f;
		sum = sum + a[i+(-10)] * 0.014119580349907273f;
		sum = sum + a[i+(-9)] * 0.014306963972088468f;
		sum = sum + a[i+(-8)] * 0.014476729952094189f;
		sum = sum + a[i+(-7)] * 0.014628195577443737f;
		sum = sum + a[i+(-6)] * 0.014760747069362649f;
		sum = sum + a[i+(-5)] * 0.01487384372505926f;
		sum = sum + a[i+(-4)] * 0.014967021591525414f;
		sum = sum + a[i+(-3)] * 0.015039896635936488f;
		sum = sum + a[i+(-2)] * 0.015092167382336447f;
		sum = sum + a[i+(-1)] * 0.015123616989276317f;
		sum = sum + a[i+(0)] * 0.01513411474837013f;
		sum = sum + a[i+(1)] * 0.015123616989276317f;
		sum = sum + a[i+(2)] * 0.015092167382336447f;
		sum = sum + a[i+(3)] * 0.015039896635936488f;
		sum = sum + a[i+(4)] * 0.014967021591525414f;
		sum = sum + a[i+(5)] * 0.01487384372505926f;
		sum = sum + a[i+(6)] * 0.014760747069362649f;
		sum = sum + a[i+(7)] * 0.014628195577443737f;
		sum = sum + a[i+(8)] * 0.014476729952094189f;
		sum = sum + a[i+(9)] * 0.014306963972088468f;
		sum = sum + a[i+(10)] * 0.014119580349907273f;
		sum = sum + a[i+(11)] * 0.013915326160093642f;
		sum = sum + a[i+(12)] * 0.01369500788105957f;
		sum = sum + a[i+(13)] * 0.013459486096355404f;
		sum = sum + a[i+(14)] * 0.01320966990406012f;
		sum = sum + a[i+(15)] * 0.012946511085023192f;
		sum = sum + a[i+(16)] * 0.0126709980821707f;
		sum = sum + a[i+(17)] * 0.0123841498439715f;
		sum = sum + a[i+(18)] * 0.012087009585442916f;
		sum = sum + a[i+(19)] * 0.011780638519768178f;
		sum = sum + a[i+(20)] * 0.011466109612714988f;
		sum = sum + a[i+(21)] * 0.011144501410610371f;
		sum = sum + a[i+(22)] * 0.010816891990671151f;
		sum = sum + a[i+(23)] * 0.010484353080049538f;
		sum = sum + a[i+(24)] * 0.010147944387071587f;
		sum = sum + a[i+(25)] * 0.009808708184870377f;
		sum = sum + a[i+(26)] * 0.009467664183997209f;
		sum = sum + a[i+(27)] * 0.00912580472668759f;
		sum = sum + a[i+(28)] * 0.00878409033132127f;
		sum = sum + a[i+(29)] * 0.008443445611305217f;
		sum = sum + a[i+(30)] * 0.008104755588184343f;
		sum = sum + a[i+(31)] * 0.007768862414304341f;
		sum = sum + a[i+(32)] * 0.00743656251587208f;
		sum = sum + a[i+(33)] * 0.0071086041628354345f;
		sum = sum + a[i+(34)] * 0.006785685467688546f;
		sum = sum + a[i+(35)] * 0.006468452811148505f;
		sum = sum + a[i+(36)] * 0.006157499688689468f;
		sum = sum + a[i+(37)] * 0.00585336596819982f;
		sum = sum + a[i+(38)] * 0.005556537545581941f;
		sum = sum + a[i+(39)] * 0.005267446381971586f;
		sum = sum + a[i+(40)] * 0.004986470903438759f;
		sum = sum + a[i+(41)] * 0.004713936741562557f;
		sum = sum + a[i+(42)] * 0.004450117791161477f;
		sum = sum + a[i+(43)] * 0.00419523755971528f;
		sum = sum + a[i+(44)] * 0.00394947078163683f;
		sum = sum + a[i+(45)] * 0.003712945269538897f;
		sum = sum + a[i+(46)] * 0.0034857439739843137f;
		sum = sum + a[i+(47)] * 0.0032679072228954287f;
		sum = sum + a[i+(48)] * 0.0030594351118147342f;
		sum = sum + a[i+(49)] * 0.0028602900165330338f;
		sum = sum + a[i+(50)] * 0.0026703992002119785f;
		sum = sum + a[i+(51)] * 0.0024896574879993603f;
		sum = sum + a[i+(52)] * 0.0023179299832409824f;
		sum = sum + a[i+(53)] * 0.0021550548007040924f;
		sum = sum + a[i+(54)] * 0.00200084579371474f;
		sum = sum + a[i+(55)] * 0.0018550952537454528f;
		sum = sum + a[i+(56)] * 0.0017175765627405672f;
		sum = sum + a[i+(57)] * 0.0015880467803052096f;
		sum = sum + a[i+(58)] * 0.0014662491497820617f;
		sum = sum + a[i+(59)] * 0.001351915509170473f;
		sum = sum + a[i+(60)] * 0.0012447685947797947f;
		sum = sum + a[i+(61)] * 0.00114452422742914f;
		sum = sum + a[i+(62)] * 0.0010508933728874807f;
		sum = sum + a[i+(63)] * 0.0009635840700714965f;
    }
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss127_h(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    float sum = 0.0f;
    int x = X(i);
    int y = Y(i);
    // Horizontal convolution
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 63) && (x<height-63) && (y >= 63) && (y < width-63);
    //int inside = (((size_t)(63*height) < i) && (i < (n-63*height)));
    sum += inside ? a[i+(-63*height)] * 0.0009635840700714965f : 0.0f;
    sum += inside ? a[i+(-62*height)] * 0.0010508933728874807f : 0.0f;
    sum += inside ? a[i+(-61*height)] * 0.00114452422742914f : 0.0f;
    sum += inside ? a[i+(-60*height)] * 0.0012447685947797947f : 0.0f;
    sum += inside ? a[i+(-59*height)] * 0.001351915509170473f : 0.0f;
    sum += inside ? a[i+(-58*height)] * 0.0014662491497820617f : 0.0f;
    sum += inside ? a[i+(-57*height)] * 0.0015880467803052096f : 0.0f;
    sum += inside ? a[i+(-56*height)] * 0.0017175765627405672f : 0.0f;
    sum += inside ? a[i+(-55*height)] * 0.0018550952537454528f : 0.0f;
    sum += inside ? a[i+(-54*height)] * 0.00200084579371474f : 0.0f;
    sum += inside ? a[i+(-53*height)] * 0.0021550548007040924f : 0.0f;
    sum += inside ? a[i+(-52*height)] * 0.0023179299832409824f : 0.0f;
    sum += inside ? a[i+(-51*height)] * 0.0024896574879993603f : 0.0f;
    sum += inside ? a[i+(-50*height)] * 0.0026703992002119785f : 0.0f;
    sum += inside ? a[i+(-49*height)] * 0.0028602900165330338f : 0.0f;
    sum += inside ? a[i+(-48*height)] * 0.0030594351118147342f : 0.0f;
    sum += inside ? a[i+(-47*height)] * 0.0032679072228954287f : 0.0f;
    sum += inside ? a[i+(-46*height)] * 0.0034857439739843137f : 0.0f;
    sum += inside ? a[i+(-45*height)] * 0.003712945269538897f : 0.0f;
    sum += inside ? a[i+(-44*height)] * 0.00394947078163683f : 0.0f;
    sum += inside ? a[i+(-43*height)] * 0.00419523755971528f : 0.0f;
    sum += inside ? a[i+(-42*height)] * 0.004450117791161477f : 0.0f;
    sum += inside ? a[i+(-41*height)] * 0.004713936741562557f : 0.0f;
    sum += inside ? a[i+(-40*height)] * 0.004986470903438759f : 0.0f;
    sum += inside ? a[i+(-39*height)] * 0.005267446381971586f : 0.0f;
    sum += inside ? a[i+(-38*height)] * 0.005556537545581941f : 0.0f;
    sum += inside ? a[i+(-37*height)] * 0.00585336596819982f : 0.0f;
    sum += inside ? a[i+(-36*height)] * 0.006157499688689468f : 0.0f;
    sum += inside ? a[i+(-35*height)] * 0.006468452811148505f : 0.0f;
    sum += inside ? a[i+(-34*height)] * 0.006785685467688546f : 0.0f;
    sum += inside ? a[i+(-33*height)] * 0.0071086041628354345f : 0.0f;
    sum += inside ? a[i+(-32*height)] * 0.00743656251587208f : 0.0f;
    sum += inside ? a[i+(-31*height)] * 0.007768862414304341f : 0.0f;
    sum += inside ? a[i+(-30*height)] * 0.008104755588184343f : 0.0f;
    sum += inside ? a[i+(-29*height)] * 0.008443445611305217f : 0.0f;
    sum += inside ? a[i+(-28*height)] * 0.00878409033132127f : 0.0f;
    sum += inside ? a[i+(-27*height)] * 0.00912580472668759f : 0.0f;
    sum += inside ? a[i+(-26*height)] * 0.009467664183997209f : 0.0f;
    sum += inside ? a[i+(-25*height)] * 0.009808708184870377f : 0.0f;
    sum += inside ? a[i+(-24*height)] * 0.010147944387071587f : 0.0f;
    sum += inside ? a[i+(-23*height)] * 0.010484353080049538f : 0.0f;
    sum += inside ? a[i+(-22*height)] * 0.010816891990671151f : 0.0f;
    sum += inside ? a[i+(-21*height)] * 0.011144501410610371f : 0.0f;
    sum += inside ? a[i+(-20*height)] * 0.011466109612714988f : 0.0f;
    sum += inside ? a[i+(-19*height)] * 0.011780638519768178f : 0.0f;
    sum += inside ? a[i+(-18*height)] * 0.012087009585442916f : 0.0f;
    sum += inside ? a[i+(-17*height)] * 0.0123841498439715f : 0.0f;
    sum += inside ? a[i+(-16*height)] * 0.0126709980821707f : 0.0f;
    sum += inside ? a[i+(-15*height)] * 0.012946511085023192f : 0.0f;
    sum += inside ? a[i+(-14*height)] * 0.01320966990406012f : 0.0f;
    sum += inside ? a[i+(-13*height)] * 0.013459486096355404f : 0.0f;
    sum += inside ? a[i+(-12*height)] * 0.01369500788105957f : 0.0f;
    sum += inside ? a[i+(-11*height)] * 0.013915326160093642f : 0.0f;
    sum += inside ? a[i+(-10*height)] * 0.014119580349907273f : 0.0f;
    sum += inside ? a[i+(-9*height)] * 0.014306963972088468f : 0.0f;
    sum += inside ? a[i+(-8*height)] * 0.014476729952094189f : 0.0f;
    sum += inside ? a[i+(-7*height)] * 0.014628195577443737f : 0.0f;
    sum += inside ? a[i+(-6*height)] * 0.014760747069362649f : 0.0f;
    sum += inside ? a[i+(-5*height)] * 0.01487384372505926f : 0.0f;
    sum += inside ? a[i+(-4*height)] * 0.014967021591525414f : 0.0f;
    sum += inside ? a[i+(-3*height)] * 0.015039896635936488f : 0.0f;
    sum += inside ? a[i+(-2*height)] * 0.015092167382336447f : 0.0f;
    sum += inside ? a[i+(-1*height)] * 0.015123616989276317f : 0.0f;
    sum += inside ? a[i+(0*height)] * 0.01513411474837013f : 0.0f;
    sum += inside ? a[i+(1*height)] * 0.015123616989276317f : 0.0f;
    sum += inside ? a[i+(2*height)] * 0.015092167382336447f : 0.0f;
    sum += inside ? a[i+(3*height)] * 0.015039896635936488f : 0.0f;
    sum += inside ? a[i+(4*height)] * 0.014967021591525414f : 0.0f;
    sum += inside ? a[i+(5*height)] * 0.01487384372505926f : 0.0f;
    sum += inside ? a[i+(6*height)] * 0.014760747069362649f : 0.0f;
    sum += inside ? a[i+(7*height)] * 0.014628195577443737f : 0.0f;
    sum += inside ? a[i+(8*height)] * 0.014476729952094189f : 0.0f;
    sum += inside ? a[i+(9*height)] * 0.014306963972088468f : 0.0f;
    sum += inside ? a[i+(10*height)] * 0.014119580349907273f : 0.0f;
    sum += inside ? a[i+(11*height)] * 0.013915326160093642f : 0.0f;
    sum += inside ? a[i+(12*height)] * 0.01369500788105957f : 0.0f;
    sum += inside ? a[i+(13*height)] * 0.013459486096355404f : 0.0f;
    sum += inside ? a[i+(14*height)] * 0.01320966990406012f : 0.0f;
    sum += inside ? a[i+(15*height)] * 0.012946511085023192f : 0.0f;
    sum += inside ? a[i+(16*height)] * 0.0126709980821707f : 0.0f;
    sum += inside ? a[i+(17*height)] * 0.0123841498439715f : 0.0f;
    sum += inside ? a[i+(18*height)] * 0.012087009585442916f : 0.0f;
    sum += inside ? a[i+(19*height)] * 0.011780638519768178f : 0.0f;
    sum += inside ? a[i+(20*height)] * 0.011466109612714988f : 0.0f;
    sum += inside ? a[i+(21*height)] * 0.011144501410610371f : 0.0f;
    sum += inside ? a[i+(22*height)] * 0.010816891990671151f : 0.0f;
    sum += inside ? a[i+(23*height)] * 0.010484353080049538f : 0.0f;
    sum += inside ? a[i+(24*height)] * 0.010147944387071587f : 0.0f;
    sum += inside ? a[i+(25*height)] * 0.009808708184870377f : 0.0f;
    sum += inside ? a[i+(26*height)] * 0.009467664183997209f : 0.0f;
    sum += inside ? a[i+(27*height)] * 0.00912580472668759f : 0.0f;
    sum += inside ? a[i+(28*height)] * 0.00878409033132127f : 0.0f;
    sum += inside ? a[i+(29*height)] * 0.008443445611305217f : 0.0f;
    sum += inside ? a[i+(30*height)] * 0.008104755588184343f : 0.0f;
    sum += inside ? a[i+(31*height)] * 0.007768862414304341f : 0.0f;
    sum += inside ? a[i+(32*height)] * 0.00743656251587208f : 0.0f;
    sum += inside ? a[i+(33*height)] * 0.0071086041628354345f : 0.0f;
    sum += inside ? a[i+(34*height)] * 0.006785685467688546f : 0.0f;
    sum += inside ? a[i+(35*height)] * 0.006468452811148505f : 0.0f;
    sum += inside ? a[i+(36*height)] * 0.006157499688689468f : 0.0f;
    sum += inside ? a[i+(37*height)] * 0.00585336596819982f : 0.0f;
    sum += inside ? a[i+(38*height)] * 0.005556537545581941f : 0.0f;
    sum += inside ? a[i+(39*height)] * 0.005267446381971586f : 0.0f;
    sum += inside ? a[i+(40*height)] * 0.004986470903438759f : 0.0f;
    sum += inside ? a[i+(41*height)] * 0.004713936741562557f : 0.0f;
    sum += inside ? a[i+(42*height)] * 0.004450117791161477f : 0.0f;
    sum += inside ? a[i+(43*height)] * 0.00419523755971528f : 0.0f;
    sum += inside ? a[i+(44*height)] * 0.00394947078163683f : 0.0f;
    sum += inside ? a[i+(45*height)] * 0.003712945269538897f : 0.0f;
    sum += inside ? a[i+(46*height)] * 0.0034857439739843137f : 0.0f;
    sum += inside ? a[i+(47*height)] * 0.0032679072228954287f : 0.0f;
    sum += inside ? a[i+(48*height)] * 0.0030594351118147342f : 0.0f;
    sum += inside ? a[i+(49*height)] * 0.0028602900165330338f : 0.0f;
    sum += inside ? a[i+(50*height)] * 0.0026703992002119785f : 0.0f;
    sum += inside ? a[i+(51*height)] * 0.0024896574879993603f : 0.0f;
    sum += inside ? a[i+(52*height)] * 0.0023179299832409824f : 0.0f;
    sum += inside ? a[i+(53*height)] * 0.0021550548007040924f : 0.0f;
    sum += inside ? a[i+(54*height)] * 0.00200084579371474f : 0.0f;
    sum += inside ? a[i+(55*height)] * 0.0018550952537454528f : 0.0f;
    sum += inside ? a[i+(56*height)] * 0.0017175765627405672f : 0.0f;
    sum += inside ? a[i+(57*height)] * 0.0015880467803052096f : 0.0f;
    sum += inside ? a[i+(58*height)] * 0.0014662491497820617f : 0.0f;
    sum += inside ? a[i+(59*height)] * 0.001351915509170473f : 0.0f;
    sum += inside ? a[i+(60*height)] * 0.0012447685947797947f : 0.0f;
    sum += inside ? a[i+(61*height)] * 0.00114452422742914f : 0.0f;
    sum += inside ? a[i+(62*height)] * 0.0010508933728874807f : 0.0f;
    sum += inside ? a[i+(63*height)] * 0.0009635840700714965f : 0.0f;
    ret[i] = sum;
    return;
}
extern "C" __kernel
void gauss127_v(int width, int height, float* a, float* ret )
{
    size_t i = get_global_id(0);
    size_t n = width*height;
    if (i >= n) return;
    int x = X(i);
    int y = Y(i);
    // Vertical convolution
    float sum = 0.0f;
    // CUDA X(i) runs along height and Y(i) along width (helpers.mako)
    int inside = (x >= 63) && (x<height-63) && (y >= 63) && (y < width-63);
    //int inside = (63 < i) && (i < (n-63));
    sum +=  inside ?  a[i+(-63)] * 0.0009635840700714965f : 0.0f;
    sum +=  inside ?  a[i+(-62)] * 0.0010508933728874807f : 0.0f;
    sum +=  inside ?  a[i+(-61)] * 0.00114452422742914f : 0.0f;
    sum +=  inside ?  a[i+(-60)] * 0.0012447685947797947f : 0.0f;
    sum +=  inside ?  a[i+(-59)] * 0.001351915509170473f : 0.0f;
    sum +=  inside ?  a[i+(-58)] * 0.0014662491497820617f : 0.0f;
    sum +=  inside ?  a[i+(-57)] * 0.0015880467803052096f : 0.0f;
    sum +=  inside ?  a[i+(-56)] * 0.0017175765627405672f : 0.0f;
    sum +=  inside ?  a[i+(-55)] * 0.0018550952537454528f : 0.0f;
    sum +=  inside ?  a[i+(-54)] * 0.00200084579371474f : 0.0f;
    sum +=  inside ?  a[i+(-53)] * 0.0021550548007040924f : 0.0f;
    sum +=  inside ?  a[i+(-52)] * 0.0023179299832409824f : 0.0f;
    sum +=  inside ?  a[i+(-51)] * 0.0024896574879993603f : 0.0f;
    sum +=  inside ?  a[i+(-50)] * 0.0026703992002119785f : 0.0f;
    sum +=  inside ?  a[i+(-49)] * 0.0028602900165330338f : 0.0f;
    sum +=  inside ?  a[i+(-48)] * 0.0030594351118147342f : 0.0f;
    sum +=  inside ?  a[i+(-47)] * 0.0032679072228954287f : 0.0f;
    sum +=  inside ?  a[i+(-46)] * 0.0034857439739843137f : 0.0f;
    sum +=  inside ?  a[i+(-45)] * 0.003712945269538897f : 0.0f;
    sum +=  inside ?  a[i+(-44)] * 0.00394947078163683f : 0.0f;
    sum +=  inside ?  a[i+(-43)] * 0.00419523755971528f : 0.0f;
    sum +=  inside ?  a[i+(-42)] * 0.004450117791161477f : 0.0f;
    sum +=  inside ?  a[i+(-41)] * 0.004713936741562557f : 0.0f;
    sum +=  inside ?  a[i+(-40)] * 0.004986470903438759f : 0.0f;
    sum +=  inside ?  a[i+(-39)] * 0.005267446381971586f : 0.0f;
    sum +=  inside ?  a[i+(-38)] * 0.005556537545581941f : 0.0f;
    sum +=  inside ?  a[i+(-37)] * 0.00585336596819982f : 0.0f;
    sum +=  inside ?  a[i+(-36)] * 0.006157499688689468f : 0.0f;
    sum +=  inside ?  a[i+(-35)] * 0.006468452811148505f : 0.0f;
    sum +=  inside ?  a[i+(-34)] * 0.006785685467688546f : 0.0f;
    sum +=  inside ?  a[i+(-33)] * 0.0071086041628354345f : 0.0f;
    sum +=  inside ?  a[i+(-32)] * 0.00743656251587208f : 0.0f;
    sum +=  inside ?  a[i+(-31)] * 0.007768862414304341f : 0.0f;
    sum +=  inside ?  a[i+(-30)] * 0.008104755588184343f : 0.0f;
    sum +=  inside ?  a[i+(-29)] * 0.008443445611305217f : 0.0f;
    sum +=  inside ?  a[i+(-28)] * 0.00878409033132127f : 0.0f;
    sum +=  inside ?  a[i+(-27)] * 0.00912580472668759f : 0.0f;
    sum +=  inside ?  a[i+(-26)] * 0.009467664183997209f : 0.0f;
    sum +=  inside ?  a[i+(-25)] * 0.009808708184870377f : 0.0f;
    sum +=  inside ?  a[i+(-24)] * 0.010147944387071587f : 0.0f;
    sum +=  inside ?  a[i+(-23)] * 0.010484353080049538f : 0.0f;
    sum +=  inside ?  a[i+(-22)] * 0.010816891990671151f : 0.0f;
    sum +=  inside ?  a[i+(-21)] * 0.011144501410610371f : 0.0f;
    sum +=  inside ?  a[i+(-20)] * 0.011466109612714988f : 0.0f;
    sum +=  inside ?  a[i+(-19)] * 0.011780638519768178f : 0.0f;
    sum +=  inside ?  a[i+(-18)] * 0.012087009585442916f : 0.0f;
    sum +=  inside ?  a[i+(-17)] * 0.0123841498439715f : 0.0f;
    sum +=  inside ?  a[i+(-16)] * 0.0126709980821707f : 0.0f;
    sum +=  inside ?  a[i+(-15)] * 0.012946511085023192f : 0.0f;
    sum +=  inside ?  a[i+(-14)] * 0.01320966990406012f : 0.0f;
    sum +=  inside ?  a[i+(-13)] * 0.013459486096355404f : 0.0f;
    sum +=  inside ?  a[i+(-12)] * 0.01369500788105957f : 0.0f;
    sum +=  inside ?  a[i+(-11)] * 0.013915326160093642f : 0.0f;
    sum +=  inside ?  a[i+(-10)] * 0.014119580349907273f : 0.0f;
    sum +=  inside ?  a[i+(-9)] * 0.014306963972088468f : 0.0f;
    sum +=  inside ?  a[i+(-8)] * 0.014476729952094189f : 0.0f;
    sum +=  inside ?  a[i+(-7)] * 0.014628195577443737f : 0.0f;
    sum +=  inside ?  a[i+(-6)] * 0.014760747069362649f : 0.0f;
    sum +=  inside ?  a[i+(-5)] * 0.01487384372505926f : 0.0f;
    sum +=  inside ?  a[i+(-4)] * 0.014967021591525414f : 0.0f;
    sum +=  inside ?  a[i+(-3)] * 0.015039896635936488f : 0.0f;
    sum +=  inside ?  a[i+(-2)] * 0.015092167382336447f : 0.0f;
    sum +=  inside ?  a[i+(-1)] * 0.015123616989276317f : 0.0f;
    sum +=  inside ?  a[i+(0)] * 0.01513411474837013f : 0.0f;
    sum +=  inside ?  a[i+(1)] * 0.015123616989276317f : 0.0f;
    sum +=  inside ?  a[i+(2)] * 0.015092167382336447f : 0.0f;
    sum +=  inside ?  a[i+(3)] * 0.015039896635936488f : 0.0f;
    sum +=  inside ?  a[i+(4)] * 0.014967021591525414f : 0.0f;
    sum +=  inside ?  a[i+(5)] * 0.01487384372505926f : 0.0f;
    sum +=  inside ?  a[i+(6)] * 0.014760747069362649f : 0.0f;
    sum +=  inside ?  a[i+(7)] * 0.014628195577443737f : 0.0f;
    sum +=  inside ?  a[i+(8)] * 0.014476729952094189f : 0.0f;
    sum +=  inside ?  a[i+(9)] * 0.014306963972088468f : 0.0f;
    sum +=  inside ?  a[i+(10)] * 0.014119580349907273f : 0.0f;
    sum +=  inside ?  a[i+(11)] * 0.013915326160093642f : 0.0f;
    sum +=  inside ?  a[i+(12)] * 0.01369500788105957f : 0.0f;
    sum +=  inside ?  a[i+(13)] * 0.013459486096355404f : 0.0f;
    sum +=  inside ?  a[i+(14)] * 0.01320966990406012f : 0.0f;
    sum +=  inside ?  a[i+(15)] * 0.012946511085023192f : 0.0f;
    sum +=  inside ?  a[i+(16)] * 0.0126709980821707f : 0.0f;
    sum +=  inside ?  a[i+(17)] * 0.0123841498439715f : 0.0f;
    sum +=  inside ?  a[i+(18)] * 0.012087009585442916f : 0.0f;
    sum +=  inside ?  a[i+(19)] * 0.011780638519768178f : 0.0f;
    sum +=  inside ?  a[i+(20)] * 0.011466109612714988f : 0.0f;
    sum +=  inside ?  a[i+(21)] * 0.011144501410610371f : 0.0f;
    sum +=  inside ?  a[i+(22)] * 0.010816891990671151f : 0.0f;
    sum +=  inside ?  a[i+(23)] * 0.010484353080049538f : 0.0f;
    sum +=  inside ?  a[i+(24)] * 0.010147944387071587f : 0.0f;
    sum +=  inside ?  a[i+(25)] * 0.009808708184870377f : 0.0f;
    sum +=  inside ?  a[i+(26)] * 0.009467664183997209f : 0.0f;
    sum +=  inside ?  a[i+(27)] * 0.00912580472668759f : 0.0f;
    sum +=  inside ?  a[i+(28)] * 0.00878409033132127f : 0.0f;
    sum +=  inside ?  a[i+(29)] * 0.008443445611305217f : 0.0f;
    sum +=  inside ?  a[i+(30)] * 0.008104755588184343f : 0.0f;
    sum +=  inside ?  a[i+(31)] * 0.007768862414304341f : 0.0f;
    sum +=  inside ?  a[i+(32)] * 0.00743656251587208f : 0.0f;
    sum +=  inside ?  a[i+(33)] * 0.0071086041628354345f : 0.0f;
    sum +=  inside ?  a[i+(34)] * 0.006785685467688546f : 0.0f;
    sum +=  inside ?  a[i+(35)] * 0.006468452811148505f : 0.0f;
    sum +=  inside ?  a[i+(36)] * 0.006157499688689468f : 0.0f;
    sum +=  inside ?  a[i+(37)] * 0.00585336596819982f : 0.0f;
    sum +=  inside ?  a[i+(38)] * 0.005556537545581941f : 0.0f;
    sum +=  inside ?  a[i+(39)] * 0.005267446381971586f : 0.0f;
    sum +=  inside ?  a[i+(40)] * 0.004986470903438759f : 0.0f;
    sum +=  inside ?  a[i+(41)] * 0.004713936741562557f : 0.0f;
    sum +=  inside ?  a[i+(42)] * 0.004450117791161477f : 0.0f;
    sum +=  inside ?  a[i+(43)] * 0.00419523755971528f : 0.0f;
    sum +=  inside ?  a[i+(44)] * 0.00394947078163683f : 0.0f;
    sum +=  inside ?  a[i+(45)] * 0.003712945269538897f : 0.0f;
    sum +=  inside ?  a[i+(46)] * 0.0034857439739843137f : 0.0f;
    sum +=  inside ?  a[i+(47)] * 0.0032679072228954287f : 0.0f;
    sum +=  inside ?  a[i+(48)] * 0.0030594351118147342f : 0.0f;
    sum +=  inside ?  a[i+(49)] * 0.0028602900165330338f : 0.0f;
    sum +=  inside ?  a[i+(50)] * 0.0026703992002119785f : 0.0f;
    sum +=  inside ?  a[i+(51)] * 0.0024896574879993603f : 0.0f;
    sum +=  inside ?  a[i+(52)] * 0.0023179299832409824f : 0.0f;
    sum +=  inside ?  a[i+(53)] * 0.0021550548007040924f : 0.0f;
    sum +=  inside ?  a[i+(54)] * 0.00200084579371474f : 0.0f;
    sum +=  inside ?  a[i+(55)] * 0.0018550952537454528f : 0.0f;
    sum +=  inside ?  a[i+(56)] * 0.0017175765627405672f : 0.0f;
    sum +=  inside ?  a[i+(57)] * 0.0015880467803052096f : 0.0f;
    sum +=  inside ?  a[i+(58)] * 0.0014662491497820617f : 0.0f;
    sum +=  inside ?  a[i+(59)] * 0.001351915509170473f : 0.0f;
    sum +=  inside ?  a[i+(60)] * 0.0012447685947797947f : 0.0f;
    sum +=  inside ?  a[i+(61)] * 0.00114452422742914f : 0.0f;
    sum +=  inside ?  a[i+(62)] * 0.0010508933728874807f : 0.0f;
    sum +=  inside ?  a[i+(63)] * 0.0009635840700714965f : 0.0f;

    ret[i] = sum;
    return;
}
