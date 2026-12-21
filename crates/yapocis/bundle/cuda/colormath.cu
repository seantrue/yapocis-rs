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

#define VXM3
#define DOT3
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


/* A variety of colorspace transforms */

__constant float transforms[] =
{
    // adobe1998_d65.rgb2xyz
    0.5767309f,0.2973769f,0.0270343f,
    0.185554f,0.6273491f,0.0706872f,
    0.1881852f,0.0752741f,0.9911085f,
    // adobe1998_d65.xyz2rgb
    2.041369f,-0.969266f,0.0134474f,
    -0.5649464f,1.8760108f,-0.1183897f,
    -0.3446944f,0.041556f,1.0154096f,
    // apple_d65.rgb2xyz
    0.4497288f,0.2446525f,0.0251848f,
    0.3162486f,0.6720283f,0.1411824f,
    0.1844926f,0.0833192f,0.9224628f,
    // apple_d65.xyz2rgb
    2.9515373f,-1.0851093f,0.0854934f,
    -1.2894116f,1.9908566f,-0.2694964f,
    -0.4738445f,0.0372026f,1.0912975f,
    // best_d50.rgb2xyz
    0.6326696f,0.2284569f,0.0f,
    0.2045558f,0.7373523f,0.0095142f,
    0.1269946f,0.0341908f,0.8156958f,
    // best_d50.xyz2rgb
    1.7552599f,-0.5441336f,0.0063467f,
    -0.4836786f,1.5068789f,-0.0175761f,
    -0.253f,0.0215528f,1.2256959f,
    // beta_d50.rgb2xyz
    0.6712537f,0.3032726f,0.0f,
    0.1745834f,0.6637861f,0.040701f,
    0.1183829f,0.0329413f,0.784509f,
    // beta_d50.xyz2rgb
    1.683227f,-0.7710229f,0.0400013f,
    -0.4282363f,1.7065571f,-0.0885376f,
    -0.2360185f,0.04469f,1.272364f,
    // bruce_d65.rgb2xyz
    0.4674162f,0.2410115f,0.0219101f,
    0.2944512f,0.6835475f,0.0736128f,
    0.1886026f,0.075441f,0.9933071f,
    // bruce_d65.xyz2rgb
    2.7454669f,-0.969266f,0.0112723f,
    -1.1358136f,1.8760108f,-0.1139754f,
    -0.4350269f,0.041556f,1.0132541f,
    // cie_e.rgb2xyz
    0.488718f,0.1762044f,0.0f,
    0.3106803f,0.8129847f,0.0102048f,
    0.2006017f,0.0108109f,0.9897952f,
    // cie_e.xyz2rgb
    2.3706743f,-0.513885f,0.0052982f,
    -0.9000405f,1.4253036f,-0.0146949f,
    -0.4706338f,0.0885814f,1.0093968f,
    // colormatch_d50.rgb2xyz
    0.5093439f,0.274884f,0.0242545f,
    0.3209071f,0.6581315f,0.1087821f,
    0.1339691f,0.0669845f,0.6921735f,
    // colormatch_d50.xyz2rgb
    2.6422874f,-1.1119763f,0.0821699f,
    -1.223427f,2.0590183f,-0.2807254f,
    -0.3930143f,0.0159614f,1.4559877f,
    // donrgb3_d50.rgb2xyz
    0.6457711f,0.2783496f,0.0037113f,
    0.1933511f,0.6879702f,0.0179861f,
    0.1250978f,0.0336802f,0.8035125f,
    // donrgb3_d50.xyz2rgb
    1.7603902f,-0.7126288f,0.0078207f,
    -0.4881198f,1.6527432f,-0.0347411f,
    -0.2536126f,0.0416715f,1.2447743f,
    // eci_d50.rgb2xyz
    0.6502043f,0.3202499f,0.0f,
    0.1780774f,0.6020711f,0.067839f,
    0.1359384f,0.0776791f,0.757371f,
    // eci_d50.xyz2rgb
    1.7827618f,-0.9593623f,0.0859317f,
    -0.4969847f,1.9477962f,-0.1744674f,
    -0.2690101f,-0.0275807f,1.3228273f,
    // ektaspaceps5_d50.rgb2xyz
    0.5938914f,0.2606286f,0.0f,
    0.2729801f,0.7349465f,0.0419969f,
    0.0973485f,0.0044249f,0.7832131f,
    // ektaspaceps5_d50.xyz2rgb
    2.0043819f,-0.7110285f,0.0381263f,
    -0.7304844f,1.6202126f,-0.086878f,
    -0.2450052f,0.0792227f,1.2725438f,
    // ntsc_c.rgb2xyz
    0.6068909f,0.2989164f,0.0f,
    0.1735011f,0.586599f,0.0660957f,
    0.200348f,0.1144845f,1.1162243f,
    // ntsc_c.xyz2rgb
    1.9099961f,-0.9846663f,0.0583056f,
    -0.5324542f,1.999171f,-0.1183781f,
    -0.2882091f,-0.0283082f,0.8975535f,
    // palsecam_d65.rgb2xyz
    0.430619f,0.2220379f,0.0201853f,
    0.3415419f,0.7066384f,0.1295504f,
    0.1783091f,0.0713236f,0.9390944f,
    // palsecam_d65.xyz2rgb
    3.0628971f,-0.969266f,0.0678775f,
    -1.3931791f,1.8760108f,-0.2288548f,
    -0.4757517f,0.041556f,1.069349f,
    // prophoto_d50.rgb2xyz
    0.7976749f,0.2880402f,0.0f,
    0.1351917f,0.7118741f,0.0f,
    0.0313534f,8.57e-05f,0.82521f,
    // prophoto_d50.xyz2rgb
    1.3459433f,-0.5445989f,0.0f,
    -0.2556075f,1.5081673f,0.0f,
    -0.0511118f,0.0205351f,1.2118128f,
    // smpte-c_d65.rgb2xyz
    0.3935891f,0.2124132f,0.0187423f,
    0.3652497f,0.7010437f,0.1119313f,
    0.1916313f,0.0865432f,0.9581563f,
    // smpte-c_d65.xyz2rgb
    3.505396f,-1.0690722f,0.05632f,
    -1.7394894f,1.9778245f,-0.1970226f,
    -0.543964f,0.0351722f,1.0502026f,
    // srgb_d65.rgb2xyz
    0.4124564f,0.2126729f,0.0193339f,
    0.3575761f,0.7151522f,0.119192f,
    0.1804375f,0.072175f,0.9503041f,
    // srgb_d65.xyz2rgb
    3.2404542f,-0.969266f,0.0556434f,
    -1.5371385f,1.8760108f,-0.2040259f,
    -0.4985314f,0.041556f,1.0572252f,
    // wide_d50.rgb2xyz
    0.7161046f,0.2581874f,0.0f,
    0.1009296f,0.7249378f,0.0517813f,
    0.1471858f,0.0168748f,0.7734287f,
    // wide_d50.xyz2rgb
    1.4628067f,-0.5217933f,0.0349342f,
    -0.1840623f,1.4472381f,-0.096893f,
    -0.2743606f,0.0677227f,1.2884099f,
    // adobe_d50.rgb2xyz
    0.6097559f,0.3111242f,0.0194811f,
    0.2052401f,0.625656f,0.0608902f,
    0.149224f,0.0632197f,0.7448387f,
    // adobe_d50.xyz2rgb
    1.9624274f,-0.9787684f,0.0286869f,
    -0.6105343f,1.9161415f,-0.1406752f,
    -0.3413404f,0.033454f,1.3487655f,
    // applergb_d50.rgb2xyz
    0.4755678f,0.2551812f,0.0184697f,
    0.3396722f,0.6725693f,0.1133771f,
    0.14898f,0.0722496f,0.6933632f,
    // applergb_d50.xyz2rgb
    2.8510695f,-1.092768f,0.1027403f,
    -1.3605261f,2.0348871f,-0.2964984f,
    -0.4708281f,0.0227598f,1.4510659f,
    // bruce_d50.rgb2xyz
    0.4941816f,0.2521531f,0.0157886f,
    0.3204834f,0.6844869f,0.0629304f,
    0.149555f,0.06336f,0.7464909f,
    // bruce_d50.xyz2rgb
    2.6502856f,-0.9787684f,0.026457f,
    -1.2014485f,1.9161415f,-0.1361227f,
    -0.4289936f,0.033454f,1.3458542f,
    // cie_d50.rgb2xyz
    0.486887f,0.1746583f,-0.0012563f,
    0.3062984f,0.8247541f,0.0169832f,
    0.1710347f,0.0005877f,0.8094831f,
    // cie_d50.xyz2rgb
    2.3638081f,-0.500594f,0.0141712f,
    -0.867603f,1.3962369f,-0.03064f,
    -0.4988161f,0.1047562f,1.2323842f,
    // ntsc_d50.rgb2xyz
    0.6343706f,0.3109496f,-0.0011817f,
    0.1852204f,0.5915984f,0.0555518f,
    0.144629f,0.097452f,0.7708399f,
    // ntsc_d50.xyz2rgb
    1.8464881f,-0.982663f,0.0736477f,
    -0.5521299f,2.0044755f,-0.145302f,
    -0.2766458f,-0.0690396f,1.3018376f,
    // palsecam_d50.rgb2xyz
    0.4552773f,0.2323025f,0.0145457f,
    0.36755f,0.7077956f,0.1049154f,
    0.1413926f,0.0599019f,0.7057489f,
    // palsecam_d50.xyz2rgb
    2.9603944f,-0.9787684f,0.0844874f,
    -1.4678519f,1.9161415f,-0.2545973f,
    -0.4685105f,0.033454f,1.4216174f,
    // smptec_d50.rgb2xyz
    0.416329f,0.2216999f,0.0136576f,
    0.3931464f,0.7032549f,0.0913604f,
    0.1547446f,0.0750452f,0.720192f,
    // smptec_d50.xyz2rgb
    3.392194f,-1.0770996f,0.0723073f,
    -1.8264027f,2.0213975f,-0.2217902f,
    -0.5385522f,0.0207989f,1.3960932f,
    // srgb_d50.rgb2xyz
    0.4360747f,0.2225045f,0.0139322f,
    0.3850649f,0.7168786f,0.0971045f,
    0.1430804f,0.0606169f,0.7141733f,
    // srgb_d50.xyz2rgb
    3.1338561f,-0.9787684f,0.0719453f,
    -1.6168667f,1.9161415f,-0.2289914f,
    -0.4906146f,0.033454f,1.4052427f,
    // unity
    1,0,0,
    0,1,0,
    0,0,1
};

extern "C" __kernel void transform(float *input, int transform_id, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0)*3;
    size_t tid  = transform_id*9;
    // transforms[] stores each 3x3 matrix column by column, so the rows a, b, c are
    // gathered across it; vxm3 then dots the pixel with each row.
    float3 a = make_float3(transforms[tid+0],transforms[tid+3],transforms[tid+6]);
    float3 b = make_float3(transforms[tid+1],transforms[tid+4],transforms[tid+7]);
    float3 c = make_float3(transforms[tid+2],transforms[tid+5],transforms[tid+8]);
    float3 rgb = make_float3(input[i], input[i+1], input[i+2]);
    float3 xyz = vxm3(rgb, a, b, c);
    output[i]   = xyz.x;
    output[i+1] = xyz.y;
    output[i+2] = xyz.z;
}

// x = X/(X+Y+Z)
// y = Y/(X+Y+Z)
// y = y
extern "C" __kernel void xyz2xyY(float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0)*3;
    float x = input[i];
    float y = input[i+1];
    float z = input[i+2];
    float sum = x+y+z;
    output[i]   = sum != 0.0f ? x/sum : 0.0f;
    output[i+1] = sum != 0.0f ? y/sum : 0.0f;
    output[i+2] = y;
}

// X = x*Y/y
// Y = Y
// Z = ((1−x−y)*Y)/y
extern "C" __kernel void xyY2xyz(float *input, float *output GLOBAL_SIZE_PARAM) {
    RETURN_IF_OUTSIDE(get_global_id(0))
    size_t i = get_global_id(0)*3;
    float x = input[i];
    float y = input[i+1];
    float Y = input[i+2];
    float X = x*Y/y;
    float Z = ((1.0f-x-y)*Y)/y;
    output[i]   = y != 0.0f ? X : 0.0f;
    output[i+1] = y != 0.0f ? Y : 0.0f;
    output[i+2] = y != 0.0f ? Z : 0.0f;
}
