
#include <metal_stdlib>
using namespace metal;

kernel void lane_sum(device float4 *v [[ buffer(0) ]],
                     device float *out [[ buffer(1) ]],
                     constant int &n [[ buffer(2) ]],
                     uint i [[ thread_position_in_grid ]])
{
    if ((int)i >= n) return;
    out[i] = v[i].x + 10.0f * v[i].y + 100.0f * v[i].z + 1000.0f * v[i].w;
}

kernel void scale2(device float2 *v [[ buffer(0) ]],
                   device float2 *out [[ buffer(1) ]],
                   constant float &s [[ buffer(2) ]],
                   constant int &n [[ buffer(3) ]],
                   uint i [[ thread_position_in_grid ]])
{
    if ((int)i >= n) return;
    out[i] = float2(v[i].x * s, v[i].y * s);
}
