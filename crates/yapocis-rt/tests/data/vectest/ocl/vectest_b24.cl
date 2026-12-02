
__kernel void lane_sum(__global float4 *v, __global float *out, int n)
{
    int i = get_global_id(0);
    if (i >= n) return;
    out[i] = v[i].x + 10.0f * v[i].y + 100.0f * v[i].z + 1000.0f * v[i].w;
}

__kernel void scale2(__global float2 *v, __global float2 *out, float s, int n)
{
    int i = get_global_id(0);
    if (i >= n) return;
    out[i] = (float2)(v[i].x * s, v[i].y * s);
}
