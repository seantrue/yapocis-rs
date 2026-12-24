/* Multiple one-dimensional convolutions given names and kernels at compile time */


__kernel
void hamming5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void hamming9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void hamming13(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-6;
    i = get_global_id(0);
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

__kernel
void hamming17(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-8;
    i = get_global_id(0);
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

__kernel
void hamming25(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-12;
    i = get_global_id(0);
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

__kernel
void hann5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void hann9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void hann13(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-6;
    i = get_global_id(0);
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

__kernel
void hann17(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-8;
    i = get_global_id(0);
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

__kernel
void hann25(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-12;
    i = get_global_id(0);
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

__kernel
void blackman7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void blackman11(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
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

__kernel
void blackman15(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-7;
    i = get_global_id(0);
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

__kernel
void blackman21(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-10;
    i = get_global_id(0);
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

__kernel
void bartlett5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void bartlett9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void bartlett13(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-6;
    i = get_global_id(0);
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

__kernel
void bartlett17(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-8;
    i = get_global_id(0);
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

__kernel
void box3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 0.33333334f;
       sum = sum + a[i+(0)] * 0.33333334f;
       sum = sum + a[i+(1)] * 0.33333334f;
    }
    ret[i] = sum;
    return;
}

__kernel
void box5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void box7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void box9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void box11(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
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

__kernel
void box15(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-7;
    i = get_global_id(0);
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

__kernel
void box21(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-10;
    i = get_global_id(0);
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

__kernel
void triangle3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 0.0f;
       sum = sum + a[i+(0)] * 1.0f;
       sum = sum + a[i+(1)] * 0.0f;
    }
    ret[i] = sum;
    return;
}

__kernel
void triangle5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void triangle7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void triangle9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void triangle11(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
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

__kernel
void binomial3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 0.25f;
       sum = sum + a[i+(0)] * 0.5f;
       sum = sum + a[i+(1)] * 0.25f;
    }
    ret[i] = sum;
    return;
}

__kernel
void binomial5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void binomial7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void binomial9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void deriv13(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -0.5f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 0.5f;
    }
    ret[i] = sum;
    return;
}

__kernel
void deriv15(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void deriv17(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void deriv23(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * 1.0f;
       sum = sum + a[i+(0)] * -2.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

__kernel
void deriv25(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void deriv27(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void sobel3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

__kernel
void prewitt3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

__kernel
void sharpen3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 3.0f;
       sum = sum + a[i+(1)] * -1.0f;
    }
    ret[i] = sum;
    return;
}

__kernel
void sharpen5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void unsharp3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -0.33333334f;
       sum = sum + a[i+(0)] * 1.6666666f;
       sum = sum + a[i+(1)] * -0.33333334f;
    }
    ret[i] = sum;
    return;
}

__kernel
void unsharp5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void unsharp7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void dog5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void dog7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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

__kernel
void dog9(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-4;
    i = get_global_id(0);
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

__kernel
void dog11(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-5;
    i = get_global_id(0);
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

__kernel
void edge3(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-1;
    i = get_global_id(0);
    sum = 0.0f;
    if ((i > 1) &&  (i < right)) {
       sum = sum + a[i+(-1)] * -1.0f;
       sum = sum + a[i+(0)] * 0.0f;
       sum = sum + a[i+(1)] * 1.0f;
    }
    ret[i] = sum;
    return;
}

__kernel
void edge5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void savgol5(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-2;
    i = get_global_id(0);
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

__kernel
void savgol7(int width, __global float* a, __global float* ret )
{
    size_t i;
    float sum;
    size_t right;
    right = width-3;
    i = get_global_id(0);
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
