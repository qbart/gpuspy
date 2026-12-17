// A compute shader: one thread per cell of a grid works out a Julia set and
// writes its colour to an image, which the second pass (surface.slang) puts
// on a mesh. The watches are kept per cell, the way a fragment shader's are
// kept per pixel.
//   gpuspy view examples/compute/compute.json

struct Params
{
    float2 resolution;   // the size of the grid: the pass's "size"
    float  time;
    uint   maxIterations;
};
ConstantBuffer<Params> params;

// What the pass shows and later passes read as "field.color". With no
// [format] it is rgba32f; "colorFormat": "rgba8" in the project changes that.
RWTexture2D<float4> result;

float3 palette(float t)
{
    return 0.5 + 0.5 * cos(6.28318 * (t + float3(0.0, 0.33, 0.67)));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void computeMain(uint3 id : SV_DispatchThreadID)
{
    // Threads come in groups of 8x8, so the last groups can reach past the
    // edge of a grid whose size is no multiple of 8.
    if (any(id.xy >= uint2(params.resolution))) return;

    float2 uv = (float2(id.xy) + 0.5) / params.resolution;
    float2 z = (uv * 2.0 - 1.0) * 1.5;
    float angle = 2.0 + params.time * 0.3;
    float2 c = 0.7885 * float2(cos(angle), sin(angle));
    WATCH(c);

    uint iterations = 0;
    while (iterations < params.maxIterations && dot(z, z) < 16.0)
    {
        z = float2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c;
        iterations++;
    }
    bool escaped = iterations < params.maxIterations;
    WATCH(iterations);
    WATCH(escaped);
    WATCH_AS("z at the end", z);
    CAPTURE_IF(any(isnan(z)));

    // Fractions of an iteration, so that the colour has no steps.
    float smooth = float(iterations) - log2(max(log2(dot(z, z)) * 0.5, 1e-6));
    float3 rgb = escaped ? palette(smooth * 0.04) * saturate(smooth / 10.0) : float3(0.0);
    WATCH(rgb);
    result[id.xy] = float4(rgb, 1.0);
}
