// A procedural fullscreen shader with a bug that only shows up at certain
// times: `falloff` becomes NaN once the ring grows past 0.7.
// Run it with:  gpuspy run examples/pulse/pulse.json
// The CAPTURE_IF below saves exactly the frames where that happens.

struct FrameParams
{
    float2 resolution;
    float  time;
};
ConstantBuffer<FrameParams> frame;

struct VertexOutput
{
    float4 position : SV_Position;
    float2 uv;
};

[shader("vertex")]
VertexOutput vertexMain(float3 position, float2 uv)
{
    VertexOutput output;
    output.position = float4(position, 1.0);
    output.uv = uv;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float2 p = input.uv * 2.0 - 1.0;
    p.x *= frame.resolution.x / frame.resolution.y;

    float radius = 0.2 + 0.6 * frac(frame.time);   // the ring grows once per second
    float ring = smoothstep(0.04, 0.0, abs(length(p) - radius));
    WATCH(radius);
    WATCH(ring);

    float falloff = sqrt(0.7 - radius);            // NaN when radius > 0.7
    WATCH(falloff);
    CAPTURE_IF(isnan(falloff));

    float3 color = float3(0.1, 0.5, 1.0) * ring * falloff;
    return float4(color, 1.0);
}
