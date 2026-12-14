// Second pass of the "passes" example: draws the first pass's colour with a
// dark outline wherever its depth changes abruptly.

struct Params
{
    float2 resolution;
    float  threshold;
};
ConstantBuffer<Params> params;

Sampler2D sceneColor;   // "scene.color" in the project file
Sampler2D sceneDepth;   // "scene.depth"

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float2 uv;
};

[shader("vertex")]
VertexOutput vertexMain(float3 position : POSITION, float2 uv : TEXCOORD0)
{
    VertexOutput output;
    output.clipPosition = float4(position, 1.0);
    output.uv = uv;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float2 texel = 1.0 / params.resolution;
    float depth = sceneDepth.Sample(input.uv).r;
    WATCH(depth);

    // Largest depth difference to the four neighbours.
    float edge = 0.0;
    edge = max(edge, abs(depth - sceneDepth.Sample(input.uv + float2(texel.x, 0)).r));
    edge = max(edge, abs(depth - sceneDepth.Sample(input.uv - float2(texel.x, 0)).r));
    edge = max(edge, abs(depth - sceneDepth.Sample(input.uv + float2(0, texel.y)).r));
    edge = max(edge, abs(depth - sceneDepth.Sample(input.uv - float2(0, texel.y)).r));
    WATCH(edge);

    bool outline = edge > params.threshold;
    WATCH(outline);

    float3 scene = sceneColor.Sample(input.uv).rgb;
    return float4(outline ? float3(0.0) : scene, 1.0);
}
