// Pass 4 of the toon example: what of the scene is bright enough to glow, at
// half the size. The scene is in floats, so the highlight and the rim light,
// which scene.slang makes brighter than 1, stand out from the rest.

struct Params
{
    float2 resolution;   // "@resolution": of this pass, half the scene's
    float  threshold;    // brightness from which a pixel glows
    float  knee;         // how gently the glow starts below that
};
ConstantBuffer<Params> params;

Sampler2D source;   // "scene.color"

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
    // The scene is 4 times this pass's size, so 4 by 4 of its pixels make one
    // here. Four samples, each between 2 by 2 of them, average all 16: small
    // highlights do not flicker in and out.
    float2 texel = 0.25 / params.resolution;
    float3 colour = 0.25 * (source.Sample(input.uv + float2(-texel.x, -texel.y)).rgb +
                            source.Sample(input.uv + float2( texel.x, -texel.y)).rgb +
                            source.Sample(input.uv + float2(-texel.x,  texel.y)).rgb +
                            source.Sample(input.uv + float2( texel.x,  texel.y)).rgb);

    float brightness = max(colour.r, max(colour.g, colour.b));
    WATCH(brightness);

    // A soft threshold: nothing below threshold - knee, all of what is above
    // the threshold, and a curve between.
    float knee = max(params.knee, 1e-4);
    float soft = clamp(brightness - params.threshold + knee, 0.0, 2.0 * knee);
    soft = soft * soft / (4.0 * knee);
    float kept = max(soft, brightness - params.threshold) / max(brightness, 1e-4);
    WATCH_AS("share kept", kept);

    return float4(colour * kept, 1.0);
}
