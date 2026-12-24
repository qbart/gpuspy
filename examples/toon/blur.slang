// Passes 5 and 6 of the toon example: a Gaussian blur along one direction.
// "blurX" runs it across the bright parts, "blurY" down what blurX made: two
// cheap blurs that add up to one round one.

struct Params
{
    float2 resolution;   // "@resolution"
    float2 direction;    // [1, 0] across, [0, 1] down
    float  spread;       // pixels between taps: wider glow, fewer taps per pixel
};
ConstantBuffer<Params> params;

Sampler2D source;   // "bright.color", then "blurX.color"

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

static const float kWeights[5] = { 0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216 };

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float2 step = params.direction * params.spread / params.resolution;
    float3 sum = source.Sample(input.uv).rgb * kWeights[0];
    for (int i = 1; i < 5; i++)
    {
        sum += source.Sample(input.uv + step * i).rgb * kWeights[i];
        sum += source.Sample(input.uv - step * i).rgb * kWeights[i];
    }
    return float4(sum, 1.0);
}
