// A toon-shaded sphere whose light, colours and pulse all come from the
// project file: see inputs.json for a formula, a colour and a gradient.

struct Camera
{
    float4x4 viewProj;
    float4x4 model;
};

struct Look
{
    float2 lightAngle; // around the sphere and above the horizon, in radians
    float  pulse;      // 0..1
    float3 tint;
    float4 rim;        // colour and strength of the light on the edge
};

ConstantBuffer<Camera> camera;
ConstantBuffer<Look>   look;
Sampler2D rampMap;     // dark on the left, lit on the right

struct VertexInput
{
    float3 position;
    float3 normal;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldNormal;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    VertexOutput output;
    output.clipPosition = mul(camera.viewProj, mul(camera.model, float4(input.position, 1.0)));
    output.worldNormal  = mul((float3x3)camera.model, input.normal);
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.worldNormal);
    float3 lightDir = float3(cos(look.lightAngle.x) * cos(look.lightAngle.y),
                             sin(look.lightAngle.y),
                             sin(look.lightAngle.x) * cos(look.lightAngle.y));
    WATCH(lightDir);

    // 0 where the surface faces away from the light, 1 where it faces it.
    float lit = dot(n, lightDir) * 0.5 + 0.5;
    WATCH(lit);

    float3 ramp = rampMap.Sample(float2(lit, 0.5)).rgb;
    WATCH(ramp);

    float3 color = ramp * look.tint + look.rim.rgb * look.rim.a * look.pulse * pow(1.0 - lit, 4.0);
    return float4(color, 1.0);
}
