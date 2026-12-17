// Second pass of the "compute" example: a lit cube with the image the compute
// shader made on every face.

struct Camera
{
    float4x4 viewProj;
    float4x4 model;
};
ConstantBuffer<Camera> camera;

Sampler2D pattern;   // "field.color" in the project file

struct VertexInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
    float2 uv       : TEXCOORD0;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldNormal;
    float2 uv;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    VertexOutput output;
    float4 world = mul(camera.model, float4(input.position, 1.0));
    output.clipPosition = mul(camera.viewProj, world);
    output.worldNormal = mul((float3x3)camera.model, input.normal);
    output.uv = input.uv;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.worldNormal);
    float diffuse = max(dot(n, normalize(float3(0.4, 0.8, 0.3))), 0.0);
    float3 albedo = pattern.Sample(input.uv).rgb;
    WATCH(albedo);

    return float4(albedo * (0.25 + diffuse), 1.0);
}
