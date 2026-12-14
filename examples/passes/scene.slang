// First pass of the "passes" example: a lit object, rendered into a float
// target that the second pass (outline.slang) reads.

struct Camera
{
    float4x4 viewProj;
    float4x4 model;
};
ConstantBuffer<Camera> camera;

struct VertexInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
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
    float4 world = mul(camera.model, float4(input.position, 1.0));
    output.clipPosition = mul(camera.viewProj, world);
    output.worldNormal = mul((float3x3)camera.model, input.normal);
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.worldNormal);
    float diffuse = max(dot(n, normalize(float3(0.4, 0.8, 0.3))), 0.0);
    WATCH(n);
    WATCH(diffuse);
    WATCH_AS("depth", input.clipPosition.z);

    float3 color = float3(0.9, 0.55, 0.2) * (0.08 + diffuse);
    return float4(color, 1.0);
}
