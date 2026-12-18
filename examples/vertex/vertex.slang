// Watches in the vertex shader. Each ring of the sphere is pushed in or out
// by a wave; what the vertex shader works out on the way is watched there.
//   gpuspy view examples/vertex/vertex.json

struct Camera
{
    float4x4 viewProj;
    float4x4 model;
    float    time;
};

ConstantBuffer<Camera> camera;

struct VertexInput
{
    float3 position;
    float3 normal;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldNormal;
    float  height;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input, uint vertexId : SV_VertexID)
{
    // A float is shown blended across each triangle, as the pixels get it.
    float height = sin(input.position.y * 12.0 - camera.time * 4.0) * 0.06;
    WATCH(height);

    // A position can be watched as a shape: next to its values there is then
    // a picture of the mesh drawn where it is. See examples/transforms.
    float3 world = mul(camera.model, float4(input.position + input.normal * height, 1.0)).xyz;
    WATCH_SHAPE(world);

    // Whole numbers and bools are not blended: a triangle shows what its
    // first vertex had.
    int ring = int(floor(input.position.y * 6.0));
    WATCH(ring);
    WATCH(vertexId);

    VertexOutput output;
    output.clipPosition = mul(camera.viewProj, float4(world, 1.0));
    output.worldNormal  = mul((float3x3)camera.model, input.normal);
    output.height       = height;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.worldNormal);
    float lit = max(dot(n, normalize(float3(0.4, 1.0, 0.3))), 0.0);
    WATCH(lit);

    float3 low  = float3(0.10, 0.25, 0.60);
    float3 high = float3(1.00, 0.75, 0.30);
    float3 color = lerp(low, high, input.height / 0.12 + 0.5) * (0.15 + lit);
    return float4(color, 1.0);
}
