// Pass 3 of the toon example: which way each pixel faces, as the camera sees
// it, and which part of the teapot it is of. final.slang draws an outline
// where either changes sharply, which finds what depth alone misses: creases,
// and where the lid, the handle and the spout meet the body.

struct Camera
{
    float4x4 viewProj;
    float4x4 view;
    float4x4 model;
};
ConstantBuffer<Camera> camera;

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 viewNormal;
    float  part;
};

[shader("vertex")]
VertexOutput vertexMain(float3 position : POSITION, float3 normal : NORMAL, float4 colour : COLOR)
{
    VertexOutput output;
    output.clipPosition = mul(camera.viewProj, mul(camera.model, float4(position, 1.0)));
    // The model only turns and moves the mesh, so its 3x3 turns normals too.
    float3 world = mul((float3x3)camera.model, normal);
    output.viewNormal = mul((float3x3)camera.view, world);
    output.part = colour.r;   // teapot.obj: 1 the body, 0.8 the lid, ... 0.2 the ground
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input, bool front : SV_IsFrontFace) : SV_Target
{
    float3 n = normalize(input.viewNormal);
    if (!front) n = -n;   // inside the spout: the back of the surface
    WATCH_AS("view normal", n);

    WATCH_AS("part", input.part);

    // -1..1 packed into 0..1: x is red, y green, towards the camera blue.
    // Alpha is the part; the background is cleared to 0.
    return float4(n * 0.5 + 0.5, input.part);
}
