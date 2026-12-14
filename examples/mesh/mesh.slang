// Sample vertex + fragment shader in Slang, targeting Vulkan (SPIR-V).
// Run it in the playground with:  gpuspy run examples/mesh/mesh.json

// ---- Descriptor set 0: per-frame data -------------------------------------
struct Camera
{
    float4x4 viewProj;
    float3   position;
    float    time;
};

[[vk::binding(0, 0)]] ConstantBuffer<Camera> camera;

// ---- Descriptor set 1: per-material data ----------------------------------
// Sampler2D is a combined image sampler (VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER).
[[vk::binding(0, 1)]] Sampler2D albedoMap;

// ---- Push constants: per-draw data ----------------------------------------
struct DrawParams
{
    float4x4 model;
    float4   tint;
};

[[vk::push_constant]] DrawParams draw;

// ---- Vertex stage ---------------------------------------------------------
struct VertexInput
{
    [[vk::location(0)]] float3 position;
    [[vk::location(1)]] float3 normal;
    [[vk::location(2)]] float2 uv;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldPosition;
    float3 worldNormal;
    float2 uv;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    float4 world = mul(draw.model, float4(input.position, 1.0));

    VertexOutput output;
    output.clipPosition  = mul(camera.viewProj, world);
    output.worldPosition = world.xyz;
    // Fine for uniform scale; use the inverse-transpose for non-uniform scale.
    output.worldNormal   = mul((float3x3)draw.model, input.normal);
    output.uv            = input.uv;
    return output;
}

// ---- Fragment stage -------------------------------------------------------
static const float3 kLightDir = normalize(float3(0.4, 1.0, 0.3));

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 n = normalize(input.worldNormal);
    float3 v = normalize(camera.position - input.worldPosition);
    float3 h = normalize(kLightDir + v);

    float4 albedo = albedoMap.Sample(input.uv) * draw.tint;
    WATCH(albedo);
    WATCH(n);

    float diffuse  = max(dot(n, kLightDir), 0.0);
    float specular = pow(max(dot(n, h), 0.0), 32.0);
    WATCH(diffuse);
    WATCH_AS("spec", specular);

    float3 color = albedo.rgb * (0.05 + diffuse) + specular * 0.25;
    CAPTURE_IF(any(isnan(color)));
    return float4(color, albedo.a);
}
