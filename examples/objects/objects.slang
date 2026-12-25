// Colours each object of the scene apart, lit from one side.
#include "gpuspy.slang"

struct Scene { float4x4 viewProj; float4x4 model; };
ConstantBuffer<Scene> scene;

struct VertexIn  { float3 position : POSITION; float3 normal : NORMAL; float object : OBJECT; };
struct VertexOut { float4 position : SV_Position; float3 normal : NORMAL; nointerpolation float object : OBJECT; };

[shader("vertex")]
VertexOut vertexMain(VertexIn v)
{
    VertexOut o;
    float4 world = mul(scene.model, float4(v.position, 1));
    o.position = mul(scene.viewProj, world);
    o.normal = mul((float3x3)scene.model, v.normal);
    o.object = v.object;
    return o;
}

[shader("fragment")]
float4 fragmentMain(VertexOut i) : SV_Target
{
    uint object = uint(round(i.object));
    WATCH_AS("object", object);
    float3 palette[4] = { float3(0.9, 0.35, 0.25), float3(0.3, 0.6, 0.9), float3(0.5, 0.8, 0.4), float3(0.9, 0.8, 0.3) };
    float light = 0.25 + 0.75 * saturate(dot(normalize(i.normal), normalize(float3(0.4, 1, 0.3))));
    WATCH_AS("light", light);
    return float4(palette[object % 4] * light, 1);
}
