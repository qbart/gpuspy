// Pass 1 of the toon example: the scene seen from the light. What matters is
// the depth target: scene.slang reads it ("shadow.depth") to tell whether
// anything stands between a point and the light.

struct Light
{
    float4x4 viewProj;   // "@viewProj": this pass's camera is the light
    float4x4 model;
    float    near, far;  // only to spread the picture's grey over the distances
};
ConstantBuffer<Light> light;

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float  distance;     // from the light, along its view
};

[shader("vertex")]
VertexOutput vertexMain(float3 position : POSITION)
{
    VertexOutput output;
    output.clipPosition = mul(light.viewProj, mul(light.model, float4(position, 1.0)));
    output.distance = output.clipPosition.w;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    // What goes into the depth target: 0 at the light's near plane, 1 at its
    // far one, most of the range spent close to the light.
    float depth = input.clipPosition.z;
    WATCH(depth);
    WATCH_AS("distance from the light", input.distance);

    // The picture: near is bright, far is dark.
    float shade = 1.0 - saturate((input.distance - light.near) / (light.far - light.near));
    return float4(shade.xxx, 1.0);
}
