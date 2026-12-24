// Pass 2 of the toon example: the teapot and the ground in cartoon light.
//   - light comes in a few flat bands instead of a smooth fall-off, each band
//     tinted by a colour of `toonRamp`;
//   - shadows come from the shadow pass: a point is in shadow when the light
//     saw something nearer than it in that direction;
//   - a hard highlight and a rim of light along the edges, brighter than 1 so
//     that the glow passes pick them up.
// The target holds floats, so nothing is cut off at 1 before final.slang.
// It is twice the size of the final picture, which averages 2 by 2 of its
// pixels into one: smoother edges, and no sparkle from details thinner than
// a pixel.

struct Scene
{
    float4x4 viewProj;
    float4x4 model;
    float3   cameraPosition;
};
ConstantBuffer<Scene> scene;

struct Light
{
    float4x4 viewProj;   // "@shadow.viewProj": how the shadow pass saw the scene
    float4x4 proj;       // "@shadow.proj": to turn its depth back into distance
    float3   position;   // "@shadow.cameraPosition": the light is its camera
    float2   mapSize;    // "@shadow.resolution"
    float3   colour;
    float    bias;       // how much nearer, in scene units, an occluder must be
    float    normalOffset; // how far along the normal the shadow map is looked up from
};
ConstantBuffer<Light> light;

struct Toon
{
    float3 potColour;
    float3 groundColour;
    float  bands;            // steps of light, from shadow to full
    float  softness;         // 0: hard steps, 1: smooth
    float  highlightSize;
    float  highlightStrength;
    float3 rimColour;
    float  rimSize;
    float  rimStrength;
};
ConstantBuffer<Toon> toon;

Sampler2D shadowMap;   // "shadow.depth"
Sampler2D toonRamp;    // a gradient: left the colour of the darkest band, right the lit one

struct VertexInput
{
    float3 position : POSITION;
    float3 normal   : NORMAL;
    float4 colour   : COLOR;     // teapot.obj: which part; 0.2 is the ground
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 world;
    float3 normal;
    float  ground;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    VertexOutput output;
    float4 world = mul(scene.model, float4(input.position, 1.0));
    output.clipPosition = mul(scene.viewProj, world);
    output.world = world.xyz;
    output.normal = mul((float3x3)scene.model, input.normal);
    output.ground = input.colour.r < 0.3 ? 1.0 : 0.0;
    return output;
}

// Distance from the light along its view, from what its depth target holds.
float lightDistance(float depth)
{
    // proj maps a view-space z to depth = (A z + B) / -z; this is that undone.
    float a = light.proj[2][2], b = light.proj[2][3];
    return b / (depth + a);
}

// 1 where the light reaches `world`, 0 where something is in the way, and in
// between at the edge of a shadow: 3 by 3 looks into the shadow map averaged.
// Where the light only grazes the surface, one texel of the shadow map covers
// a long stretch of it, and the surface would shadow itself in stripes
// ("shadow acne"); looking up from a little above the surface avoids that.
float shadowAt(float3 world, float3 normal, float nDotL)
{
    world += normal * light.normalOffset * (1.0 - nDotL);
    float4 clip = mul(light.viewProj, float4(world, 1.0));
    float2 uv = clip.xy / clip.w * 0.5 + 0.5;   // clip y points down, as v does
    WATCH_AS("shadow map uv", uv);
    if (any(uv < 0.0) || any(uv > 1.0) || clip.w <= 0.0) return 1.0;   // the light did not look here

    float receiver = clip.w;   // this point's distance from the light
    WATCH_AS("distance from the light", receiver);
    WATCH_AS("occluder distance", lightDistance(shadowMap.Sample(uv).r));

    float2 texel = 1.0 / light.mapSize;
    float lit = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
        {
            float occluder = lightDistance(shadowMap.Sample(uv + float2(x, y) * texel).r);
            lit += receiver - light.bias <= occluder ? 1.0 : 0.0;
        }
    return lit / 9.0;
}

// 0..1 light in `bands` flat steps, the steps blended over `softness`.
float toonSteps(float light, float bands, float softness)
{
    float t = light * bands;
    float band = floor(t);
    float blend = smoothstep(1.0 - max(softness, 1e-3), 1.0, frac(t));
    return saturate(min(band + blend, bands - 1.0) / max(bands - 1.0, 1.0));
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input, bool front : SV_IsFrontFace) : SV_Target
{
    float3 n = normalize(input.normal);
    if (!front) n = -n;
    float3 toLight = normalize(light.position - input.world);
    float3 toCamera = normalize(scene.cameraPosition - input.world);
    bool ground = input.ground > 0.5;
    WATCH(ground);

    float nDotL = dot(n, toLight);
    WATCH(nDotL);
    float shadow = nDotL > 0.0 ? shadowAt(input.world, n, nDotL) : 0.0;
    WATCH_AS("lit (shadow map)", shadow);

    float amount = saturate(nDotL) * shadow;
    float band = toonSteps(amount, toon.bands, toon.softness);
    WATCH_AS("light before bands", amount);
    WATCH_AS("light in bands", band);

    float3 albedo = ground ? toon.groundColour : toon.potColour;
    float3 colour = albedo * toonRamp.Sample(float2(band, 0.5)).rgb * light.colour;

    // A highlight with a hard edge: Blinn-Phong cut off at a size.
    float3 halfway = normalize(toLight + toCamera);
    float facing = saturate(dot(n, halfway));
    float highlight = smoothstep(1.0 - toon.highlightSize, 1.0 - toon.highlightSize * 0.8, facing) * shadow;
    // Rim: where the surface turns away from the camera, on the lit side.
    float edge = 1.0 - saturate(dot(n, toCamera));
    float rim = smoothstep(1.0 - toon.rimSize, 1.0 - toon.rimSize * 0.85, edge) * smoothstep(0.0, 0.3, nDotL);
    if (ground) highlight = rim = 0.0;
    WATCH(highlight);
    WATCH(rim);

    colour += light.colour * highlight * toon.highlightStrength;
    colour += toon.rimColour * rim * toon.rimStrength;
    WATCH_AS("colour (can be over 1)", colour);
    return float4(colour, 1.0);
}
