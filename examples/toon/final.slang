// Pass 7 of the toon example: everything put together.
//   - an outline where the distance, the facing or the part of neighbouring
//     pixels jumps;
//   - the glow (blurY) added on top of the scene;
//   - tone mapping from the scene's floats down to what a screen shows;
//   - a sky behind, and darker corners.

struct Post
{
    float2   resolution;     // "@resolution"
    float4x4 proj;           // "@scene.proj": to turn depth back into distance
    float    exposure;
    float    bloomStrength;
    float    outlineWidth;   // pixels
    float    depthEdge;      // how much farther a neighbour must be, as a part of the distance
    float    normalEdge;     // how differently it must face, 0..2
    float3   outlineColour;
    float3   skyTop;
    float3   skyBottom;
    float    vignette;
};
ConstantBuffer<Post> post;

// scene and normals are twice this pass's size: a sample between four of
// their pixels, which is where this pass's pixels fall, is their average.
Sampler2D sceneColor;     // "scene.color"
Sampler2D sceneDepth;     // "scene.depth"
Sampler2D sceneNormals;   // "normals.color": the normal, and the part in alpha
Sampler2D bloom;          // "blurY.color"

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

float distanceAt(float2 uv)
{
    float a = post.proj[2][2], b = post.proj[2][3];
    return b / (sceneDepth.Sample(uv).r + a);
}

float3 normalAt(float2 uv)
{
    return sceneNormals.Sample(uv).rgb * 2.0 - 1.0;
}

// A fit of the ACES film curve (Krzysztof Narkowicz): bright colours bend
// down towards 1 instead of being cut off.
float3 aces(float3 x)
{
    return saturate((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14));
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float2 uv = input.uv;
    float2 step = post.outlineWidth / post.resolution;

    // Outline: compare this pixel with four around it.
    float d = distanceAt(uv);
    float3 n = normalAt(uv);
    WATCH_AS("distance", d);
    float part = sceneNormals.Sample(uv).a;
    bool onMesh = part > 0.1;
    float depthJump = 0.0, normalJump = 0.0, partJump = 0.0;
    float2 offsets[4] = { float2(step.x, 0), float2(-step.x, 0), float2(0, step.y), float2(0, -step.y) };
    for (int i = 0; i < 4; i++)
    {
        float other = distanceAt(uv + offsets[i]);
        // Only the nearer side of a jump gets the line, so lines stay thin.
        depthJump = max(depthJump, (other - d) / d);
        if (onMesh) normalJump = max(normalJump, 1.0 - dot(n, normalAt(uv + offsets[i])));
        // The part only on one side as well: the one with the higher number.
        partJump = max(partJump, part - sceneNormals.Sample(uv + offsets[i]).a);
    }
    WATCH_AS("depth jump", depthJump);
    WATCH_AS("normal jump", normalJump);
    WATCH_AS("part jump", partJump);
    float outline = max(smoothstep(post.depthEdge, post.depthEdge * 1.5, depthJump),
                        smoothstep(post.normalEdge, post.normalEdge * 1.5, normalJump));
    outline = max(outline, smoothstep(0.05, 0.1, partJump));
    WATCH(outline);

    // The scene, or the sky where nothing was drawn.
    float3 colour = onMesh ? sceneColor.Sample(uv).rgb : lerp(post.skyTop, post.skyBottom, uv.y);
    float3 glow = bloom.Sample(uv).rgb * post.bloomStrength;
    WATCH(glow);
    float3 hdr = (colour + glow) * post.exposure;
    WATCH_AS("before tone mapping", hdr);

    float3 mapped = aces(hdr);
    mapped = lerp(mapped, post.outlineColour, outline);

    float2 fromCentre = uv - 0.5;
    mapped *= 1.0 - post.vignette * dot(fromCentre, fromCentre) * 2.0;
    WATCH_AS("after tone mapping", mapped);

    // The target is sRGB: the shader writes linear values.
    return float4(mapped, 1.0);
}
