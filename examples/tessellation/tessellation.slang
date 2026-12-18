// Tessellation: a plane of few, large triangles that the hull shader cuts
// into smaller ones where the camera is near, and the domain shader then
// moves with waves.
//   gpuspy view examples/tessellation/tessellation.json    press W for the triangles

struct Scene
{
    float4x4 viewProj;
    float4x4 model;
    float3   cameraPosition;
    float    time;
};

struct Detail
{
    float pixelsPerEdge; // how long an edge of a small triangle should be on screen
    float maxLevel;      // the most an edge is cut into
    float2 resolution;
    float waveHeight;
};

ConstantBuffer<Scene>  scene;
ConstantBuffer<Detail> detail;

struct VertexInput
{
    float3 position;
    float2 uv;
};

// What the vertex shader hands to the hull shader, and that to the domain
// shader: a corner of a patch.
struct ControlPoint
{
    float3 position : POSITION;
    float2 uv       : TEXCOORD;
};

struct PatchConstants
{
    float edges[3] : SV_TessFactor;
    float inside   : SV_InsideTessFactor;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 worldPosition;
    float3 normal;
    float  level;
};

[shader("vertex")]
ControlPoint vertexMain(VertexInput input)
{
    ControlPoint point;
    point.position = mul(scene.model, float4(input.position, 1.0)).xyz;
    point.uv       = input.uv;
    return point;
}

// How many pieces to cut the edge from a to b into: as many as it takes for
// each piece to be about pixelsPerEdge long on screen.
float edgeLevel(float3 a, float3 b)
{
    float3 middle = (a + b) * 0.5;
    float  depth  = max(mul(scene.viewProj, float4(middle, 1.0)).w, 0.01);
    // How large one unit at depth 1 is drawn: the length of the row of the
    // matrix that makes y, which is the same for every point.
    float scale  = length(scene.viewProj[1].xyz);
    float pixels = distance(a, b) * scale / depth * detail.resolution.y * 0.5;
    return clamp(pixels / detail.pixelsPerEdge, 1.0, detail.maxLevel);
}

// Runs once for each patch. An edge is cut by its own length alone, so two
// patches that share it agree and no gap opens between them.
PatchConstants patchConstants(InputPatch<ControlPoint, 3> patch)
{
    PatchConstants constants;
    constants.edges[0] = edgeLevel(patch[1].position, patch[2].position);
    constants.edges[1] = edgeLevel(patch[2].position, patch[0].position);
    constants.edges[2] = edgeLevel(patch[0].position, patch[1].position);
    constants.inside   = (constants.edges[0] + constants.edges[1] + constants.edges[2]) / 3.0;
    return constants;
}

// Runs once for each corner of each patch.
[shader("hull")]
[domain("tri")]
[partitioning("fractional_odd")]
[outputtopology("triangle_cw")] // the winding that faces the camera in gpuspy
[outputcontrolpoints(3)]
[patchconstantfunc("patchConstants")]
ControlPoint hullMain(InputPatch<ControlPoint, 3> patch, uint corner : SV_OutputControlPointID)
{
    return patch[corner];
}

float3 waves(float2 at, float time)
{
    float height = sin(at.x * 1.3 + time * 1.7) * 0.5 + sin(at.y * 2.1 - time * 1.1) * 0.3 +
                   sin((at.x + at.y) * 3.7 + time * 2.3) * 0.12;
    return float3(0.0, height * detail.waveHeight, 0.0);
}

// Runs once for each vertex the tessellator makes; `at` says where in the
// patch it is, as weights of the three corners.
[shader("domain")]
[domain("tri")]
VertexOutput domainMain(PatchConstants constants, float3 at : SV_DomainLocation,
                        const OutputPatch<ControlPoint, 3> patch)
{
    // Two positions as shapes: the mesh as the tessellator cut it, and then
    // with the waves on it.
    float3 flat = patch[0].position * at.x + patch[1].position * at.y + patch[2].position * at.z;
    WATCH_SHAPE(flat);

    // Watches in the domain shader. What the hull shader decided for the
    // patch arrives here as an input, so this is where to look at it.
    float level = constants.inside;
    WATCH(level);
    WATCH_AS("place in the patch", at);

    float3 world = flat + waves(flat.xz, scene.time);
    WATCH_SHAPE_AS("with waves", world);
    float height = world.y;
    WATCH(height);

    // The slope of the waves, from two points a little to the side.
    float3 dx = float3(0.05, 0, 0) + waves(flat.xz + float2(0.05, 0), scene.time) - waves(flat.xz, scene.time);
    float3 dz = float3(0, 0, 0.05) + waves(flat.xz + float2(0, 0.05), scene.time) - waves(flat.xz, scene.time);

    VertexOutput output;
    output.worldPosition = world;
    output.clipPosition  = mul(scene.viewProj, float4(world, 1.0));
    output.normal        = normalize(cross(dz, dx));
    output.level         = level;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    float3 normal = normalize(input.normal);
    float lit = saturate(dot(normal, normalize(float3(0.4, 0.8, 0.3))));
    WATCH(lit);

    // Blue where patches are left nearly whole, orange where they are cut most.
    float3 coarse = float3(0.10, 0.30, 0.75);
    float3 fine   = float3(1.00, 0.55, 0.15);
    float3 color = lerp(coarse, fine, smoothstep(0.15, 0.85, input.level / detail.maxLevel)) * (0.08 + lit * lit * 0.8);
    return float4(color, 1.0);
}
