// A geometry shader: it gets each triangle of the mesh whole and decides what
// to hand on. This one moves every triangle out along its own normal as a
// wave passes, shrinks it, and tells the fragment shader where its edges are.
//   gpuspy view examples/geometry/geometry.json

struct Scene
{
    float4x4 viewProj;
    float4x4 model;
    float    time;
};

struct Burst
{
    float push;      // how far a triangle moves out at the top of the wave
    float shrink;    // how much of its size it loses there, 0..1
    float waves;     // how many waves fit the mesh from bottom to top
    float edgeWidth; // of the outline, in pixels
};

ConstantBuffer<Scene> scene;
ConstantBuffer<Burst> burst;

struct VertexInput
{
    float3 position;
    float3 normal;
};

// What the vertex shader hands to the geometry shader: a corner of a
// triangle, in the world.
struct Corner
{
    float3 position : POSITION;
};

struct GeometryOutput
{
    float4 clipPosition : SV_Position;
    float3 normal; // of the whole triangle
    float3 corner; // (1,0,0), (0,1,0), (0,0,1): blended, it tells how far the edges are
    float  wave;
};

[shader("vertex")]
Corner vertexMain(VertexInput input)
{
    Corner corner;
    corner.position = mul(scene.model, float4(input.position, 1.0)).xyz;
    return corner;
}

// Runs once for each triangle, with its three corners.
[shader("geometry")]
[maxvertexcount(3)]
void geometryMain(triangle Corner input[3], inout TriangleStream<GeometryOutput> stream,
                  uint triangleId : SV_PrimitiveID)
{
    float3 a = input[0].position, b = input[1].position, c = input[2].position;
    float3 across = cross(b - a, c - a);
    float3 normal = normalize(across);
    float3 centre = (a + b + c) / 3.0;
    float  area   = length(across) * 0.5;

    // A wave that travels up the mesh.
    float wave = sin(centre.y * burst.waves * 3.14159 - scene.time * 2.5);
    wave = saturate(wave);
    wave *= wave;

    // Watches in the geometry shader. Each vertex that is appended takes
    // along what was watched up to then, so these are the same for all
    // three and show on the whole triangle.
    WATCH_AS("face normal", normal);
    WATCH(area);
    WATCH(wave);
    WATCH_AS("triangle", triangleId);

    for (uint i = 0; i < 3; i++)
    {
        // Two positions as shapes. A vertex takes along what was watched up
        // to the moment it is appended, so each is where its own corner was.
        WATCH_SHAPE_AS("as it came", input[i].position);
        float3 position = lerp(input[i].position, centre, burst.shrink * wave) + normal * burst.push * wave;
        WATCH_SHAPE_AS("pushed out", position);

        GeometryOutput output;
        output.clipPosition = mul(scene.viewProj, float4(position, 1.0));
        output.normal = normal;
        output.corner = float3(i == 0 ? 1.0 : 0.0, i == 1 ? 1.0 : 0.0, i == 2 ? 1.0 : 0.0);
        output.wave   = wave;

        // Watched again for every vertex, this one differs between them and
        // is blended across the triangle like any float.
        WATCH_AS("corner", output.corner);
        stream.Append(output);
    }
    stream.RestartStrip();
}

[shader("fragment")]
float4 fragmentMain(GeometryOutput input, bool front : SV_IsFrontFace) : SV_Target
{
    float3 normal = front ? input.normal : -input.normal;
    float lit = saturate(dot(normal, normalize(float3(0.4, 0.8, 0.5)))) * 0.85 + 0.15;

    // How many pixels it is to the nearest edge: a corner's number falls to
    // zero on the edge across from it.
    float3 perPixel = fwidth(input.corner);
    float3 toEdge = input.corner / max(perPixel, 1e-6);
    float edge = min(toEdge.x, min(toEdge.y, toEdge.z));
    WATCH_AS("pixels to the edge", edge);

    float3 calm  = float3(0.16, 0.42, 0.72);
    float3 burstColor = float3(1.00, 0.52, 0.12);
    float3 color = lerp(calm, burstColor, input.wave) * lit;
    if (!front) color *= 0.35;
    color = lerp(float3(0.02, 0.02, 0.03), color, smoothstep(burst.edgeWidth - 0.5, burst.edgeWidth + 0.5, edge));
    return float4(color, 1.0);
}
