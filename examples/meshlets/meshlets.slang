// Mesh and task shaders. The mesh is cut into meshlets, small enough for a
// mesh shader to hand on in one go. A task shader runs once for each meshlet
// and decides whether it is drawn at all; the mesh shader then reads the
// meshlet's vertices and triangles from buffers and hands them on.
//   gpuspy view examples/meshlets/meshlets.json

struct Scene
{
    float4x4 viewProj;
    float4x4 model;
    float    time;
    uint     meshletCount;
};

struct Look
{
    float apart; // how far the meshlets move away from the middle
    float cut;   // how much of the mesh the passing cut takes away, 0..1
};

ConstantBuffer<Scene> scene;
ConstantBuffer<Look>  look;

// The mesh, as buffers. A field gets the mesh attribute it is named for.
struct Vertex
{
    float3 position;
    float3 normal;
};

// One meshlet: where its vertices and triangles are in the two lists below,
// and a sphere around it.
struct Meshlet
{
    uint   firstVertex, vertexCount;
    uint   firstTriangle, triangleCount;
    float3 centre;
    float  radius;
};

StructuredBuffer<Vertex>  vertices;         // "@mesh.vertices"
StructuredBuffer<Meshlet> meshlets;         // "@mesh.meshlets"
StructuredBuffer<uint>    meshletVertices;  // "@mesh.meshletVertices": which vertex of the mesh each one is
StructuredBuffer<uint>    meshletTriangles; // "@mesh.meshletTriangles": three corners in one number

// What the task shader sends to the mesh shader it starts.
struct Payload
{
    uint meshlet;
};

struct VertexOutput
{
    float4 clipPosition : SV_Position;
    float3 normal;
};

// What a triangle gets as a whole, rather than each of its corners.
struct TriangleOutput
{
    float3 tint;
};

// A height that goes up and down the mesh; what is above it is left out.
float cutHeight()
{
    return lerp(1.2, 1.2 - 2.4 * look.cut, 0.5 - 0.5 * cos(scene.time * 1.3));
}

// Runs once for each meshlet (see "groups" in the README).
[shader("amplification")]
[numthreads(1, 1, 1)]
void taskMain(uint3 id : SV_DispatchThreadID)
{
    Payload payload;
    payload.meshlet = id.x;

    bool drawn = id.x < scene.meshletCount;
    if (drawn)
    {
        // Left out when all of it is above the cut: the mesh shader is not
        // even started for it.
        Meshlet meshlet = meshlets[id.x];
        drawn = meshlet.centre.y - meshlet.radius < cutHeight();
    }
    DispatchMesh(drawn ? 1 : 0, 1, 1, payload);
}

float3 colourOf(uint meshlet)
{
    // A different colour for each, from its number.
    float3 phase = float3(0.0, 2.1, 4.2) + float(meshlet) * 2.4;
    return 0.55 + 0.4 * cos(phase);
}

// Runs once for each meshlet the task shader let through.
[shader("mesh")]
[outputtopology("triangle")]
[numthreads(1, 1, 1)]
void meshMain(in payload Payload sent,
              OutputVertices<VertexOutput, 64> outVertices,
              OutputIndices<uint3, 124> outTriangles,
              OutputPrimitives<TriangleOutput, 124> outPerTriangle)
{
    Meshlet meshlet = meshlets[sent.meshlet];
    SetMeshOutputCounts(meshlet.vertexCount, meshlet.triangleCount);

    // Watches in the mesh shader. They are kept for each run of it, so every
    // triangle of a meshlet shows what the watch held when the shader was done.
    WATCH_AS("meshlet", sent.meshlet);
    WATCH_AS("vertices", meshlet.vertexCount);
    WATCH_AS("triangles", meshlet.triangleCount);
    WATCH_AS("radius", meshlet.radius);

    float3 away = normalize(meshlet.centre) * look.apart;
    for (uint v = 0; v < meshlet.vertexCount; v++)
    {
        Vertex vertex = vertices[meshletVertices[meshlet.firstVertex + v]];
        // Two positions as shapes. A mesh shader says which of its vertices
        // each is of.
        WATCH_SHAPE_AT_AS(v, "as the mesh has it", vertex.position);
        float3 world = mul(scene.model, float4(vertex.position + away, 1.0)).xyz;
        WATCH_SHAPE_AT_AS(v, "moved apart", world);
        outVertices[v].clipPosition = mul(scene.viewProj, float4(world, 1.0));
        outVertices[v].normal       = mul(scene.model, float4(vertex.normal, 0.0)).xyz;
    }

    float3 tint = colourOf(sent.meshlet);
    for (uint t = 0; t < meshlet.triangleCount; t++)
    {
        uint corners = meshletTriangles[meshlet.firstTriangle + t];
        outTriangles[t] = uint3(corners & 0xff, (corners >> 8) & 0xff, (corners >> 16) & 0xff);
        outPerTriangle[t].tint = tint;
    }
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input, TriangleOutput whole) : SV_Target
{
    // The cut shows the inside of the mesh, which gets a dimmer light.
    float towards = dot(normalize(input.normal), normalize(float3(0.4, 0.8, 0.5)));
    float lit = (towards > 0.0 ? towards : -0.45 * towards) * 0.85 + 0.15;
    WATCH(lit);
    return float4(whole.tint * lit, 1.0);
}
