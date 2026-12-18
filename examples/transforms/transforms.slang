// A cube deformed in three steps, one after the other, in one vertex shader.
// The position is watched after each step with WATCH_SHAPE, which has gpuspy
// draw the mesh where the watch puts it: the pictures of "1 cube", "2 skewed"
// and "3 squashed" are the cube, the cube skewed, and the skewed cube squashed.
// Select one to look around it; the mouse reads where the point under it is
// after every step.
//   gpuspy view examples/transforms/transforms.json

struct Deform
{
    float skew;     // how far a point is pushed sideways for each unit of height
    float squash;   // what the height is multiplied by
};

struct Camera
{
    float4x4 viewProj;
};

ConstantBuffer<Deform> deform;
ConstantBuffer<Camera> camera;

struct VertexInput
{
    float3 position;
    float3 normal;
};

struct VertexOutput
{
    float4 position : SV_Position;
    float3 normal;
    float3 local;
};

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    // Step 1: the cube as the mesh has it, from -1 to 1.
    float3 p = input.position;
    WATCH_SHAPE_AS("1 cube", p);

    // Step 2: skewed. The higher a point is, the further it goes along x.
    p.x += p.y * deform.skew;
    WATCH_SHAPE_AS("2 skewed", p);

    // Step 3: squashed. Every height is made smaller.
    p.y *= deform.squash;
    WATCH_SHAPE_AS("3 squashed", p);

    VertexOutput output;
    output.position = mul(camera.viewProj, float4(p, 1.0));
    output.normal   = input.normal;
    output.local    = input.position;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    // Each face keeps the brightness it has on the cube, and the colours and
    // the lines (one every half unit of the cube) go where its points go, so
    // a face can be followed from one shape to the next.
    float lit = max(dot(normalize(input.normal), normalize(float3(0.4, 1.0, 0.6))), 0.0);

    float3 cell  = input.local * 2.0;
    float3 lines = abs(frac(cell + 0.5) - 0.5) / max(fwidth(cell), 1e-6);
    lines = max(lines, step(0.999, abs(input.local)) * 2.0);   // not along the face's own axis
    float grid = saturate(min(lines.x, min(lines.y, lines.z)));

    float3 color = (input.local * 0.5 + 0.5) * 0.8 + 0.1;
    color *= lerp(0.45, 1.0, grid);
    return float4(color * (0.3 + 0.7 * lit), 1.0);
}
