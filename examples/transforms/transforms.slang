// A vertex on its way from the mesh to the screen, one transform at a time.
// The position is watched after every step:
//   - Shape, above the picture, draws the box where one of those watches puts
//     it: the cube the mesh is, the box it is scaled to, that box turned, and
//     so on. A right-drag looks around it.
//   - the pixel under the mouse shows where that point of the box is after
//     each step, whichever shape is drawn.
//   gpuspy view examples/transforms/transforms.json

struct Object
{
    float3 scale;    // along x, y and z
    float  turn;     // about the vertical, in radians
    float3 offset;   // where the box goes in the world
};

struct Camera
{
    float4x4 view;
    float4x4 proj;
    float2   resolution;
};

ConstantBuffer<Object> object;
ConstantBuffer<Camera> camera;

struct VertexInput
{
    float3 position;
    float3 normal;
};

struct VertexOutput
{
    float4 position : SV_Position;
    float4 clip;          // the same, for the fragment shader to finish by hand
    float3 worldNormal;
    float3 local;
};

float4x4 scaling(float3 s)
{
    return float4x4(s.x, 0,   0,   0,
                    0,   s.y, 0,   0,
                    0,   0,   s.z, 0,
                    0,   0,   0,   1);
}

float4x4 turningAboutY(float angle)
{
    float c = cos(angle), s = sin(angle);
    return float4x4( c, 0, s, 0,
                     0, 1, 0, 0,
                    -s, 0, c, 0,
                     0, 0, 0, 1);
}

float4x4 moving(float3 by)
{
    return float4x4(1, 0, 0, by.x,
                    0, 1, 0, by.y,
                    0, 0, 1, by.z,
                    0, 0, 0, 1);
}

[shader("vertex")]
VertexOutput vertexMain(VertexInput input)
{
    // One position, changed step by step and watched after each.
    float4 p = float4(input.position, 1.0);
    WATCH_AS("1 local", p.xyz);       // as the mesh has it: the cube is -1..1

    p = mul(scaling(object.scale), p);
    WATCH_AS("2 scaled", p.xyz);      // still around the origin, now a box

    p = mul(turningAboutY(object.turn), p);
    WATCH_AS("3 turned", p.xyz);      // y stays, x and z go round

    p = mul(moving(object.offset), p);
    WATCH_AS("4 world", p.xyz);       // where it is in the scene

    p = mul(camera.view, p);
    WATCH_AS("5 view", p.xyz);        // as the camera sees it: -z is ahead

    p = mul(camera.proj, p);
    WATCH_AS("6 clip", p);            // what the vertex shader hands over; w is the distance ahead

    VertexOutput output;
    output.position    = p;
    output.clip        = p;
    output.worldNormal = mul(turningAboutY(object.turn), float4(input.normal / object.scale, 0.0)).xyz;
    output.local       = input.position;
    return output;
}

[shader("fragment")]
float4 fragmentMain(VertexOutput input) : SV_Target
{
    // What the GPU does with a clip position after the vertex shader, done
    // again by hand: divide by w, then stretch -1..1 over the picture.
    float3 ndc = input.clip.xyz / input.clip.w;
    WATCH_AS("7 ndc", ndc);           // x and y are -1..1 across the picture, z is the depth

    float2 pixel = (ndc.xy * 0.5 + 0.5) * camera.resolution;
    WATCH_AS("8 pixel", pixel);       // the pixel under the mouse, counted from the top left

    // And what the GPU made of it itself: the same pixel and the same depth.
    WATCH_AS("SV_Position", input.position.xyz);

    float3 n = normalize(input.worldNormal);
    float lit = max(dot(n, normalize(float3(0.4, 1.0, 0.3))), 0.0);
    WATCH(lit);

    // Coloured by where the point is on the cube, with a line every half unit
    // of it, so the picture shows the local space the box takes along.
    float3 cell  = input.local * 2.0;
    float3 lines = abs(frac(cell + 0.5) - 0.5) / max(fwidth(cell), 1e-6);
    lines = max(lines, step(0.999, abs(input.local)) * 2.0);   // not along the face's own axis
    float grid = saturate(min(lines.x, min(lines.y, lines.z)));

    float3 color = (input.local * 0.5 + 0.5) * 0.8 + 0.1;
    color *= lerp(0.45, 1.0, grid);
    return float4(color * (0.25 + 0.75 * lit), 1.0);
}
