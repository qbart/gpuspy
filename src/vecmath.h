// Minimal vector/matrix math. Matrices are indexed m[row][col] and transform
// column vectors (v' = M * v), independent of how they are laid out in a buffer.
#pragma once
#include <cmath>

namespace gpuspy {

struct Vec3 {
    float x = 0, y = 0, z = 0;
};

inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 normalize(Vec3 a) {
    float len = std::sqrt(dot(a, a));
    return len > 0 ? a * (1.0f / len) : a;
}

struct Mat4 {
    float m[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
};

inline Mat4 operator*(const Mat4& a, const Mat4& b) {
    Mat4 r;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++) {
            float s = 0;
            for (int k = 0; k < 4; k++) s += a.m[i][k] * b.m[k][j];
            r.m[i][j] = s;
        }
    return r;
}

inline Mat4 translation(Vec3 t) {
    Mat4 r;
    r.m[0][3] = t.x;
    r.m[1][3] = t.y;
    r.m[2][3] = t.z;
    return r;
}

inline Mat4 scaling(float s) {
    Mat4 r;
    r.m[0][0] = r.m[1][1] = r.m[2][2] = s;
    return r;
}

inline Mat4 rotationX(float radians) {
    Mat4 r;
    float c = std::cos(radians), s = std::sin(radians);
    r.m[1][1] = c;
    r.m[1][2] = -s;
    r.m[2][1] = s;
    r.m[2][2] = c;
    return r;
}

inline Mat4 rotationZ(float radians) {
    Mat4 r;
    float c = std::cos(radians), s = std::sin(radians);
    r.m[0][0] = c;
    r.m[0][1] = -s;
    r.m[1][0] = s;
    r.m[1][1] = c;
    return r;
}

inline Mat4 rotationY(float radians) {
    Mat4 r;
    float c = std::cos(radians), s = std::sin(radians);
    r.m[0][0] = c;
    r.m[0][2] = s;
    r.m[2][0] = -s;
    r.m[2][2] = c;
    return r;
}

// Right-handed view matrix: the camera looks down -Z in view space.
inline Mat4 lookAt(Vec3 eye, Vec3 target, Vec3 up) {
    Vec3 f = normalize(target - eye);
    Vec3 s = normalize(cross(f, up));
    Vec3 u = cross(s, f);
    Mat4 r;
    r.m[0][0] = s.x, r.m[0][1] = s.y, r.m[0][2] = s.z, r.m[0][3] = -dot(s, eye);
    r.m[1][0] = u.x, r.m[1][1] = u.y, r.m[1][2] = u.z, r.m[1][3] = -dot(u, eye);
    r.m[2][0] = -f.x, r.m[2][1] = -f.y, r.m[2][2] = -f.z, r.m[2][3] = dot(f, eye);
    return r;
}

// Perspective projection for Vulkan clip space: Y points down, depth is 0..1.
inline Mat4 perspective(float fovYRadians, float aspect, float zNear, float zFar) {
    float f = 1.0f / std::tan(fovYRadians * 0.5f);
    Mat4 r;
    r.m[0][0] = f / aspect;
    r.m[1][1] = -f;
    r.m[2][2] = zFar / (zNear - zFar);
    r.m[2][3] = zNear * zFar / (zNear - zFar);
    r.m[3][2] = -1;
    r.m[3][3] = 0;
    return r;
}

} // namespace gpuspy
