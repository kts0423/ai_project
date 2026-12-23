#[vertex]
#version 450

layout(location = 0) out vec2 uv;

void main() {
	uv = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
	gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

#[fragment]
#version 450
// 화면 깊이를 절반 크기의 거리(m)로 줄인다.

layout(location = 0) in vec2 uv;
layout(location = 0) out float distance_m;
layout(set = 0, binding = 0) uniform sampler2D depth_tex;
layout(push_constant, std430) uniform Params {
	vec2 unproject;  // 1/P00, 1/P11
	vec2 depth_to_m; // 거리 = y / (깊이 + x)
	vec2 texel;      // 읽는 그림의 한 점 크기
	float radius_px; // 1m 앞에 있는 반지름의 크기(점)
	float radius;    // m
	float intensity;
	float power;
	float fade_from;
	float fade_to;
	float ambient;   // 해가 안 닿는 보통 물건의 밝기. 이보다 밝은 점은 그만큼 햇빛을 바로 받는 것으로 본다
	float pad0;
	float pad1;
	float pad2;
} p;

void main() {
	float raw = texelFetch(depth_tex, ivec2(gl_FragCoord.xy) * 2, 0).r;  // 1 = 가까움, 0 = 하늘
	distance_m = p.depth_to_m.y / max(raw + p.depth_to_m.x, 1e-7);
}
