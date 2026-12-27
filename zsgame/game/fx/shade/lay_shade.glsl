#[vertex]
#version 450

layout(location = 0) out vec2 uv;

void main() {
	uv = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
	gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

#[fragment]
#version 450
// 원래 크기로 키워 화면에 곱한다. 가장자리는 거리가 맞는 점만 쓴다.

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 tint;
layout(set = 0, binding = 0) uniform sampler2D shade_tex;
layout(set = 1, binding = 0) uniform sampler2D depth_tex;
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
	float raw = texelFetch(depth_tex, ivec2(gl_FragCoord.xy), 0).r;
	float d = p.depth_to_m.y / max(raw + p.depth_to_m.x, 1e-7);
	if (d >= p.fade_to) {
		discard;
	}
	vec4 s = textureGather(shade_tex, uv, 0);
	vec4 z = textureGather(shade_tex, uv, 1);
	vec2 f = fract(uv / p.texel - 0.5);
	vec4 w = vec4((1.0 - f.x) * f.y, f.x * f.y, f.x * (1.0 - f.y), (1.0 - f.x) * (1.0 - f.y));
	w *= max(1.0 - abs(z - d) / (0.08 * d + 0.02), 0.001);
	tint = vec4(vec3(dot(s, w) / dot(w, vec4(1.0))), 1.0);
}
