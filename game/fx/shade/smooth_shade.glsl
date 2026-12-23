#[vertex]
#version 450

layout(location = 0) out vec2 uv;

void main() {
	uv = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
	gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

#[fragment]
#version 450
// 4x4 무늬를 고르게 편다. 거리가 다른 점은 섞지 않는다.

layout(location = 0) in vec2 uv;
layout(location = 0) out vec2 shade;
layout(set = 0, binding = 0) uniform sampler2D shade_tex;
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
	float d = textureLod(shade_tex, uv, 0.0).g;
	float sum = 0.0;
	float all = 0.0;
	for (int y = 0; y < 2; y++) {
		for (int x = 0; x < 2; x++) {
			vec2 at = uv + (vec2(x, y) * 2.0 - 0.5) * p.texel;  // 2x2 묶음 넷 = 4x4
			vec4 s = textureGather(shade_tex, at, 0);
			vec4 z = textureGather(shade_tex, at, 1);
			vec4 w = max(1.0 - abs(z - d) / (0.08 * d + 0.02), 0.0);
			sum += dot(s, w);
			all += dot(w, vec4(1.0));
		}
	}
	shade = vec2(all > 0.01 ? sum / all : textureLod(shade_tex, uv, 0.0).r, d);
}
