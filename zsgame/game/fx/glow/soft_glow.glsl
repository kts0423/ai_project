#[versions]

pick = "#define PICK";
bright = "#define BRIGHT";
blur = "#define BLUR";
gather = "#define GATHER";
lay = "#define LAY";

#[vertex]
#version 450

layout(location = 0) out vec2 uv;

void main() {
	uv = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
	gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

#[fragment]
#version 450
#VERSION_DEFINES
// 빛 번짐의 다섯 단계(game/fx/soft_glow.gd). 엔진 것과 같은 식을 쓰되 1/4 크기에서 시작한다.

layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 result;
layout(set = 0, binding = 0) uniform sampler2D from;
#ifdef GATHER
layout(set = 1, binding = 0) uniform sampler2D wide;
layout(set = 2, binding = 0) uniform sampler2D widest;
#endif
layout(push_constant, std430) uniform Params {
	vec2 pitch;      // 이웃 점까지의 거리(화면 = 1). 흐리게 할 때는 방향도 정한다
	float threshold; // 이 밝기부터 번진다
	float scale;     // 다 번지기까지의 폭
	float bloom;     // 어두운 곳도 번지는 몫
	float cap;       // 가장 밝은 값
	float intensity;
	float white;     // 하얗게 되는 밝기
	vec4 weights;    // 크기별 세기(1/4, 1/8, 1/16)
} p;

const vec3 LUMA = vec3(0.299, 0.587, 0.114);

vec3 squeeze(vec3 c) {  // 한 점만 아주 밝은 곳이 깜빡이지 않게 눌러서 섞는다
	return c / (1.0 + dot(c, LUMA) / max(p.cap, 6.0));
}

vec3 corners(vec2 at, float reach) {
	vec2 o = p.pitch * reach;
	return 0.25 * (texture(from, at + o).rgb + texture(from, at - o).rgb
			+ texture(from, at + vec2(o.x, -o.y)).rgb + texture(from, at + vec2(-o.x, o.y)).rgb);
}

void main() {
	vec3 c;
#ifdef PICK
	vec2 o = p.pitch;
	c = 0.25 * (squeeze(texture(from, uv + o).rgb) + squeeze(texture(from, uv - o).rgb)
			+ squeeze(texture(from, uv + vec2(o.x, -o.y)).rgb) + squeeze(texture(from, uv + vec2(-o.x, o.y)).rgb));
	c = mix(c, vec3(0.0), isnan(c));
#endif
#ifdef BRIGHT
	c = corners(uv, 0.86);
	c /= 1.0 - dot(c, LUMA) / max(p.cap, 6.0);
	float light = max(c.r, max(c.g, c.b));
	c = min(c * max(smoothstep(p.threshold, p.threshold + p.scale, light), p.bloom), vec3(p.cap));
#endif
#ifdef BLUR
	const float KERNEL[5] = float[](0.2024, 0.1790, 0.1240, 0.0672, 0.0285);
	c = texture(from, uv).rgb * KERNEL[0];
	for (int i = 1; i < 5; i++) {
		c += (texture(from, uv + p.pitch * float(i)).rgb + texture(from, uv - p.pitch * float(i)).rgb) * KERNEL[i];
	}
#endif
#ifdef GATHER
	c = (texture(from, uv).rgb * p.weights.x + texture(wide, uv).rgb * p.weights.y + texture(widest, uv).rgb * p.weights.z) * p.intensity;
#endif
#ifdef LAY
	// 결과 = 번진 빛 + 원래 색 x (1 - 번진 빛 / 하양). 섞기 설정이 투명도를 원래 색에 곱한다
	c = clamp(texture(from, uv).rgb, 0.0, p.white);
	result = vec4(c, 1.0 - dot(c, LUMA) / p.white);
#else
	result = vec4(c, 1.0);
#endif
}
