#[vertex]
#version 450

layout(location = 0) out vec2 uv;

void main() {
	uv = vec2(gl_VertexIndex == 1 ? 2.0 : 0.0, gl_VertexIndex == 2 ? 2.0 : 0.0);
	gl_Position = vec4(uv * 2.0 - 1.0, 0.0, 1.0);
}

#[fragment]
#version 450
// 구석 그늘: 둘레 8곳의 거리를 보아 얼마나 가려졌는지. x = 밝기(1 = 안 가려짐), y = 거리(m)

layout(location = 0) in vec2 uv;
layout(location = 0) out vec2 shade;
layout(set = 0, binding = 0) uniform sampler2D dist_tex;
layout(set = 1, binding = 0) uniform sampler2D color_tex;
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

const int TAPS = 8;

vec3 at(vec2 where) {
	float d = textureLod(dist_tex, where, 0.0).r;
	return vec3((where * 2.0 - 1.0) * vec2(1.0, -1.0) * p.unproject * d, -d);
}

void main() {
	vec3 c = at(uv);
	float d = -c.z;
	if (d >= p.fade_to) {
		shade = vec2(1.0, d);
		return;
	}
	// 면의 방향: 양옆 가운데 거리가 덜 튀는 쪽으로
	vec3 l = at(uv - vec2(p.texel.x, 0.0)), r = at(uv + vec2(p.texel.x, 0.0));
	vec3 t = at(uv - vec2(0.0, p.texel.y)), b = at(uv + vec2(0.0, p.texel.y));
	vec3 dx = abs(l.z - c.z) < abs(r.z - c.z) ? c - l : r - c;
	vec3 dy = abs(t.z - c.z) < abs(b.z - c.z) ? t - c : c - b;
	vec3 n = normalize(cross(dx, dy));

	ivec2 cell = ivec2(gl_FragCoord.xy) & 3;
	int order = ((cell.x ^ cell.y) & 1) * 8 + (cell.y & 1) * 4 + (((cell.x ^ cell.y) >> 1) & 1) * 2 + ((cell.y >> 1) & 1);
	float turn = (float(order) + 0.5) / 16.0;
	float reach = min(p.radius_px / d, 90.0);
	float sum = 0.0;
	float r2 = p.radius * p.radius;
	for (int i = 0; i < TAPS; i++) {
		float a = (float(i) + turn) * 2.39996 + turn * 6.28318;
		float len = reach * (float(i) + turn) / float(TAPS);  // 가까운 곳을 더 촘촘히: 모서리에 모이는 그늘
		vec3 v = at(uv + vec2(cos(a), sin(a)) * len * p.texel) - c;
		float vv = dot(v, v);
		float up = dot(v, n) * inversesqrt(vv + 1e-5);
		sum += max(up - 0.08, 0.0) * max(1.0 - vv / r2, 0.0);
	}
	float open = clamp(1.0 - p.intensity * sum / float(TAPS), 0.0, 1.0);
	open = max(pow(open, p.power), 0.3);
	open = mix(open, 1.0, smoothstep(p.fade_from, p.fade_to, d));
	open = mix(1.0, open, smoothstep(0.5, 1.0, d));  // 손과 든 물건은 깊이를 눌러 그리므로 뺀다
	// 구석 그늘은 둘레에서 오는 약한 빛만 가린다: 햇빛을 바로 받아 밝은 점에서는 옅게
	float bright = dot(texelFetch(color_tex, ivec2(gl_FragCoord.xy) * 2, 0).rgb, vec3(0.21, 0.72, 0.07));
	float share = clamp(p.ambient / max(bright, 1e-4), 0.0, 1.0);
	shade = vec2(mix(1.0, open, share * share), d);
}
