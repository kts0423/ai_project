shader_type spatial;
// 지면: 이음새 없는 노이즈에 지역 색을 입힌다. 툰 그림자.
// mode 1 = 들판: 큰 흙 얼룩 + 이동 범위 바깥은 어둡게. mode 2 = 투기장: 둥근 흙바닥 + 동심원 무늬.
render_mode cull_back, specular_disabled;

uniform sampler2D noise : filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 side_a : source_color = vec3(0.42, 0.68, 0.30);   // 지면 기본색 (풀·모래·눈)
uniform vec3 side_b : source_color = vec3(0.55, 0.78, 0.36);   // 지면 얼룩색
uniform vec3 side_c : source_color = vec3(0.32, 0.55, 0.26);   // 잔무늬(풀결·돌), 맵 바깥
uniform vec3 path_a : source_color = vec3(0.82, 0.70, 0.50);   // 흙·바닥 기본색
uniform vec3 path_b : source_color = vec3(0.70, 0.57, 0.40);   // 흙 얼룩·자갈
uniform int mode = 1;
uniform vec2 bounds = vec2(16.0, 11.0);    // 이동 가능 범위 반폭 (x, z)
uniform vec2 arena_r = vec2(9.7, 7.2);     // 투기장 바닥 반지름 (x, z)
uniform vec3 shade : source_color = vec3(0.55, 0.52, 0.75);
uniform vec3 glow_col : source_color = vec3(0.0);   // 용암 균열 등 발광
uniform float glow_amt = 0.0;
varying vec3 wpos;

void vertex() {
	wpos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 p = wpos.xz;
	vec3 n1 = texture(noise, p / 16.0).rgb;
	vec3 n2 = texture(noise, p / 4.3 + vec2(0.37, 0.11)).rgb;
	float sp = texture(noise, p / 1.3 + vec2(0.71, 0.29)).b;
	vec3 big = texture(noise, p / 37.0 + vec2(0.13, 0.57)).rgb;
	vec3 side = mix(side_a, side_b, smoothstep(0.38, 0.62, n1.r));
	side = mix(side, side_c, smoothstep(0.62, 0.74, n2.g) * 0.55);
	side = mix(side, side_b * 1.08, smoothstep(0.80, 0.88, sp) * 0.5);
	vec3 path = mix(path_a, path_b, smoothstep(0.35, 0.68, n2.r) * 0.7);
	path = mix(path, path_b * 0.82, smoothstep(0.80, 0.86, sp) * 0.7);
	float pm;
	float rim;
	float outside;
	if (mode == 2) {
		float e = length(p / arena_r);
		float edge = 1.0 + (n1.g - 0.5) * 0.10 + (n2.b - 0.5) * 0.04;
		pm = 1.0 - smoothstep(edge - 0.025, edge + 0.01, e);
		rim = smoothstep(edge - 0.08, edge - 0.02, e) * (1.0 - smoothstep(edge - 0.01, edge + 0.04, e));
		float ring = 1.0 - smoothstep(0.0, 0.010, abs(e - 0.74));
		float ring2 = 1.0 - smoothstep(0.0, 0.006, abs(e - 0.80));
		path = mix(path, path_b * 0.7, (ring + ring2 * 0.7) * 0.6);
		outside = smoothstep(1.05, 1.7, e);
	} else {
		float wob = (n1.g - 0.5) * 0.22 + (n2.b - 0.5) * 0.05;
		float blob = smoothstep(0.585, 0.62, big.r + wob);
		pm = blob * 0.9;
		rim = (smoothstep(0.54, 0.585, big.r + wob) - blob) * 0.7;
		vec2 q = abs(p) - bounds;
		float d = max(q.x, q.y) + (n1.b - 0.5) * 1.8;
		outside = smoothstep(-0.2, 2.6, d);
	}
	vec3 col = mix(side, path, pm);
	col *= 1.0 - max(rim, 0.0) * 0.16;
	col = mix(col, side_c * 0.8, outside * 0.5);
	ALBEDO = col;
	// 용암 균열: 큰 얼룩의 경계선 일부만 가늘게 빛난다
	float band = 1.0 - smoothstep(0.0, 0.025, abs(n1.b - 0.5));
	float cr = band * smoothstep(0.55, 0.7, n2.r);
	EMISSION = glow_col * glow_amt * cr * (1.0 - pm);
}

void light() {
	float ndl = dot(NORMAL, LIGHT);
	float lit = smoothstep(0.0, 0.2, ndl) * smoothstep(0.15, 0.55, ATTENUATION);
	DIFFUSE_LIGHT += mix(shade, vec3(1.0), lit) * LIGHT_COLOR / PI;
}
