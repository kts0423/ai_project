// 겹쳐 그리는 털: 같은 몸을 조금씩 부풀려 여러 겹 그리고, 겹마다 털 가닥만 남긴다(바깥일수록 가늘다).
// 꼭짓점 색의 빨강 = 털 길이 비율(tools/art/animals). 재질은 Beasts.fur_material이 겹 수만큼 이어 붙인다.
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_disabled, shadows_disabled;

uniform sampler2D albedo_tex : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform float layer = 0.5; // 0(살갗) ~ 1(털끝)
uniform float fur_length = 0.03;
uniform float density = 260.0; // 그림 한 변에 심는 가닥 수
uniform float fade_from = 9.0;
uniform float fade_to = 15.0;

varying float len;

float hash(vec2 p) {
	p = fract(p * vec2(0.1031, 0.1030));
	p += dot(p, p.yx + 33.33);
	return fract((p.x + p.y) * p.x);
}

void vertex() {
	len = COLOR.r;
	vec3 droop = vec3(0.0, -0.45, -0.55) * layer * layer; // 털은 뒤와 아래로 눕는다(모델 앞 = +Z)
	VERTEX += (NORMAL + droop) * fur_length * layer * len;
}

void fragment() {
	float dist = length(VERTEX);
	vec2 q = UV * density;
	vec2 cell = floor(q);
	float h = hash(cell);
	vec2 c = fract(q) - 0.5 + (vec2(hash(cell + 17.0), hash(cell + 41.0)) - 0.5) * 0.5;
	float tall = 0.35 + 0.65 * h;
	float thick = 0.62 * (1.0 - layer / tall);
	if (len < 0.06 || layer > tall || length(c) > thick || dist > mix(fade_from, fade_to, h)) {
		discard;
	}
	vec3 col = texture(albedo_tex, UV).rgb;
	ALBEDO = col * mix(0.72, 1.28, layer) * (0.85 + 0.3 * h);
	ROUGHNESS = 0.95;
}
