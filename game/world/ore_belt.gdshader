// 벨트 위 광석: 가운데가 볼록한 덩어리들이 흐른다. speed 0이면 멈춘 채 조금만 남아 있다.
shader_type spatial;

uniform float speed = 0.0;
uniform float load = 0.35;
uniform vec2 half_size = vec2(0.6, 5.0);

varying vec2 at;

float hash(vec2 p) {
	p = fract(p * vec2(123.34, 456.21));
	p += dot(p, p + 45.32);
	return fract(p.x * p.y);
}

float lump(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}

float pile(vec2 p) {
	float side = 1.0 - pow(abs(p.x) / half_size.x, 2.0);
	vec2 q = vec2(p.x, p.y - TIME * speed);
	return side * (0.03 + 0.2 * load * (0.35 + lump(q * 3.2)) * step(0.62 - load * 0.62, lump(q * vec2(0.4, 0.55) + 7.0)));
}

void vertex() {
	at = VERTEX.xz;
	VERTEX.y += pile(at);
}

void fragment() {
	vec2 q = vec2(at.x, at.y - TIME * speed);
	float h = pile(at);
	float e = 0.04;
	vec3 n = normalize(vec3(h - pile(at + vec2(e, 0.0)), e, h - pile(at + vec2(0.0, e))));
	NORMAL = normalize((VIEW_MATRIX * MODEL_MATRIX * vec4(n, 0.0)).xyz);
	float g = lump(q * 9.0) * 0.6 + lump(q * 23.0) * 0.4;
	vec3 ore = mix(vec3(0.16, 0.10, 0.065), vec3(0.42, 0.29, 0.19), g);
	ALBEDO = mix(vec3(0.03), ore, smoothstep(0.028, 0.06, h));
	ROUGHNESS = 0.95;
}
