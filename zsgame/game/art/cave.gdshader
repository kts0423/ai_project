// 동굴 겉면: 벽·천장은 바위, 바닥은 흙자갈. 지면과 같은 사진 재질을 월드 기준으로 세 방향에서 비춘다(천장까지 이어진다).
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;

#include "res://game/world/terrain_layers.gdshaderinc"

const int LAYER_GRAVEL = 3;
const float LAYER_MIN = 0.04;

// 카메라가 땅속에 있는 정도(0~1): 안에서는 주변광 자체가 어두우므로 하늘빛 가림을 거둔다
uniform float under = 0.0;

varying vec3 world_pos;
varying vec3 world_normal;

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	world_normal = (MODEL_MATRIX * vec4(NORMAL, 0.0)).xyz;
}

// 한 방향에서 비춘 무늬를 더한다. u·v = 그림의 가로·세로가 놓이는 월드 축
void project(int layer, vec2 uv, vec2 gx, vec2 gy, vec3 u, vec3 v, float w, float bump, inout vec3 tone, inout vec3 tilt) {
	float s = 1.0 / LAYER_SIZE[layer];
	vec3 at = vec3(uv * s, float(layer));
	tone += textureGrad(ground_color, at, gx * s, gy * s).rgb * w;
	if (bump > 0.0) {
		vec2 d = (textureGrad(ground_shape, at, gx * s, gy * s).xy * 2.0 - 1.0) * bump * w;
		tilt += u * d.x + v * d.y;
	}
}

void fragment() {
	vec3 p = world_pos;
	vec3 n = normalize(world_normal);
	vec3 dx = dFdx(p);
	vec3 dy = dFdy(p);
	float bump = relief * (1.0 - smoothstep(30.0, 55.0, distance(p, CAMERA_POSITION_WORLD)));
	vec3 w = pow(abs(n), vec3(5.0));
	w /= w.x + w.y + w.z;
	float ground = smoothstep(0.7, 0.88, n.y);
	vec3 tone = vec3(0.0);
	vec3 tilt = vec3(0.0);
	if (w.x > LAYER_MIN) {
		project(LAYER_ROCK, vec2(p.z, -p.y), vec2(dx.z, -dx.y), vec2(dy.z, -dy.y), vec3(0.0, 0.0, 1.0), vec3(0.0, 1.0, 0.0), w.x, bump, tone, tilt);
	}
	if (w.z > LAYER_MIN) {
		project(LAYER_ROCK, vec2(p.x, -p.y), vec2(dx.x, -dx.y), vec2(dy.x, -dy.y), vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0), w.z, bump, tone, tilt);
	}
	if (w.y > LAYER_MIN) {
		project(ground > 0.5 ? LAYER_GRAVEL : LAYER_ROCK, p.xz, dx.xz, dy.xz, vec3(1.0, 0.0, 0.0), vec3(0.0, 0.0, -1.0), w.y, bump, tone, tilt);
	}
	vec3 base = mix(rock_color, vec3(0.16, 0.13, 0.1), ground * 0.75);
	if (OUTPUT_IS_SRGB) {
		base = pow(base, vec3(1.0 / 2.2));
	}
	ALBEDO = base * tone / (OUTPUT_IS_SRGB ? LAYER_GAIN_SRGB : LAYER_GAIN);
	NORMAL = normalize((VIEW_MATRIX * vec4(normalize(n + tilt), 0.0)).xyz);
	AO = mix(COLOR.r, 1.0, under);
	AO_LIGHT_AFFECT = 0.0;
	ROUGHNESS = mix(0.82, 0.95, ground);
	SPECULAR = 0.3;
}
