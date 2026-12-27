// 가까운 지면: 정점 색(바이옴 색) x 사진 재질 일곱 장. 비중은 정점 CUSTOM0(숲, 모래, 흙자갈, 눈)과 정점 색 a(1 - 갈라진 마른 땅).
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;

#include "res://game/world/terrain_layers.gdshaderinc"

// 풀이 덮은 가까운 풀밭은 그늘진 흙색으로 어둡게, 풀이 끝나는 거리부터는 풀 색 그대로(0 = 풀 끔)
uniform float grass_end = 0.0;
uniform float grass_shade = 0.55;
// 울퉁불퉁한 빛이 옅어지기 시작해 사라지는 거리(m): 그보다 멀면 밉맵이 평평해져 거의 안 보이므로 그림을 읽지 않는다
const vec2 RELIEF_FADE = vec2(45.0, 75.0);

varying vec3 world_pos;
varying vec3 world_normal;
varying vec4 layer_mix;

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	world_normal = NORMAL;
	layer_mix = CUSTOM0;
	COLOR.rgb = vertex_color_linear(COLOR.rgb, OUTPUT_IS_SRGB);
}

void fragment() {
	vec3 albedo;
	vec3 n;
	float far = distance(world_pos, CAMERA_POSITION_WORLD);
	float bump = relief * (1.0 - smoothstep(RELIEF_FADE.x, RELIEF_FADE.y, far));
	blend_ground(world_pos, normalize(world_normal), layer_mix, 1.0 - COLOR.a, COLOR.rgb, OUTPUT_IS_SRGB, bump, albedo, n);
	float turf = max(COLOR.a - dot(layer_mix, vec4(0.4, 1.0, 1.0, 1.0)), 0.0) * smoothstep(0.78, 0.86, world_normal.y);
	float cover = 1.0 - smoothstep(grass_end * 0.55, max(grass_end, 0.01), far);
	ALBEDO = albedo * mix(1.0, grass_shade, turf * cover);
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);
	ROUGHNESS = 0.95;
	SPECULAR = 0.25;
}
