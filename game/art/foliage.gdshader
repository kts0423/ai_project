// 나뭇잎 카드(TreeMesh): 정점 색 r = 그늘, g = 흔들림, b = 시각 차이. 나무마다 색이 조금씩 다르다.
shader_type spatial;
render_mode cull_disabled, diffuse_lambert_wrap, specular_disabled, world_vertex_coords;

#include "res://game/art/tree_wind.gdshaderinc"

uniform sampler2D cards : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
// 나무마다 이 두 빛깔 사이에서 다르게 물든다
uniform vec3 tone_a = vec3(0.86, 0.90, 0.80);
uniform vec3 tone_b = vec3(1.10, 1.02, 0.86);
// 수관 안쪽의 그늘을 옅게 하는 정도(눈 덮인 가지)
uniform float shade_lift = 0.0;
const vec2 CARD_PIXELS = vec2(2048.0, 1024.0);

varying vec3 tone;

void vertex() {
	vec3 root = MODEL_MATRIX[3].xyz;
	float d = distance(root, MAIN_CAM_INV_VIEW_MATRIX[3].xyz);
	float pick = fract(sin(dot(floor(root.xz * 4.0), vec2(12.9898, 78.233))) * 43758.5453);
	VERTEX += tree_sway(root, VERTEX.y - root.y, COLOR.g, COLOR.b, TIME);
	if (d > (IN_SHADOW_PASS ? SHADOW_LOD : lod_distance)) {
		VERTEX = root;
	}
	tone = mix(tone_a, tone_b, pick) * mix(0.8, 1.1, fract(pick * 9.0)) * mix(COLOR.r, 1.0, shade_lift);
}

void fragment() {
	vec2 gx = dFdx(UV) * CARD_PIXELS;
	vec2 gy = dFdy(UV) * CARD_PIXELS;
	float lod = max(0.5 * log2(max(dot(gx, gx), dot(gy, gy))), 0.0);
	// 그림자 지도에는 구멍 모양만 있으면 된다: 비스듬한 카드에 비싼 비등방 읽기를 쓰지 않는다
	vec4 c = IN_SHADOW_PASS ? textureLod(cards, UV, lod) : texture(cards, UV);
	ALPHA = c.a * (1.0 + lod * 0.3);
	ALPHA_SCISSOR_THRESHOLD = 0.4;
	vec3 a = c.rgb * tone;
	ALBEDO = mix(vec3(dot(a, vec3(0.3, 0.6, 0.1))), a, 0.82);
	if (!FRONT_FACING) {
		NORMAL = -NORMAL;
	}
	ROUGHNESS = 1.0;
	BACKLIGHT = ALBEDO * 0.45;
}
