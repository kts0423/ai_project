// 먼 나무 카드(TreeMesh.far_mesh): 가까운 모양을 미리 그려 둔 그림. 가까우면 접어서 숨긴다.
// masked = 섬 전체에 깔아 둔 배경 나무(Horizon): 청크가 올라온 자리는 진짜 나무가 있으므로 숨긴다.
shader_type spatial;
render_mode cull_disabled, diffuse_lambert_wrap, specular_disabled, world_vertex_coords, shadows_disabled;

#include "res://game/art/tree_wind.gdshaderinc"

uniform sampler2D trees : source_color, filter_linear_mipmap, repeat_disable;
uniform sampler2D loaded_mask : filter_nearest, repeat_disable;
uniform vec4 mask_rect;
uniform bool masked = false;
const vec2 ATLAS_PIXELS = vec2(2048.0, 2048.0);

varying vec3 tone;

void vertex() {
	vec3 root = MODEL_MATRIX[3].xyz;
	float pick = fract(sin(dot(floor(root.xz * 4.0), vec2(12.9898, 78.233))) * 43758.5453);
	bool hide;
	float plain = masked ? INSTANCE_CUSTOM.y : COLOR.b;  // 눈 덮인 나무는 누렇게 물들이지 않는다
	if (masked) {
		UV = (vec2(mod(INSTANCE_CUSTOM.x, 4.0), floor(INSTANCE_CUSTOM.x / 4.0)) + UV * 0.996 + 0.002) / vec2(4.0, 4.0);
		hide = textureLod(loaded_mask, (root.xz - mask_rect.xy) / mask_rect.zw, 0.0).g > 0.5;
	} else {
		hide = distance(root, MAIN_CAM_INV_VIEW_MATRIX[3].xyz) <= (IN_SHADOW_PASS ? SHADOW_LOD : lod_distance);
	}
	if (hide) {
		VERTEX = root;
	}
	tone = mix(mix(vec3(0.86, 0.90, 0.80), vec3(1.10, 1.02, 0.86), pick), vec3(1.0), plain * 0.8) * mix(0.8, 1.1, fract(pick * 9.0));
}

void fragment() {
	vec2 gx = dFdx(UV) * ATLAS_PIXELS;
	vec2 gy = dFdy(UV) * ATLAS_PIXELS;
	float lod = max(0.5 * log2(max(dot(gx, gx), dot(gy, gy))), 0.0);
	// 그림자 지도에는 구멍 모양만 있으면 된다: 비스듬한 카드에 비싼 비등방 읽기를 쓰지 않는다
	vec4 c = IN_SHADOW_PASS ? textureLod(trees, UV, lod) : texture(trees, UV);
	ALPHA = c.a * (1.0 + lod * 0.25);
	ALPHA_SCISSOR_THRESHOLD = 0.4;
	ALBEDO = c.rgb * tone;
	if (!FRONT_FACING) {
		NORMAL = -NORMAL;
	}
	ROUGHNESS = 1.0;
	BACKLIGHT = ALBEDO * 0.35;
}
