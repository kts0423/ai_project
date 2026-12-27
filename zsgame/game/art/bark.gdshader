// 나무줄기·가지: 껍질 사진과 울퉁불퉁한 결.
shader_type spatial;
render_mode cull_back, world_vertex_coords;

#include "res://game/art/tree_wind.gdshaderinc"

uniform sampler2D bark : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D bark_normal : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec3 tint = vec3(1.0);
uniform float saturation = 1.0;

void vertex() {
	vec3 root = MODEL_MATRIX[3].xyz;
	VERTEX += tree_sway(root, VERTEX.y - root.y, 0.0, 0.0, TIME);
	if (distance(root, MAIN_CAM_INV_VIEW_MATRIX[3].xyz) > (IN_SHADOW_PASS ? SHADOW_LOD : lod_distance)) {
		VERTEX = root;
	}
}

void fragment() {
	vec3 c = texture(bark, UV).rgb;
	ALBEDO = mix(vec3(dot(c, vec3(0.3, 0.6, 0.1))), c, saturation) * tint * COLOR.rgb * 0.8;
	NORMAL_MAP = texture(bark_normal, UV).rgb;
	NORMAL_MAP_DEPTH = 1.2;
	ROUGHNESS = 0.95;
	SPECULAR = 0.2;
}
