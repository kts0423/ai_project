// 1인칭 팔에 입은 소매와 장갑: 구운 주름(밝기·요철) 위에 천이나 가죽의 결을 깔고 옷 색을 입힌다.
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#include "res://game/art/near_view.gdshaderinc"

uniform sampler2D form_map : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D form_bump : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D weave_map : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D weave_bump : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec2 tiles = vec2(3.0, 6.0);
uniform vec3 dye : source_color = vec3(0.4);
uniform float rough = 0.95;
uniform float gloss = 0.2;
uniform float metal = 0.0;
#include "res://game/art/hand_shade.gdshaderinc"

const float PHOTO_GAIN = 2.096;  // 회색 천·가죽 사진의 평균 밝기(sRGB 0.72)를 되돌리는 배율

void vertex() {
	shade = hand_shade(UV2);
	NEAR_VIEW
}

void fragment() {
	float form = texture(form_map, UV).r;
	vec2 big = texture(form_bump, UV).xy * 2.0 - 1.0;
	vec2 fine = texture(weave_bump, UV * tiles).xy * 2.0 - 1.0;
	NORMAL_MAP = vec3((big + fine * 0.8) * 0.5 + 0.5, 1.0);
	ALBEDO = min(dye * texture(weave_map, UV * tiles).rgb * PHOTO_GAIN * form * 1.25, vec3(1.0)) * mix(0.35, 1.0, shade);
	AO = shade;
	AO_LIGHT_AFFECT = 0.5;
	ROUGHNESS = clamp(rough + (0.6 - form) * 0.3, 0.2, 1.0);
	SPECULAR = gloss;
	METALLIC = metal;
}
