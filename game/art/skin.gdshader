// 1인칭 손과 팔의 살: 사람 사진 + 가까이서 보이는 땀구멍 한 겹 + 손가락 사이와 쥔 물건 밑의 그늘(자세마다 미리 구운 것).
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#include "res://game/art/near_view.gdshaderinc"

uniform sampler2D skin_map : source_color, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D bump_map : hint_normal, filter_linear_mipmap_anisotropic, repeat_disable;
uniform sampler2D pore_map : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform vec2 pores = vec2(6.8, 9.0);  // 땀구멍 그림을 까는 횟수
#include "res://game/art/hand_shade.gdshaderinc"

void vertex() {
	shade = hand_shade(UV2);
	NEAR_VIEW
}

void fragment() {
	vec3 c = texture(skin_map, UV).rgb;
	vec2 big = texture(bump_map, UV).xy * 2.0 - 1.0;
	vec2 fine = texture(pore_map, UV * pores).xy * 2.0 - 1.0;
	NORMAL_MAP = vec3((big * 1.1 + fine * 0.36) * 0.5 + 0.5, 1.0);
	// 살 사이의 그늘은 검지 않고 붉게 가라앉는다
	ALBEDO = c * mix(vec3(0.50, 0.34, 0.28), vec3(1.0), shade);
	AO = shade;
	AO_LIGHT_AFFECT = 0.5;
	ROUGHNESS = clamp(0.57 - (fine.x + fine.y) * 0.10, 0.38, 0.8);
	SPECULAR = 0.38;
	BACKLIGHT = vec3(0.07, 0.028, 0.017);
}
