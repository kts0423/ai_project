// 먼 풍경: 섬 전체를 성긴 격자로 그린 땅. 올라와 있는 청크 자리는 버리고, 경계에서는 살짝 가라앉혀 겹쳐 보이지 않게 한다.
// 재질은 가까운 지면과 같은 사진을 크게 늘려 쓴다(바위·눈 덮인 산).
shader_type spatial;
render_mode cull_back, diffuse_lambert, specular_disabled;

#include "res://game/world/terrain_layers.gdshaderinc"

uniform sampler2D loaded_mask : filter_nearest, repeat_disable;
uniform sampler2D loaded_soft : filter_linear, repeat_disable;
uniform vec4 mask_rect;
uniform float sink = 4.0;

varying vec3 world_pos;
varying vec3 world_normal;
varying vec4 layer_mix;

void vertex() {
	vec3 w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec2 mu = (w.xz - mask_rect.xy) / mask_rect.zw;
	VERTEX.y -= texture(loaded_soft, mu).g * sink;
	world_pos = w;
	world_normal = NORMAL;
	layer_mix = CUSTOM0;
}

void fragment() {
	vec2 mu = (world_pos.xz - mask_rect.xy) / mask_rect.zw;
	if (texture(loaded_mask, mu).r > 0.5) {
		discard;
	}
	vec3 albedo;
	vec3 n;
	blend_ground(world_pos, normalize(world_normal), layer_mix, COLOR.rgb, OUTPUT_IS_SRGB, relief, albedo, n);
	ALBEDO = albedo;
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);
	ROUGHNESS = 1.0;
}
