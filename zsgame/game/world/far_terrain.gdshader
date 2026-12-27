// 먼 풍경: 섬 전체를 성긴 격자로 그린 땅. 올라와 있는 청크 자리는 버리고, 경계에서는 살짝 가라앉혀 겹쳐 보이지 않게 한다.
// 재질은 가까운 지면과 같은 사진을 크게 늘려 쓴다(바위·눈 덮인 산).
shader_type spatial;
render_mode cull_back, diffuse_lambert, specular_disabled;

#include "res://game/world/terrain_layers.gdshaderinc"

uniform sampler2D loaded_mask : filter_nearest, repeat_disable;
uniform sampler2D loaded_soft : filter_linear, repeat_disable;
uniform vec4 mask_rect;
uniform float sink = 4.0;

// 올라온 청크 밑에 완전히 가려진 땅은 꼭짓점에서 접어 화소를 칠하지 않는다(false = 예전 방식, 비교 측정용)
uniform bool fold_hidden = true;
uniform float grid = 16.0;  // 격자 한 칸(m, IslandMap.cell)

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
	if (fold_hidden) {
		vec2 g = vec2(grid) / mask_rect.zw;
		// 이 점을 쓰는 네 칸이 모두 버려질 자리일 때만 접는다
		if (min(min(texture(loaded_mask, mu + vec2(g.x, g.y) * 0.99).r, texture(loaded_mask, mu + vec2(-g.x, g.y) * 0.99).r),
				min(texture(loaded_mask, mu + vec2(g.x, -g.y) * 0.99).r, texture(loaded_mask, mu - g * 0.99).r)) > 0.5) {
			VERTEX = vec3(uintBitsToFloat(0x7fc00000u));  // 수가 아닌 점이 든 삼각형은 그려지지 않는다
		}
	}
}

void fragment() {
	vec2 mu = (world_pos.xz - mask_rect.xy) / mask_rect.zw;
	if (texture(loaded_mask, mu).r > 0.5) {
		discard;
	}
	vec3 albedo;
	vec3 n;
	blend_ground(world_pos, normalize(world_normal), layer_mix, 1.0 - COLOR.a, COLOR.rgb, OUTPUT_IS_SRGB, relief, albedo, n);
	ALBEDO = albedo;
	NORMAL = normalize((VIEW_MATRIX * vec4(n, 0.0)).xyz);
	ROUGHNESS = 1.0;
}
