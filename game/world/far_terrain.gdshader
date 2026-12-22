// 먼 풍경: 섬 전체를 성긴 격자로 그린 땅. 올라와 있는 청크 자리는 버리고, 경계에서는 살짝 가라앉혀 겹쳐 보이지 않게 한다.
shader_type spatial;
render_mode cull_back, diffuse_lambert, specular_disabled;

uniform sampler2D loaded_mask : filter_nearest, repeat_disable;
uniform sampler2D loaded_soft : filter_linear, repeat_disable;
uniform vec4 mask_rect;
uniform float sink = 4.0;

varying vec3 world_pos;

void vertex() {
	vec3 w = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	vec2 mu = (w.xz - mask_rect.xy) / mask_rect.zw;
	VERTEX.y -= texture(loaded_soft, mu).g * sink;
	world_pos = w;
}

void fragment() {
	vec2 mu = (world_pos.xz - mask_rect.xy) / mask_rect.zw;
	if (texture(loaded_mask, mu).r > 0.5) {
		discard;
	}
	NORMAL = normalize(cross(dFdy(VERTEX), dFdx(VERTEX)));  // 면마다 한 방향(가까운 지형처럼 각지게)
	ALBEDO = COLOR.rgb;
	ROUGHNESS = 1.0;
}
