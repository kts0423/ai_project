// 먼 바다: 올라와 있지 않은 청크 자리만 그린다(가까운 바다는 청크가 제 깊이로 그림). 깊이는 섬 높이 그림에서 읽는다.
shader_type spatial;
render_mode cull_back, specular_schlick_ggx;

uniform sampler2D loaded_mask : filter_nearest, repeat_disable;
uniform sampler2D height_map : filter_linear, repeat_disable;
uniform vec4 mask_rect;  // 원점 x, z, 크기(m)
uniform vec4 height_rect;
uniform float sea_level;
uniform vec3 shallow : source_color = vec3(0.13, 0.28, 0.30);
uniform vec3 deep : source_color = vec3(0.035, 0.13, 0.20);

varying vec3 world_pos;

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
}

void fragment() {
	vec2 mu = (world_pos.xz - mask_rect.xy) / mask_rect.zw;
	bool inside = mu.x > 0.0 && mu.y > 0.0 && mu.x < 1.0 && mu.y < 1.0;
	if (inside && texture(loaded_mask, mu).g > 0.5) {
		discard;
	}
	float depth = 22.0;
	vec2 hu = (world_pos.xz - height_rect.xy) / height_rect.zw;
	if (hu.x > 0.0 && hu.y > 0.0 && hu.x < 1.0 && hu.y < 1.0) {
		depth = sea_level - texture(height_map, hu).r;
	}
	ALBEDO = mix(shallow, deep, clamp(depth / 2.6, 0.0, 1.0));
	ROUGHNESS = 0.25;
	SPECULAR = 0.5;
}
