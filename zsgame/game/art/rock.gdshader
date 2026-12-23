// 바위·광맥: 스캔한 바위 사진에 색을 조금 빼고, 광맥이면 겉면 군데군데 광석이 드러난다.
shader_type spatial;
render_mode cull_back;

uniform sampler2D rock : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D rock_normal : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
// 광석이 드러난 자리를 정하는 무늬(회색 잡음)
uniform sampler2D ore_noise : filter_linear_mipmap, repeat_enable;
uniform vec3 tint : source_color = vec3(1.0);
uniform float saturation : hint_range(0.0, 1.0) = 0.45;
uniform vec3 ore_dark : source_color = vec3(0.3, 0.12, 0.05);
uniform vec3 ore_light : source_color = vec3(0.7, 0.35, 0.15);
uniform float ore_amount : hint_range(0.0, 1.0) = 0.0;
uniform float ore_metallic : hint_range(0.0, 1.0) = 0.0;

varying vec3 local_pos;
varying vec3 local_normal;

void vertex() {
	local_pos = VERTEX;
	local_normal = NORMAL;
}

void fragment() {
	vec3 photo = texture(rock, UV).rgb;
	float grey = dot(photo, vec3(0.3, 0.55, 0.15));
	vec3 col = mix(vec3(grey), photo, saturation) * tint;
	float metal = 0.0;
	float rough = 0.92;
	if (ore_amount > 0.0) {
		vec3 w = pow(abs(normalize(local_normal)), vec3(4.0));
		w /= w.x + w.y + w.z;
		vec3 p = local_pos * 0.42;
		float n = texture(ore_noise, p.zy).r * w.x + texture(ore_noise, p.xz).r * w.y + texture(ore_noise, p.xy).r * w.z;
		vec3 q = local_pos * 2.1;
		float fine = texture(ore_noise, q.zy).r * w.x + texture(ore_noise, q.xz).r * w.y + texture(ore_noise, q.xy).r * w.z;
		float line = 1.0 - ore_amount;
		float ore = smoothstep(line, line + 0.07, n + (fine - 0.5) * 0.3 + (grey - 0.2) * 0.25);
		vec3 vein = mix(ore_dark, ore_light, clamp(fine * 0.7 + grey * 1.2, 0.0, 1.0));
		col = mix(col, vein, ore * 0.92);
		metal = ore * ore_metallic;
		rough = mix(rough, 0.5, ore);
	}
	ALBEDO = col;
	METALLIC = metal;
	ROUGHNESS = rough;
	SPECULAR = 0.3;
	NORMAL_MAP = texture(rock_normal, UV).rgb;
	NORMAL_MAP_DEPTH = 1.3;
}
