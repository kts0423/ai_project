// 1인칭 손과 팔의 살. 붉은 기, 땀구멍과 잔주름, 때, 솜털을 입히고 땀과 기름으로 자리마다 다르게 반짝인다.
// 정점 색 rgb = 살색, a = 1.
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;

// r = 붉은 기, g = 살결, b = 때, a = 솜털(tools/art/make_wear_maps.py)
uniform sampler2D skin_map : filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D bump : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
uniform float grime = 0.42;
uniform vec3 dirt : source_color = vec3(0.36, 0.25, 0.17);

varying vec3 at;
varying vec3 facing;

void vertex() {
	at = VERTEX;
	facing = NORMAL;
	COLOR.rgb = mix(pow((COLOR.rgb + vec3(0.055)) * (1.0 / 1.055), vec3(2.4)), COLOR.rgb * (1.0 / 12.92), lessThan(COLOR.rgb, vec3(0.04045)));
	TANGENT = normalize(vec3(0.0, 0.0, -1.0) * abs(NORMAL.x) + vec3(1.0, 0.0, 0.0) * (abs(NORMAL.y) + abs(NORMAL.z)));
	BINORMAL = normalize(vec3(0.0, 1.0, 0.0) * (abs(NORMAL.x) + abs(NORMAL.z)) + vec3(0.0, 0.0, -1.0) * abs(NORMAL.y));
	Z_CLIP_SCALE = 0.25;
}

vec4 around(sampler2D tex, vec3 p, vec3 w) {
	return texture(tex, p.zy) * w.x + texture(tex, p.xz) * w.y + texture(tex, p.xy) * w.z;
}

void fragment() {
	vec3 w = pow(abs(normalize(facing)), vec3(4.0));
	w /= w.x + w.y + w.z;
	// 넓은 무늬는 24cm, 살결은 7cm마다 한 장
	vec4 wide = around(skin_map, at * 4.2, w);
	vec4 fine = around(skin_map, at * 14.0 + 0.37, w);
	vec3 p = at * vec3(26.0, -26.0, 26.0);
	NORMAL_MAP = texture(bump, p.zy * vec2(-1.0, 1.0)).rgb * w.x + texture(bump, p.xz).rgb * w.y + texture(bump, p.xy).rgb * w.z;
	NORMAL_MAP_DEPTH = 0.95;
	vec3 c = COLOR.rgb;
	float red = (wide.r - 0.5) * 1.5 + (fine.r - 0.5) * 0.5;
	c *= 1.0 + red * vec3(0.12, -0.34, -0.38);
	c *= 0.62 + fine.g * 0.76;
	float soot = clamp(wide.b * 0.9 + fine.b * 0.35, 0.0, 1.0) * grime;
	c = mix(c, c * dirt * 1.5, soot);
	// 솜털은 팔 길이 쪽(z)으로 눕는다: 위와 옆을 보는 면에만
	float hair = texture(skin_map, vec2(at.x + at.y * 0.6, at.z) * 6.0).a * smoothstep(0.03, 0.1, at.z);
	c *= 1.0 - hair * 0.45;
	ALBEDO = c;
	ROUGHNESS = clamp(0.5 + (0.5 - fine.g) * 0.5 + (wide.r - 0.5) * 0.25 + soot * 0.35, 0.3, 0.95);
	SPECULAR = 0.4;
}
