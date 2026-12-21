// 풀 덤불(Grass.clump_mesh): 바람에 흔들리고, 카메라에서 fade_begin~fade_end 사이에서 뿌리 쪽으로 줄어 사라진다.
// 색 = 정점 밝기 x MultiMesh 덤불 색(sRGB 값). 선형 공간에서 그리는 렌더러(Forward+·Mobile)에서만 선형으로 바꾼다
// (BaseMaterial3D의 vertex_color_is_srgb와 같은 방식. Compatibility는 OUTPUT_IS_SRGB라 그대로).
// 법선은 위쪽으로 고정해 땅과 같은 밝기로 보이게 한다(양면).
shader_type spatial;
render_mode cull_disabled;

uniform float fade_begin = 26.0;
uniform float fade_end = 38.0;
uniform float wind = 0.18;
uniform float wind_speed = 1.6;

void vertex() {
	vec3 root = MODEL_MATRIX[3].xyz;
	float d = distance(root, INV_VIEW_MATRIX[3].xyz);
	float k = 1.0 - smoothstep(fade_begin, fade_end, d);
	float h = VERTEX.y;
	float ph = TIME * wind_speed + root.x * 0.31 + root.z * 0.23;
	VERTEX.xz += vec2(sin(ph), cos(ph * 0.83)) * wind * h * h;
	VERTEX *= k;
	if (!OUTPUT_IS_SRGB) {
		COLOR.rgb = mix(pow((COLOR.rgb + vec3(0.055)) * (1.0 / 1.055), vec3(2.4)), COLOR.rgb * (1.0 / 12.92), lessThan(COLOR.rgb, vec3(0.04045)));
	}
}

void fragment() {
	ALBEDO = COLOR.rgb;
	ROUGHNESS = 1.0;
	SPECULAR = 0.1;
	NORMAL = (VIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz;
}
