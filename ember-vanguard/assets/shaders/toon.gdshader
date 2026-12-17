shader_type spatial;
// 캐릭터·소품용 툰 셰이딩: 2단 명암(그림자 쪽은 shade 색), 가장자리 림 라이트, 정점 알파로 발광 표시, 피격 번쩍임.
render_mode cull_back, specular_disabled;

uniform vec3 shade : source_color = vec3(0.50, 0.47, 0.72);
uniform float rim = 0.30;
uniform vec3 rim_color : source_color = vec3(1.0, 0.97, 0.9);
uniform float emit = 2.4;
uniform vec3 tint : source_color = vec3(1.0);
uniform vec4 flash : source_color = vec4(1.0, 1.0, 1.0, 0.0);

varying float v_emit;

void vertex() {
	v_emit = COLOR.a < 0.6 ? clamp((0.6 - COLOR.a) / 0.55, 0.0, 1.0) : 0.0;
}

void fragment() {
	vec3 base = COLOR.rgb * tint;
	ALBEDO = base;
	float fr = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 3.0);
	EMISSION = COLOR.rgb * v_emit * emit + rim_color * fr * rim * 0.35 + flash.rgb * flash.a;
}

void light() {
	float ndl = dot(NORMAL, LIGHT);
	float lit = smoothstep(-0.02, 0.10, ndl) * smoothstep(0.15, 0.55, ATTENUATION);
	DIFFUSE_LIGHT += mix(shade, vec3(1.0), lit) * LIGHT_COLOR / PI;
}
