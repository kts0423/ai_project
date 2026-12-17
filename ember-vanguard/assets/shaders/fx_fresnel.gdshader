shader_type spatial;
// 보호막 구·빛 기둥: 가장자리가 밝은 반투명 에너지 (가산). mode 0 = 구(보호막), 1 = 기둥(아래가 밝고 위로 사라짐, 흐르는 결)
render_mode blend_add, unshaded, cull_back, depth_draw_never, shadows_disabled, fog_disabled;

uniform sampler2D noise : filter_linear_mipmap, repeat_enable;
uniform vec4 color : source_color = vec4(0.5, 0.8, 1.0, 1.0);
uniform float fade = 1.0;
uniform int mode = 0;

void fragment() {
	float fr = pow(1.0 - clamp(abs(dot(NORMAL, VIEW)), 0.0, 1.0), 2.2);
	float a;
	if (mode == 0) {
		float n = texture(noise, UV * vec2(3.0, 2.0) + vec2(TIME * 0.05, TIME * 0.11)).g;
		a = 0.08 + fr * 0.9 + smoothstep(0.62, 0.8, n) * 0.18;
	} else {
		float h = UV.y;   // 0 위, 1 아래
		float n = texture(noise, vec2(UV.x * 2.0, h * 0.6 - TIME * 0.9)).g;
		a = (0.45 + fr * 1.1) * smoothstep(0.0, 0.85, h) * (0.6 + n * 0.9) * 1.6;
	}
	ALBEDO = mix(color.rgb, vec3(1.0), fr * 0.4) * a * fade * color.a;
	ALPHA = 1.0;
}
