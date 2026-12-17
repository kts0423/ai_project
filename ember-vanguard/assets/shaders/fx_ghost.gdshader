shader_type spatial;
// 잔상: 캐릭터 모양을 그대로 본뜬 빛나는 실루엣 (가산, 가장자리 강조)
render_mode blend_add, unshaded, cull_back, depth_draw_never, shadows_disabled, fog_disabled;

uniform vec4 color : source_color = vec4(0.6, 0.8, 1.0, 1.0);
uniform float fade = 1.0;

void fragment() {
	float fr = pow(1.0 - clamp(dot(NORMAL, VIEW), 0.0, 1.0), 1.6);
	ALBEDO = color.rgb * (0.06 + fr * 0.75) * fade;
	ALPHA = 1.0;
}
