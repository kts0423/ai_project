shader_type spatial;
// 무기 궤적(검기). UV.x = 호를 따라 0(꼬리)→1(머리), UV.y = 안쪽 0 → 바깥 1.
// head가 0→1+ 로 진행하며 호가 그려지고 꼬리부터 사라진다.
render_mode blend_add, unshaded, cull_disabled, depth_draw_never, shadows_disabled, fog_disabled;

uniform vec4 color : source_color = vec4(0.6, 0.8, 1.0, 1.0);
uniform float head = 1.0;
uniform float tail = 0.75;
uniform float fade = 1.0;
uniform float width = 0.6;   // 0~1: 두께 비율

void fragment() {
	float u = UV.x;
	float v = UV.y;
	float along = smoothstep(head - tail, head, u) * (1.0 - smoothstep(head, head + 0.04, u));
	float inner = 1.0 - width;
	float across = smoothstep(inner, inner + (1.0 - inner) * 0.75, v) * (1.0 - smoothstep(0.93, 1.0, v));
	float core = smoothstep(0.62, 0.92, v) * along;
	vec3 c = mix(color.rgb, vec3(1.0), core * 0.85);
	float a = along * across * fade * color.a;
	ALBEDO = c * a * 1.6;
	ALPHA = 1.0;
}
