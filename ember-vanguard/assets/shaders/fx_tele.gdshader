shader_type spatial;
// 보스 장판 예고: 바닥에 눕힌 원. 테두리 + 반투명 채움 + 안쪽에서 바깥으로 차오르는 진행 원 (다 차면 폭발).
render_mode unshaded, blend_mix, depth_draw_never, cull_disabled, shadows_disabled;

uniform vec4 color : source_color = vec4(1.0, 0.2, 0.12, 1.0);
uniform float progress = 0.0;   // 0 → 1
uniform float seed = 0.0;

void fragment() {
	vec2 uv = UV * 2.0 - 1.0;
	float r = length(uv);
	if (r > 1.0) {
		discard;
	}
	float aa = max(fwidth(r) * 1.5, 0.004);
	float ring = smoothstep(0.90 - aa, 0.925, r) * (1.0 - smoothstep(0.985 - aa, 1.0, r));
	float pulse = 0.5 + 0.5 * sin(TIME * 12.0 + seed);
	float fill = 0.14 + 0.08 * pulse * progress;
	float disc = 1.0 - smoothstep(progress - aa, progress + aa, r);
	float front = disc * smoothstep(progress - 0.07, progress, r);
	// 바깥으로 흐르는 경고 줄무늬
	float stripes = smoothstep(0.55, 0.6, fract(r * 6.0 - TIME * 1.4)) * 0.08;
	float a = max(max(ring * 0.95, fill + stripes), disc * 0.30 + front * 0.55);
	ALBEDO = color.rgb * (1.0 + ring * 0.7 + front * 0.9);
	ALPHA = clamp(a * color.a, 0.0, 1.0);
}
