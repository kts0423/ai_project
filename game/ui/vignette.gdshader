// 화면 가장자리를 살짝 어둡게. mask = 방독면을 쓴 정도: 둥근 유리창 둘레의 고무 테와 김 서린 아래쪽.
shader_type canvas_item;
uniform float strength = 0.26;
uniform float mask : hint_range(0.0, 1.0) = 0.0;

void fragment() {
	vec2 p = (UV - 0.5) * 2.0;
	float d = dot(p, p) * 0.5;
	COLOR = vec4(0.0, 0.0, 0.0, strength * smoothstep(0.25, 1.05, d));
	if (mask > 0.0) {
		vec2 q = pow(abs(p * vec2(0.97, 1.0 + 0.06 * p.x * p.x)), vec2(4.5));
		float rim = smoothstep(0.86, 1.16, q.x + q.y);
		float mist = 0.10 * smoothstep(0.35, 1.0, p.y) + 0.05 * smoothstep(0.45, 1.0, d);
		COLOR = vec4(mix(vec3(0.62, 0.66, 0.60), vec3(0.018, 0.02, 0.02), rim), mask * max(rim * 0.97, mist));
	}
}
