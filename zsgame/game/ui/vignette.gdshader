// 화면 가장자리를 살짝 어둡게.
shader_type canvas_item;
uniform float strength = 0.26;

void fragment() {
	vec2 p = (UV - 0.5) * 2.0;
	float d = dot(p, p) * 0.5;
	COLOR = vec4(0.0, 0.0, 0.0, strength * smoothstep(0.25, 1.05, d));
}
