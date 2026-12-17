shader_type spatial;
// 뒤집은 껍질(inverted hull) 외곽선. 정점 알파 0.9 미만(외곽선 없음·발광) 부분은 접어서 그리지 않는다.
render_mode cull_front, unshaded, shadows_disabled;

uniform vec4 ink : source_color = vec4(0.11, 0.08, 0.19, 1.0);
uniform float width = 0.027;

void vertex() {
	if (COLOR.a < 0.9) {
		VERTEX = vec3(0.0);
	} else {
		VERTEX += NORMAL * width;
	}
}

void fragment() {
	ALBEDO = ink.rgb;
}
