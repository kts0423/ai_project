shader_type spatial;
// 이펙트 스프라이트 (가산 혼합, 깊이 기록 안 함). billboard면 카메라를 향하고 spin만큼 화면 안에서 돈다.
render_mode blend_add, unshaded, cull_disabled, depth_draw_never, shadows_disabled, fog_disabled;

uniform sampler2D tex : source_color, filter_linear_mipmap;
uniform vec4 color : source_color = vec4(1.0);
uniform bool billboard = true;
uniform float spin = 0.0;

void vertex() {
	if (billboard) {
		float c = cos(spin);
		float s = sin(spin);
		VERTEX.xy = mat2(vec2(c, s), vec2(-s, c)) * VERTEX.xy;
		MODELVIEW_MATRIX = VIEW_MATRIX * mat4(INV_VIEW_MATRIX[0], INV_VIEW_MATRIX[1], INV_VIEW_MATRIX[2], MODEL_MATRIX[3]);
		MODELVIEW_MATRIX = MODELVIEW_MATRIX * mat4(vec4(length(MODEL_MATRIX[0].xyz), 0.0, 0.0, 0.0), vec4(0.0, length(MODEL_MATRIX[1].xyz), 0.0, 0.0), vec4(0.0, 0.0, length(MODEL_MATRIX[2].xyz), 0.0), vec4(0.0, 0.0, 0.0, 1.0));
	}
}

void fragment() {
	vec4 t = texture(tex, UV);
	ALBEDO = t.rgb * color.rgb * t.a * color.a;
	ALPHA = 1.0;
}
