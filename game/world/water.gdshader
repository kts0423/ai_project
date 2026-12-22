// 물 표면(바다·강 공용). 정점 색 r = 깊이(0~1), g = 강이면 1. 각진 지형에 어울리게 잔물결을 큰 면으로만 흔든다.
shader_type spatial;
render_mode blend_mix, cull_disabled, depth_draw_opaque, specular_schlick_ggx;

uniform vec3 shallow : source_color = vec3(0.20, 0.42, 0.44);
uniform vec3 deep : source_color = vec3(0.035, 0.13, 0.20);
uniform vec3 foam : source_color = vec3(0.80, 0.86, 0.86);

varying vec3 world_pos;
varying vec3 info;

void vertex() {
	world_pos = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	info = COLOR.rgb;
}

// 잔물결 높이의 기울기(사인 물결 네 개)
vec2 ripple(vec2 p, float t) {
	vec2 g = vec2(0.0);
	g += vec2(0.80, 0.60) * cos(dot(p, vec2(0.80, 0.60)) * 0.9 + t * 1.1) * 0.055;
	g += vec2(-0.50, 0.87) * cos(dot(p, vec2(-0.50, 0.87)) * 1.7 + t * 1.6) * 0.05;
	g += vec2(0.26, -0.97) * cos(dot(p, vec2(0.26, -0.97)) * 3.1 - t * 2.1) * 0.04;
	g += vec2(-0.95, -0.31) * cos(dot(p, vec2(-0.95, -0.31)) * 5.3 + t * 2.7) * 0.03;
	return g;
}

void fragment() {
	float river = info.g;
	// 강은 물길을 따라, 바다는 제자리에서 일렁인다
	vec2 p = mix(world_pos.xz, vec2(UV.x * 5.0, UV.y - TIME * 1.4), river);
	vec2 g = ripple(p, TIME);
	float dist = length(world_pos - CAMERA_POSITION_WORLD);
	g *= 1.0 - smoothstep(40.0, 200.0, dist) * 0.93;
	NORMAL = normalize((VIEW_MATRIX * vec4(normalize(vec3(-g.x, 1.0, -g.y)), 0.0)).xyz);
	float depth = info.r;
	float d = clamp(depth * 3.2, 0.0, 1.0);
	vec3 c = mix(shallow, deep, d);
	// 물가 거품: 아주 얕은 곳에 물결처럼 들락거리는 흰 띠
	float edge = 0.030 + 0.012 * sin(TIME * 0.9 + (world_pos.x + world_pos.z) * 0.35);
	float f = (1.0 - smoothstep(edge * 0.35, edge, depth)) * (1.0 - river * 0.75);
	f += river * smoothstep(0.86, 1.0, abs(UV.x)) * 0.25;
	ALBEDO = mix(c, foam, f * 0.75);
	ALPHA = mix(0.62, 0.96, d) + f * 0.2;
	ROUGHNESS = 0.12;
	SPECULAR = 0.5;
	METALLIC = 0.0;
}
