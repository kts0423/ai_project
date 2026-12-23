shader_type canvas_item;
// 조준경 그림: 가운데 둥근 유리 밖은 검고, 십자선과 거리 눈금을 그린다.
uniform vec2 view_size = vec2(1280.0, 720.0);
uniform float radius = 0.46; // 화면 높이에 대한 비율

float line(float d, float half_width) {
	return 1.0 - smoothstep(half_width, half_width + 1.0, abs(d));
}

void fragment() {
	vec2 p = (UV - 0.5) * view_size; // 가운데에서 잰 픽셀
	float r = view_size.y * radius;
	float d = length(p);
	float outside = smoothstep(r - 1.5, r + 1.5, d);
	float shade = smoothstep(r * 0.72, r, d) * 0.75; // 가장자리로 갈수록 어둡게
	vec2 a = abs(p);
	// 가는 십자선(가운데는 비움) + 바깥쪽 굵은 선
	float gap = r * 0.012;
	float cross_lines = max(line(p.y, 0.4) * step(gap, a.x), line(p.x, 0.4) * step(gap, a.y));
	float thick = max(line(p.y, 2.2) * step(r * 0.45, a.x), line(p.x, 2.2) * step(r * 0.45, p.y));
	// 눈금: 가로는 양쪽, 세로는 아래쪽
	float unit = r * 0.09;
	float near_tick_x = abs(a.x - round(a.x / unit) * unit);
	float near_tick_y = abs(p.y - round(p.y / unit) * unit);
	float ticks = max(line(near_tick_x, 0.5) * step(a.y, r * 0.012) * step(unit * 0.5, a.x) * step(a.x, r * 0.42),
		line(near_tick_y, 0.5) * step(a.x, r * 0.012) * step(unit * 0.5, p.y) * step(p.y, r * 0.42));
	float ink = max(max(cross_lines, thick), ticks) * 0.9;
	float dot_mark = 1.0 - smoothstep(1.0, 2.0, d);
	vec3 col = mix(vec3(0.0), vec3(0.85, 0.1, 0.06), dot_mark);
	COLOR = vec4(col * (1.0 - outside), max(max(outside, shade), max(ink, dot_mark)));
}
