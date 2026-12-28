// 쥔 자세마다 미리 구운 그늘(tools/art/hands/solve_grips.py). UV2 = 한 자세 안에서 이 정점의 자리, 자세마다 세로로 한 칸.
uniform sampler2D shade_map : filter_nearest, repeat_disable;
uniform vec3 shade_rows = vec3(0.0);  // 지금 자세의 칸, 옮겨 가는 자세의 칸, 옮겨 간 정도
uniform float shade_count = 0.0;      // 구운 자세의 수(0 = 그늘 없음)
varying float shade;

float hand_shade(vec2 at) {
	if (shade_count < 0.5) {
		return 1.0;
	}
	float a = textureLod(shade_map, vec2(at.x, (at.y + shade_rows.x) / shade_count), 0.0).r;
	float b = textureLod(shade_map, vec2(at.x, (at.y + shade_rows.y) / shade_count), 0.0).r;
	return mix(a, b, shade_rows.z);
}
