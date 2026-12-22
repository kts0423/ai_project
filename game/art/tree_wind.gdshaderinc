// 나무 공통: 큰 바람결에 나무 전체가 기울고 잎 카드는 잘게 떤다. 거리마다 자세한 모양과 그림 카드를 바꿔 그린다.
uniform float wind = 0.18;
uniform float lod_distance = 70.0;
// 그림자는 더 가까운 거리부터 그림 카드가 대신 만든다(잎 카드를 그림자 지도마다 다시 그리는 값이 크다)
const float SHADOW_LOD = 26.0;

// 바람에 밀린 양(월드). high = 밑동에서 잰 높이(m), flex = 카드의 흔들림 정도
vec3 tree_sway(vec3 root, float high, float flex, float phase, float time) {
	float gust = sin(time * 0.7 - root.x * 0.05 - root.z * 0.04) * 0.5 + 0.6;
	vec2 lean = vec2(0.8, 0.5) * gust * high * high * 0.0022 * wind * 5.0;
	float ph = time * 2.6 + phase * 6.28 + root.x;
	vec2 flutter = vec2(sin(ph), cos(ph * 0.87)) * flex * 0.16 * wind;
	return vec3(lean.x + flutter.x, sin(ph * 1.3) * flex * 0.12 * wind, lean.y + flutter.y);
}
