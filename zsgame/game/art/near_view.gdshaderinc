// 눈앞의 손과 든 물건: 벽에 파묻히지 않게 깊이를 당기고, 세상과 다른 시야각(hand_fov, 도)으로 그린다.
// 0 = 세상의 물건과 똑같이 그린다(핸들·노를 쥔 손이 쥔 것에 제대로 가려지게).
// vertex()에서 NEAR_VIEW를 한 번 적는다. 시야각은 ViewModel.FOV.
uniform float hand_fov = 0.0;

#define NEAR_VIEW \
	Z_CLIP_SCALE = hand_fov > 0.0 ? 0.25 : 1.0; \
	if (hand_fov > 0.0) { \
		float lens = 1.0 / tan(radians(hand_fov) * 0.5); \
		PROJECTION_MATRIX[0][0] = lens * abs(PROJECTION_MATRIX[0][0] / PROJECTION_MATRIX[1][1]); \
		PROJECTION_MATRIX[1][1] = lens * sign(PROJECTION_MATRIX[1][1]); \
	}
