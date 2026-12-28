// 겉면: 색은 모델의 색 팔레트에서, 결과 때는 세상 기준으로(크기가 제각각인 소품)
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#define WORLD_SPACE
#define PALETTE
#include "res://game/art/surface/surface.gdshaderinc"
