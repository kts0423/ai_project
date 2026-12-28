// 겉면: 세상 기준 + 정점 색(청크 사이가 이어지는 도로)
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#define VERTEX_TINT
#define WORLD_SPACE
#define ASPHALT
#include "res://game/art/surface/surface.gdshaderinc"
