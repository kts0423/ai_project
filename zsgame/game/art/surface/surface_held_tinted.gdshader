// 겉면: 손에 든 물건 + 정점 색
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#define HELD
#define VERTEX_TINT
#include "res://game/art/near_view.gdshaderinc"
#include "res://game/art/surface/surface.gdshaderinc"
