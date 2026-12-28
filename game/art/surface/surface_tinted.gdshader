// 겉면: 정점 색을 곱한다(합친 메시·건물 장식·차도)
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#define VERTEX_TINT
#include "res://game/art/surface/surface.gdshaderinc"
