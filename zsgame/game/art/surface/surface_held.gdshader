// 겉면: 손에 든 물건(벽에 파묻히지 않음)
shader_type spatial;
render_mode cull_back, diffuse_burley, specular_schlick_ggx;
#define HELD
#include "res://game/art/near_view.gdshaderinc"
#include "res://game/art/surface/surface.gdshaderinc"
