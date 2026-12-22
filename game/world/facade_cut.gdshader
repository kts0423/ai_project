// 들어갈 수 있는 층의 창 자리: 창틀·남은 유리·커튼만 그리고 나머지는 비운다(실내에서도 보임).
shader_type spatial;
render_mode cull_disabled;

#define CUT
#include "res://game/world/facade.gdshaderinc"
