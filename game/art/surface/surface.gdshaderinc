// 벽·바닥·기계·도로가 함께 쓰는 겉면. 물체(또는 세상) 기준으로 사진을 세 방향에서 입힌다.
// 찰흙처럼 고르게 보이지 않게 넓은 얼룩, 흘러내린 자국, 금, 가까이서 보이는 잔무늬를 더하고 거칠기도 자리마다 다르게 한다.
// 면이 향하지 않는 쪽의 사진은 읽지 않는다: 반듯한 벽은 세 번이 아니라 한 번만 읽는다.

uniform sampler2D photo : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2D bump : hint_normal, filter_linear_mipmap_anisotropic, repeat_enable;
// r = 얼룩, g = 흘러내린 자국, b = 금, a = 잔무늬(tools/art/make_wear_maps.py)
uniform sampler2D wear_map : filter_linear_mipmap, repeat_enable;
uniform vec4 tint : source_color = vec4(1.0);
uniform float tiles = 0.5;      // 1 / 사진 한 장의 크기(m)
uniform float relief = 1.0;     // 요철(0 = 끔)
uniform float metal = 0.0;
uniform float rough = 0.9;
uniform float shine = 0.3;      // 밝은 곳이 어두운 곳보다 얼마나 매끈한지(음수면 반대)
uniform float gloss = 0.5;      // 비금속 반사 세기
uniform float stain = 0.25;     // 얼룩
uniform float runs = 0.0;       // 흘러내린 자국(세로 면만)
uniform float cracks = 0.0;
uniform float grain = 0.3;      // 가까이서 보이는 잔무늬
uniform vec3 dirt : source_color = vec3(0.42, 0.36, 0.29);
#ifdef PALETTE
uniform sampler2D palette : source_color, filter_nearest_mipmap;  // 부품마다 색 한 칸
#endif
// 같은 부품이 나란히 놓여도 얼룩이 되풀이되지 않게 하는 어긋남(m). OpenGL은 물체마다의 값을 256개까지만 담을 수 있어 뺀다
#if CURRENT_RENDERER == RENDERER_COMPATIBILITY
const vec3 shift = vec3(0.0);
#else
instance uniform vec3 shift = vec3(0.0);
#endif

varying vec3 at;      // 사진을 입히는 자리(m)
varying vec3 facing;
varying float eye;    // 눈까지 거리(m)

const float WEAR_TILES = 0.17;  // 얼룩 한 장 = 약 6m
const float NEAR = 5.0;         // 잔무늬가 보이는 거리(m)

void vertex() {
#ifdef WORLD_SPACE
	at = (MODEL_MATRIX * vec4(VERTEX, 1.0)).xyz;
	facing = normalize(MODEL_NORMAL_MATRIX * NORMAL);
	vec3 t = vec3(0.0, 0.0, -1.0) * abs(facing.x) + vec3(1.0, 0.0, 0.0) * (abs(facing.y) + abs(facing.z));
	TANGENT = normalize(inverse(MODEL_NORMAL_MATRIX) * t);
	vec3 b = vec3(0.0, 1.0, 0.0) * (abs(facing.x) + abs(facing.z)) + vec3(0.0, 0.0, -1.0) * abs(facing.y);
	BINORMAL = normalize(inverse(MODEL_NORMAL_MATRIX) * b);
#else
	at = VERTEX;
	facing = NORMAL;
	TANGENT = normalize(vec3(0.0, 0.0, -1.0) * abs(facing.x) + vec3(1.0, 0.0, 0.0) * (abs(facing.y) + abs(facing.z)));
	BINORMAL = normalize(vec3(0.0, 1.0, 0.0) * (abs(facing.x) + abs(facing.z)) + vec3(0.0, 0.0, -1.0) * abs(facing.y));
#endif
#ifdef VERTEX_TINT
	COLOR.rgb = mix(pow((COLOR.rgb + vec3(0.055)) * (1.0 / 1.055), vec3(2.4)), COLOR.rgb * (1.0 / 12.92), lessThan(COLOR.rgb, vec3(0.04045)));  // sRGB로 적은 색
#endif
	eye = -(MODELVIEW_MATRIX * vec4(VERTEX, 1.0)).z;
#ifdef HELD
	Z_CLIP_SCALE = 0.25;  // ModelLibrary.VIEW_CLIP_SCALE
#endif
}

void fragment() {
	vec3 w = pow(abs(normalize(facing)), vec3(4.0));
	w /= w.x + w.y + w.z;
	w = max(w - 0.04, 0.0);
	w /= w.x + w.y + w.z;
	vec3 p = at * vec3(tiles, -tiles, tiles);
	vec2 ux = p.zy * vec2(-1.0, 1.0), uy = p.xz, uz = p.xy;  // 고르기 전에 셈해 두어야 경계에서 사진이 흐려지지 않는다
	vec3 c = vec3(0.0);
	vec3 n = vec3(0.0);
	if (w.x > 0.0) {
		c += texture(photo, ux).rgb * w.x;
	}
	if (w.y > 0.0) {
		c += texture(photo, uy).rgb * w.y;
	}
	if (w.z > 0.0) {
		c += texture(photo, uz).rgb * w.z;
	}
	if (relief > 0.0) {
		if (w.x > 0.0) {
			n += texture(bump, ux).rgb * w.x;
		}
		if (w.y > 0.0) {
			n += texture(bump, uy).rgb * w.y;
		}
		if (w.z > 0.0) {
			n += texture(bump, uz).rgb * w.z;
		}
	}
	float light = sqrt(dot(c, vec3(0.3, 0.59, 0.11)));  // 눈에 보이는 밝기(0~1)
	// 얼룩은 가장 많이 향한 면에서 한 번만 읽는다
	vec3 q = (at + shift) * vec3(1.0, -1.0, 1.0);
	bool flat_up = w.y > max(w.x, w.z);
	vec2 uw = flat_up ? q.xz : (w.x > w.z ? q.zy : q.xy);
	vec4 worn = texture(wear_map, uw * WEAR_TILES);
	float old = (worn.r - 0.5) * stain;
	if (!flat_up) {
		old += (worn.g - 0.5) * runs;
	}
	float gap = worn.b * cracks;
	float fine = 0.0;
	float close = 1.0 - smoothstep(NEAR * 0.4, NEAR, eye);
	vec2 uf = uw * 1.9;
	if (close > 0.0) {
		fine = (texture(wear_map, uf).a - 0.5) * grain * close;
	}
#ifdef ASPHALT
	// 아스팔트 사진은 갈색이고 고르다: 빛바랜 회색으로 빼고 자갈의 밝고 어두운 차이를 살린다
	float stones = dot(c, vec3(0.3, 0.59, 0.11));
	c = mix(c, vec3(stones), 0.7) * clamp(pow(stones / 0.08, 1.6), 0.45, 2.4);
#endif
	vec3 col = c * tint.rgb;
#ifdef VERTEX_TINT
	col *= COLOR.rgb;
#endif
#ifdef PALETTE
	col *= texture(palette, UV).rgb;
#endif
	float faded = clamp(old * 1.6, 0.0, 0.6);  // 햇볕에 바랜 곳은 색이 빠지고 밝다
	col = mix(col, vec3(dot(col, vec3(0.3, 0.59, 0.11))), faded) * (1.0 + max(old, 0.0) * 0.8 + fine * 1.6);
	col = mix(col, col * dirt, clamp(-old * 2.4, 0.0, 0.85));
	col *= 1.0 - gap * 0.75;
	ALBEDO = max(col, vec3(0.0));
	METALLIC = metal * clamp(1.0 + old * 2.0 - gap, 0.0, 1.0);
	ROUGHNESS = clamp(rough + (0.72 - light) * shine - old * 0.9 - fine * 0.8 + gap * 0.3, 0.2, 1.0);
	SPECULAR = gloss * (1.0 - gap);
	if (relief > 0.0) {
		NORMAL_MAP = n;
		NORMAL_MAP_DEPTH = relief;
	}
}
