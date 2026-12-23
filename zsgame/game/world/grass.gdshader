// 풀 덤불(Grass.clump_mesh): 풀 사진 카드를 바람에 흔들고, fade_begin~fade_end 사이에서 뿌리 쪽으로 줄여 없앤다.
// 색 = 사진(평균 CARD_GAIN) x MultiMesh 덤불 색(땅 색, sRGB 값). 선형 공간에서 그리는 렌더러에서만 선형으로 바꾼다.
// 법선은 위쪽에 가깝게 둥글려 땅과 이어지는 밝기로 보이게 하고, 해를 마주 보면 잎이 비쳐 밝아진다(BACKLIGHT).
shader_type spatial;
render_mode cull_disabled, diffuse_lambert_wrap, specular_disabled, world_vertex_coords;

uniform sampler2D cards : source_color, filter_linear_mipmap, repeat_disable;
uniform float fade_begin = 28.0;
uniform float fade_end = 42.0;
uniform float wind = 0.18;
uniform float wind_speed = 1.6;

const vec2 ATLAS = vec2(2.0, 4.0);
const vec2 ATLAS_PIXELS = vec2(1024.0, 1024.0);
const float CARD_GAIN = 0.179;  // sRGB 0.46의 선형 값
const float CARD_GAIN_SRGB = 0.46;

void vertex() {
	vec3 root = MODEL_MATRIX[3].xyz;
	float d = distance(root, INV_VIEW_MATRIX[3].xyz);
	float k = 1.0 - smoothstep(fade_begin, fade_end, d);
	float up = UV2.y;
	// 덤불마다 다른 카드를 고르고 절반은 좌우를 뒤집는다
	float pick = fract(sin(dot(root.xz, vec2(12.9898, 78.233))) * 43758.5453);
	float card = floor(fract(pick + UV2.x) * ATLAS.x * ATLAS.y);
	vec2 uv = UV;
	uv.x = fract(pick * 7.0 + UV2.x) > 0.5 ? 1.0 - uv.x : uv.x;
	uv = uv * vec2(0.98, 0.985) + vec2(0.01, 0.01);
	UV = (vec2(mod(card, ATLAS.x), floor(card / ATLAS.x)) + uv) / ATLAS;
	// 큰 바람결이 들판을 훑고 지나가고 잎은 잘게 떤다
	float gust = sin(TIME * wind_speed * 0.55 - root.x * 0.09 - root.z * 0.06) * 0.6 + 0.55;
	float ph = TIME * wind_speed * 2.1 + root.x * 0.61 + root.z * 0.43;
	vec2 sway = vec2(0.8, 0.5) * gust + vec2(sin(ph), cos(ph * 0.83)) * 0.35;
	VERTEX = root + (VERTEX - root) * k;
	VERTEX.xz += sway * wind * up * up * k;
	if (!OUTPUT_IS_SRGB) {
		COLOR.rgb = mix(pow((COLOR.rgb + vec3(0.055)) * (1.0 / 1.055), vec3(2.4)), COLOR.rgb * (1.0 / 12.92), lessThan(COLOR.rgb, vec3(0.04045)));
	}
}

void fragment() {
	vec4 c = texture(cards, UV);
	// 먼 곳은 밉맵 때문에 잎이 가늘어지므로 투명도를 되살린다
	vec2 gx = dFdx(UV) * ATLAS_PIXELS;
	vec2 gy = dFdy(UV) * ATLAS_PIXELS;
	float lod = max(0.5 * log2(max(dot(gx, gx), dot(gy, gy))), 0.0);
	ALPHA = c.a * (1.0 + lod * 0.35);
	ALPHA_SCISSOR_THRESHOLD = 0.42;
	ALBEDO = COLOR.rgb * c.rgb / (OUTPUT_IS_SRGB ? CARD_GAIN_SRGB : CARD_GAIN);
	if (!FRONT_FACING) {
		NORMAL = -NORMAL;
	}
	ROUGHNESS = 1.0;
	BACKLIGHT = ALBEDO * 0.35;
}
