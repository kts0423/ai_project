// 지면 사진 재질 일곱 장(풀밭·숲 바닥·모래·흙자갈·바위·눈·갈라진 마른 땅)을 섞는다. 가까운 지형과 먼 지형이 같이 쓴다.
// 색은 정점 색(바이옴)이 정하고, 사진은 평균을 LAYER_GAIN으로 맞춰 둔 무늬만 곱한다(tools/art/make_ground_layers.py).
// 한 점에서 비중이 큰 두 장만 읽는다(내장 그래픽에서도 가볍게).

uniform sampler2DArray ground_color : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2DArray ground_shape : filter_linear_mipmap_anisotropic, repeat_enable;
// 사진 한 장의 크기를 몇 배로 늘려 쓸지(먼 지형은 크게)
uniform float layer_stretch = 1.0;
// 0이면 울퉁불퉁한 빛을 계산하지 않는다(낮은 품질)
uniform float relief = 1.0;
// 층이 갈리지 않는 곳은 보통 읽기로(실험: 노트북에서 빨라지는지 잰 뒤에 켤지 정한다. 클라우드에서는 이득이 없었다)
uniform bool fast_layers = false;
uniform vec3 rock_color : source_color = vec3(0.47, 0.435, 0.39);

const float LAYER_GAIN = 0.42;
const float LAYER_GAIN_SRGB = 0.68;
const float LAYER_SIZE[7] = {2.4, 2.3, 5.0, 3.15, 5.2, 3.0, 4.2};
const int LAYER_ROCK = 4;

vec3 vertex_color_linear(vec3 c, bool srgb_out) {
	return srgb_out ? c : mix(pow((c + vec3(0.055)) * (1.0 / 1.055), vec3(2.4)), c * (1.0 / 12.92), lessThan(c, vec3(0.04045)));
}

// 기울기를 직접 넘겨 읽기(textureGrad)는 보통 읽기보다 느릴 수 있다. 이웃한 네 화소가 같은 층을 같은 방향에서 읽으면(even)
// GPU가 스스로 구한 기울기와 같으므로 보통 읽기를 쓰고, 층이 갈리는 경계의 화소만 기울기를 넘긴다.
vec4 read_layer(sampler2DArray tex, vec3 at, vec2 gx, vec2 gy, bool even) {
	return even ? texture(tex, at) : textureGrad(tex, at, gx, gy);
}

// 층 하나의 색 무늬와 월드 법선 기울기. 바위만 가파른 면을 옆에서 투영한다.
void layer_at(int layer, vec3 p, vec3 n, vec3 dpx, vec3 dpy, float bump, bool even, out vec3 tone, out vec3 tilt, out float height, out float bump_height) {
	float s = 1.0 / (LAYER_SIZE[layer] * layer_stretch);
	vec2 uv = p.xz;
	vec2 gx = dpx.xz;
	vec2 gy = dpy.xz;
	vec3 u_axis = vec3(1.0, 0.0, 0.0);
	vec3 v_axis = vec3(0.0, 0.0, -1.0);
	if (layer == LAYER_ROCK && n.y < 0.72) {
		v_axis = vec3(0.0, 1.0, 0.0);
		if (abs(n.x) > abs(n.z)) {
			uv = vec2(p.z, -p.y);
			gx = vec2(dpx.z, -dpx.y);
			gy = vec2(dpy.z, -dpy.y);
			u_axis = vec3(0.0, 0.0, 1.0);
		} else {
			uv = vec2(p.x, -p.y);
			gx = vec2(dpx.x, -dpx.y);
			gy = vec2(dpy.x, -dpy.y);
		}
	}
	vec3 at = vec3(uv * s, float(layer));
	tone = read_layer(ground_color, at, gx * s, gy * s, even).rgb;
	height = dot(tone, vec3(0.6));
	bump_height = 0.0;
	tilt = vec3(0.0);
	if (bump > 0.0) {
		vec3 t = read_layer(ground_shape, at, gx * s, gy * s, even).rgb;
		vec2 d = (t.xy * 2.0 - 1.0) * bump;
		tilt = u_axis * d.x + v_axis * d.y;
		bump_height = t.z;
		height = mix(height, t.z, min(bump / relief, 1.0));
	}
}

// bump = 울퉁불퉁한 빛의 세기(0이면 그 그림을 읽지 않는다). w = 정점 비중(숲, 모래, 흙자갈, 눈). dry = 갈라진 마른 땅 비중. 나머지는 풀밭, 비탈은 바위.
void blend_ground(vec3 p, vec3 n, vec4 w, float dry, vec3 base, bool srgb_out, float bump, out vec3 albedo, out vec3 normal_ws) {
	float steep = smoothstep(0.84, 0.70, n.y);
	float keep = 1.0 - steep;
	float weight[7] = {max(1.0 - w.x - w.y - w.z - w.w - dry, 0.0) * keep, w.x * keep, w.y * keep, w.z * keep, steep, w.w * mix(1.0, 0.35, steep), dry * keep};
	int a = 0;
	int b = 1;
	if (weight[1] > weight[0]) {
		a = 1;
		b = 0;
	}
	for (int i = 2; i < 7; i++) {
		if (weight[i] > weight[a]) {
			b = a;
			a = i;
		} else if (weight[i] > weight[b]) {
			b = i;
		}
	}
	vec3 dpx = dFdx(p);
	vec3 dpy = dFdy(p);
	// 네 화소가 고른 층, 바위를 비추는 방향(위 / 옆 둘), 읽는 그림 수까지 모두 같은가(Coarse = 넷이 같은 답을 얻는다)
	float side = n.y < 0.72 ? (abs(n.x) > abs(n.z) ? 2.0 : 1.0) : 0.0;
	float pick = float(a * 21 + b * 3) + side + (bump > 0.0 ? 147.0 : 0.0) + (weight[b] > 0.04 ? 294.0 : 0.0);
#if CURRENT_RENDERER == RENDERER_COMPATIBILITY
	bool even = false;  // 이 렌더러에는 Coarse가 없다(쓰면 땅이 하얗게 나온다)
#else
	bool even = fast_layers && dFdxCoarse(pick) == 0.0 && dFdyCoarse(pick) == 0.0;
#endif
	vec3 tone;
	vec3 tilt;
	float ha;
	float ba;
	layer_at(a, p, n, dpx, dpy, bump, even, tone, tilt, ha, ba);
	float rock = a == LAYER_ROCK ? 1.0 : 0.0;
	if (weight[b] > 0.04) {
		vec3 tone_b;
		vec3 tilt_b;
		float hb;
		float bb;
		layer_at(b, p, n, dpx, dpy, bump, even, tone_b, tilt_b, hb, bb);
		// 높은 돌·잎이 먼저 드러나게 높이로 경계를 가른다
		float sum = weight[a] + weight[b];
		float share = (weight[b] / sum - 0.5) * 1.3;
		float k = smoothstep(-0.18, 0.18, share + (hb - ha) * 0.35);
		tone = mix(tone, tone_b, k);
		// 기울기는 색 사진 없이 요철 그림만으로 섞는다: 법선만 그리는 단계(구석 그늘용)에서 색 사진을 읽지 않아도 된다
		tilt = mix(tilt, tilt_b, smoothstep(-0.18, 0.18, share + (bb - ba) * 0.35));
		rock = mix(rock, b == LAYER_ROCK ? 1.0 : 0.0, k);
	}
	vec3 rc = srgb_out ? pow(rock_color, vec3(1.0 / 2.2)) : rock_color;
	albedo = mix(base, mix(rc, base, 0.25 + 0.6 * min(dry * 4.0, 1.0)), rock) * tone / (srgb_out ? LAYER_GAIN_SRGB : LAYER_GAIN);
	normal_ws = normalize(n + tilt);
}
