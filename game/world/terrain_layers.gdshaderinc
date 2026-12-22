// 지면 사진 재질 여섯 장(풀밭·숲 바닥·모래·흙자갈·바위·눈)을 섞는다. 가까운 지형과 먼 지형이 같이 쓴다.
// 색은 정점 색(바이옴)이 정하고, 사진은 평균을 LAYER_GAIN으로 맞춰 둔 무늬만 곱한다(tools/art/make_ground_layers.py).
// 한 점에서 비중이 큰 두 장만 읽는다(내장 그래픽에서도 가볍게).

uniform sampler2DArray ground_color : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2DArray ground_shape : filter_linear_mipmap_anisotropic, repeat_enable;
// 사진 한 장의 크기를 몇 배로 늘려 쓸지(먼 지형은 크게)
uniform float layer_stretch = 1.0;
// 0이면 울퉁불퉁한 빛을 계산하지 않는다(낮은 품질)
uniform float relief = 1.0;
uniform vec3 rock_color : source_color = vec3(0.47, 0.435, 0.39);

const float LAYER_GAIN = 0.42;
const float LAYER_GAIN_SRGB = 0.68;
const float LAYER_SIZE[6] = {2.4, 2.3, 5.0, 3.15, 5.2, 3.0};
const int LAYER_ROCK = 4;

vec3 vertex_color_linear(vec3 c, bool srgb_out) {
	return srgb_out ? c : mix(pow((c + vec3(0.055)) * (1.0 / 1.055), vec3(2.4)), c * (1.0 / 12.92), lessThan(c, vec3(0.04045)));
}

// 층 하나의 색 무늬와 월드 법선 기울기. 바위만 가파른 면을 옆에서 투영한다.
void layer_at(int layer, vec3 p, vec3 n, vec3 dpx, vec3 dpy, float bump, out vec3 tone, out vec3 tilt, out float height) {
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
	tone = textureGrad(ground_color, at, gx * s, gy * s).rgb;
	height = dot(tone, vec3(0.6));
	tilt = vec3(0.0);
	if (bump > 0.0) {
		vec3 t = textureGrad(ground_shape, at, gx * s, gy * s).rgb;
		vec2 d = (t.xy * 2.0 - 1.0) * bump;
		tilt = u_axis * d.x + v_axis * d.y;
		height = mix(height, t.z, min(bump / relief, 1.0));
	}
}

// bump = 울퉁불퉁한 빛의 세기(0이면 그 그림을 읽지 않는다). w = 정점 비중(숲, 모래, 흙자갈, 눈). 나머지는 풀밭, 비탈은 바위.
void blend_ground(vec3 p, vec3 n, vec4 w, vec3 base, bool srgb_out, float bump, out vec3 albedo, out vec3 normal_ws) {
	float steep = smoothstep(0.84, 0.70, n.y);
	float keep = 1.0 - steep;
	float weight[6] = {max(1.0 - w.x - w.y - w.z - w.w, 0.0) * keep, w.x * keep, w.y * keep, w.z * keep, steep, w.w * mix(1.0, 0.35, steep)};
	int a = 0;
	int b = 1;
	if (weight[1] > weight[0]) {
		a = 1;
		b = 0;
	}
	for (int i = 2; i < 6; i++) {
		if (weight[i] > weight[a]) {
			b = a;
			a = i;
		} else if (weight[i] > weight[b]) {
			b = i;
		}
	}
	vec3 dpx = dFdx(p);
	vec3 dpy = dFdy(p);
	vec3 tone;
	vec3 tilt;
	float ha;
	layer_at(a, p, n, dpx, dpy, bump, tone, tilt, ha);
	float rock = a == LAYER_ROCK ? 1.0 : 0.0;
	if (weight[b] > 0.04) {
		vec3 tone_b;
		vec3 tilt_b;
		float hb;
		layer_at(b, p, n, dpx, dpy, bump, tone_b, tilt_b, hb);
		// 높은 돌·잎이 먼저 드러나게 높이로 경계를 가른다
		float sum = weight[a] + weight[b];
		float k = smoothstep(-0.18, 0.18, (weight[b] / sum - 0.5) * 1.3 + (hb - ha) * 0.35);
		tone = mix(tone, tone_b, k);
		tilt = mix(tilt, tilt_b, k);
		rock = mix(rock, b == LAYER_ROCK ? 1.0 : 0.0, k);
	}
	vec3 rc = srgb_out ? pow(rock_color, vec3(1.0 / 2.2)) : rock_color;
	albedo = mix(base, mix(rc, base, 0.25), rock) * tone / (srgb_out ? LAYER_GAIN_SRGB : LAYER_GAIN);
	normal_ws = normalize(n + tilt);
}
