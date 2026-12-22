// 대도시 건물 외벽: 벽 사진 4장(벽돌·콘크리트·회반죽) 위에 창을 계산으로 그린다. 도시 전체가 재질 하나를 함께 쓴다.
// 창 안은 상자 모양 방으로 보이게 시선을 따라 계산하고(가까울 때만), 깨진 창·판자로 막은 창·커튼을 칸마다 섞는다.
// 정점: UV = 벽 왼쪽 아래에서 잰 거리(m), UV2 = (벽 번호 + 창 모양 × 8, 건물 시드), COLOR = 벽 색.
// 창 크기는 CityShapes.STYLES와 같아야 한다(가까이서는 진짜로 뚫린 창과 바뀌어 보이므로).
uniform sampler2DArray wall_color : source_color, filter_linear_mipmap_anisotropic, repeat_enable;
uniform sampler2DArray wall_nor : filter_linear_mipmap, repeat_enable;

const float FLOOR_H = 3.3;
const vec4 WALL_M = vec4(2.0, 2.4, 2.71, 3.2); // 사진 한 장의 크기(m)
// 창 모양마다 (칸 너비, 창 너비, 창 아래 높이, 창 높이), 세로 살 수
const vec4 STYLES[4] = {vec4(3.0, 1.5, 0.95, 1.45), vec4(3.0, 2.7, 0.8, 1.9), vec4(3.0, 1.3, 0.7, 1.8), vec4(1.5, 1.4, 0.12, 3.06)};
const float PANES[4] = {2.0, 3.0, 2.0, 1.0};

varying vec3 tangent_v;
varying vec3 up_v;
varying flat vec2 info;

float hash(vec2 p) {
	vec3 q = fract(vec3(p.xyx) * 0.1031);
	q += dot(q, q.yzx + 33.33);
	return fract((q.x + q.y) * q.z);
}

float noise(vec2 p) {
	vec2 i = floor(p);
	vec2 f = fract(p);
	f = f * f * (3.0 - 2.0 * f);
	return mix(mix(hash(i), hash(i + vec2(1.0, 0.0)), f.x), mix(hash(i + vec2(0.0, 1.0)), hash(i + vec2(1.0, 1.0)), f.x), f.y);
}

void vertex() {
	info = UV2;
	COLOR.rgb = mix(pow((COLOR.rgb + 0.055) / 1.055, vec3(2.4)), COLOR.rgb / 12.92, lessThan(COLOR.rgb, vec3(0.04045)));
	tangent_v = (MODELVIEW_MATRIX * vec4(cross(vec3(0.0, 1.0, 0.0), NORMAL), 0.0)).xyz;
	up_v = (MODELVIEW_MATRIX * vec4(0.0, 1.0, 0.0, 0.0)).xyz;
}

void fragment() {
	int code = int(info.x + 0.5);
	int layer = code % 8;
	int style = code / 8; // 4 = 창 없는 벽
	float seed = info.y;
	vec3 T = normalize(tangent_v);
	vec3 B = normalize(up_v);
	vec3 N = normalize(NORMAL);
	float fw = max(max(fwidth(UV.x), fwidth(UV.y)), 0.0005);

	vec2 wuv = UV / WALL_M[layer];
	wuv.y = -wuv.y;
	vec3 col = texture(wall_color, vec3(wuv, float(layer))).rgb * COLOR.rgb * 1.25;
	vec3 n = texture(wall_nor, vec3(wuv, float(layer))).xyz * 2.0 - 1.0;
	float grime = noise(UV * vec2(0.9, 0.16) + seed * 7.0) * 0.6 + noise(UV * vec2(0.13, 0.09) + seed) * 0.4;
	col *= mix(1.12, 0.62, smoothstep(0.35, 0.85, grime));
	col *= mix(0.72, 1.0, smoothstep(0.0, 1.6, UV.y)); // 땅에서 튄 흙
	float rough = 0.92;
	float spec = 0.3;
	float hollow = 0.0; // 1 = 유리가 없는 자리(뚫린 창)

	if (style < 4) {
		vec4 st = STYLES[style];
		vec2 size = vec2(st.x, FLOOR_H);
		vec2 cell = floor(UV / size);
		vec2 p = UV - cell * size;
		vec2 lo = vec2((st.x - st.y) * 0.5, st.z);
		vec2 q = p - lo; // 창 왼쪽 아래 기준
		vec2 win = vec2(st.y, st.w);
		vec2 e = min(q, win - q); // 창 가장자리까지(안이 +)
		float inside = smoothstep(-fw, fw, e.x) * smoothstep(-fw, fw, e.y);
		// 창턱에서 흘러내린 물 자국
		float below = clamp(-q.y / 1.1, 0.0, 1.0);
		col *= 1.0 - 0.22 * step(q.y, 0.0) * (1.0 - below) * smoothstep(-0.1, 0.15, e.x) * noise(UV * vec2(9.0, 0.7));
		if (style < 3) { // 창틀 돌림띠
			float trim = smoothstep(-0.16 - fw, -0.16 + fw, min(e.x, e.y)) * (1.0 - inside);
			col = mix(col, vec3(0.34, 0.33, 0.3) * (0.7 + 0.3 * COLOR.rgb), trim * 0.85);
		}
		if (inside > 0.001) {
			float roll = hash(cell + seed * 13.7);
			float tone = hash(cell * 1.7 + seed * 3.1 + 5.0);
			vec3 room = vec3(0.035, 0.036, 0.035);
			vec3 to = -normalize(VIEW); // 눈에서 벽으로
			vec3 d = vec3(dot(to, T), dot(to, B), -dot(to, N));
			d.z = max(d.z, 0.02);
			if (fw < 0.045) { // 가까우면 방 안(벽·천장·바닥)을 그린다
				vec3 box = vec3(st.x, FLOOR_H, 3.6 + tone * 2.0);
				vec3 t3 = (mix(vec3(0.0), box, step(vec3(0.0), d)) - vec3(p, 0.0)) / (d + sign(d) * 0.00001);
				float t = min(t3.x, min(t3.y, t3.z));
				vec3 hit = vec3(p, 0.0) + d * t;
				vec3 paint = mix(vec3(0.3, 0.27, 0.22), vec3(0.2, 0.25, 0.27), tone);
				if (t3.y <= t + 0.0001) {
					paint = d.y > 0.0 ? vec3(0.3) : vec3(0.13, 0.1, 0.08);
				} else {
					paint *= 0.75 + 0.25 * step(0.9, hit.y);
					paint *= 0.55 + 0.45 * step(0.35, hash(floor(hit.xy * vec2(1.3, 0.8) + hit.z) + cell)); // 가구처럼 보이는 어두운 덩이
				}
				room = mix(paint * exp(-hit.z * 0.42) * 0.34, room, smoothstep(0.02, 0.045, fw));
			}
			// 유리 안쪽 가장자리의 그늘(벽 두께)
			float shade = smoothstep(0.0, 0.35, win.y - q.y) * smoothstep(0.0, 0.16, e.x);
			vec3 glass = room * mix(0.35, 1.0, shade);
			float g_rough = 0.12;
			float g_spec = 0.55;
			if (style == 3) {
				glass = mix(glass, COLOR.rgb * 0.1, 0.55);
			}
			float dust = noise(UV * 2.3 + seed) * 0.5 + 0.5 * smoothstep(0.5, 0.0, q.y);
			glass += vec3(0.05, 0.047, 0.04) * dust;
			g_rough += dust * 0.25;
#ifdef CUT
			roll = roll < 0.31 ? roll * 0.6 : (roll < 0.55 && style != 3 ? roll : 0.19); // 뚫린 창은 유리가 깨졌거나 커튼만 남음
#endif
			if (roll < 0.2) { // 깨진 창: 가장자리에만 유리가 남음
				float jag = 0.12 + 0.26 * noise(q * 5.0 + roll * 91.0);
				float hole = smoothstep(jag - fw, jag + fw, min(e.x, e.y));
				glass = mix(glass, room * 0.8, hole);
				g_rough = mix(g_rough, 1.0, hole);
				g_spec = mix(g_spec, 0.0, hole);
				hollow = hole;
			} else if (roll < 0.31 && style < 3) { // 판자로 막음
				float k = q.y / 0.27;
				float gap = smoothstep(0.03, 0.08, fract(k)) * smoothstep(0.0, 0.05, 1.0 - fract(k));
				vec3 wood = vec3(0.2, 0.145, 0.09) * (0.65 + 0.6 * hash(vec2(floor(k), roll * 50.0))) * (0.8 + 0.35 * noise(q * vec2(1.4, 22.0)));
				glass = mix(vec3(0.02), wood, gap);
				g_rough = 0.95;
				g_spec = 0.1;
			} else if (roll < 0.55 && style != 3) { // 커튼
				float open = 0.12 + 0.3 * tone;
				float cloth = 1.0 - smoothstep(open * win.x - 0.05, open * win.x + 0.05, e.x);
				vec3 cc = mix(vec3(0.3, 0.27, 0.21), vec3(0.2, 0.13, 0.11), tone) * (0.6 + 0.4 * sin(q.x * 46.0));
				glass = mix(glass, cc * 0.55, cloth * 0.9);
				hollow = 1.0 - cloth;
			}
			// 창틀과 살
			float pane = win.x / PANES[style];
			float bar = min(min(e.x, e.y), min(abs(fract(q.x / pane + 0.5) - 0.5) * pane, style == 3 ? 9.0 : abs(q.y - win.y * 0.66)));
			float wide = style == 3 ? 0.035 : 0.045;
			float frame = 1.0 - smoothstep(wide - fw, wide + fw, bar);
			frame *= clamp(wide * 2.0 / fw, 0.0, 1.0);
			vec3 frame_col = style == 3 ? vec3(0.06) : mix(vec3(0.34, 0.33, 0.3), vec3(0.1, 0.12, 0.11), step(0.5, fract(seed * 5.3)));
			hollow *= 1.0 - frame;
			glass = mix(glass, frame_col * (0.55 + 0.45 * shade), frame);
			g_rough = mix(g_rough, 0.7, frame);
			col = mix(col, glass, inside);
			rough = mix(rough, g_rough, inside);
			spec = mix(spec, g_spec, inside);
			n = mix(n, vec3(0.0, 0.0, 1.0), inside);
		}
	}
#ifdef CUT
	if (hollow > 0.5) {
		discard;
	}
#endif
	ALBEDO = col;
	ROUGHNESS = rough;
	SPECULAR = spec;
#ifdef CUT
	N = FRONT_FACING ? N : -N;
#endif
	NORMAL = normalize(T * n.x + B * n.y + N * max(n.z, 0.2));
}
