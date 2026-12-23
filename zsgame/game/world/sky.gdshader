// 하늘: 위·지평선 색, 해와 햇무리, 바람에 흐르는 구름, 밤에는 달과 별. 색과 구름 양은 EnvironmentController가 정한다.
// TIME이나 LIGHT0을 쓰면 구름과 해가 움직일 때마다 하늘빛(반사·주변광)을 다시 굽게 되므로, 구름 이동과 해는 전역 값으로 받는다.
// 하늘빛에는 가끔만 바뀌는 bake_sun_*을 쓴다(EnvironmentController가 눈에 띄게 달라졌을 때만 넣음).
shader_type sky;

global uniform vec2 cloud_shift;
global uniform vec3 sky_sun_dir;    // 해(달)가 있는 쪽
global uniform vec3 sky_sun_light;  // 해 빛의 색 x 세기(선형)
uniform vec3 bake_sun_dir = vec3(0.0, 1.0, 0.0);
uniform vec3 bake_sun_light = vec3(0.0);
// 해 둘레 안개가 번지는 빛(엔진은 LIGHT0을 쓰는 하늘에만 더해 주므로 같은 식으로 직접 더한다)
uniform float fog_glow = 0.0;

uniform sampler2D clouds : filter_linear_mipmap, repeat_enable;
uniform vec3 top_color : source_color = vec3(0.16, 0.34, 0.66);
uniform vec3 horizon_color : source_color = vec3(0.66, 0.78, 0.88);
uniform vec3 ground_color : source_color = vec3(0.35, 0.34, 0.30);
uniform vec3 cloud_light : source_color = vec3(1.0, 0.97, 0.92);
uniform vec3 cloud_dark : source_color = vec3(0.60, 0.66, 0.74);
// 구름이 하늘을 덮는 정도(0 맑음 ~ 1 온통)
uniform float cover = 0.4;
// 구름 밝기(밤에는 어둡게)
uniform float cloud_energy = 1.0;
// 0 낮 ~ 1 한밤
uniform float night = 0.0;

float hash(vec3 p) {
	p = fract(p * 0.3183099 + 0.1);
	p *= 17.0;
	return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

float cloud_at(vec2 uv) {
	float big = texture(clouds, uv).r;
	float fine = texture(clouds, uv * 3.7 + vec2(0.31, 0.17)).g;
	return big - fine * 0.16;
}

void sky() {
	vec3 dir = EYEDIR;
	float h = max(dir.y, 0.0);
	// 지평선 가까이는 뿌옇고 위로 갈수록 빠르게 짙어진다
	vec3 c = mix(horizon_color, top_color, 1.0 - exp(-h * 3.6));
	vec3 sun_dir = AT_CUBEMAP_PASS ? bake_sun_dir : sky_sun_dir;
	vec3 sun = AT_CUBEMAP_PASS ? bake_sun_light : sky_sun_light;
	float s = max(dot(dir, sun_dir), 0.0);
	c += sun * (pow(s, 6.0) * 0.045 + pow(s, 48.0) * 0.10) * (1.0 - night * 0.6);
	if (dir.y < 0.0) {
		c = mix(horizon_color, ground_color * cloud_energy, smoothstep(0.0, 0.25, -dir.y));
	}
	if (AT_CUBEMAP_PASS) {
		// 주변광에는 구름의 평균만 넣는다
		c = mix(c, mix(cloud_dark, cloud_light, 0.5) * cloud_energy, cover * 0.45 * smoothstep(0.02, 0.3, dir.y));
	} else if (dir.y > 0.0) {
		float glow = 0.0;
		if (night > 0.05) {
			vec3 cell = floor(dir * 190.0);
			float star = step(0.9965, hash(cell)) * smoothstep(0.05, 0.35, dir.y);
			float point = 1.0 - smoothstep(0.1, 0.45, length(fract(dir * 190.0) - 0.5));
			glow = star * point * night * (0.35 + hash(cell + 7.0));
		}
		float disc = smoothstep(0.99985, 0.99993, s);
		vec3 bright = sun * disc * mix(14.0, 5.0, night) + vec3(0.85, 0.9, 1.0) * glow;
		vec2 uv = dir.xz / (dir.y + 0.13) * 0.115 + cloud_shift;
		float n = cloud_at(uv);
		float edge = mix(0.86, 0.12, cover);
		float a = smoothstep(edge, edge + 0.24, n);
		// 해 쪽으로 조금 옮긴 곳의 두께와 비교해 해를 받는 면과 그늘진 면을 나눈다
		float toward = cloud_at(uv + sun_dir.xz * 0.018);
		float lit = clamp(0.62 + (n - toward) * 2.6 - (n - edge) * 0.55, 0.0, 1.0);
		vec3 cc = mix(cloud_dark, cloud_light, lit) * cloud_energy;
		cc += sun * pow(s, 10.0) * 0.22 * (1.0 - a * 0.7);
		float fade = smoothstep(0.015, 0.16, dir.y);
		cc = mix(horizon_color, cc, smoothstep(0.02, 0.32, dir.y) * 0.75 + 0.25);
		c = mix(c + bright * (1.0 - a), cc, a * fade * 0.94);
	}
	if (!AT_CUBEMAP_PASS) {
		c += sun * pow(s, 8.0) * fog_glow;
	}
	COLOR = c;
}
