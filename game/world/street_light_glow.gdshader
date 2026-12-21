// 가로등 전구 갓(StreetLights.gltf의 "Light" 면): 낮에는 팔레트 색 그대로, 밤에는 따뜻한 빛을 낸다.
// 가로등마다 MultiMesh 사용자 값(INSTANCE_CUSTOM)을 쓴다: r = 밝기(0~1, 깜빡이는 등은 매 프레임 바뀜), g = 1이면 고장.
// night(0 낮 ~ 1 밤)는 공유 재질 하나에 StreetLights가 넣는다.
shader_type spatial;

uniform sampler2D albedo_tex : source_color, filter_nearest_mipmap;
uniform float night = 0.0;
uniform vec3 glow_color : source_color = vec3(1.0, 0.82, 0.55);
uniform float glow_energy = 2.5;

varying flat float lit;
varying flat float broken;

void vertex() {
	lit = INSTANCE_CUSTOM.r;
	broken = INSTANCE_CUSTOM.g;
}

void fragment() {
	vec3 base = texture(albedo_tex, UV).rgb;
	ALBEDO = base * mix(1.0, 0.45, broken);
	ROUGHNESS = 0.95;
	EMISSION = glow_color * glow_energy * night * lit * (1.0 - broken);
}
