extends CanvasLayer
## 화면 분위기 연출 (전투 화면 위, HUD 아래)
## - 셰이더 한 장: 가장자리 비네트 + 위에서 비치는 빛줄기 + 체력이 낮을 때 붉은 맥박
## - 떠다니는 입자: 바이옴마다 나뭇잎/벚꽃잎/모래먼지/반딧불. 카메라와 다른 속도로 움직여 깊이감을 줍니다.
## 성능: 셰이더는 텍스처를 읽지 않는 계산만 하고, 입자는 이펙트 아틀라스로 한 번에 묶어 그립니다.

const A := preload("res://scripts/run/fx_atlas.gd")
const Ground := preload("res://scripts/run/ground.gd")
const N_PARTS := 34

const SHADER := """
shader_type canvas_item;
uniform vec4 vig_col : source_color = vec4(0.2, 0.3, 0.2, 0.3);
uniform vec4 light_col : source_color = vec4(1.0, 1.0, 0.9, 0.15);
uniform float danger = 0.0;
uniform float night = 0.0;  // 별빛 숲: 말랑이 주변만 밝은 등불 느낌

void fragment() {
	vec2 d = UV - vec2(0.5);
	float r = length(d) * 1.414;
	float vig = smoothstep(0.42, 1.08, r) * vig_col.a;
	float s = UV.x * 0.9 + UV.y * 0.55;
	float band = 0.5 + 0.5 * sin(s * 10.0 + TIME * 0.35 + sin(s * 3.3 - TIME * 0.21) * 2.2);
	float light = pow(band, 7.0) * pow(max(0.0, 1.0 - UV.y * 1.25), 1.6) * light_col.a;
	float dang = smoothstep(0.3, 1.05, r) * danger * (0.65 + 0.35 * sin(TIME * 7.0));
	float rn = length(d * vec2(0.5625, 1.0));
	float dark = night * 0.42 * smoothstep(0.1, 0.42, rn);
	float a = vig + light + dang + dark;
	vec3 col = (vig_col.rgb * vig + light_col.rgb * light + vec3(1.0, 0.18, 0.28) * dang + vec3(0.04, 0.05, 0.16) * dark) / max(a, 0.0001);
	COLOR = vec4(col, clamp(a, 0.0, 0.85));
}
"""

var run
var overlay: ColorRect
var parts_node: Parts
var biome := 0
var _danger := 0.0


class Parts extends Node2D:
	var items: Array = []
	var kind := "leaf"
	var col := Color.WHITE
	var cam := Vector2.ZERO
	var t := 0.0

	func setup(k: String, c: Color, screen: Vector2) -> void:
		kind = k
		col = c
		items.clear()
		for i in N_PARTS:
			items.append({
				"p": Vector2(randf() * screen.x, randf() * screen.y),
				"v": _vel(),
				"depth": randf_range(0.15, 0.6),
				"s": randf_range(0.6, 1.4),
				"ph": randf() * TAU,
				"rot": randf() * TAU,
			})
		if kind == "firefly":
			var m := CanvasItemMaterial.new()
			m.blend_mode = CanvasItemMaterial.BLEND_MODE_ADD
			material = m
		else:
			material = null

	func _vel() -> Vector2:
		match kind:
			"petal":
				return Vector2(randf_range(-40, -15), randf_range(35, 70))
			"dust":
				return Vector2(randf_range(30, 70), randf_range(-8, 8))
			"firefly":
				return Vector2(randf_range(-12, 12), randf_range(-18, -4))
		return Vector2(randf_range(-20, 20), randf_range(10, 30))

	func step(delta: float, screen: Vector2) -> void:
		t += delta
		for it in items:
			it["p"] += it["v"] * delta
		queue_redraw()

	func _draw() -> void:
		# 성능: 같은 종류의 그리기 명령끼리 몰아서 찍어야 GPU 배칭이 끊기지 않습니다.
		# 1단계 = 사각형 그리기(후광·점), 2단계 = 회전 사각형(꽃잎·잎·반짝이)
		var tex := A.texture()
		var screen := get_viewport_rect().size
		var m := Vector2(60, 60)
		var span := screen + m * 2.0
		var pos: Array[Vector2] = []
		pos.resize(items.size())
		for i in items.size():
			var it: Dictionary = items[i]
			var p: Vector2 = it["p"] - cam * float(it["depth"])
			p = Vector2(fposmod(p.x + m.x, span.x) - m.x, fposmod(p.y + m.y, span.y) - m.y)
			if kind == "firefly":
				var ph0: float = it["ph"]
				p += Vector2(sin(t * 1.3 + ph0) * 14.0, cos(t * 0.9 + ph0 * 1.7) * 10.0)
			pos[i] = p
		for pass_i in 2:
			for i in items.size():
				var it: Dictionary = items[i]
				var p := pos[i]
				var s: float = it["s"]
				var ph: float = it["ph"]
				match kind:
					"petal":
						if pass_i == 1:
							var a: float = it["rot"] + t * 1.6 * s
							var flip := cos(t * 2.4 + ph)
							var ax := Vector2(cos(a), sin(a)) * 9.0 * s
							var ay := Vector2(-sin(a), cos(a)) * 5.0 * s * (0.35 + 0.65 * absf(flip))
							A.quad(self, tex, A.DOT, p, ax, ay, Color(col, 0.75))
					"dust":
						if pass_i == 0:
							A.glow_at(self, tex, p, 10.0 * s, Color(col, 0.35))
							A.rect(self, tex, A.DOT, p, 2.2 * s, Color(1, 1, 1, 0.55))
					"firefly":
						if pass_i == 0:
							var blink := 0.35 + 0.65 * pow(0.5 + 0.5 * sin(t * 2.2 + ph), 3.0)
							A.glow_at(self, tex, p, 26.0 * s, Color(col, 0.35 * blink))
							A.rect(self, tex, A.DOT, p, 3.0 * s, Color(1, 1, 0.85, blink))
					_:
						# 반짝이는 꽃가루와 작은 잎
						var tw := 0.4 + 0.6 * (0.5 + 0.5 * sin(t * 3.0 + ph))
						if int(ph * 10.0) % 3 == 0:
							if pass_i == 1:
								var a2: float = it["rot"] + t * s
								A.quad(self, tex, A.DOT, p, Vector2(cos(a2), sin(a2)) * 7.0 * s, Vector2(-sin(a2), cos(a2)) * 3.5 * s, Color("bfe59a", 0.7))
						elif pass_i == 0:
							A.glow_at(self, tex, p, 9.0 * s, Color(col, 0.4 * tw))
						else:
							A.quad(self, tex, A.STAR, p, Vector2(5.0 * s * tw, 0), Vector2(0, 5.0 * s * tw), Color(1, 1, 1, 0.8 * tw))


func _ready() -> void:
	layer = 2
	overlay = ColorRect.new()
	overlay.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	overlay.mouse_filter = Control.MOUSE_FILTER_IGNORE
	var sh := Shader.new()
	sh.code = SHADER
	var mat := ShaderMaterial.new()
	mat.shader = sh
	overlay.material = mat
	add_child(overlay)
	parts_node = Parts.new()
	add_child(parts_node)
	set_biome(biome)


func set_biome(b: int) -> void:
	biome = b
	if overlay == null:
		return
	var bd: Dictionary = Ground.BIOMES[b]
	var mat: ShaderMaterial = overlay.material
	mat.set_shader_parameter("vig_col", bd["vignette"])
	mat.set_shader_parameter("light_col", bd["light"])
	mat.set_shader_parameter("night", 1.0 if bd["deco"] == "night" else 0.0)
	parts_node.setup(bd["ambient"], bd["ambient_col"], get_viewport().get_visible_rect().size)
	apply_quality()


## 그래픽 품질: 낮음 = 화면 효과·입자 끔, 보통 = 입자 절반, 높음 = 전부
func apply_quality() -> void:
	var gq: int = GameData.gfx_quality
	overlay.visible = gq >= 1
	parts_node.visible = gq >= 1
	if gq == 2 and parts_node.items.size() < N_PARTS:
		set_biome(biome)
		return
	if gq == 1 and parts_node.items.size() > (N_PARTS >> 1):
		parts_node.items.resize((N_PARTS >> 1))


func _process(delta: float) -> void:
	if run == null or run.player == null:
		return
	parts_node.cam = run.camera.position
	parts_node.step(delta, get_viewport().get_visible_rect().size)
	var ratio: float = run.player.hp / maxf(1.0, run.player.max_hp)
	var target := clampf((0.35 - ratio) / 0.35, 0.0, 1.0) * 0.55 if not run.player.dead else 0.0
	_danger = lerpf(_danger, target, minf(1.0, delta * 4.0))
	if overlay.visible:
		(overlay.material as ShaderMaterial).set_shader_parameter("danger", _danger)
