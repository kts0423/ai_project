## 기지 외곽 모델을 만든다(개발용): 높은 나무 담·돌담, 대문, 담 위 철조망, 간판, 액자. 자체 제작 모양에 이미 있는 CC0 사진 재질을 쓴다.
## 실행: godot --headless --path . -s res://tools/art/build_outer.gd [-- id …]
## 결과: assets/models/outer/<id>.res. 담과 대문은 폭 6m, 원점 = 땅 높이의 가운데(땅속으로 1.5m 더 내려감), +Z = 바깥.
extends "res://tools/art/mesh_kit.gd"

const OUT := "res://assets/models/outer/"
const W := 6.0  # 담 한 칸
const DEEP := 1.5  # 비탈에서 밑이 뜨지 않게 묻히는 깊이
const LOG := "#7d7d75"
const CUT := "#e8d6b4"


func _init() -> void:
	var only := OS.get_cmdline_user_args()
	var jobs := {
		"wall_wood": _wall_wood, "wall_stone": _wall_stone,
		"gate_wood_frame": _gate_wood_frame, "gate_wood_left": _gate_wood_leaf.bind(1.0), "gate_wood_right": _gate_wood_leaf.bind(-1.0),
		"gate_stone_frame": _gate_stone_frame, "gate_stone_left": _gate_metal_leaf.bind(1.0), "gate_stone_right": _gate_metal_leaf.bind(-1.0),
		"wire_top": _wire.bind(W), "wire_top_short": _wire.bind(3.0),
		"sign_post": _sign_post, "sign_wall": _sign_wall, "sign_hanging": _sign_hanging, "sign_large": _sign_large,
		"frame_small": _frame.bind(0.64, 0.48, 0.05), "frame_large": _frame.bind(1.6, 1.2, 0.09),
	}
	_face_looks()
	var k := 100
	for id: String in jobs:
		k += 1
		if not only.is_empty() and not only.has(id):
			continue
		begin(k)
		(jobs[id] as Callable).call()
		finish(OUT + id + ".res")
	quit()


## 간판·액자의 그림 면 재질. 쓰는 쪽에서 복사해 uv1_offset으로 칸을 고른다(assets/textures/signs).
func _face_looks() -> void:
	for e: Array in [["sign_face", "marks.png", Vector3(1.0 / 6, 1.0 / 4, 1), true], ["picture_face", "pictures.jpg", Vector3(1.0 / 4, 1.0 / 2, 1), false]]:
		var m := StandardMaterial3D.new()
		m.albedo_texture = load("res://assets/textures/signs/" + str(e[1]))
		m.uv1_scale = e[2]
		m.roughness = 0.9
		m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
		if e[3]:
			m.albedo_color = Color("#2a241d")
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
			m.alpha_scissor_threshold = 0.45
		ResourceSaver.save(m, MATERIALS + str(e[0]) + ".tres")
		m.take_over_path(MATERIALS + str(e[0]) + ".tres")


## 그림 면(+Z를 봄). 그림의 위가 +Y.
func _face(mat: String, w: float, h: float, xf: Transform3D) -> void:
	quad(mat, xf * Vector3(-w * 0.5, h * 0.5, 0), xf * Vector3(w * 0.5, h * 0.5, 0), xf * Vector3(w * 0.5, -h * 0.5, 0), xf * Vector3(-w * 0.5, -h * 0.5, 0), xf.basis.z, Color.WHITE,
		[Vector2(0, 0), Vector2(1, 0), Vector2(1, 1), Vector2(0, 1)])


# ---------------------------------------------------------------- 담

## 세워 박은 통나무 하나. 끝은 뾰족하게 깎여 속살이 보인다.
func _pale(x: float, z: float, r: float, top: float) -> void:
	var bend := Vector3(_rng.randf_range(-0.025, 0.025), 0, _rng.randf_range(-0.03, 0.03))
	var c := vary(col(LOG), 0.13)
	var flat := Basis(Vector3.RIGHT, -PI * 0.5) * Basis(Vector3.BACK, _rng.randf() * TAU)
	loft("bark", [circle(r * 1.06, 8, at(x, -DEEP, z, flat)), circle(r, 8, at(x + bend.x, top * 0.5, z + bend.z, flat)), circle(r * 0.95, 8, at(x, top - 0.42, z, flat))], c, false, false)
	loft("board", [circle(r * 0.95, 8, at(x, top - 0.42, z, flat)), circle(0.035, 8, at(x + bend.x, top, z, flat))], vary(col(CUT), 0.1), false, true)


## 통나무 울타리. 폭 6m, 높이 약 5m.
func _wall_wood() -> void:
	const N := 14
	for i in N:
		_pale((i + 0.5) * W / N - W * 0.5, 0.0, W / N * 0.525, 4.95 + _rng.randf_range(-0.22, 0.1))
	for y: float in [1.05, 3.55]:  # 안쪽 가로대와 묶은 밧줄
		rod("bark", Vector3(-W * 0.5, y, -0.31), Vector3(W * 0.5, y + 0.03, -0.31), 0.13, 0.12, 8, vary(col(LOG, -0.12)))
		for i in 5:
			var x := -2.36 + i * 1.18
			strap("board", [Vector3(x - 0.03, y - 0.17, -0.22), Vector3(x - 0.02, y - 0.1, -0.43), Vector3(x, y + 0.03, -0.465), Vector3(x + 0.02, y + 0.15, -0.41), Vector3(x + 0.03, y + 0.19, -0.22)], 0.05, 0.016, Vector3.RIGHT, col("#a8926a"))
	for x: float in [-1.5, 1.5]:  # 버팀목
		rod("bark", Vector3(x, 3.35, -0.42), Vector3(x, -0.5, -1.75), 0.12, 0.14, 8, vary(col(LOG, -0.08)))


## 돌담: 아래가 두꺼운 벽과 고르지 않은 갓돌, 가운데 버팀 기둥.
func _wall_stone() -> void:
	var c := col("#c9c4ba")
	var rings: Array = []
	for e: Array in [[-DEEP, 0.52], [0.0, 0.5], [0.42, 0.47], [0.46, 0.4], [4.55, 0.3]]:
		rings.append(PackedVector3Array([Vector3(-W * 0.5, e[0], -e[1]), Vector3(W * 0.5, e[0], -e[1]), Vector3(W * 0.5, e[0], e[1]), Vector3(-W * 0.5, e[0], e[1])]))
	for r in rings.size() - 1:  # 칸마다 따로 이어 모서리를 살린다
		var a: PackedVector3Array = rings[r]
		var b: PackedVector3Array = rings[r + 1]
		var tone := c.darkened(0.16) if r < 2 else c
		for i in 4:
			var j := (i + 1) % 4
			var n := (a[j] - a[i]).cross(b[i] - a[i])
			var mid := (a[i] + a[j]) * 0.5
			if n.dot(Vector3(mid.x, 0, mid.z)) < 0.0:
				n = -n
			quad("stone", a[i], a[j], b[j], b[i], n, tone)
	var x := -W * 0.5
	while x < W * 0.5 - 0.05:  # 갓돌
		var w := minf(_rng.randf_range(0.5, 0.82), W * 0.5 - x)
		if W * 0.5 - x - w < 0.35:
			w = W * 0.5 - x
		var h := _rng.randf_range(0.3, 0.46)
		box("stone", Vector3(w - 0.015, h, _rng.randf_range(0.74, 0.82)), at(x + w * 0.5, 4.54 + h * 0.5, 0, turn(0, _rng.randf_range(-1.5, 1.5), _rng.randf_range(-1.2, 1.2))), vary(c.lightened(0.06), 0.1), 0.05)
		x += w
	for s: float in [-1.0, 1.0]:
		var h := [3.7, 0.62]
		box("stone", Vector3(0.7, DEEP + h[0], 0.4), at(0, (h[0] - DEEP) * 0.5, s * 0.42), c.darkened(0.05), 0.03)
		box("stone", Vector3(0.78, 0.16, 0.36), at(0, h[0] + 0.02, s * 0.46, turn(s * 18.0, 0, 0)), c.lightened(0.05), 0.03)
		box("stone", Vector3(0.9, DEEP + h[1], 0.5), at(0, (h[1] - DEEP) * 0.5, s * 0.47), c.darkened(0.18), 0.04)


# ---------------------------------------------------------------- 대문 (안여닫이 두 짝)
# 나무 대문: 구멍 폭 4.8m, 높이 4.45m. 경첩 자리 x = ±2.38. 돌 대문: 폭 4.4m, 높이 4.5m, 경첩 자리 x = ±2.18.
# 왼쪽 문짝(left)은 원점에서 +X로, 오른쪽(right)은 -X로 뻗는다. 원점 = 경첩 축의 땅 높이.

func _gate_wood_frame() -> void:
	for s: float in [-1.0, 1.0]:
		var flat := Basis(Vector3.RIGHT, -PI * 0.5)
		loft("bark", [circle(0.31, 12, at(s * 2.69, -DEEP, 0, flat)), circle(0.29, 12, at(s * 2.69, 5.1, 0, flat))], vary(col(LOG)), false, false)
		loft("board", [circle(0.29, 12, at(s * 2.69, 5.1, 0, flat)), circle(0.06, 12, at(s * 2.69, 5.5, 0, flat))], col(CUT), false, true)
		rod("bark", Vector3(s * 2.69, 3.6, -0.3), Vector3(s * 2.69, -0.5, -1.9), 0.13, 0.15, 8, vary(col(LOG, -0.08)))
		rod("bark", Vector3(s * 2.55, 3.85, 0), Vector3(s * 1.95, 4.6, 0), 0.09, 0.09, 6, col(LOG, -0.1))
		for y: float in [0.55, 3.95]:  # 문을 받는 쇠고리
			box("steel", Vector3(0.12, 0.2, 0.34), at(s * 2.42, y, -0.02), col("#4a4846"), 0.02)
	rod("bark", Vector3(-3.0, 4.72, 0), Vector3(3.0, 4.74, 0), 0.2, 0.19, 10, vary(col(LOG)))
	for s: float in [-1.0, 1.0]:
		for x: float in [-2.69, 2.69]:
			strap("board", [Vector3(x - 0.28, 4.45, s * 0.24), Vector3(x, 4.72, s * 0.315), Vector3(x + 0.28, 5.0, s * 0.24)], 0.07, 0.02, Vector3.BACK, col("#a8926a"))
			strap("board", [Vector3(x + 0.28, 4.45, s * 0.25), Vector3(x, 4.72, s * 0.335), Vector3(x - 0.28, 5.0, s * 0.25)], 0.07, 0.02, Vector3.BACK, col("#9c8660"))


func _gate_wood_leaf(s: float) -> void:
	const LW := 2.36
	const LH := 4.32
	const N := 7
	var w := LW / N
	for i in N:
		var h := LH - 0.08 - _rng.randf_range(0.0, 0.05)
		box("board", Vector3(w - 0.014, h, 0.075), at(s * (i + 0.5) * w, 0.09 + h * 0.5, 0.02), vary(col("#b9ab92"), 0.14), 0.01)
	for y: float in [0.55, 2.25, 3.95]:
		box("board", Vector3(LW - 0.06, 0.24, 0.09), at(s * LW * 0.5, y, -0.06), vary(col("#94836a")), 0.015)
	for k in 2:  # 빗장살: 경첩 쪽 아래에서 바깥 위로
		var a := Vector3(s * 0.12, 0.66 + k * 1.7, -0.055)
		var b := Vector3(s * (LW - 0.12), 2.14 + k * 1.7, -0.055)
		box("board", Vector3(a.distance_to(b) - 0.12, 0.18, 0.07), Transform3D(Basis(Vector3.BACK, atan2(b.y - a.y, b.x - a.x)), (a + b) * 0.5), vary(col("#94836a")), 0.01)
	for y: float in [0.55, 3.95]:  # 경첩 쇠띠
		box("steel", Vector3(1.5, 0.11, 0.02), at(s * 0.74, y, 0.067), col("#4a4846"), 0.006)
		for i in 5:
			lathe("steel", [[0.026, 0.0], [0.014, 0.014]], 6, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(s * (0.14 + i * 0.3), y, 0.076)), col("#6a6764"), true)
	var ring: Array = []
	for i in 11:
		var a := TAU * i / 10.0
		ring.append(Vector3(s * (LW - 0.24) + cos(a) * 0.1, 1.35 + sin(a) * 0.1, 0.085))
	strap("steel", ring, 0.012, 0.012, Vector3.BACK, col("#55524f"))
	if s > 0.0:  # 빗장
		box("board", Vector3(1.5, 0.17, 0.11), at(LW - 0.35, 1.72, -0.16), col("#a58a63"), 0.02)
		for x: float in [LW - 0.85, LW - 0.2]:
			box("steel", Vector3(0.06, 0.28, 0.2), at(x, 1.72, -0.13), col("#4a4846"), 0.01)


func _gate_stone_frame() -> void:
	var c := col("#c9c4ba")
	for s: float in [-1.0, 1.0]:
		var x := s * 2.6
		box("stone", Vector3(0.8, DEEP + 5.0, 1.0), at(x, (5.0 - DEEP) * 0.5, 0), c, 0.05)
		box("stone", Vector3(0.8, DEEP + 0.5, 1.16), at(x, (0.5 - DEEP) * 0.5, 0), c.darkened(0.16), 0.04)
		box("stone", Vector3(0.96, 0.22, 1.16), at(x, 5.06, 0), c.lightened(0.05), 0.05)
		box("stone", Vector3(0.7, 0.2, 0.86), at(x, 5.26, 0), c, 0.06)
		for y: float in [0.6, 3.9]:
			box("steel", Vector3(0.1, 0.24, 0.24), at(s * 2.19, y, 0), col("#4a5054"), 0.02)
	box("steel", Vector3(4.44, 0.16, 0.2), at(0, 4.62, 0), col("#4a5054"), 0.02)  # 윗틀
	box("steel", Vector3(4.44, 0.05, 0.12), at(0, 4.73, 0), col("#3c4245"))


func _gate_metal_leaf(s: float) -> void:
	const LW := 2.16
	const LH := 4.4
	var frame := col("#4f575b")
	var x := s * LW * 0.5
	box("paint", Vector3(LW - 0.14, LH - 0.2, 0.03), at(x, 0.08 + LH * 0.5, 0.01), col("#6e7a72"))
	for i in 6:  # 골
		box("paint", Vector3(0.09, LH - 0.24, 0.05), at(s * (0.27 + i * (LW - 0.54) / 5.0), 0.08 + LH * 0.5, 0.035), col("#66716a"), 0.018)
	for e: float in [0.05, LW - 0.05]:
		box("steel", Vector3(0.1, LH, 0.1), at(s * e, 0.08 + LH * 0.5, 0), frame, 0.012)
	for y: float in [0.14, 1.5, 3.0, LH + 0.02]:
		box("steel", Vector3(LW - 0.1, 0.1, 0.09), at(x, y, -0.012), frame, 0.012)
	for k in 3:
		var y0: float = [0.19, 1.55, 3.05][k]
		var y1: float = [1.45, 2.95, LH - 0.03][k]
		var a := Vector3(s * 0.1, y0, -0.03)
		var b := Vector3(s * (LW - 0.1), y1, -0.03)
		box("steel", Vector3(a.distance_to(b), 0.06, 0.04), Transform3D(Basis(Vector3.BACK, atan2(b.y - a.y, b.x - a.x)), (a + b) * 0.5), frame)
	box("steel", Vector3(0.06, 0.5, 0.05), at(s * (LW - 0.16), 1.32, 0.085), col("#9aa1a2"), 0.012)
	box("steel", Vector3(0.36, 0.07, 0.05), at(s * (LW - 0.2), 1.72, -0.075), col("#8a9193"), 0.01)


# ---------------------------------------------------------------- 철조망

## 담 위에 얹는 철조망: 바깥으로 벌어진 받침, 가시 줄 넷, 말린 철망. 원점 = 담 윗면 가운데.
func _wire(w: float) -> void:
	var iron := col("#5a544e")
	var line := col("#8d8983")
	var posts := maxi(2, roundi(w / 1.5))
	for i in posts:
		var x := (i + 0.5) * w / posts - w * 0.5
		box("steel", Vector3(0.12, 0.03, 0.34), at(x, 0.0, 0), iron)
		for s: float in [-1.0, 1.0]:
			rod("steel", Vector3(x, -0.05, s * 0.08), Vector3(x, 0.56, s * 0.42), 0.022, 0.018, 5, iron)
	for s: float in [-1.0, 1.0]:
		for y: float in [0.3, 0.54]:
			var z: float = s * (0.08 + (y + 0.05) / 0.61 * 0.34)
			rod("steel", Vector3(-w * 0.5, y, z), Vector3(w * 0.5, y, z), 0.008, 0.008, 3, line, false)
			var n := roundi(w / 0.25)
			for i in n:
				_barb(Vector3((i + 0.5) * w / n - w * 0.5, y, z), 0.04, line)
	var turns := roundi(w / 0.42)
	var pts: Array = []
	for i in turns * 9 + 1:  # 양 끝 높이가 같아 옆 칸과 이어진다
		var a := TAU * i / 9.0
		pts.append(Vector3(w * (i / (turns * 9.0) - 0.5), 0.4 + cos(a) * 0.27, sin(a) * 0.27))
	strap("steel", pts, 0.01, 0.008, Vector3.RIGHT, line.lightened(0.1), 3)
	for i in range(1, pts.size(), 3):
		_barb(pts[i], 0.045, line)


## 가시 하나: 엇갈린 얇은 세모 둘(앞뒤 모두 보이게 두 번).
func _barb(p: Vector3, r: float, c: Color) -> void:
	var a := _rng.randf() * PI
	for k in 2:
		var d := Vector3(0.35, cos(a + k * PI * 0.5), sin(a + k * PI * 0.5)).normalized() * r
		var side := d.cross(Vector3.RIGHT).normalized() * r * 0.16
		for f: float in [-1.0, 1.0]:
			var n := d.cross(side) * f
			tri("steel", [p - d, p + side, p + d], [n, n, n], [c, c, c])


# ---------------------------------------------------------------- 간판

## 널판을 이어 붙인 판(앞 = +Z). 한 장씩 색과 길이가 조금 다르다.
func _boards(w: float, h: float, n: int, center: Vector3, thick := 0.028) -> void:
	for i in n:
		var bh := h / n
		box("board", Vector3(w + _rng.randf_range(-0.03, 0.01), bh - 0.008, thick), Transform3D(Basis(Vector3.BACK, deg_to_rad(_rng.randf_range(-0.5, 0.5))), center + Vector3(0, (i + 0.5) * bh - h * 0.5, 0)), vary(col("#d2c4a8"), 0.1), 0.006)


## 땅에 꽂는 말뚝 간판. 판 0.9 × 0.5m, 그림 면 0.44m.
func _sign_post() -> void:
	box("board", Vector3(0.09, 1.9 + 0.5, 0.07), at(0, 0.7, 0), col("#8f8069"), 0.01)
	_boards(0.9, 0.5, 3, Vector3(0, 1.48, 0.052))
	for y: float in [1.32, 1.64]:
		for x: float in [-0.022, 0.022]:
			lathe("steel", [[0.008, 0.0], [0.005, 0.005]], 5, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(x, y, 0.066)), col("#4a4846"))
	_face("sign_face", 0.44, 0.44, at(0, 1.48, 0.0715))


## 벽에 붙이는 널판 간판 1.2 × 0.6m. 원점 = 뒷면 가운데(벽면).
func _sign_wall() -> void:
	for x: float in [-0.42, 0.42]:
		box("board", Vector3(0.07, 0.54, 0.024), at(x, 0, 0.012), col("#8f8069"))
	_boards(1.2, 0.6, 3, Vector3(0, 0, 0.04))
	for x: float in [-0.42, 0.42]:
		for y: float in [-0.2, 0.0, 0.2]:
			lathe("steel", [[0.009, 0.0], [0.006, 0.005]], 5, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(x, y, 0.054)), col("#4a4846"))
	_face("sign_face", 0.52, 0.52, at(0, 0, 0.0595))


## 벽에서 튀어나온 쇠막대에 매단 간판(양면). 원점 = 벽면, 막대는 +Z로 0.95m. 판은 옆(±X)을 본다.
func _sign_hanging() -> void:
	var iron := col("#45413d")
	box("steel", Vector3(0.09, 0.36, 0.016), at(0, 0.0, 0.008), iron, 0.004)
	rod("steel", Vector3(0, 0.1, 0.0), Vector3(0, 0.1, 0.95), 0.014, 0.014, 6, iron)
	strap("steel", [Vector3(0, -0.14, 0.01), Vector3(0, -0.1, 0.14), Vector3(0, 0.0, 0.27), Vector3(0, 0.095, 0.34)], 0.009, 0.009, Vector3.RIGHT, iron)
	for z: float in [0.3, 0.78]:
		rod("steel", Vector3(0, 0.09, z), Vector3(0, -0.02, z), 0.005, 0.005, 4, iron)
	var side := Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(0, -0.25, 0.54))
	box("board", Vector3(0.72, 0.46, 0.03), side, col("#d2c4a8"), 0.008)
	for y: float in [-0.225, 0.225]:
		box("board", Vector3(0.76, 0.035, 0.045), side * at(0, y, 0), col("#94836a"), 0.006)
	_face("sign_face", 0.38, 0.38, side * at(0, 0, 0.0175))
	_face("sign_face", 0.38, 0.38, side * Transform3D(Basis(Vector3.UP, PI), Vector3(0, 0, -0.0175)))


## 큰 철판 간판 2.4 × 1.2m, 기둥 둘. 판 가운데 높이 2.1m, 그림 면 1.0m.
func _sign_large() -> void:
	for x: float in [-0.95, 0.95]:
		box("steel", Vector3(0.09, 2.8 + 0.6, 0.09), at(x, 1.1, -0.03), col("#565d60"), 0.01)
	box("paint", Vector3(2.4, 1.2, 0.03), at(0, 2.1, 0.03), col("#c9c3ae"), 0.006)
	for y: float in [-0.6, 0.6]:
		box("steel", Vector3(2.48, 0.06, 0.06), at(0, 2.1 + y, 0.03), col("#565d60"), 0.008)
	for x: float in [-1.21, 1.21]:
		box("steel", Vector3(0.06, 1.2, 0.06), at(x, 2.1, 0.03), col("#565d60"), 0.008)
	_face("sign_face", 1.0, 1.0, at(0, 2.1, 0.0475))


## 그림 액자(4:3). 원점 = 뒷면 가운데.
func _frame(w: float, h: float, bar: float) -> void:
	var c := col("#7d5f3f")
	var o := bar * 0.5
	for s: float in [-1.0, 1.0]:
		box("board", Vector3(w + bar * 2.0, bar, 0.035), at(0, s * (h * 0.5 + o), 0.0175), vary(c), bar * 0.14)
		box("board", Vector3(bar, h, 0.033), at(s * (w * 0.5 + o), 0, 0.0165), vary(c), bar * 0.14)
	box("board", Vector3(w, h, 0.008), at(0, 0, 0.004), col("#6a5237"))
	_face("picture_face", w, h, at(0, 0, 0.014))
