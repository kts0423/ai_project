## 보급품 투하·출입 카드·배낭 모델을 만든다(개발용). 모두 이 도구가 조립한 자체 제작 모양이고, 겉에는 이미 있는 CC0 사진 재질을 쓴다.
## 실행: godot --headless --path . -s res://tools/art/build_drop.gd [-- id …]
## 결과: assets/models/drop/<id>.res, 손에 드는 것은 assets/prep/held/<id>.res. 좌표: +Z = 앞, 따로 적지 않으면 원점 = 바닥 가운데.
extends "res://tools/art/mesh_kit.gd"

const OUT := "res://assets/models/drop/"
const HELD := "res://assets/prep/held/"
const OLIVE := "#6b7050"


func _init() -> void:
	var only := OS.get_cmdline_user_args()
	var jobs := {
		"cargo_plane": _plane, "propeller": _propeller, "parachute": _parachute, "supply_crate": _crate,
		"card_reader": _reader, "card_door_frame": _door_frame, "card_door_leaf": _door_leaf,
		"pack_small": _pack_small, "pack_hiker": _pack_hiker, "pack_army": _pack_army, "drop_bag": _drop_bag,
	}
	var held := {
		"signal_smoke": _smoke, "keycard_guard": _card.bind("#d99a2b", 1), "keycard_admin": _card.bind("#7a58b0", 2), "keycard_control": _card.bind("#2c3036", 3),
	}
	var k := 0
	for group: Array in [[jobs, OUT], [held, HELD]]:
		for id: String in group[0]:
			k += 1
			if not only.is_empty() and not only.has(id):
				continue
			begin(k)
			(group[0][id] as Callable).call()
			finish(group[1] + id + ".res")
	quit()


# ---------------------------------------------------------------- 하늘

## 높은 날개의 쌍발 화물기(어느 실제 기종도 아님). 길이 22m, 폭 29m. 원점 = 몸통 가운데, +Z = 앞.
## 프로펠러(propeller.res)는 (±4.6, 1.75, 4.55)에 따로 단다.
func _plane() -> void:
	var skin := col("#8d968f")
	var belly := col("#a9b0ab")
	var glass := col("#1d262b")
	var trim := col("#b5672c")
	# [z, 가운데 높이, 반폭, 반높이, 네모난 정도]
	var body := [[10.9, -0.35, 0.12, 0.1, 2.0], [10.5, -0.32, 0.6, 0.5, 2.0], [9.7, -0.22, 1.05, 0.92, 2.1], [8.9, -0.08, 1.3, 1.2, 2.2], [8.1, 0.1, 1.45, 1.5, 2.4],
		[7.2, 0.15, 1.52, 1.6, 2.6], [3.0, 0.15, 1.55, 1.62, 2.7], [-2.0, 0.15, 1.55, 1.62, 2.7], [-4.2, 0.3, 1.5, 1.48, 2.6], [-6.6, 0.72, 1.24, 1.08, 2.4], [-9.0, 1.15, 0.82, 0.68, 2.2], [-11.2, 1.5, 0.32, 0.32, 2.0]]
	var rings: Array = []
	for b: Array in body:
		rings.append(squircle(b[2], b[3], b[4], 20, at(0, b[1], b[0])))
	loft("paint", rings, func(r: int, i: int) -> Color:
		var a := TAU * (i + 1.0) / 20.0
		if r in [3] and sin(a) > 0.25 and sin(a) < 0.97:
			return glass
		if r >= 5 and r <= 8 and absf(sin(a) - 0.16) < 0.17:
			return trim
		return belly if sin(a) < -0.45 else skin)
	# 창틀: 조종석 유리 사이 기둥
	for x: float in [-0.5, 0.0, 0.5]:
		box("paint", Vector3(0.09, 0.09, 1.0), at(x, 1.36 - absf(x) * 0.28, 8.52, turn(33, 0, 0)), skin)
	for s: float in [-1.0, 1.0]:
		_wing([[0.0, 1.78, 2.9, 3.4, 0.46], [4.6, 1.86, 2.8, 3.2, 0.42], [10.2, 2.02, 2.3, 2.3, 0.28], [14.0, 2.12, 1.8, 1.55, 0.16], [14.5, 2.13, 1.35, 0.9, 0.06]], s, skin, trim)
		_wing([[0.0, 1.95, -9.3, 2.2, 0.22], [3.6, 2.12, -9.6, 1.6, 0.16], [5.0, 2.18, -9.8, 1.15, 0.08]], s, skin, trim)
		# 엔진
		var n: Array = []
		for e: Array in [[4.35, 0.36], [4.2, 0.5], [3.4, 0.62], [1.4, 0.6], [-0.4, 0.42], [-1.6, 0.12]]:
			n.append(squircle(e[1], e[1] * 1.08, 2.2, 12, at(s * 4.6, 1.75, e[0])))
		loft("paint", n, func(r: int, _i: int) -> Color: return glass if r == 0 else skin)
		rod("steel", Vector3(s * 4.95, 1.42, 1.2), Vector3(s * 5.05, 1.35, 0.2), 0.13, 0.13, 8, col("#4a4038"))
		# 바퀴 덮개
		var g: Array = []
		for e: Array in [[2.6, 0.06], [2.0, 0.4], [0.6, 0.56], [-1.4, 0.52], [-3.0, 0.08]]:
			g.append(squircle(e[1], e[1] * 1.15, 2.4, 10, at(s * 1.55, -1.0, e[0])))
		loft("paint", g, belly)
		for z: float in [5.6, 4.2, -2.6]:  # 옆 창
			box("steel", Vector3(0.05, 0.42, 0.34), at(s * 1.55, 0.72, z), glass, 0.02)
	# 수직 꼬리날개
	var fin: Array = []
	for e: Array in [[1.55, -8.3, 3.6, 0.17], [3.2, -9.3, 2.6, 0.13], [5.4, -10.3, 1.75, 0.08], [5.65, -10.5, 1.2, 0.03]]:
		var ring := PackedVector3Array()
		for p: Array in _foil():
			ring.append(Vector3(p[1] * e[3] * 2.0, e[0], e[1] - p[0] * e[2] + 0.6))
		fin.append(ring)
	loft("paint", fin, func(r: int, _i: int) -> Color: return trim if r == 1 else skin)
	# 뒷문 이음매와 등의 안테나
	box("steel", Vector3(2.1, 0.04, 0.06), at(0, -0.98, -4.6, turn(-24, 0, 0)), glass)
	rod("steel", Vector3(0, 1.75, 6.2), Vector3(0, 2.15, 6.0), 0.03, 0.02, 5, skin)


## 날개꼴 단면: [앞전 0 ~ 뒷전 1, 두께 -0.5~0.5].
static func _foil() -> Array:
	return [[0.0, 0.0], [0.06, 0.3], [0.28, 0.5], [0.62, 0.32], [1.0, 0.03], [1.0, -0.03], [0.62, -0.2], [0.28, -0.3], [0.06, -0.2]]


## 날개: secs = [가운데에서의 거리, 높이, 앞전 z, 앞뒤 길이, 두께].
func _wing(secs: Array, s: float, skin: Color, tip: Color) -> void:
	var rings: Array = []
	for e: Array in secs:
		var ring := PackedVector3Array()
		for p: Array in _foil():
			ring.append(Vector3(s * e[0], e[1] + p[1] * e[4], e[2] - p[0] * e[3]))
		rings.append(ring)
	loft("paint", rings, func(r: int, i: int) -> Color:
		if r == secs.size() - 2:
			return tip
		return skin.darkened(0.1) if i in [3, 5] else skin)


## 프로펠러(지름 3.8m). 원점 = 축 가운데, 도는 축 = Z.
func _propeller() -> void:
	lathe("steel", [[0.3, 0.0], [0.28, 0.2], [0.17, 0.42], [0.02, 0.52]], 10, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0, -0.12)), col("#b5672c"))
	for i in 4:
		var turned := Basis(Vector3.BACK, TAU * i / 4.0)
		var rings: Array = []
		for e: Array in [[0.2, 0.09, 0.05, 55.0], [0.7, 0.16, 0.035, 42.0], [1.4, 0.15, 0.022, 28.0], [1.86, 0.09, 0.012, 20.0]]:
			rings.append(squircle(e[1], e[2], 2.0, 6, Transform3D(turned, Vector3.ZERO) * Transform3D(Basis(Vector3.UP, deg_to_rad(e[3])) * Basis(Vector3.RIGHT, -PI * 0.5), Vector3(0, e[0], 0.05))))
		loft("steel", rings, func(r: int, _i: int) -> Color: return col("#c8b24a") if r == 2 else col("#3a3e40"))


## 낙하산: 원점 = 줄이 모이는 곳(상자 윗면에 맞춤), 위로 8.6m, 지름 8.4m.
func _parachute() -> void:
	const GORES := 14
	var rows: Array = []
	var prof := [[0.45, 8.6], [1.55, 8.42], [2.65, 7.92], [3.55, 7.1], [4.08, 6.1], [4.2, 5.35]]
	for r in prof.size():
		var ring := PackedVector3Array()
		for i in GORES * 2:
			var a := TAU * i / (GORES * 2.0)
			var bulge := (0.055 if i % 2 == 1 else -0.045) * (r + 1.0) / prof.size()
			var lift := -0.28 if r == prof.size() - 1 and i % 2 == 0 else 0.0  # 줄이 당기는 가장자리
			ring.append(Vector3(cos(a), 0, sin(a)) * float(prof[r][0]) * (1.0 + bulge) + Vector3.UP * (float(prof[r][1]) + lift))
		rows.append(ring)
	loft("canopy", rows, func(r: int, i: int) -> Color:
		if r == prof.size() - 2:
			return col("#5d6340")
		return col("#c78f3a") if (i / 2) % 2 == 0 else col("#d9d3bf"), false, false, true)
	for i in GORES:
		var a := TAU * i / float(GORES)
		var top := Vector3(cos(a), 0, sin(a)) * 4.02 + Vector3.UP * 5.08
		rod("cloth", Vector3(cos(a) * 0.12, 0.7, sin(a) * 0.12), top, 0.014, 0.014, 3, col("#b9b39c"), false)
	for x: float in [-1.0, 1.0]:
		for z: float in [-1.0, 1.0]:
			rod("cloth", Vector3(x * 0.72, -0.02, z * 0.5), Vector3(0, 0.75, 0), 0.03, 0.03, 4, col("#4a4d3a"), false)
	lathe("steel", [[0.1, 0.0], [0.13, 0.05], [0.1, 0.12]], 8, at(0, 0.68, 0), col("#8a8f90"))


# ---------------------------------------------------------------- 보급 상자

## 나무 받침 위의 골판 수송 상자. 1.7 × 1.36 × 1.3m(뚜껑 이음매 아래로 걸쇠).
func _crate() -> void:
	var paint := col("#7c8468")
	var dark := col("#4a4f40")
	for z: float in [-0.52, 0.0, 0.52]:
		box("board", Vector3(1.7, 0.09, 0.12), at(0, 0.045, z), vary(col("#a99a80")))
	for i in 7:
		box("board", Vector3(0.2, 0.035, 1.3), at(-0.75 + i * 0.25, 0.108, 0), vary(col("#b8a88c"), 0.12))
	var body := at(0, 0.61, 0)
	box("paint", Vector3(1.52, 0.94, 1.12), body, paint, 0.035)
	box("paint", Vector3(1.58, 0.2, 1.18), at(0, 1.16, 0), paint.lightened(0.06), 0.04)
	for i in 5:  # 세로 골
		for s: float in [-1.0, 1.0]:
			box("paint", Vector3(0.07, 0.8, 0.05), at(-0.56 + i * 0.28, 0.58, s * 0.57), paint.darkened(0.08), 0.02)
	for i in 3:
		for s: float in [-1.0, 1.0]:
			box("paint", Vector3(0.05, 0.8, 0.07), at(s * 0.77, 0.58, -0.32 + i * 0.32), paint.darkened(0.08), 0.02)
	for x: float in [-1.0, 1.0]:  # 모서리 쇠
		for z: float in [-1.0, 1.0]:
			box("steel", Vector3(0.12, 0.14, 0.12), at(x * 0.75, 0.2, z * 0.55), dark, 0.02)
			box("steel", Vector3(0.12, 0.12, 0.12), at(x * 0.755, 1.2, z * 0.555), dark, 0.02)
			box("steel", Vector3(0.05, 0.03, 0.12), at(x * 0.72, 1.28, z * 0.5), dark)
	for x: float in [-0.42, 0.42]:  # 걸쇠
		box("steel", Vector3(0.12, 0.2, 0.05), at(x, 1.03, 0.6), col("#8f9698"), 0.012)
		box("steel", Vector3(0.05, 0.12, 0.05), at(x, 1.04, 0.63), dark, 0.01)
		box("cloth", Vector3(0.09, 1.165, 0.012), at(x * 0.62, 0.69, 0.622), col("#c47a2e"))  # 화물 띠
		box("cloth", Vector3(0.09, 1.165, 0.012), at(x * 0.62, 0.69, -0.622), col("#c47a2e"))
		box("cloth", Vector3(0.09, 0.012, 1.25), at(x * 0.62, 1.27, 0), col("#c47a2e"))
	box("paint", Vector3(0.5, 0.26, 0.01), at(0, 0.72, 0.602), col("#d8d2bb"))  # 빈 표지판(글은 넣지 않음)
	for s: float in [-1.0, 1.0]:  # 손잡이
		strap("steel", [Vector3(s * 0.79, 0.86, -0.16), Vector3(s * 0.85, 0.82, -0.12), Vector3(s * 0.85, 0.82, 0.12), Vector3(s * 0.79, 0.86, 0.16)], 0.014, 0.014, Vector3.UP, dark)


## 연막 신호탄. 원점 = 쥔 곳, 뚜껑이 앞(-Z).
func _smoke() -> void:
	var lie := Transform3D(Basis(Vector3.RIGHT, -PI * 0.5), Vector3(0, 0, 0.075))
	lathe("paint", [[0.026, 0.0], [0.031, 0.004], [0.031, 0.036], [0.031, 0.108], [0.031, 0.142], [0.026, 0.15]], 16, lie, func(r: int, _i: int) -> Color:
		return col("#c9742a") if r in [1, 3] else col("#5f6650"))
	lathe("steel", [[0.015, 0.15], [0.017, 0.153], [0.017, 0.172], [0.011, 0.176]], 10, lie, col("#7d8486"))
	strap("steel", [Vector3(0, 0.012, -0.098), Vector3(0, 0.032, -0.09), Vector3(0, 0.038, -0.06), Vector3(0, 0.036, 0.02)], 0.007, 0.0015, Vector3.UP, col("#8c9394"))
	var ring: Array = []
	for i in 9:
		var a := TAU * i / 8.0
		ring.append(Vector3(0.024 + cos(a) * 0.012, sin(a) * 0.012, -0.09))
	strap("steel", ring, 0.0013, 0.0013, Vector3.BACK, col("#b9bfc0"))


# ---------------------------------------------------------------- 출입 카드

## 카드(86 × 54mm). 등급은 띠 색과 띠 수로 구분한다(색을 못 가려도 알 수 있게). 원점 = 쥔 곳, 앞면 = +Y, 카드 앞쪽 = -Z.
func _card(hex: String, bars: int) -> void:
	var c := col(hex)
	var base := col("#e6e4da") if bars < 3 else col("#2c3036")
	var ink := col("#4b5157") if bars < 3 else col("#d8d4c4")
	box("paint", Vector3(0.054, 0.0016, 0.086), at(0, 0, -0.03), base, 0.0006)
	for i in bars:
		box("paint", Vector3(0.0542, 0.0018, 0.006), at(0, 0, -0.068 + i * 0.0095), c if bars < 3 else col("#d9c25a"))
	box("paint", Vector3(0.019, 0.0018, 0.023), at(-0.0125, 0, -0.022), c if bars < 3 else col("#6a7076"))  # 사진 자리
	lathe("paint", [[0.0052, 0.0009], [0.0052, 0.0012]], 10, at(-0.0125, 0, -0.026), base)
	box("paint", Vector3(0.0125, 0.0022, 0.006), at(-0.0125, 0, -0.0145), base)
	for i in 3:
		box("paint", Vector3([0.02, 0.016, 0.018][i], 0.0018, 0.0022), at(0.0125, 0, -0.03 + i * 0.006), ink)
	box("steel", Vector3(0.011, 0.002, 0.009), at(0.012, 0, 0.002), col("#c9ab55"), 0.0004)
	box("steel", Vector3(0.014, 0.0018, 0.0035), at(0, 0, 0.0095), col("#22262a"))  # 목걸이 구멍


## 벽에 붙는 카드 단말기. 원점 = 벽면 바닥(눈높이 1.35m), +Z = 앞. 등 자리 (0.075, 1.5, 0.082), 카드 넣는 곳 (0, 1.27, 0.1).
func _reader() -> void:
	var shell := col("#5d666b")
	var dark := col("#23282b")
	box("steel", Vector3(0.3, 0.46, 0.02), at(0, 1.35, 0.01), col("#7d868b"), 0.005)
	box("paint", Vector3(0.24, 0.38, 0.07), at(0, 1.36, 0.045), shell, 0.018)
	box("paint", Vector3(0.18, 0.085, 0.012), at(0, 1.49, 0.079), dark, 0.004)
	box("paint", Vector3(0.1, 0.05, 0.004), at(-0.028, 1.49, 0.087), col("#7fb8a8"))
	for r in 3:
		for c in 3:
			box("paint", Vector3(0.03, 0.022, 0.01), at(-0.042 + c * 0.042, 1.415 - r * 0.031, 0.083), col("#b9bdb6"), 0.003)
	box("steel", Vector3(0.17, 0.05, 0.045), at(0, 1.27, 0.09), col("#8f989c"), 0.008)
	box("paint", Vector3(0.12, 0.008, 0.02), at(0, 1.272, 0.106), dark)
	rod("steel", Vector3(0, 1.58, 0.035), Vector3(0, 2.35, 0.035), 0.017, 0.017, 8, col("#6b7478"))
	for y: float in [1.75, 2.2]:
		box("steel", Vector3(0.07, 0.025, 0.045), at(0, y, 0.022), col("#7d868b"))
	for x: float in [-1.0, 1.0]:
		for y: float in [1.15, 1.55]:
			lathe("steel", [[0.009, 0.0], [0.006, 0.006]], 6, Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(x * 0.135, y, 0.02)), dark)


const DOOR := Vector2(1.2, 2.2)  # 건축물 문 구멍과 같은 크기

## 보안문 틀: 폭 1.2m, 높이 2.2m 구멍을 두른다. 원점 = 문지방 가운데.
func _door_frame() -> void:
	var c := col("#6b7479")
	for s: float in [-1.0, 1.0]:
		box("paint", Vector3(0.16, DOOR.y + 0.16, 0.3), at(s * (DOOR.x * 0.5 + 0.08), (DOOR.y + 0.16) * 0.5, 0), c, 0.02)
		for i in 5:  # 노란 경고 띠
			box("paint", Vector3(0.05, 0.14, 0.012), at(s * (DOOR.x * 0.5 + 0.08), 0.25 + i * 0.4, 0.15), col("#c9a033"))
	box("paint", Vector3(DOOR.x + 0.32, 0.22, 0.3), at(0, DOOR.y + 0.11 + 0.0, 0), c, 0.02)
	box("steel", Vector3(DOOR.x + 0.2, 0.1, 0.1), at(0, DOOR.y + 0.13, 0.17), col("#4a5358"), 0.015)
	box("steel", Vector3(DOOR.x, 0.02, 0.26), at(0, 0.005, 0), col("#4a5358"))


## 보안문 문짝(옆으로 미끄러짐). 등급 띠는 "tier" 면이라 재질만 바꾸면 된다. 원점 = 문지방 가운데.
func _door_leaf() -> void:
	var c := col("#7f898d")
	box("paint", Vector3(DOOR.x - 0.02, DOOR.y - 0.03, 0.08), at(0, DOOR.y * 0.5, 0), c, 0.01)
	for s: float in [-1.0, 1.0]:
		box("paint", Vector3(DOOR.x - 0.22, 0.62, 0.02), at(0, 0.5, s * 0.045), c.darkened(0.12), 0.012)
		box("paint", Vector3(DOOR.x - 0.22, 0.42, 0.02), at(0, 1.83, s * 0.045), c.darkened(0.12), 0.012)
		box("steel", Vector3(0.42, 0.18, 0.012), at(0, 1.86, s * 0.056), col("#1f2a30"), 0.004)  # 좁은 유리
		for y: float in [0.92, 1.5]:
			box("steel", Vector3(DOOR.x - 0.06, 0.07, 0.03), at(0, y, s * 0.05), col("#566065"), 0.01)
		box("steel", Vector3(0.05, 0.34, 0.04), at(0.46, 1.21, s * 0.07), col("#aab1b3"), 0.012)
		box("tier", Vector3(DOOR.x - 0.3, 0.2, 0.012), at(-0.08, 1.21, s * 0.046), Color.WHITE)


# ---------------------------------------------------------------- 가방 (등이 닿는 쪽 = -Z)

## 부드러운 가방 몸통: rows = [높이, 반폭, 반두께, 앞으로 나온 정도]. 사이를 매끈하게 잇고 천이 접힌 주름을 조금 넣는다.
func _sack(rows: Array, k: float, colors: Variant) -> void:
	var rings: Array = []
	var from: Array[int] = []
	var ph := _rng.randf() * TAU
	for r in rows.size():
		for half in (2 if r < rows.size() - 1 and rows[r + 1][0] - rows[r][0] > 0.05 else 1):
			var e: Array = []
			for v in 4:
				var a: float = rows[maxi(r - 1, 0)][v]
				var b: float = rows[r][v]
				var c: float = rows[mini(r + 1, rows.size() - 1)][v]
				var d: float = rows[mini(r + 2, rows.size() - 1)][v]
				e.append(b if half == 0 else (lerpf(b, c, 0.5) if v == 0 else cubic_interpolate(b, c, a, d, 0.5)))
			var ring := squircle(e[1], e[2], k, 20, Transform3D(Basis(Vector3.RIGHT, -PI * 0.5), Vector3(0, e[0], e[3])))
			for i in ring.size():
				var a := TAU * (i + 0.5) / ring.size()
				var fold := sin(a * 3.0 + e[0] * 26.0 + ph) * 0.6 + sin(a * 7.0 - e[0] * 41.0 + ph * 2.0) * 0.4
				ring[i] += (ring[i] - Vector3(0, e[0], e[3])).normalized() * fold * 0.007
			rings.append(ring)
			from.append(r)
	loft("cloth", rings, colors if colors is Color else func(r: int, i: int) -> Color: return (colors as Callable).call(from[r], i))


func _shoulder_straps(x: float, top: float, low: float, back: float, c: Color) -> void:
	for s: float in [-1.0, 1.0]:
		strap("cloth", [Vector3(s * x * 0.7, top, back + 0.03), Vector3(s * x * 0.85, top + 0.02, back - 0.05), Vector3(s * x, top - 0.12, back - 0.1), Vector3(s * x * 1.12, (top + low) * 0.5, back - 0.1), Vector3(s * x * 1.25, low + 0.04, back - 0.05), Vector3(s * x * 1.3, low, back + 0.02)], 0.032, 0.009, Vector3.BACK, c)


func _pocket(w: float, h: float, d: float, pos: Vector3, c: Color, yaw := 0.0) -> void:
	var b := Basis(Vector3.UP, deg_to_rad(yaw))
	var rings: Array = []
	for e: Array in [[-0.5, 0.82], [-0.42, 1.0], [0.3, 1.0], [0.5, 0.86]]:
		rings.append(squircle(w * 0.5 * e[1], d * 0.5 * e[1], 4.0, 12, Transform3D(b * Basis(Vector3.RIGHT, -PI * 0.5), pos + Vector3.UP * h * e[0])))
	loft("cloth", rings, c)
	var flap := pos + Vector3.UP * h * 0.36 + b * Vector3(0, 0, 0.008)
	box("cloth", Vector3(w * 1.02, h * 0.3, d * 1.02), Transform3D(b, flap), c.lightened(0.08), 0.012)
	box("steel", Vector3(0.026, 0.022, 0.008), Transform3D(b, flap + b * Vector3(0, -h * 0.13, d * 0.52)), col("#2b2f31"), 0.002)


## 작은 천 가방: 입구를 끈으로 조인 주머니.
func _pack_small() -> void:
	var c := col("#a08a62")
	_sack([[0.0, 0.13, 0.07, 0.0], [0.02, 0.165, 0.095, 0.0], [0.14, 0.18, 0.115, 0.012], [0.27, 0.165, 0.1, 0.008], [0.34, 0.12, 0.07, 0.0], [0.365, 0.085, 0.05, 0.0], [0.41, 0.115, 0.07, 0.0]], 2.6, func(r: int, _i: int) -> Color:
		return c.darkened(0.22) if r == 0 else (c.lightened(0.05) if r >= 5 else c))
	strap("cloth", [Vector3(-0.09, 0.365, 0.03), Vector3(-0.04, 0.37, 0.058), Vector3(0.04, 0.37, 0.058), Vector3(0.09, 0.365, 0.03)], 0.007, 0.007, Vector3.UP, col("#4b3a28"))
	for x: float in [-0.02, 0.025]:
		strap("cloth", [Vector3(x, 0.37, 0.06), Vector3(x * 1.6, 0.31, 0.098), Vector3(x * 2.0, 0.24, 0.12)], 0.005, 0.005, Vector3.BACK, col("#4b3a28"))
	_pocket(0.2, 0.13, 0.05, Vector3(0, 0.12, 0.125), c.darkened(0.1))
	_shoulder_straps(0.08, 0.33, 0.04, -0.09, col("#5a4630"))


## 등산 배낭: 큰 주머니, 덮개, 말아 묶은 깔개.
func _pack_hiker() -> void:
	lift = Vector3(0, 0.106, 0)
	var c := col("#4f6f73")
	var d := col("#33454a")
	_sack([[0.0, 0.14, 0.09, 0.0], [0.025, 0.18, 0.125, 0.0], [0.2, 0.195, 0.145, 0.01], [0.42, 0.19, 0.14, 0.01], [0.58, 0.17, 0.12, 0.0], [0.63, 0.13, 0.09, 0.0]], 3.0, func(r: int, _i: int) -> Color: return d if r < 2 else c)
	_sack([[0.59, 0.17, 0.13, 0.012], [0.61, 0.2, 0.158, 0.014], [0.68, 0.19, 0.15, 0.008], [0.72, 0.13, 0.09, 0.0]], 3.0, d)
	_pocket(0.25, 0.25, 0.08, Vector3(0, 0.2, 0.17), c.darkened(0.12))
	for s: float in [-1.0, 1.0]:
		_pocket(0.13, 0.2, 0.07, Vector3(s * 0.205, 0.14, 0.01), d.lightened(0.06), s * 90.0)
		strap("cloth", [Vector3(s * 0.085, 0.68, 0.155), Vector3(s * 0.085, 0.56, 0.176), Vector3(s * 0.085, 0.4, 0.168)], 0.012, 0.004, Vector3.BACK, col("#1f2729"))
		strap("cloth", [Vector3(s * 0.13, 0.03, 0.1), Vector3(s * 0.13, -0.0, 0.17), Vector3(s * 0.13, -0.075, 0.165), Vector3(s * 0.13, -0.105, 0.09), Vector3(s * 0.13, -0.075, 0.015), Vector3(s * 0.13, 0.01, 0.01)], 0.012, 0.004, Vector3.RIGHT, col("#1f2729"))
	var roll: Array = []
	for x: float in [-0.25, -0.235, 0.235, 0.25]:
		roll.append(circle(0.066 if absf(x) > 0.24 else 0.075, 14, Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(x, -0.03, 0.09))))
	loft("cloth", roll, col("#b0793a"))
	_shoulder_straps(0.09, 0.56, 0.08, -0.13, d)
	strap("cloth", [Vector3(-0.03, 0.62, -0.09), Vector3(-0.025, 0.68, -0.13), Vector3(0.025, 0.68, -0.13), Vector3(0.03, 0.62, -0.09)], 0.01, 0.006, Vector3.BACK, col("#1f2729"))


## 군용 배낭: 네모난 몸통에 주머니 넷과 가로 띠.
func _pack_army() -> void:
	var c := col("#666b4a")
	var d := col("#474b35")
	_sack([[0.0, 0.17, 0.11, 0.0], [0.02, 0.205, 0.15, 0.0], [0.3, 0.215, 0.16, 0.005], [0.56, 0.21, 0.155, 0.0], [0.62, 0.18, 0.125, 0.0], [0.64, 0.13, 0.08, 0.0]], 4.5, c)
	_sack([[0.55, 0.205, 0.16, 0.012], [0.565, 0.222, 0.175, 0.012], [0.64, 0.21, 0.16, 0.004], [0.675, 0.14, 0.1, 0.0]], 4.0, c.lightened(0.07))
	for s: float in [-1.0, 1.0]:
		_pocket(0.17, 0.2, 0.08, Vector3(s * 0.1, 0.13, 0.19), c.darkened(0.08))
		_pocket(0.2, 0.3, 0.09, Vector3(s * 0.245, 0.2, 0.0), c.darkened(0.12), s * 90.0)
		strap("cloth", [Vector3(s * 0.1, 0.65, 0.165), Vector3(s * 0.1, 0.54, 0.19), Vector3(s * 0.1, 0.34, 0.172)], 0.014, 0.004, Vector3.BACK, d)
		box("steel", Vector3(0.036, 0.03, 0.012), at(s * 0.1, 0.45, 0.182), col("#23261f"), 0.003)
	for i in 3:
		box("cloth", Vector3(0.36, 0.024, 0.012), at(0, 0.3 + i * 0.065, 0.164), d)
	var roll: Array = []
	for x: float in [-0.24, -0.225, 0.225, 0.24]:
		roll.append(circle(0.058 if absf(x) > 0.23 else 0.068, 14, Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(x, 0.735, 0.0))))
	loft("cloth", roll, col("#7d7a58"))
	for x: float in [-0.14, 0.14]:
		var loop: Array = []
		for i in 11:
			var a := TAU * i / 10.0
			loop.append(Vector3(x, 0.735 + sin(a) * 0.073, cos(a) * 0.073))
		strap("cloth", loop, 0.014, 0.003, Vector3.RIGHT, d)
	_shoulder_straps(0.1, 0.56, 0.06, -0.155, d)


## 쓰러진 자리에 남는 길쭉한 가방. 길이 0.86m.
func _drop_bag() -> void:
	var c := col("#5a6470")
	var d := col("#363d46")
	var rings: Array = []
	for e: Array in [[-0.42, 0.1, 0.15], [-0.4, 0.155, 0.175], [-0.3, 0.17, 0.186], [-0.22, 0.176, 0.19], [-0.1, 0.168, 0.186], [0.0, 0.165, 0.188], [0.1, 0.17, 0.186], [0.22, 0.177, 0.192], [0.31, 0.168, 0.186], [0.4, 0.152, 0.172], [0.42, 0.1, 0.15]]:
		var ring := squircle(e[2], e[1], 2.7, 16, Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(e[0], e[1], 0)))
		for i in 16:
			var a := TAU * (i + 0.5) / 16.0
			if sin(a) > -0.7:
				ring[i] *= Vector3(1.0, 1.0 + 0.022 * sin(a * 5.0 + float(e[0]) * 31.0), 1.0 + 0.02 * sin(a * 4.0 - float(e[0]) * 27.0))
		rings.append(ring)
	loft("cloth", rings, func(r: int, i: int) -> Color: return d if r in [0, 9] or sin(TAU * (i + 1.0) / 16.0) < -0.6 else c)
	box("cloth", Vector3(0.7, 0.012, 0.03), at(0, 0.347, 0), col("#20252a"), 0.004)  # 지퍼
	box("steel", Vector3(0.035, 0.012, 0.014), at(0.3, 0.358, 0), col("#b0b5b6"), 0.003)
	for x: float in [-0.17, 0.17]:
		var loop: Array = []
		for i in 9:
			var a := PI * (i / 8.0)
			loop.append(Vector3(x, 0.175 + sin(a) * 0.182, cos(a) * 0.203))
		strap("cloth", loop, 0.02, 0.005, Vector3.RIGHT, col("#b87a35"))
	for s: float in [-1.0, 1.0]:
		strap("cloth", [Vector3(-0.17, 0.33, s * 0.1), Vector3(-0.12, 0.4, s * 0.09), Vector3(0.0, 0.425, s * 0.07), Vector3(0.12, 0.4, s * 0.09), Vector3(0.17, 0.33, s * 0.1)], 0.014, 0.007, Vector3.BACK, col("#b87a35"))
	_pocket(0.2, 0.15, 0.05, Vector3(0, 0.16, 0.195), c.darkened(0.12))
