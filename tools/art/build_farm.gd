## 작물·농사 시설·요리 모델을 만든다(개발용). 모두 이 도구가 조립한 자체 제작 모양이고, 겉에는 이미 있는 CC0 사진 재질을 쓴다.
## 실행: godot --headless --path . -s res://tools/art/build_farm.gd [-- id …]
## 결과: assets/models/farm/<id>.res. 좌표: 원점 = 바닥 가운데(작물은 흙 높이), 기계 앞 = -Z.
extends "res://tools/art/mesh_kit.gd"

const OUT := "res://assets/models/farm/"
const STEM := "#6f8a3a"
const LEAF := "#55792f"


func _init() -> void:
	var only := OS.get_cmdline_user_args()
	var jobs := {
		"sprout": _sprout, "corn_grown": _corn_plant.bind(false), "corn_ripe": _corn_plant.bind(true), "tomato_grown": _tomato_plant.bind(false), "tomato_ripe": _tomato_plant.bind(true),
		"carrot_grown": _carrot_plant.bind(false), "carrot_ripe": _carrot_plant.bind(true), "cabbage_grown": _cabbage.bind(false), "cabbage_ripe": _cabbage.bind(true),
		"corn": _corn.bind(false), "tomato": _tomato, "carrot": _carrot, "cabbage": _cabbage_head, "seed_packet": _packet, "fertilizer": _fertilizer,
		"planter_long": _planter, "planter_soil": _planter_soil, "sprinkler": _sprinkler, "sprinkler_head": _sprinkler_head, "grow_lamp": _grow_lamp, "grow_tubes": _grow_tubes, "compost_bin": _compost,
		"kitchen_counter": _counter, "cook_pot": _pot, "pot_soup": _soup, "pot_tripod": _tripod,
		"meat_stew": _stew, "tomato_soup": _tomato_soup, "salad": _salad, "roast_corn": _corn.bind(true), "kimchi": _kimchi,
		"potato_grown": _potato_plant.bind(false), "potato_ripe": _potato_plant.bind(true), "potato_tuber": _tuber,
	}
	var k := 200
	for id: String in jobs:
		k += 1
		if only.is_empty() or only.has(id):
			begin(k)
			(jobs[id] as Callable).call()
			finish(OUT + id + ".res")
	quit()


# ---------------------------------------------------------------- 잎

static func _dir(yaw: float) -> Vector3:
	return Vector3(sin(yaw), 0, cos(yaw))


## 잎 하나: from에서 yaw 쪽으로 rise(라디안)만큼 들려 나가 끝이 droop만큼 처진다. 가운데가 살짝 접힌 두 폭.
## shape = 길이를 따라간 폭의 비율(뿌리 → 끝).
func _leaf(from: Vector3, yaw: float, length: float, width: float, rise: float, droop: float, color: Color, shape := [0.35, 1.0, 0.85, 0.0], fold := 0.25, rib := Color(0, 0, 0, 0)) -> void:
	var out := _dir(yaw)
	var side := Vector3(out.z, 0, -out.x)
	var p := from
	var segs := shape.size() - 1
	var rows: Array = []
	for i in segs + 1:
		var t := float(i) / segs
		var a := rise - droop * t * t
		var along := out * cos(a) + Vector3.UP * sin(a)
		var up := side.cross(along) * -1.0
		if up.y < 0.0 and absf(a) < PI * 0.5:
			up = -up
		var w: float = width * 0.5 * float(shape[i])
		rows.append([p, p + side * w + up * w * fold * 2.0, p - side * w + up * w * fold * 2.0, up])
		p += along * length / segs
	var mid := rib if rib.a > 0.0 else color.lightened(0.12)
	for i in segs:
		for k: int in [1, 2]:
			var tilt := side * (-0.35 if k == 1 else 0.35)
			var n0: Vector3 = rows[i][3] + tilt
			var n1: Vector3 = rows[i + 1][3] + tilt
			tri("leaf", [rows[i][0], rows[i][k], rows[i + 1][k]], [rows[i][3], n0, n1], [mid, color, color])
			tri("leaf", [rows[i][0], rows[i + 1][k], rows[i + 1][0]], [rows[i][3], n1, rows[i + 1][3]], [mid, color, mid])


func _ball(mat: String, c: Vector3, r: float, squash: float, sides: int, color: Variant, tilt := Basis()) -> void:
	var rows := []
	for i in 5:
		var a := PI * (i / 4.0) - PI * 0.5
		rows.append([r * maxf(cos(a), 0.12), r * squash * sin(a)])
	lathe(mat, rows, sides, Transform3D(tilt, c), color)


# ---------------------------------------------------------------- 작물

func _sprout() -> void:
	rod("leaf", Vector3.ZERO, Vector3(0.004, 0.07, 0.002), 0.005, 0.004, 5, col("#93ad57"), false)
	for i in 2:
		_leaf(Vector3(0.004, 0.068, 0.002), 0.4 + PI * i, 0.075, 0.04, 0.7, 0.9, col("#7da345"), [0.3, 1.0, 0.8, 0.0])
	for i in 2:
		_leaf(Vector3(0.004, 0.072, 0.002), 1.9 + PI * i, 0.05, 0.026, 1.05, 0.7, col("#8db552"), [0.3, 1.0, 0.0])


## 옥수수: 곧은 대, 어긋나게 난 긴 잎, 꼭대기 수술, 익으면 자루 둘.
func _corn_plant(ripe: bool) -> void:
	var tall := 1.5 if ripe else 1.05
	var stem := col("#7f9447")
	var lean := Vector3(0.05, tall, 0.03)
	rod("leaf", Vector3.ZERO, lean, 0.021, 0.009, 6, stem, false)
	var count := 10 if ripe else 7
	for i in count:
		var t := (i + 0.8) / (count + 0.6)
		var yaw := PI * i + _rng.randf_range(-0.85, 0.85) + 0.3
		var c := vary(col("#b0a052") if ripe and i < 2 else col("#5b8234"), 0.1)
		_leaf(lean * t, yaw, lerpf(0.72, 0.46, t) * _rng.randf_range(0.9, 1.1), 0.085, 1.0, lerpf(2.3, 1.6, t), c, [0.55, 1.0, 0.95, 0.7, 0.0], 0.3)
	if not ripe:
		return
	for i in 7:  # 수술
		_leaf(lean * 0.985, TAU * i / 7.0 + 0.2, 0.24, 0.016, 1.35 - 0.1 * (i % 3), 0.7, col("#c9b06a"), [1.0, 0.8, 0.0], 0.1)
	for e: Array in [[0.44, 0.9], [0.55, 4.1]]:  # 껍질에 싸인 자루와 수염
		var d := _dir(e[1])
		var a := lean * float(e[0])
		var tip := (d * 0.42 + Vector3.UP).normalized()
		var side := Transform3D(Basis.looking_at(-tip, d) * Basis(Vector3.RIGHT, PI * 0.5), a + d * 0.015)
		side.basis = Basis(Quaternion(Vector3.UP, tip))
		lathe("leaf", [[0.013, 0.0], [0.034, 0.04], [0.038, 0.11], [0.029, 0.19], [0.011, 0.245]], 7, side, func(_r: int, i: int) -> Color: return col("#93ab55") if i % 2 else col("#86a04b"))
		for k in 4:
			_leaf(a + d * 0.015 + tip * 0.235, e[1] + (k - 1.5) * 0.9, 0.08, 0.012, 1.0, 2.6, col("#8f4a26"), [1.0, 0.7, 0.0], 0.1)


## 토마토: 받침대에 기댄 덩굴, 갈라진 잎, 익으면 붉은 송이.
func _tomato_plant(ripe: bool) -> void:
	var tall := 1.12 if ripe else 0.72
	rod("board", Vector3(0.035, -0.05, 0.02), Vector3(0.02, 1.22 if ripe else 0.95, 0.01), 0.012, 0.01, 5, col("#a08a6a"))
	var pts: Array = []
	for i in 7:
		var t := i / 6.0
		pts.append(Vector3(sin(t * 7.0) * 0.03, t * tall, cos(t * 6.0) * 0.03 - 0.03))
	strap("leaf", pts, 0.009, 0.009, Vector3.RIGHT, col(STEM), 5)
	var count := 17 if ripe else 11
	for i in count:
		var t := (i + 1.0) / count
		var at_ := Vector3(sin(t * 7.0) * 0.03, t * tall, cos(t * 6.0) * 0.03 - 0.03)
		var yaw := i * 2.4
		var c := vary(col("#4c7030"), 0.12)
		var l := lerpf(0.33, 0.2, t)
		_leaf(at_, yaw, l, 0.19 * l / 0.3 + 0.03, 0.55, 1.2, c, [0.12, 0.35, 1.0, 0.0])
		var d := _dir(yaw)
		for s: float in [-1.0, 1.0]:  # 곁잎
			_leaf(at_ + d * l * 0.42 + Vector3(0, l * 0.18, 0), yaw + s * 1.15, l * 0.52, 0.1, 0.3, 1.0, c.darkened(0.06), [0.3, 1.0, 0.0])
	if not ripe:
		return
	for i in 7:
		var t := 0.22 + 0.095 * i
		var d := _dir(i * 2.4 + 1.2)
		var c := Vector3(0, t * tall, 0) + d * _rng.randf_range(0.095, 0.13)
		var r := _rng.randf_range(0.036, 0.045)
		rod("leaf", Vector3(0, t * tall + 0.06, 0), c + Vector3(0, r * 0.8, 0), 0.004, 0.004, 4, col(STEM), false)
		_ball("gloss", c, r, 0.86, 7, col("#8fa53a") if i == 6 else col("#d07a2a") if i == 5 else vary(col("#c22a1c"), 0.08))


## 당근: 깃털 같은 잎 다발, 익으면 흙 위로 어깨가 나온다.
func _carrot_plant(ripe: bool) -> void:
	var k := 1.0 if ripe else 0.72
	for i in (11 if ripe else 8):
		_frond(Vector3(0, 0.015, 0), i * 2.4, 0.42 * k * _rng.randf_range(0.8, 1.05), 1.3 - 0.055 * i, vary(col("#5d8a35"), 0.12))
	if ripe:
		lathe("gloss", [[0.036, -0.05], [0.036, 0.004], [0.031, 0.018], [0.012, 0.023]], 9, at(0, 0, 0), func(r: int, _i: int) -> Color: return col("#d97321") if r < 2 else col("#a57a35"))


func _frond(from: Vector3, yaw: float, length: float, rise: float, c: Color) -> void:
	_leaf(from, yaw, length, 0.012, rise, 0.9, c, [1.0, 0.8, 0.6, 0.3], 0.1)
	var d := _dir(yaw)
	var path: Array[Vector3] = [from]  # _leaf와 같은 길
	for i in 4:
		var a := rise - 0.9 * pow(i / 3.0, 2)
		path.append(path[-1] + (d * cos(a) + Vector3.UP * sin(a)) * length / 3.0)
	for j in 4:  # 곁가지 네 쌍
		var t := (0.34 + 0.19 * j) * 3.0
		var p := path[int(t)].lerp(path[int(t) + 1], t - int(t))
		for s: float in [-1.0, 1.0]:
			_leaf(p, yaw + s * 0.95, length * lerpf(0.33, 0.18, j / 3.0), 0.045, rise * 0.6 - 0.12 * j, 0.8, c.lightened(0.04 * j), [0.3, 1.0, 0.0], 0.15)


## 감자: 여러 줄기가 벌어진 낮은 덤불, 익으면 꽃이 피고 흙 위로 알이 조금 보인다.
func _potato_plant(ripe: bool) -> void:
	var tall := 0.46 if ripe else 0.3
	var stems := 6 if ripe else 4
	for i in stems:
		var yaw := TAU * i / stems + _rng.randf_range(-0.3, 0.3)
		var d := _dir(yaw)
		var top := d * tall * 0.42 + Vector3.UP * tall * _rng.randf_range(0.8, 1.0)
		rod("leaf", d * 0.02, top, 0.009, 0.006, 5, col("#6a8440"), false)
		for k in 5:
			var t := 0.3 + 0.175 * k
			var from := (d * 0.02).lerp(top, t)
			var side := yaw + (1.25 if k % 2 else -1.25) * (1.0 - 0.18 * k)
			var c := vary(col("#46702c") if ripe else col("#517f33"), 0.12)
			var l := lerpf(0.21, 0.15, t) * (1.0 if ripe else 0.85)
			_leaf(from, side, l, 0.105, 0.6, 1.15, c, [0.2, 0.9, 1.0, 0.0])
			_leaf(from + _dir(side) * l * 0.3 + Vector3.UP * l * 0.15, side + 1.2, l * 0.5, 0.06, 0.4, 0.9, c.darkened(0.06), [0.3, 1.0, 0.0])
		if ripe and i % 2 == 0:  # 흰 꽃
			for k in 5:
				_leaf(top + Vector3.UP * 0.03, k * TAU / 5.0, 0.035, 0.03, 0.5, 0.3, col("#ece6ee"), [0.5, 1.0, 0.0], 0.05)
			_ball("gloss", top + Vector3.UP * 0.036, 0.007, 1.2, 5, col("#d9b22f"))
	if ripe:
		for e: Array in [[0.11, 0.6, 0.032], [0.14, 3.3, 0.027]]:
			_ball("gloss", _dir(e[1]) * float(e[0]) + Vector3(0, 0.004, 0), e[2], 0.7, 7, col("#a98650"))


## 거둔 감자 한 알.
func _tuber() -> void:
	var long := Basis(Vector3.UP, 0.4) * Basis.from_scale(Vector3(1.35, 1.0, 0.95))
	_ball("gloss", Vector3(0, 0.032, 0), 0.05, 0.68, 9, col("#b08d57"), long)


## 배추: 자라는 동안은 벌어진 잎, 익으면 속이 찬다.
func _cabbage(ripe: bool) -> void:
	var c := col("#668f3b")
	var rib := col("#a9c184")
	for i in (9 if ripe else 8):
		_leaf(Vector3(0, 0.02, 0) + _dir(i * 2.4) * 0.02, i * 2.4, (0.34 if ripe else 0.24) * _rng.randf_range(0.9, 1.1), 0.24 if ripe else 0.16, 0.75 + 0.03 * i, 1.1, vary(c, 0.1), [0.35, 0.85, 1.0, 0.45], 0.22, rib)
	if ripe:
		_head(at(0, 0, 0), 1.0)
	else:
		for i in 4:
			_leaf(Vector3(0, 0.03, 0), i * 1.7 + 0.6, 0.15, 0.1, 1.25, 0.3, col("#8fb053"), [0.4, 1.0, 0.8, 0.3], 0.3, rib)


## 속이 찬 배추통: 아래는 흰 줄기, 위로 갈수록 푸른 잎, 잎 끝이 겹친 결.
func _head(xf: Transform3D, k: float) -> void:
	var rings: Array = []
	for e: Array in [[0.045, 0.0], [0.082, 0.03], [0.098, 0.1], [0.1, 0.18], [0.086, 0.25], [0.055, 0.3], [0.018, 0.315]]:
		var ring := circle(1.0, 14, xf * at(0, e[1] * k, 0, Basis(Vector3.RIGHT, -PI * 0.5)))
		for i in ring.size():
			var mid := xf * Vector3(0, e[1] * k, 0)
			ring[i] = mid + (ring[i] - mid).normalized() * float(e[0]) * k * (1.06 if i % 2 else 0.95)
		rings.append(ring)
	loft("leaf", rings, func(r: int, i: int) -> Color:
		var white := col("#e9ebd3")
		var green := col("#86ab4a")
		return white.lerp(green, clampf((r - 0.6 + (0.5 if i % 2 else 0.0)) / 3.0, 0.0, 1.0)))
	for i in 6:  # 바깥에 붙은 잎
		var d := xf.basis * _dir(i * 1.047)
		var b := xf.origin + d * 0.088 * k + xf.basis.y * 0.02 * k
		if xf.basis.y.y > 0.9:
			_leaf(b, atan2(d.x, d.z), 0.27 * k, 0.13 * k, 1.42, -0.25 if i % 2 else 0.35, vary(col("#7ba244"), 0.08), [0.55, 0.9, 1.0, 0.5], 0.12, col("#c6d5a2"))


# ---------------------------------------------------------------- 거둔 것

## 옥수수 한 자루(누운 모습). roast면 구운 것: 껍질 대신 꼬챙이, 알이 그을렸다.
func _corn(roast: bool) -> void:
	var xf := Transform3D(Basis(Vector3.BACK, -PI * 0.5), Vector3(-0.1, 0.031, 0))  # 축(Y)을 +X로 눕힘
	var rings: Array = []
	var prof := [[0.018, 0.0], [0.027, 0.012], [0.029, 0.05], [0.029, 0.09], [0.0275, 0.125], [0.024, 0.155], [0.018, 0.18], [0.007, 0.195]]
	var rows: Array = []
	for i in prof.size() - 1:  # 알 줄이 보이게 두 배로 나눔
		rows.append(prof[i])
		rows.append([(prof[i][0] + prof[i + 1][0]) * 0.5 - 0.0016, (prof[i][1] + prof[i + 1][1]) * 0.5])
	rows.append(prof[-1])
	for e: Array in rows:
		var ring := PackedVector3Array()
		for i in 24:
			var a := TAU * i / 24.0
			ring.append(xf * Vector3(cos(a) * e[0] * (1.05 if i % 2 else 0.95), e[1], sin(a) * e[0] * (1.05 if i % 2 else 0.95)))
		rings.append(ring)
	loft("gloss", rings, func(r: int, i: int) -> Color:
		var c := vary(col("#e2b43a"), 0.1)
		if r % 2 == 0:
			c = c.darkened(0.1)
		if roast:
			var burn := sin(r * 0.55 + 1.0) * 0.6 + sin(i * 0.52) * 0.7 + _rng.randf_range(-0.35, 0.35)
			c = c.lerp(col("#54300f"), clampf(burn, 0.12, 0.85))
		return c)
	if roast:
		rod("board", Vector3(-0.24, 0.031, 0), Vector3(-0.08, 0.031, 0), 0.006, 0.006, 6, col("#c2a372"))
		return
	for i in 7:  # 벌어진 껍질
		var a := TAU * i / 7.0
		var d := Vector3(0.62, cos(a) * 0.5, sin(a) * 0.7).normalized()
		var root := Vector3(-0.108, 0.031 + cos(a) * 0.014, sin(a) * 0.014)
		var tip := root + d * 0.12 + Vector3(0.03, 0, 0)
		if tip.y < 0.004:
			tip.y = 0.004
		var side := d.cross(Vector3(0, cos(a), sin(a))).normalized() * 0.022
		var n := Vector3(0, cos(a), sin(a))
		var c := vary(col("#a7ba68"), 0.1)
		var mid := root.lerp(tip, 0.5) + n * 0.012
		mid.y = maxf(mid.y, 0.004)
		tri("leaf", [root, mid + side, mid - side], [n, n, n], [c.lightened(0.2), c, c])
		tri("leaf", [mid + side, tip, mid - side], [n, n, n], [c, c.lightened(0.15), c])
	rod("leaf", Vector3(-0.15, 0.03, 0), Vector3(-0.1, 0.031, 0), 0.009, 0.014, 7, col("#9aac5f"))


func _tomato() -> void:
	var rings: Array = []
	for e: Array in [[0.012, 0.002], [0.028, 0.006], [0.039, 0.02], [0.042, 0.036], [0.037, 0.053], [0.022, 0.063], [0.006, 0.0605]]:
		var ring := PackedVector3Array()
		for i in 15:
			var a := TAU * i / 15.0
			var r: float = e[0] * (1.0 + 0.035 * cos(a * 5.0))
			ring.append(Vector3(cos(a) * r, e[1], sin(a) * r))
		rings.append(ring)
	loft("gloss", rings, func(r: int, _i: int) -> Color: return col("#c4281b") if r < 4 else col("#c5301c"))
	for i in 5:
		_leaf(Vector3(0, 0.0625, 0), TAU * i / 5.0, 0.03, 0.011, 0.35, 1.3, col("#54802f"), [0.6, 1.0, 0.0], 0.15)
	rod("leaf", Vector3(0, 0.06, 0), Vector3(0.004, 0.078, 0.002), 0.003, 0.0035, 5, col("#5f8434"))


func _carrot() -> void:
	var rings: Array = []
	var prof := [[0.012, 0.0], [0.021, 0.006], [0.0225, 0.02], [0.0205, 0.05], [0.0175, 0.085], [0.0135, 0.12], [0.009, 0.15], [0.0035, 0.178]]
	for e: Array in prof:
		rings.append(circle(e[0], 10, at(-0.05 + e[1], 0.0225 - e[1] * 0.06, sin(e[1] * 14.0) * 0.004, Basis(Vector3.UP, PI * 0.5))))
	loft("gloss", rings, func(r: int, _i: int) -> Color: return col("#d9741f") if r % 2 else col("#d06a1c"))
	for i in 6:  # 잘라 남긴 잎줄기
		var a := TAU * i / 6.0
		_leaf(Vector3(-0.05, 0.0225 + cos(a) * 0.006, sin(a) * 0.006), -PI * 0.5 + (i - 2.5) * 0.18, 0.1, 0.022, 0.25 + 0.12 * cos(a), 0.5, vary(col("#628c37"), 0.12), [0.3, 0.45, 1.0, 0.0], 0.2)


func _cabbage_head() -> void:
	_head(Transform3D(Basis(Vector3.BACK, -PI * 0.5), Vector3(-0.15, 0.1, 0)), 1.0)
	for i in 5:  # 누운 배추통을 감싼 잎
		var a := TAU * i / 5.0 + 0.6
		var n := Vector3(0, cos(a), sin(a))
		var side := Vector3(0, -sin(a), cos(a))
		var c := vary(col("#6f9a40"), 0.08)
		var p: Array = []
		for e: Array in [[-0.13, 0.09, 0.03], [-0.02, 0.112, 0.055], [0.09, 0.112, 0.06], [0.175, 0.085, 0.03]]:
			p.append([Vector3(e[0], 0.1, 0) + n * e[1], side * e[2]])
		for j in 3:
			quad("leaf", p[j][0] - p[j][1], p[j][0] + p[j][1], p[j + 1][0] + p[j + 1][1], p[j + 1][0] - p[j + 1][1], n, col("#d5dfb2").lerp(c, minf(1.0, j * 0.6)))


## 씨앗 봉투(누운 종이 봉투). 가운데 띠 = tier 면(작물 색으로 바꿔 끼움).
func _packet() -> void:
	var paper := col("#cdb991")
	var rings: Array = []
	for e: Array in [[-0.075, 0.05, 0.002], [-0.066, 0.051, 0.006], [-0.02, 0.052, 0.011], [0.03, 0.052, 0.009], [0.06, 0.051, 0.004], [0.078, 0.05, 0.002]]:
		rings.append(squircle(e[1], e[2], 5.0, 12, at(0, 0.012, e[0])))
	loft("cloth", rings, paper)
	box("cloth", Vector3(0.102, 0.003, 0.026), at(0, 0.0185, -0.062, turn(9, 0, 0)), paper.darkened(0.12), 0.001)  # 접은 뚜껑
	var pts := [Vector3(-0.0525, 0.02, 0.028), Vector3(0.0525, 0.02, 0.028), Vector3(0.0525, 0.0165, 0.052), Vector3(-0.0525, 0.0165, 0.052)]
	quad("tier", pts[0] + Vector3(0, 0.0022, 0), pts[1] + Vector3(0, 0.0022, 0), pts[2] + Vector3(0, 0.0022, 0), pts[3] + Vector3(0, 0.0022, 0), Vector3.UP, col("#e8e8e0"))
	for i in 7:  # 쏟아진 씨앗
		_ball("gloss", Vector3(_rng.randf_range(-0.03, 0.05), 0.004, 0.088 + _rng.randf_range(0.0, 0.03)), 0.0055, 0.7, 5, vary(col("#c9a35a"), 0.15))


## 거름 자루: 묶은 마대와 옆에 쏟아진 거름.
func _fertilizer() -> void:
	var c := col("#a08a62")
	var rings: Array = []
	for e: Array in [[0.0, 0.15, 0.1], [0.03, 0.185, 0.125], [0.14, 0.195, 0.135], [0.28, 0.18, 0.12], [0.37, 0.12, 0.085], [0.41, 0.045, 0.04], [0.44, 0.04, 0.035], [0.5, 0.085, 0.06]]:
		var ring := squircle(e[1], e[2], 2.8, 14, at(sin(e[0] * 9.0) * 0.008, e[0], 0, Basis(Vector3.RIGHT, -PI * 0.5)))
		for i in ring.size():
			ring[i] += Vector3(_rng.randf_range(-1, 1), 0, _rng.randf_range(-1, 1)) * 0.006
		rings.append(ring)
	loft("cloth", rings, func(r: int, _i: int) -> Color: return c.darkened(0.1) if r == 0 or r >= 5 else c)
	lathe("cloth", [[0.047, 0.405], [0.052, 0.415], [0.052, 0.432], [0.046, 0.44]], 10, at(0.004, 0, 0), col("#5a4326"))
	for s: float in [-1.0, 1.0]:  # 앞면의 잎 그림
		_flat_leaf(Vector3(0, 0.13, -0.1385), s, col("#3f6a34"))
	_mound(Vector3(0.2, 0, -0.08), 0.11, 0.05, 3)


func _flat_leaf(c: Vector3, s: float, color: Color) -> void:
	var p := [Vector3(0, 0, 0), Vector3(s * 0.045, 0.02, 0), Vector3(s * 0.062, 0.06, 0.003), Vector3(s * 0.05, 0.1, 0.006), Vector3(s * 0.012, 0.06, -0.001)]
	for i in 3:
		tri("cloth", [c + p[0] if i == 0 else c + p[4], c + p[i + 1] if i < 3 else c, c + p[i + 1 if i == 0 else i]], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [color, color, color])
	tri("cloth", [c + p[0], c + p[1], c + p[4]], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [color, color, color])
	tri("cloth", [c + p[4], c + p[1], c + p[2]], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [color, color, color])
	tri("cloth", [c + p[4], c + p[2], c + p[3]], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [color, color, color])


## 흙무더기: 낮은 둔덕과 덩어리.
func _mound(c: Vector3, r: float, h: float, clods: int) -> void:
	var rings: Array = []
	for e: Array in [[1.0, 0.0], [0.82, 0.4], [0.5, 0.8], [0.15, 1.0]]:
		var ring := PackedVector3Array()
		for i in 11:
			var a := TAU * i / 11.0
			ring.append(c + Vector3(cos(a), 0, sin(a)) * r * float(e[0]) * _rng.randf_range(0.86, 1.1) + Vector3(0, h * float(e[1]), 0))
		rings.append(ring)
	loft("soil", rings, func(_r: int, _i: int) -> Color: return vary(col("#5b432c"), 0.12), false, true)
	for i in clods:
		var a := _rng.randf() * TAU
		_ball("soil", c + Vector3(cos(a), 0.0, sin(a)) * r * _rng.randf_range(0.7, 1.15) + Vector3(0, h * 0.25, 0), 0.02, 0.7, 5, vary(col("#4e3925"), 0.12))


# ---------------------------------------------------------------- 농사 시설

## 긴 재배 상자 3.0 × 0.5 × 1.0. 흙(planter_soil)은 따로: 마름·젖음 색을 바꾸기 좋게. 심는 자리 = x -1.2~1.2 간격 0.6, z ±0.2 (10포기).
func _planter() -> void:
	var c := col("#a98d68")
	for z: float in [-0.47, 0.47]:
		for i in 3:
			box("board", Vector3(2.98, 0.15, 0.04), at(0, 0.1 + 0.155 * i, z), vary(c, 0.1), 0.008)
	for x: float in [-1.47, 1.47]:
		for i in 3:
			box("board", Vector3(0.04, 0.15, 0.9), at(x, 0.1 + 0.155 * i, 0), vary(c, 0.1), 0.008)
	for x: float in [-1.45, -0.5, 0.5, 1.45]:  # 모서리·중간 기둥
		for z: float in [-0.5, 0.5]:
			box("board", Vector3(0.08, 0.52, 0.045), at(x, 0.26, z), vary(c.darkened(0.12), 0.08), 0.008)
			for y: float in [0.1, 0.4]:
				_ball("steel", Vector3(x, y, z * 1.045), 0.011, 0.6, 5, col("#8b8f8d"))
	for z: float in [-0.485, 0.485]:  # 위를 덮는 테
		box("board", Vector3(3.02, 0.03, 0.09), at(0, 0.505, z), vary(c.lightened(0.05), 0.06), 0.008)
	for x: float in [-1.465, 1.465]:
		box("board", Vector3(0.09, 0.03, 0.88), at(x, 0.505, 0), vary(c.lightened(0.05), 0.06), 0.008)


## 고랑이 진 흙. 재질 soil을 복사해 albedo_color를 0.55배로 어둡게 하면 젖은 흙.
func _planter_soil() -> void:
	var nx := 24
	var nz := 8
	var noise := FastNoiseLite.new()
	noise.seed = 9
	noise.frequency = 3.0
	var h := func(x: float, z: float) -> float:
		return 0.44 + 0.03 * cos(z / 0.2 * PI + PI) * (1.0 if absf(z) < 0.42 else 0.3) + 0.02 * noise.get_noise_2d(x, z)
	var c := col("#6f5136")
	for i in nx:
		for j in nz:
			var p: Array = []
			var n: Array = []
			for e: Array in [[0, 0], [1, 0], [1, 1], [0, 1]]:
				var x := lerpf(-1.455, 1.455, float(i + e[0]) / nx)
				var z := lerpf(-0.455, 0.455, float(j + e[1]) / nz)
				p.append(Vector3(x, h.call(x, z), z))
				n.append(Vector3(h.call(x - 0.02, z) - h.call(x + 0.02, z), 0.04, h.call(x, z - 0.02) - h.call(x, z + 0.02)))
			tri("soil", [p[0], p[1], p[2]], [n[0], n[1], n[2]], [c, c, c])
			tri("soil", [p[0], p[2], p[3]], [n[0], n[2], n[3]], [c, c, c])


## 물뿌리개 장치: 물통 위로 세운 관. 도는 머리(sprinkler_head)는 (0, 1.32, 0).
func _sprinkler() -> void:
	var blue := col("#3f6f86")
	for i in 3:  # 다리
		var d := _dir(TAU * i / 3.0)
		rod("steel", d * 0.36, d * 0.2 + Vector3(0, 0.22, 0), 0.016, 0.016, 6, col("#8a9092"))
		lathe("steel", [[0.035, 0.0], [0.035, 0.012], [0.018, 0.02]], 8, at(d.x * 0.36, 0, d.z * 0.36), col("#5c6264"))
	lathe("paint", [[0.16, 0.13], [0.23, 0.16], [0.235, 0.17], [0.235, 0.34], [0.242, 0.35], [0.235, 0.36], [0.235, 0.54], [0.242, 0.55], [0.235, 0.56], [0.235, 0.7], [0.22, 0.73], [0.05, 0.76]], 18, at(0, 0, 0),
		func(r: int, _i: int) -> Color: return blue.lightened(0.1) if r in [4, 5, 7, 8] else blue)
	lathe("steel", [[0.055, 0.745], [0.06, 0.755], [0.06, 0.785], [0.03, 0.795]], 10, at(0, 0, 0), col("#a9aead"))
	rod("steel", Vector3(0, 0.78, 0), Vector3(0, 1.3, 0), 0.017, 0.017, 8, col("#a4a9a8"))
	lathe("steel", [[0.024, 1.27], [0.028, 1.28], [0.028, 1.305], [0.02, 1.315]], 6, at(0, 0, 0), col("#b98f45"))
	lathe("steel", [[0.024, 0.98], [0.03, 0.99], [0.03, 1.03], [0.024, 1.04]], 6, at(0, 0, 0), col("#b98f45"))
	rod("steel", Vector3(0, 1.01, -0.02), Vector3(0, 1.01, -0.07), 0.012, 0.012, 6, col("#b98f45"))
	box("gloss", Vector3(0.09, 0.016, 0.012), at(0, 1.01, -0.076), col("#b3261d"), 0.004)  # 잠금 손잡이
	# 양수 전동기와 물 보임창
	box("paint", Vector3(0.17, 0.15, 0.1), at(0.0, 0.27, 0.27), col("#4a5053"), 0.012)
	strap("paint", [Vector3(0.0, 0.34, 0.29), Vector3(0.0, 0.5, 0.3), Vector3(0, 0.75, 0.26), Vector3(0, 0.9, 0.12), Vector3(0, 0.93, 0.015)], 0.014, 0.014, Vector3.RIGHT, col("#26282a"), 6)
	box("steel", Vector3(0.05, 0.42, 0.012), at(0, 0.45, -0.238), col("#23282b"), 0.004)
	box("gloss", Vector3(0.03, 0.26, 0.012), at(0, 0.38, -0.241), col("#6fb1cc"), 0.003)


## 도는 머리: 양팔 끝에서 물이 나온다. 축 = Y, 물 나오는 곳 (±0.17, 0.06, 0).
func _sprinkler_head() -> void:
	var brass := col("#c29a4c")
	lathe("steel", [[0.022, 0.0], [0.03, 0.008], [0.03, 0.035], [0.016, 0.05], [0.008, 0.062]], 8, at(0, 0, 0), brass)
	for s: float in [-1.0, 1.0]:
		strap("steel", [Vector3(s * 0.02, 0.022, 0), Vector3(s * 0.09, 0.026, 0), Vector3(s * 0.14, 0.036, s * 0.005), Vector3(s * 0.165, 0.056, s * 0.014)], 0.009, 0.009, Vector3.BACK, brass, 6)
		box("steel", Vector3(0.02, 0.018, 0.022), at(s * 0.168, 0.062, s * 0.016, turn(0, 0, s * -35)), col("#8f9594"), 0.004)


## 재배등: 재배 상자를 넘어 서는 틀(안쪽 폭 3.1m, 높이 2.5m)과 갓. 빛나는 관(grow_tubes)은 같은 원점에 겹쳐 놓는다.
func _grow_lamp() -> void:
	var c := col("#7d8587")
	for x: float in [-1.6, 1.6]:
		box("steel", Vector3(0.05, 2.5, 0.05), at(x, 1.25, 0), c, 0.007)
		box("steel", Vector3(0.06, 0.04, 0.7), at(x, 0.02, 0), c.darkened(0.15), 0.007)
		for s: float in [-1.0, 1.0]:
			rod("steel", Vector3(x, 0.38, 0), Vector3(x, 0.04, s * 0.3), 0.013, 0.013, 6, c)
		rod("steel", Vector3(x, 2.22, 0), Vector3(x * 0.84, 2.48, 0), 0.013, 0.013, 6, c)
	box("steel", Vector3(3.25, 0.05, 0.05), at(0, 2.485, 0), c, 0.007)
	for x: float in [-1.0, 1.0]:
		for s: float in [-1.0, 1.0]:
			rod("steel", Vector3(x, 2.47, 0), Vector3(x, 2.36, s * 0.12), 0.004, 0.004, 4, col("#3a3e3f"), false)
	# 갓: 아래가 열린 사다리꼴
	var pr := [Vector2(-0.21, 2.255), Vector2(-0.13, 2.36), Vector2(0.13, 2.36), Vector2(0.21, 2.255)]
	for i in 3:
		var a: Vector2 = pr[i]
		var b: Vector2 = pr[i + 1]
		var n := Vector3(0, b.x - a.x, -(b.y - a.y))
		for in_: float in [0.0, 0.012]:
			var off := n.normalized() * -in_
			quad("paint", Vector3(-1.3, a.y, a.x) + off, Vector3(1.3, a.y, a.x) + off, Vector3(1.3, b.y, b.x) + off, Vector3(-1.3, b.y, b.x) + off, n if in_ == 0.0 else -n, col("#50605a") if in_ == 0.0 else col("#dfe2dc"))
	for x: float in [-1.3, 1.3]:
		box("paint", Vector3(0.02, 0.115, 0.28), at(x, 2.305, 0), col("#46544f"), 0.004)
	box("paint", Vector3(0.36, 0.07, 0.12), at(0, 2.395, 0), col("#2d3233"), 0.01)
	strap("paint", [Vector3(0.15, 2.42, 0), Vector3(0.4, 2.45, 0.03), Vector3(1.5, 2.45, 0.035), Vector3(1.63, 2.4, 0.02), Vector3(1.64, 0.03, 0.03)], 0.01, 0.01, Vector3.BACK, col("#26282a"), 5)


func _grow_tubes() -> void:
	for z: float in [-0.11, 0.0, 0.11]:
		rod("tier", Vector3(-1.24, 2.3, z), Vector3(1.24, 2.3, z), 0.017, 0.017, 8, col("#f0ecf4"))


## 거름통: 널빤지 틈이 벌어진 상자 1.0 × 0.95 × 1.0에 풀·찌꺼기가 쌓였다.
func _compost() -> void:
	var c := col("#8d7a60")
	for x: float in [-0.46, 0.46]:
		for z: float in [-0.46, 0.46]:
			box("board", Vector3(0.07, 0.95, 0.07), at(x, 0.475, z), vary(c.darkened(0.15), 0.08), 0.01)
	for i in 6:
		var y := 0.09 + 0.15 * i
		for s: float in [-1.0, 1.0]:
			box("board", Vector3(0.03, 0.115, 0.98), at(s * 0.49, y, 0, turn(0, 0, _rng.randf_range(-2, 2))), vary(c, 0.12), 0.006)
			if s > 0.0 or i < 4:  # 앞(-Z)은 퍼내기 좋게 낮다
				box("board", Vector3(0.98, 0.115, 0.03), at(0, y, s * 0.49, turn(0, 0, _rng.randf_range(-1.2, 1.2))), vary(c, 0.12), 0.006)
	var rings: Array = []
	for e: Array in [[0.46, 0.5], [0.45, 0.6], [0.3, 0.72], [0.1, 0.78]]:
		var ring := squircle(e[0], e[0], 4.0, 16, at(0, e[1], 0.02, Basis(Vector3.RIGHT, -PI * 0.5)))
		for i in ring.size():
			ring[i] += Vector3(0, _rng.randf_range(-0.03, 0.03), 0)
		rings.append(ring)
	loft("soil", rings, func(_r: int, _i: int) -> Color: return vary(col("#543e28"), 0.15), false, true)
	for i in 16:
		var a := i * 2.4
		var r := 0.09 + 0.022 * i
		var p := Vector3(cos(a) * r, 0.8 - r * 0.42, sin(a) * r)
		_leaf(p, a + 1.0, _rng.randf_range(0.12, 0.22), 0.05, 0.25, 0.7, [col("#8a8a3e"), col("#6d8a3a"), col("#a08040"), col("#71572e")][i % 4])
	for e: Array in [[Vector3(0.12, 0.75, -0.2), "#d07a2a"], [Vector3(-0.2, 0.72, 0.05), "#c4b27a"], [Vector3(0.05, 0.78, 0.15), "#d9d5c0"]]:
		_ball("gloss", e[0], 0.035, 0.6, 7, col(e[1]))


# ---------------------------------------------------------------- 부엌

## 조리대 1.5 × 0.95 × 0.7(뒤판 1.45): 도마·칼·개수대·걸어 둔 조리 도구. 냄비(cook_pot)는 (-0.45, 0.95, 0.02)에 놓는다.
func _counter() -> void:
	var body := col("#7f8f8a")
	var wood := col("#b0946c")
	box("paint", Vector3(1.44, 0.8, 0.58), at(0, 0.48, 0.04), body.darkened(0.55), 0.012)
	box("steel", Vector3(1.36, 0.09, 0.5), at(0, 0.045, 0.06), col("#33383a"))
	for i in 3:  # 앞문 셋과 서랍
		var x := -0.475 + 0.475 * i
		box("paint", Vector3(0.45, 0.5, 0.02), at(x, 0.37, -0.26), vary(col("#b9c0ae"), 0.05), 0.006)
		box("paint", Vector3(0.45, 0.17, 0.02), at(x, 0.755, -0.26), vary(col("#b9c0ae"), 0.05), 0.006)
		box("steel", Vector3(0.13, 0.016, 0.024), at(x, 0.76, -0.282), col("#5b605e"), 0.004)
		box("steel", Vector3(0.016, 0.12, 0.024), at(x + (0.17 if i != 1 else -0.17), 0.5, -0.282), col("#5b605e"), 0.004)
	for i in 4:  # 상판 널
		box("board", Vector3(1.5, 0.05, 0.168), at(0, 0.915, -0.262 + 0.172 * i), vary(wood, 0.08), 0.007)
	# 개수대(스테인리스 대야)와 물통 꼭지
	var rim: Array = []
	for e: Array in [[0.2, 0.15, 0.6], [0.2, 0.15, 0.985], [0.188, 0.138, 0.994], [0.176, 0.126, 0.985], [0.155, 0.105, 0.948], [0.02, 0.02, 0.944]]:
		rim.append(squircle(e[0], e[1], 4.0, 16, at(0.48, e[2], 0.02, Basis(Vector3.RIGHT, -PI * 0.5))))
	loft("steel", rim, func(r: int, _i: int) -> Color: return col("#c5cac8") if r < 3 else col("#8f9694"), false, true)
	# 뒤판과 걸이 막대
	for x: float in [-0.71, 0.71]:
		box("board", Vector3(0.05, 0.52, 0.04), at(x, 1.19, 0.31), vary(wood.darkened(0.15), 0.06), 0.006)
	for i in 3:
		box("board", Vector3(1.48, 0.15, 0.022), at(0, 1.03 + 0.158 * i, 0.335), vary(wood.darkened(0.08), 0.1), 0.006)
	rod("steel", Vector3(-0.66, 1.36, 0.27), Vector3(0.66, 1.36, 0.27), 0.008, 0.008, 6, col("#b8bcb8"))
	for x: float in [-0.66, 0.66]:
		rod("steel", Vector3(x, 1.36, 0.27), Vector3(x, 1.36, 0.32), 0.006, 0.006, 5, col("#b8bcb8"))
	for e: Array in [[-0.5, 0], [-0.36, 1], [-0.22, 2], [0.3, 0]]:  # 국자·뒤집개·거품기
		var p := Vector3(e[0], 1.35, 0.262)
		rod("steel", p, p - Vector3(0, 0.2, 0), 0.005, 0.005, 5, col("#aeb3b0"))
		match e[1]:
			0: _ball("steel", p - Vector3(0, 0.22, 0.012), 0.034, 0.7, 8, col("#a4a9a6"))
			1: box("steel", Vector3(0.06, 0.085, 0.005), at(p.x, p.y - 0.235, p.z), col("#a4a9a6"), 0.002)
			2: _ball("steel", p - Vector3(0, 0.24, 0), 0.028, 1.6, 6, col("#8d9390"))
	# 도마·칼·썰던 채소
	box("board", Vector3(0.34, 0.022, 0.22), at(0.04, 0.951, -0.08, turn(0, 8, 0)), col("#d3b68a"), 0.006)
	box("steel", Vector3(0.15, 0.002, 0.032), at(0.09, 0.964, -0.13, turn(0, 20, 0)), col("#cfd4d2"))
	box("board", Vector3(0.09, 0.016, 0.022), at(-0.02, 0.97, -0.092, turn(0, 20, 0)), col("#4c3524"), 0.004)
	for i in 4:
		lathe("gloss", [[0.014, 0.962], [0.015, 0.964], [0.015, 0.968], [0.014, 0.97]], 8, at(-0.05 + 0.028 * i, 0, -0.03 + 0.008 * (i % 2)), col("#dc7624"))


## 국 냄비: 법랑 냄비(지름 0.36, 높이 0.24). 안의 국물(pot_soup)은 따로. 원점 = 바닥.
func _pot() -> void:
	var c := col("#3f5a68")
	var rings: Array = []
	for e: Array in [[0.15, 0.0], [0.165, 0.012], [0.172, 0.05], [0.172, 0.215], [0.182, 0.228], [0.182, 0.236], [0.17, 0.238], [0.164, 0.225], [0.162, 0.05], [0.05, 0.03]]:
		rings.append(circle(e[0], 20, at(0, e[1], 0, Basis(Vector3.RIGHT, -PI * 0.5))))
	loft("gloss", rings, func(r: int, _i: int) -> Color: return col("#26292a") if r == 0 else col("#e6e3d8") if r >= 6 else col("#20282c") if r in [4, 5] else c)
	for s: float in [-1.0, 1.0]:
		strap("gloss", [Vector3(s * 0.17, 0.17, -0.05), Vector3(s * 0.215, 0.18, -0.045), Vector3(s * 0.225, 0.183, 0), Vector3(s * 0.215, 0.18, 0.045), Vector3(s * 0.17, 0.17, 0.05)], 0.011, 0.007, Vector3.UP, col("#20282c"), 6)


## 냄비 속 국물과 건더기. 냄비와 같은 원점. 끓을 때 y로 1~2mm 흔들면 된다.
func _soup() -> void:
	_liquid(0.162, 0.185, col("#9c4a1f"))
	for i in 11:
		var a := i * 2.4
		var r := 0.035 + 0.0095 * i
		_chunk(Vector3(cos(a) * r, 0.187, sin(a) * r), i)


func _liquid(r: float, y: float, c: Color) -> void:
	var pts := circle(r, 20, at(0, y, 0, Basis(Vector3.RIGHT, -PI * 0.5)))
	var edge := c.lightened(0.12)
	for i in 20:
		var a := pts[i]
		var b := pts[(i + 1) % 20]
		var a1 := Vector3(a.x * 0.9, y, a.z * 0.9)
		var b1 := Vector3(b.x * 0.9, y, b.z * 0.9)
		tri("gloss", [Vector3(0, y, 0), a1, b1], [Vector3.UP, Vector3.UP, Vector3.UP], [c, c, c])
		tri("gloss", [a1, a, b], [Vector3.UP, Vector3.UP, Vector3.UP], [c, edge, edge])
		tri("gloss", [a1, b, b1], [Vector3.UP, Vector3.UP, Vector3.UP], [c, edge, c])


## 건더기: 고기·감자·당근·파란 잎이 돌아가며.
func _chunk(p: Vector3, i: int, k := 1.0) -> void:
	var b := turn(_rng.randf_range(-20, 20), _rng.randf() * 360.0, _rng.randf_range(-20, 20))
	match i % 4:
		0: box("gloss", Vector3(0.03, 0.02, 0.024) * k, Transform3D(b, p), vary(col("#5e3520"), 0.12), 0.006 * k)
		1: box("gloss", Vector3(0.026, 0.02, 0.026) * k, Transform3D(b, p), vary(col("#dcbf73"), 0.08), 0.006 * k)
		2: lathe("gloss", [[0.012 * k, -0.004 * k], [0.014 * k, 0.0], [0.012 * k, 0.005 * k]], 8, Transform3D(b, p), col("#dd7825"))
		3: _leaf(p + Vector3(0, 0.003, 0), _rng.randf() * TAU, 0.026 * k, 0.016 * k, 0.15, 0.5, col("#5f8d34"), [0.4, 1.0, 0.0])


## 모닥불 위에 세우는 삼발이와 고리(높이 1.35). 냄비는 (0, 0.52, 0)에 매달린다.
func _tripod() -> void:
	var c := col("#5d5a55")
	for i in 3:
		var d := _dir(TAU * i / 3.0 + 0.5)
		rod("steel", d * 0.72, d * -0.05 + Vector3(0, 1.35, 0), 0.015, 0.013, 6, c)
	lathe("steel", [[0.045, 1.22], [0.05, 1.235], [0.05, 1.255], [0.045, 1.27]], 10, at(0, 0, 0), col("#77736c"))
	for i in 9:  # 사슬
		var y := 1.215 - 0.034 * i
		box("steel", Vector3(0.02, 0.04, 0.007), at(0, y, 0, turn(0, 90 * (i % 2), 0)), col("#8b8780"), 0.003)
	var hub := Vector3(0, 0.92, 0)
	for s: float in [-1.0, 1.0]:  # 냄비 손잡이로 내려가는 철사
		strap("steel", [hub, Vector3(s * 0.12, 0.87, 0), Vector3(s * 0.2, 0.78, 0), Vector3(s * 0.218, 0.705, 0)], 0.005, 0.005, Vector3.BACK, col("#8b8780"), 5)


# ---------------------------------------------------------------- 요리

func _bowl(c: Color, inner: Color) -> void:
	var rings: Array = []
	for e: Array in [[0.04, 0.0], [0.042, 0.008], [0.062, 0.022], [0.08, 0.05], [0.086, 0.072], [0.083, 0.075], [0.078, 0.07], [0.07, 0.045], [0.03, 0.025]]:
		rings.append(circle(e[0], 18, at(0, e[1], 0, Basis(Vector3.RIGHT, -PI * 0.5))))
	loft("gloss", rings, func(r: int, _i: int) -> Color: return inner if r >= 5 else c)


func _stew() -> void:
	_bowl(col("#6b4a33"), col("#8a6547"))
	_liquid(0.077, 0.06, col("#7a3d1c"))
	for i in 12:
		var a := i * 2.4
		_chunk(Vector3(cos(a), 0, sin(a)) * (0.012 + 0.0045 * i) + Vector3(0, 0.064, 0), i, 1.0)


func _tomato_soup() -> void:
	_bowl(col("#d9d4c4"), col("#eeeade"))
	_liquid(0.0775, 0.061, col("#c5371b"))
	for i in 5:
		_leaf(Vector3(cos(i * 1.3) * 0.014, 0.064, sin(i * 1.3) * 0.014), i * 1.3, 0.024, 0.014, 0.3, 0.6, col("#4f8a33"), [0.4, 1.0, 0.0])
	strap("gloss", [Vector3(-0.045, 0.0625, 0.01), Vector3(-0.03, 0.0625, 0.034), Vector3(0.0, 0.0625, 0.044), Vector3(0.03, 0.0625, 0.034), Vector3(0.046, 0.0625, 0.008)], 0.004, 0.001, Vector3.UP, col("#efe2c4"))
	rod("steel", Vector3(0.05, 0.062, -0.03), Vector3(0.13, 0.098, -0.085), 0.004, 0.0055, 6, col("#c2c6c4"))


func _salad() -> void:
	_bowl(col("#a47e52"), col("#b98f60"))
	_liquid(0.072, 0.05, col("#54762f"))
	for i in 22:
		var a := i * 2.4
		var r := 0.008 + 0.0028 * i
		_leaf(Vector3(cos(a) * r, 0.068 - r * 0.15, sin(a) * r), a + 0.5, 0.05, 0.04, 0.55, 1.3, vary(col("#86ad48") if i % 3 else col("#d3dda6"), 0.12), [0.5, 1.0, 0.6], 0.2)
	for i in 6:
		var a := i * 1.05 + 0.3
		var p := Vector3(cos(a) * 0.045, 0.079, sin(a) * 0.045)
		if i % 2:
			lathe("gloss", [[0.011, -0.003], [0.013, 0.0], [0.011, 0.003]], 8, Transform3D(turn(30, i * 50, 10), p), col("#de7a26"))
		else:
			_ball("gloss", p, 0.013, 0.9, 7, col("#c7301e"))


## 배추김치: 옹기 보시기에 담긴 붉은 배추 줄기.
func _kimchi() -> void:
	_bowl(col("#4b2f22"), col("#6b4632"))
	_liquid(0.072, 0.05, col("#a52a12"))
	for i in 9:  # 가지런히 썬 배추: 흰 줄기에 붉은 양념
		var x := -0.044 + 0.011 * i
		var h := 0.03 * sqrt(maxf(0.0, 1.0 - pow(x / 0.06, 2)))
		var c := col("#e9c9a4").lerp(col("#c8401c"), [0.35, 0.85, 0.55][i % 3])
		box("gloss", Vector3(0.0085, 0.022, 0.03 + h * 2.2), at(x, 0.066 + h * 0.25, 0, turn(0, _rng.randf_range(-5, 5), 18)), c, 0.003)
	for i in 8:
		var a := i * 2.4
		_leaf(Vector3(cos(a) * 0.03, 0.08, sin(a) * 0.035), a, 0.035, 0.024, 0.2, 0.9, [col("#b3321a"), col("#7f8f35"), col("#c94a22")][i % 3], [0.6, 1.0, 0.3], 0.2)
