## 기지 식구가 드는 물건(빗자루·물뿌리개)을 만든다(개발용). 모두 이 도구가 조립한 자체 제작 모양이고, 겉에는 이미 있는 CC0 사진 재질을 쓴다.
## 실행: godot --headless --path . -s res://tools/art/build_crew.gd [-- id …]
## 결과: assets/models/held/<id>.res. 좌표: 원점 = 오른손이 쥔 곳, -Z = 앞(People.give의 "tool" 자세).
## 물뿌리개는 손이 손잡이를 위에서 감싸므로 몸통이 +Y 쪽에 있다(work_water에서 +Y가 땅을 향한다).
extends "res://tools/art/mesh_kit.gd"

const OUT := "res://assets/models/held/"
const REACH := 1.12  # 쥔 곳에서 빗자루 끝까지(make_work_anims.py의 BROOM과 같은 값)


func _init() -> void:
	var only := OS.get_cmdline_user_args()
	var jobs := {"broom": _broom, "watering_can": _can}
	var k := 400
	for id: String in jobs:
		k += 1
		if only.is_empty() or only.has(id):
			begin(k)
			(jobs[id] as Callable).call()
			finish(OUT + id + ".res")
	quit()


## 싸리 빗자루: 나무 자루에 짚을 묶어 납작하게 편 것.
func _broom() -> void:
	var wood := col("#a98457")
	rod("bark", Vector3(0, 0, 0.27), Vector3(0, 0, -0.74), 0.0125, 0.0145, 8, wood)
	var straw := col("#c7a35a")
	var rings: Array = []
	for e: Array in [[-0.70, 0.019, 0.019, 2.0], [-0.76, 0.034, 0.026, 2.2], [-0.82, 0.062, 0.031, 2.6], [-0.92, 0.098, 0.033, 3.0], [-1.03, 0.124, 0.030, 3.0]]:
		rings.append(squircle(e[1], e[2], e[3], 18, at(0, 0, e[0])))
	loft("bark", rings, func(r: int, i: int) -> Color: return straw.darkened(0.12 + 0.1 * float((i * 7 + r) % 3)))
	for i in 34:  # 끝에서 갈라진 짚 가닥
		var x := lerpf(-0.118, 0.118, (i + 0.5) / 34.0)
		var y := _rng.randf_range(-0.022, 0.022)
		var end := -REACH + _rng.randf_range(0.0, 0.035)
		rod("bark", Vector3(x * 0.96, y, -1.0), Vector3(x * 1.12 + _rng.randf_range(-0.006, 0.006), y * 1.25, end), 0.0052, 0.0022, 4, vary(straw, 0.16), false)
	for e: Array in [[-0.735, 0.026, 0.0225], [-0.80, 0.054, 0.031], [-0.87, 0.083, 0.0345]]:  # 묶은 끈
		var ring: Array = []
		for dz: float in [-0.007, 0.0, 0.007]:
			var fat := 1.0 + (0.05 if dz == 0.0 else 0.0)
			ring.append(squircle(float(e[1]) * fat + 0.002, float(e[2]) * fat + 0.002, 2.6, 18, at(0, 0, float(e[0]) + dz)))
		loft("cloth", ring, col("#7a3b2c"), true, true)


## 양철 물뿌리개: 몸통, 위 손잡이, 앞으로 뻗은 주둥이와 구멍 뚫린 꼭지.
func _can() -> void:
	var tin := col("#6f8a86")
	var dark := col("#4c605d")
	var lie := Basis(Vector3.RIGHT, PI)  # 몸통의 위가 -Y
	var mid := Vector3(0, 0.30, 0.03)
	lathe("steel", [[0.098, -0.125], [0.104, -0.118], [0.104, -0.108], [0.099, -0.10], [0.099, 0.07], [0.104, 0.078], [0.104, 0.088], [0.094, 0.10], [0.088, 0.10], [0.086, 0.06]], 20, Transform3D(lie, mid), func(r: int, _i: int) -> Color: return dark if r in [1, 5, 6] else col("#2b3331") if r >= 7 else tin)
	# 위 손잡이: 앞뒤로 걸친 납작한 띠, 쥐는 곳은 둥근 나무
	strap("steel", [mid + Vector3(0, -0.09, -0.092), Vector3(0, 0.055, -0.075), Vector3(0, 0.006, -0.052), Vector3(0, 0.0, 0.0), Vector3(0, 0.006, 0.055), Vector3(0, 0.06, 0.105), mid + Vector3(0, -0.085, 0.094)], 0.0095, 0.0035, Vector3.UP, dark)
	rod("bark", Vector3(0, 0, -0.05), Vector3(0, 0, 0.05), 0.0125, 0.0125, 8, col("#8a6540"))
	# 주둥이와 받침 막대
	var from := mid + Vector3(0, 0.075, -0.088)
	var tip := Vector3(0, 0.155, -0.40)
	rod("steel", from, tip, 0.023, 0.0135, 10, tin)
	rod("steel", mid + Vector3(0, -0.07, -0.097), from.lerp(tip, 0.62), 0.004, 0.004, 5, dark)
	var d := (tip - from).normalized()
	var rose := Transform3D(Basis.looking_at(d, Vector3.UP), tip)
	loft("steel", [circle(0.0135, 14, rose * at(0, 0, 0.004)), circle(0.036, 14, rose * at(0, 0, -0.042)), circle(0.038, 14, rose * at(0, 0, -0.05)), circle(0.034, 14, rose * at(0, 0, -0.054))], tin)
	for r: Array in [[0.0, 1], [0.013, 6], [0.025, 10]]:
		for i in int(r[1]):
			var a := TAU * i / float(r[1])
			var p := rose * Vector3(cos(a) * float(r[0]), sin(a) * float(r[0]), -0.0545)
			rod("steel", p, p + d * 0.0012, 0.0022, 0.0022, 5, col("#1c2221"))
