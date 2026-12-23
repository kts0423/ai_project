## 스위치·타이머·전력 분배기·배터리 계기 모델을 만든다(개발용). 모두 이 도구가 조립한 자체 제작 모양이고, 겉에는 이미 있는 CC0 사진 재질을 쓴다.
## 실행: godot --headless --path . -s res://tools/art/build_power.gd [-- id …]
## 결과: assets/models/power/<id>.res. 좌표: 기계 앞 = -Z(다른 전력 기계와 같음), 원점 = 바닥 가운데. 움직이는 조각(레버·바늘·표지)은 원점 = 도는 축.
extends "res://tools/art/mesh_kit.gd"

const OUT := "res://assets/models/power/"
const GREY := "#8b9294"
const DARK := "#2b2e30"
const PALE := "#d8d6c8"


func _init() -> void:
	var only := OS.get_cmdline_user_args()
	var jobs := {
		"switch_box": _switch, "switch_lever": _lever, "timer_box": _timer, "timer_hand": _hand, "power_splitter": _splitter, "splitter_lever": _toggle,
		"battery_gauge": _gauge, "gauge_needle": _needle, "gauge_mark": _mark, "lamp": _lamp,
	}
	var k := 100
	for id: String in jobs:
		k += 1
		if only.is_empty() or only.has(id):
			begin(k)
			(jobs[id] as Callable).call()
			finish(OUT + id + ".res")
	quit()


## 앞(-Z)을 보는 원판. c = 앞면 가운데.
func _disc(mat: String, c: Vector3, r: float, depth: float, sides: int, color: Color) -> void:
	rod(mat, c + Vector3(0, 0, depth), c, r, r, sides, color)


func _screws(w: float, h: float, cy: float, z: float) -> void:
	for x: float in [-1.0, 1.0]:
		for y: float in [-1.0, 1.0]:
			_disc("steel", Vector3(x * w, cy + y * h, z), 0.009, 0.01, 6, col("#c3c6c4"))


## 땅에 박은 기둥과 그 위의 함. cy = 함 가운데 높이.
func _post_box(size: Vector3, cy: float, color: Color, top := 0.0) -> void:
	box("steel", Vector3(0.24, 0.03, 0.22), at(0, 0.015, 0), col("#5a5f61"), 0.006)
	for x: float in [-0.09, 0.09]:
		for z: float in [-0.08, 0.08]:
			lathe("steel", [[0.014, 0.03], [0.014, 0.045], [0.008, 0.05]], 6, at(x, 0, z), col("#a9adab"))
	box("steel", Vector3(0.06, cy + top, 0.06), at(0, (cy + top) * 0.5, 0.05), col("#767c7e"), 0.008)
	box("paint", size, at(0, cy, -0.03), color, 0.014)
	# 앞문: 살짝 튀어나온 판과 옆 경첩
	box("paint", Vector3(size.x - 0.03, size.y - 0.03, 0.012), at(0, cy, -0.03 - size.z * 0.5 - 0.005), color.lightened(0.07), 0.005)
	for y: float in [-0.3, 0.3]:
		rod("steel", Vector3(size.x * 0.5 - 0.004, cy + size.y * y - 0.025, -0.03 - size.z * 0.5), Vector3(size.x * 0.5 - 0.004, cy + size.y * y + 0.025, -0.03 - size.z * 0.5), 0.009, 0.009, 6, col("#6a6f70"))
	# 전선: 함 아래에서 기둥을 따라 땅으로
	var low := cy - size.y * 0.5
	strap("paint", [Vector3(-0.06, low + 0.01, -0.02), Vector3(-0.065, low - 0.07, -0.01), Vector3(-0.05, low - 0.2, 0.03), Vector3(-0.045, 0.25, 0.035), Vector3(-0.05, 0.02, 0.02)], 0.012, 0.012, Vector3.RIGHT, col("#26282a"), 6)
	lathe("steel", [[0.02, low - 0.025], [0.02, low]], 8, at(-0.06, 0, -0.02), col("#b2b5b2"))
	for y: float in [0.3, 0.6]:
		if y < low - 0.2:
			box("steel", Vector3(0.09, 0.02, 0.085), at(-0.012, y, 0.046), col("#9aa09f"))


# ---------------------------------------------------------------- 스위치: 레버 축 (0, 1.04, -0.115), 등 (0, 1.215, -0.112)

func _switch() -> void:
	_post_box(Vector3(0.27, 0.42, 0.14), 1.07, col("#87908f"))
	var z := -0.117
	box("paint", Vector3(0.15, 0.24, 0.01), at(0, 1.04, z), col("#d0a132"), 0.004)  # 노란 바탕판
	box("steel", Vector3(0.05, 0.19, 0.012), at(0, 1.04, z - 0.002), col("#17191a"), 0.003)  # 레버 홈
	for x: float in [-0.034, 0.034]:  # 축을 잡는 귀
		box("steel", Vector3(0.012, 0.05, 0.035), at(x, 1.04, z - 0.018), col("#8f9594"), 0.004)
	# 켬 = 막대, 끔 = 고리(글자 없이 어느 나라나 같은 기호)
	box("paint", Vector3(0.008, 0.032, 0.004), at(0.055, 1.125, z - 0.006), col("#1d1e1e"))
	var ring: Array = []
	for i in 13:
		var a := TAU * i / 12.0
		ring.append(Vector3(0.055 + cos(a) * 0.012, 0.955 + sin(a) * 0.015, z - 0.007))
	strap("paint", ring, 0.003, 0.002, Vector3.BACK, col("#1d1e1e"))
	_disc("steel", Vector3(0, 1.215, z), 0.026, 0.012, 12, col("#3a3d3e"))
	_screws(0.113, 0.185, 1.07, z + 0.002)


## 스위치 레버. 원점 = 축(X), 위로 뻗은 모습. X축으로 -38°(켬)~-142°(끔) 돌린다.
func _lever() -> void:
	rod("steel", Vector3(-0.036, 0, 0), Vector3(0.036, 0, 0), 0.011, 0.011, 8, col("#c0c4c2"))
	box("steel", Vector3(0.022, 0.1, 0.014), at(0, 0.05, 0), col("#a7acab"), 0.004)
	lathe("gloss", [[0.012, 0.085], [0.019, 0.095], [0.021, 0.135], [0.017, 0.165], [0.008, 0.174]], 10, at(0, 0, 0), col("#b3261d"))


# ---------------------------------------------------------------- 타이머: 바늘 축 (0, 1.09, -0.137), 등 (0.1, 0.9, -0.112)

func _timer() -> void:
	_post_box(Vector3(0.3, 0.48, 0.14), 1.05, col("#6f7f76"))
	var z := -0.117
	var c := Vector3(0, 1.09, z)
	_disc("steel", c + Vector3(0, 0, -0.012), 0.128, 0.018, 24, col("#3b3f40"))
	_disc("gloss", c + Vector3(0, 0, -0.014), 0.116, 0.008, 24, col(PALE))
	# 하루 고리: 아래 반은 밤(짙은 파랑), 위 반은 낮(노랑). 바늘이 한 바퀴 = 하루
	for i in 24:
		var a := TAU * (i + 0.5) / 24.0
		var day := i >= 6 and i < 18
		var b := Basis(Vector3.BACK, -a)
		box("gloss", Vector3(0.0245, 0.018, 0.003), Transform3D(b, c + Vector3(0, 0, -0.0155) + b * Vector3(0, -0.103, 0)), col("#dcaa35") if day else col("#2e4668"))
		if i % 2 == 0:
			var a2 := TAU * i / 24.0
			var b2 := Basis(Vector3.BACK, -a2)
			box("paint", Vector3(0.004 if i % 6 else 0.008, 0.013, 0.003), Transform3D(b2, c + Vector3(0, 0, -0.0155) + b2 * Vector3(0, -0.084, 0)), col("#1b1c1c"))
	# 해와 달 표시
	_disc("gloss", c + Vector3(0, 0.055, -0.017), 0.013, 0.003, 10, col("#d28a1e"))
	_disc("gloss", c + Vector3(0, -0.055, -0.017), 0.013, 0.003, 10, col("#2e4668"))
	_disc("gloss", c + Vector3(-0.006, -0.051, -0.018), 0.011, 0.002, 10, col(PALE))
	# 켜는 때·끄는 때를 맞추는 손잡이 둘
	for x: float in [-0.09, -0.015]:
		_disc("steel", Vector3(x, 0.895, z - 0.004), 0.029, 0.01, 12, col("#c9ccc8"))
		_disc("paint", Vector3(x, 0.895, z - 0.026), 0.021, 0.024, 10, col("#222425"))
		box("paint", Vector3(0.005, 0.018, 0.003), at(x, 0.903, z - 0.027), col("#e6e2d2") if x < -0.05 else col("#c05a2a"))
	_disc("steel", Vector3(0.1, 0.895, z), 0.026, 0.012, 12, col("#3a3d3e"))
	_screws(0.13, 0.215, 1.05, z + 0.002)


## 타이머 바늘. 원점 = 축(Z), 아래(자정)를 가리킨 모습이 0. 시각 t(0~1)에 Z축으로 +360°×t(앞에서 보아 시계 방향).
func _hand() -> void:
	_disc("paint", Vector3(0, 0, -0.006), 0.012, 0.01, 10, col("#8c1f18"))
	tri("paint", [Vector3(-0.006, 0.02, -0.004), Vector3(0.006, 0.02, -0.004), Vector3(0, -0.092, -0.004)], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [col("#a82a20"), col("#a82a20"), col("#a82a20")])


# ---------------------------------------------------------------- 전력 분배기: 줄마다 레버·등, 위에서부터 1·2·3순위

const ROWS := [1.19, 0.87, 0.55]

func _splitter() -> void:
	var body := col("#5f6f78")
	for x: float in [-0.3, 0.3]:
		box("steel", Vector3(0.05, 0.12, 0.3), at(x, 0.06, 0), col("#3a3f42"), 0.006)
	box("paint", Vector3(0.72, 1.32, 0.3), at(0, 0.76, 0.02), body, 0.02)
	box("steel", Vector3(0.78, 0.04, 0.38), at(0, 1.44, 0.0, turn(4, 0, 0)), col("#4b5558"), 0.008)  # 비 막는 지붕
	var z := -0.135
	for i in 3:
		var y: float = ROWS[i]
		box("paint", Vector3(0.62, 0.27, 0.014), at(0, y, z), body.lightened(0.1), 0.005)
		box("steel", Vector3(0.1, 0.17, 0.012), at(0.02, y, z - 0.008), col("#1a1c1d"), 0.004)
		for x: float in [-0.012, 0.052]:
			box("steel", Vector3(0.01, 0.04, 0.03), at(x, y, z - 0.022), col("#8f9594"))
		for d in i + 1:  # 순위 점
			_disc("paint", Vector3(-0.245 + 0.05 * d, y + 0.045, z - 0.011), 0.017, 0.005, 10, col("#e8e2cc"))
		box("paint", Vector3(0.14, 0.018, 0.004), at(-0.195, y - 0.03, z - 0.009), [col("#4f9d57"), col("#d2a233"), col("#b8482f")][i])
		_disc("steel", Vector3(0.22, y, z - 0.01), 0.032, 0.012, 12, col("#3a3d3e"))
		for x: float in [-0.29, 0.29]:
			_disc("steel", Vector3(x, y + 0.115, z - 0.01), 0.009, 0.006, 6, col("#c3c6c4"))
	# 위로 들어오는 굵은 선과 옆으로 나가는 가는 선 셋
	lathe("steel", [[0.045, 1.45], [0.045, 1.5], [0.03, 1.51]], 10, at(-0.2, 0, 0.05), col("#a9adab"))
	strap("paint", [Vector3(-0.2, 1.48, 0.05), Vector3(-0.2, 1.56, 0.06), Vector3(-0.2, 1.6, 0.13), Vector3(-0.2, 1.5, 0.19), Vector3(-0.2, 0.9, 0.195), Vector3(-0.2, 0.02, 0.195)], 0.022, 0.022, Vector3.RIGHT, col("#26282a"), 6)
	for i in 3:
		var y: float = ROWS[i]
		rod("steel", Vector3(0.355, y, 0.03), Vector3(0.385, y, 0.03), 0.024, 0.024, 8, col("#b2b5b2"))
		strap("paint", [Vector3(0.38, y, 0.03), Vector3(0.42, y - 0.02, 0.03), Vector3(0.44, y - 0.1, 0.03), Vector3(0.435, 0.02, 0.03 + 0.03 * (i - 1))], 0.011, 0.011, Vector3.BACK, [col("#3c6b45"), col("#8d702c"), col("#7e3524")][i], 6)


## 분배기의 줄마다 놓는 작은 레버. 원점 = 축(X). 자리 (0.02, 줄 높이, -0.16).
func _toggle() -> void:
	rod("steel", Vector3(-0.034, 0, 0), Vector3(0.034, 0, 0), 0.009, 0.009, 8, col("#c0c4c2"))
	box("gloss", Vector3(0.036, 0.075, 0.018), at(0, 0.04, 0), col("#1f2122"), 0.007)
	box("gloss", Vector3(0.037, 0.02, 0.019), at(0, 0.068, 0), col("#d8d2bd"), 0.006)


# ---------------------------------------------------------------- 배터리 계기: 바늘 축 (0, 1.03, -0.139), 등 (0, 0.87, -0.112)

func _gauge() -> void:
	_post_box(Vector3(0.32, 0.44, 0.14), 1.05, col("#4d5a66"))
	var z := -0.117
	var c := Vector3(0, 1.03, z)
	# 부채꼴 눈금판: 왼쪽 빨강(빈 배터리)에서 오른쪽 초록(가득)
	var pale := col("#e4e1d3")
	var arc := PackedVector3Array()
	for i in 21:
		var a := PI * (i / 20.0) * 1.12 - PI * 0.06
		arc.append(c + Vector3(cos(a) * 0.142, sin(a) * 0.142, -0.014))
	arc.append(c + Vector3(0, -0.045, -0.014))
	var mid := c + Vector3(0, 0.03, -0.014)
	for i in arc.size():
		var a := arc[i]
		var b := arc[(i + 1) % arc.size()]
		tri("gloss", [mid, a, b], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [pale, pale, pale])
		quad("gloss", a, b, b + Vector3(0, 0, 0.018), a + Vector3(0, 0, 0.018), (a + b) * 0.5 - mid, pale)
	for i in 10:
		var a0 := PI - PI * i / 10.0 - 0.015
		var a1 := PI - PI * (i + 1) / 10.0 + 0.015
		var tone := col("#b23524") if i < 3 else col("#d7a52f") if i < 6 else col("#4c9a52")
		var p := func(a: float, r: float) -> Vector3: return c + Vector3(-cos(a) * r, sin(a) * r, -0.0165)
		quad("gloss", p.call(a0, 0.098), p.call(a1, 0.098), p.call(a1, 0.128), p.call(a0, 0.128), Vector3.FORWARD, tone)
	# 배터리 그림
	box("paint", Vector3(0.05, 0.024, 0.003), at(0, 1.083, z - 0.0155), col("#26282a"))
	box("paint", Vector3(0.006, 0.012, 0.003), at(-0.028, 1.083, z - 0.0155), col("#26282a"))
	box("paint", Vector3(0.026, 0.014, 0.003), at(0.009, 1.083, z - 0.0165), col("#4c9a52"))
	_disc("steel", Vector3(0, 0.885, z), 0.026, 0.012, 12, col("#3a3d3e"))
	for x: float in [-0.09, 0.09]:  # 켜는 양·끄는 양을 맞추는 손잡이
		_disc("steel", Vector3(x, 0.895, z - 0.004), 0.029, 0.01, 12, col("#c9ccc8"))
		_disc("paint", Vector3(x, 0.895, z - 0.026), 0.021, 0.024, 10, col("#4c9a52") if x < 0.0 else col("#b23524"))
	_screws(0.14, 0.2, 1.05, z + 0.002)


## 계기 바늘. 원점 = 축(Z), 위(절반)를 가리킨 모습이 0. 양 r(0~1)에 Z축으로 (0.5 - r) × -180°(앞에서 보아 왼쪽이 0).
func _needle() -> void:
	_disc("paint", Vector3(0, 0, -0.008), 0.014, 0.012, 10, col("#1d1f20"))
	tri("paint", [Vector3(-0.006, -0.02, -0.005), Vector3(0.006, -0.02, -0.005), Vector3(0, 0.116, -0.005)], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [col("#1d1f20"), col("#1d1f20"), col("#1d1f20")])


## 켜는 양·끄는 양을 가리키는 세모 표지(눈금 바깥에서 안쪽을 봄). 바늘과 같은 축·각도.
func _mark() -> void:
	var c := col("#f0ede0")
	tri("tier", [Vector3(-0.011, 0.142, -0.005), Vector3(0.011, 0.142, -0.005), Vector3(0, 0.12, -0.005)], [Vector3.FORWARD, Vector3.FORWARD, Vector3.FORWARD], [c, c, c])


## 상태 등 알(모든 장치가 함께 씀). 원점 = 붙는 면, -Z로 볼록. 재질 tier 면을 빛나는 색으로 바꿔 끼운다.
func _lamp() -> void:
	var rings: Array = []
	for e: Array in [[0.0, 0.02], [0.008, 0.019], [0.015, 0.014], [0.019, 0.006]]:
		rings.append(circle(e[1], 12, at(0, 0, -e[0])))
	loft("tier", rings, col("#e8e8e0"), false, true)
