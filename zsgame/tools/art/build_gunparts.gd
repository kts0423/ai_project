## 총 부착물·석궁·볼트 모델을 만든다(개발용). 모두 이 도구가 조립한 자체 제작 모양이고, 겉에는 이미 있는 CC0 사진 재질을 쓴다.
## 실행: godot --headless --path . -s res://tools/art/build_gunparts.gd [-- id …]
## 결과: 부착물과 석궁 조각은 assets/models/gunparts/<id>.res, 손에 드는 완성품은 assets/models/held/<id>.res. 좌표: -Z = 총구 쪽, +Y = 위.
## 부착물 원점 = 붙는 자리(총마다의 자리는 MOUNTS). mag_*와 석궁 조각은 총과 같은 원점(오른손 쥐는 곳)이라 겹쳐 놓기만 하면 된다.
extends "res://tools/art/mesh_kit.gd"

const OUT := "res://assets/models/gunparts/"
const HELD := "res://assets/models/held/"
const BLACK := "#4a4e52"
const DARK := "#33363a"
const BOW_STEPS := 8  # 석궁 활대가 휘는 단계(CrossbowView.STEPS와 같게)
## 총마다 부착물을 놓는 자리와 배율(총 메시의 총구·윗면을 재서 정함)
const MOUNTS := {
	"pistol": {"suppressor": [0.0, 0.0615, -0.196, 0.72], "sight_reddot": [0.0, 0.072, -0.02, 0.62]},
	"smg": {"suppressor": [0.0, 0.07, -0.398, 0.9], "sight_reddot": [0.0, 0.086, -0.09, 0.85], "sight_scope": [0.0, 0.086, -0.07, 0.85]},
	"rifle": {"suppressor": [0.0, 0.0925, -0.945, 1.0], "sight_reddot": [0.0, 0.103, -0.1, 0.85], "sight_scope": [0.0, 0.103, -0.1, 1.0]},
	"sniper_rifle": {"suppressor": [0.0, 0.0925, -0.945, 1.0]},
	"shotgun": {"sight_reddot": [0.0, 0.088, -0.15, 0.85]},
	"crossbow": {"sight_reddot": [0.0, 0.082, -0.06, 0.85], "sight_scope": [0.0, 0.082, -0.05, 1.0]},
}


func _init() -> void:
	var only := OS.get_cmdline_user_args()
	var jobs := {
		"suppressor": _suppressor, "sight_reddot": _reddot, "sight_scope": _scope, "mag_pistol": _mag_pistol, "mag_smg": _mag_smg, "mag_rifle": _mag_rifle, "mag_shotgun": _mag_shotgun,
		"crossbow_body": _body, "shell": _shell,
	}
	for i in BOW_STEPS + 1:
		jobs["crossbow_bow_%d" % i] = _prod.bind(float(i) / BOW_STEPS)
	var held := {"crossbow": _crossbow, "bolt_wood": _bolt.bind(false), "bolt_iron": _bolt.bind(true), "pistol_magazine": _pistol_magazine}
	var k := 300
	for group: Array in [[jobs, OUT], [held, HELD]]:
		for id: String in group[0]:
			k += 1
			if only.is_empty() or only.has(id):
				begin(k)
				(group[0][id] as Callable).call()
				finish(group[1] + id + ".res")
	quit()


## 축이 Z인 도는 모양. rows = [[반지름, z], …]
func _tube(mat: String, rows: Array, sides: int, c: Vector3, color: Variant, caps := true) -> void:
	var rings: Array = []
	for e: Array in rows:
		rings.append(circle(e[0], sides, at(c.x, c.y, c.z + e[1])))
	loft(mat, rings, color, caps, caps)


# ---------------------------------------------------------------- 부착물

## 소음기: 길이 0.19, 반지름 0.019. 원점 = 총구에 끼우는 뒤끝의 가운데, 새 총구 = (0, 0, -0.19) × 배율.
func _suppressor() -> void:
	var c := col(BLACK)
	var rows: Array = [[0.0125, 0.012], [0.0145, 0.01], [0.0145, -0.006], [0.0185, -0.012], [0.0195, -0.016]]
	for i in 4:  # 식히는 홈
		var z := -0.03 - 0.016 * i
		rows.append_array([[0.0195, z], [0.0178, z - 0.0015], [0.0178, z - 0.0045], [0.0195, z - 0.006]])
	rows.append_array([[0.0195, -0.176], [0.0175, -0.187], [0.016, -0.19], [0.007, -0.19], [0.0055, -0.17]])
	_tube("gunmetal", rows, 12, Vector3.ZERO, func(r: int, _i: int) -> Color:
		return col("#17191b") if r >= rows.size() - 2 else c.darkened(0.25) if r > 4 and r < 21 and (r - 5) % 4 in [0, 1, 2] else c)
	for i in 8:  # 뒤쪽 손잡이 줄무늬
		var a := TAU * i / 8.0
		box("gunmetal", Vector3(0.0035, 0.0022, 0.014), at(cos(a) * 0.0147, sin(a) * 0.0147, 0.001, Basis(Vector3.BACK, a - PI * 0.5)), c.lightened(0.08))


## 받침: 총 윗면을 무는 클램프.
func _clamp(length: float, z: float, c: Color) -> void:
	box("gunmetal", Vector3(0.026, 0.01, length), at(0, 0.004, z), c, 0.002)
	for x: float in [-0.0135, 0.0135]:
		box("gunmetal", Vector3(0.004, 0.014, length * 0.92), at(x, 0.001, z), c.darkened(0.15), 0.0015)
	for k: float in [-0.3, 0.3]:
		rod("steel", Vector3(0.015, 0.002, z + length * k), Vector3(0.0195, 0.002, z + length * k), 0.0045, 0.0045, 8, col("#a7aba9"))


## 점 조준경: 열린 네모 창. 보는 가운데 높이 0.036. 붉은 점은 화면 가운데에 게임이 그린다.
func _reddot() -> void:
	var c := col(BLACK)
	_clamp(0.056, 0.0, c)
	box("gunmetal", Vector3(0.032, 0.012, 0.052), at(0, 0.0125, 0), c, 0.003)
	# 창틀: 속이 빈 둥근 네모
	var rings: Array = []
	for e: Array in [[0.0195, 0.0195, -0.02], [0.0205, 0.0205, -0.017], [0.0205, 0.0205, 0.004], [0.0185, 0.0185, 0.007], [0.0165, 0.0165, 0.005], [0.0165, 0.0165, -0.018], [0.0195, 0.0195, -0.02]]:
		rings.append(squircle(e[0], e[1], 4.0, 20, at(0, 0.0365, e[2])))
	loft("gunmetal", rings, func(r: int, _i: int) -> Color: return col("#26282b") if r in [4] else c, false, false)
	box("gunmetal", Vector3(0.026, 0.012, 0.022), at(0, 0.0195, 0.016), c.darkened(0.1), 0.003)  # 전지 칸
	rod("steel", Vector3(0.0165, 0.0135, 0.008), Vector3(0.0215, 0.0135, 0.008), 0.0065, 0.006, 10, col("#8a8f8f"))
	box("gloss", Vector3(0.008, 0.002, 0.004), at(0, 0.026, 0.018), col("#b3261d"))


## 3배 조준경. 보는 축 높이 0.034, 눈 쪽 끝 z +0.085.
func _scope() -> void:
	var c := col(DARK)
	for z: float in [-0.036, 0.034]:
		_clamp(0.018, z, c)
		_tube("gunmetal", [[0.0165, -0.007], [0.0175, -0.006], [0.0175, 0.006], [0.0165, 0.007]], 14, Vector3(0, 0.034, z), c.lightened(0.08))
		box("gunmetal", Vector3(0.016, 0.014, 0.014), at(0, 0.014, z), c.lightened(0.05), 0.002)
	_tube("gunmetal", [[0.0155, -0.098], [0.0215, -0.1], [0.0225, -0.098], [0.0225, -0.066], [0.0145, -0.046], [0.0145, 0.044], [0.0195, 0.058], [0.0205, 0.062], [0.0205, 0.083], [0.0195, 0.086], [0.0145, 0.084]], 18, Vector3(0, 0.034, 0),
		func(r: int, _i: int) -> Color: return c.lightened(0.06) if r in [2, 7] else c)
	for z: float in [-0.0985, 0.0845]:
		var s := -1.0 if z < 0.0 else 1.0
		rod("gloss", Vector3(0, 0.034, z), Vector3(0, 0.034, z + s * 0.001), 0.0165, 0.016, 16, col("#243c58") if s < 0.0 else col("#1c2430"))
	# 위·옆 조절 손잡이
	rod("gunmetal", Vector3(0, 0.046, 0), Vector3(0, 0.0605, 0), 0.0085, 0.008, 10, c.lightened(0.1))
	rod("gunmetal", Vector3(0.012, 0.034, 0), Vector3(0.0265, 0.034, 0), 0.0085, 0.008, 10, c.lightened(0.1))
	for i in 8:
		var a := TAU * i / 8.0
		box("gunmetal", Vector3(0.0035, 0.004, 0.005), at(cos(a) * 0.0212, 0.034 + sin(a) * 0.0212, 0.072, Basis(Vector3.BACK, a - PI * 0.5)), c.darkened(0.2))


## 권총 큰 탄창: 손잡이 밑으로 5cm 더 나온다.
func _mag_pistol() -> void:
	var tilt := turn(-14, 0, 0)
	box("gunmetal", Vector3(0.022, 0.062, 0.036), at(0, -0.074, 0.006, tilt), col(BLACK), 0.004)
	box("gunmetal", Vector3(0.026, 0.009, 0.042), at(0, -0.105, 0.0135, tilt), col(DARK), 0.003)
	box("gunmetal", Vector3(0.025, 0.008, 0.04), at(0, -0.054, 0.001, tilt), col(DARK), 0.003)


## 권총 탄창: 손잡이 안에 들어 있다가 재장전할 때 왼손에 들려 나온다. 바닥판만 밖으로 보인다.
func _pistol_magazine() -> void:
	var tilt := turn(-14, 0, 0)
	var place := Transform3D(tilt, Vector3(0, -0.054, 0.001))
	box("gunmetal", Vector3(0.017, 0.094, 0.026), place * at(0, 0.047, 0), col(BLACK), 0.003)
	box("gunmetal", Vector3(0.021, 0.007, 0.034), place * at(0, -0.002, 0), col(DARK), 0.0025)
	for i in 4:  # 남은 탄이 보이는 구멍
		box("steel", Vector3(0.0174, 0.003, 0.003), place * at(0, 0.02 + 0.014 * i, 0.004), col("#a8843c"))
	rod("steel", place * Vector3(0, 0.097, 0.009), place * Vector3(0, 0.097, -0.007), 0.0046, 0.0046, 8, col("#b08a3e"))
	rod("steel", place * Vector3(0, 0.097, -0.007), place * Vector3(0, 0.0965, -0.0135), 0.0045, 0.0018, 8, col("#8a5b3a"))


## 산탄 한 발. 왼손이 집어 총 밑으로 밀어 넣는다. 총과 같은 원점(집는 손 모양이 계산된 자리).
func _shell() -> void:
	var c := Vector3(0, 0.013, -0.113)
	_tube("paint", [[0.0088, 0.018], [0.009, 0.016], [0.009, -0.029], [0.0082, -0.031], [0.004, -0.0295]], 12, c, col("#9c2a22"))
	_tube("steel", [[0.0102, 0.031], [0.0102, 0.0285], [0.0092, 0.028], [0.0092, 0.0165]], 12, c, col("#b8923f"))


## 기관단총 큰 탄창: 있던 탄창 밑에 이어 붙인 통.
func _mag_smg() -> void:
	box("gunmetal", Vector3(0.028, 0.022, 0.05), at(0, -0.128, -0.1335), col(DARK), 0.004)
	box("gunmetal", Vector3(0.022, 0.1, 0.044), at(0, -0.182, -0.1355, turn(2.2, 0, 0)), col(BLACK), 0.004)
	for z: float in [-0.012, 0.012]:  # 눌러 만든 골
		for x: float in [-0.0112, 0.0112]:
			box("gunmetal", Vector3(0.0018, 0.078, 0.005), Transform3D(turn(2.2, 0, 0), Vector3(x, -0.182, -0.1355)) * at(0, 0, z), col(BLACK, 0.12))
	box("gunmetal", Vector3(0.027, 0.009, 0.05), at(0, -0.233, -0.1375, turn(2.2, 0, 0)), col(DARK), 0.003)


## 소총 큰 탄창: 몸통 밑으로 휘어 나온 10발들이.
func _mag_rifle() -> void:
	var rings: Array = []
	for i in 7:
		var t := i / 6.0
		var a := t * 0.42
		rings.append(squircle(0.0125, 0.032, 7.0, 12, Transform3D(Basis(Vector3.RIGHT, PI * 0.5 + a), Vector3(0, 0.012 - t * 0.108, -0.145 - 0.024 * t * t))))
	loft("gunmetal", rings, col(BLACK))
	box("gunmetal", Vector3(0.03, 0.009, 0.07), at(0, -0.1, -0.17, turn(24, 0, 0)), col(DARK), 0.003)
	for x: float in [-0.0128, 0.0128]:
		for z: float in [-0.012, 0.01]:
			strap("gunmetal", [Vector3(x, -0.012, -0.146 + z), Vector3(x, -0.05, -0.151 + z), Vector3(x, -0.085, -0.163 + z)], 0.0028, 0.0012, Vector3.RIGHT, col(BLACK, 0.12))


## 산탄총 긴 탄창관: 총열 밑 관 끝에 끼워 총구까지 잇는다.
func _mag_shotgun() -> void:
	_tube("gunmetal", [[0.0135, -0.655], [0.0155, -0.65], [0.0155, -0.6], [0.0165, -0.595], [0.0165, -0.57]], 12, Vector3(0, 0.046, 0), col(BLACK))
	for x: float in [-1.0, 1.0]:
		box("gunmetal", Vector3(0.004, 0.036, 0.016), at(x * 0.0165, 0.064, -0.622), col(DARK), 0.001)
	box("gunmetal", Vector3(0.036, 0.004, 0.016), at(0, 0.0835, -0.622), col(DARK), 0.001)


# ---------------------------------------------------------------- 석궁

const RAIL := 0.066  # 볼트가 놓이는 홈의 높이
const HUB := Vector3(0, 0.05, -0.4)  # 활이 물리는 곳

## 석궁 몸통: 쇠 각관에 나무 앞손잡이, 감은 손잡이, 관 개머리판, 발걸이.
func _body() -> void:
	var tube := col("#56636a")
	var wood := col("#8a6a48")
	box("paint", Vector3(0.032, 0.036, 0.56), at(0, 0.043, -0.13), tube, 0.005)
	# 볼트 홈: 두 줄 레일
	for x: float in [-0.0085, 0.0085]:
		box("steel", Vector3(0.007, 0.008, 0.43), at(x, RAIL - 0.002, -0.195), col("#a3a8a7"), 0.002)
	# 앞손잡이
	var fore: Array = []
	for e: Array in [[-0.36, 0.019, 0.018], [-0.345, 0.023, 0.023], [-0.27, 0.025, 0.026], [-0.19, 0.024, 0.025], [-0.17, 0.02, 0.02]]:
		fore.append(squircle(e[1], e[2], 3.0, 12, at(0, 0.02, e[0])))
	loft("board", fore, wood)
	for i in 3:
		box("board", Vector3(0.052, 0.004, 0.006), at(0, 0.004 - 0.0, -0.3 + 0.03 * i), wood.darkened(0.35), 0.001)
	# 손잡이(천으로 감음)와 방아쇠울
	var grip: Array = []
	for i in 9:
		var t := i / 8.0
		var r := 0.0165 + (0.0012 if i % 2 else -0.0006)
		grip.append(squircle(r * 0.86, r * 1.3, 2.4, 10, Transform3D(turn(-90 + 16, 0, 0), Vector3(0, 0.028 - t * 0.095, 0.012 + t * 0.027))))
	loft("cloth", grip, col("#3b3530"))
	strap("steel", [Vector3(0, 0.026, -0.075), Vector3(0, 0.0, -0.074), Vector3(0, -0.012, -0.055), Vector3(0, -0.012, -0.025), Vector3(0, 0.002, -0.006)], 0.007, 0.0016, Vector3.BACK, col("#6d7375"))
	strap("steel", [Vector3(0, 0.024, -0.036), Vector3(0, 0.008, -0.034), Vector3(0, -0.004, -0.042)], 0.004, 0.002, Vector3.BACK, col("#b0b4b2"))
	# 시위를 무는 걸쇠 뭉치
	box("paint", Vector3(0.042, 0.03, 0.085), at(0, 0.069, 0.01), tube.darkened(0.3), 0.006)
	box("steel", Vector3(0.026, 0.012, 0.018), at(0, 0.075, -0.036), col("#a3a8a7"), 0.003)
	# 가늠쇠
	box("steel", Vector3(0.026, 0.014, 0.004), at(0, 0.091, 0.034), col("#3a3f41"), 0.001)
	box("steel", Vector3(0.003, 0.008, 0.005), at(0.006, 0.101, 0.034), col("#3a3f41"))
	box("steel", Vector3(0.003, 0.008, 0.005), at(-0.006, 0.101, 0.034), col("#3a3f41"))
	# 개머리판: 관 둘과 어깨받침
	for y: float in [0.052, 0.006]:
		rod("steel", Vector3(0, 0.044, 0.13) if y > 0.03 else Vector3(0, 0.03, 0.12), Vector3(0, y - 0.004, 0.31), 0.0095, 0.0095, 8, col("#7d8486"))
	var butt: Array = []
	for e: Array in [[0.3, 0.016, 0.055], [0.312, 0.021, 0.062], [0.328, 0.021, 0.062], [0.336, 0.017, 0.056]]:
		butt.append(squircle(e[1], e[2], 3.2, 12, at(0, 0.022, e[0])))
	loft("cloth", butt, col("#2f2b29"))
	strap("cloth", [Vector3(0, 0.063, 0.17), Vector3(0, 0.066, 0.2), Vector3(0, 0.0655, 0.25), Vector3(0, 0.062, 0.275)], 0.017, 0.011, Vector3.UP, col("#6b5a44"), 8)  # 뺨 받침
	# 활을 무는 앞머리와 발걸이
	box("paint", Vector3(0.05, 0.046, 0.05), at(0, 0.046, -0.402), tube.darkened(0.25), 0.007)
	for x: float in [-0.014, 0.014]:
		lathe("steel", [[0.0065, 0.069], [0.0065, 0.073], [0.004, 0.076]], 6, at(x, 0, -0.4), col("#c3c6c4"))
	strap("steel", [Vector3(-0.02, 0.036, -0.415), Vector3(-0.044, 0.034, -0.45), Vector3(-0.045, 0.034, -0.5), Vector3(-0.026, 0.034, -0.524), Vector3(0.026, 0.034, -0.524), Vector3(0.045, 0.034, -0.5), Vector3(0.044, 0.034, -0.45), Vector3(0.02, 0.036, -0.415)], 0.0048, 0.0048, Vector3.UP, col("#7d8486"), 6)


## 휜 정도 k의 활대 한쪽 가운데 줄. t = 뿌리(0) → 끝(1). 놓으면 앞으로 살짝, 당기면 뒤로 휜다.
static func _limb(t: float, k: float) -> Vector3:
	var a := lerpf(0.05, 0.16, k)
	var b := lerpf(0.42, 0.95, k) - a
	var l := 0.3
	return HUB + Vector3((sin(a + b * t) - sin(a)) / b * l, 0.0, (cos(a) - cos(a + b * t)) / b * l)


## 시위가 걸리는 곳의 z(가운데). 놓았을 때와 다 당겼을 때.
static func string_z(k: float) -> float:
	return lerpf(-0.305, -0.034, k)


## 활대·도르래 바퀴·시위. k: 0 = 놓음, 1 = 걸쇠에 걸림.
func _prod(k: float) -> void:
	var green := col("#5d6b45")
	for s: float in [-1.0, 1.0]:
		for layer in 2:  # 겹판: 뿌리 쪽이 두 겹
			var pts: Array = []
			var n := 8 if layer == 0 else 5
			for i in n:
				var p := _limb(i / 7.0, k)
				pts.append(Vector3(p.x * s, p.y, p.z - 0.0062 * layer))
			strap("paint", pts, 0.016 if layer == 0 else 0.0135, 0.0032, Vector3.BACK, green if layer == 0 else green.darkened(0.3), 4)
		var tip := _limb(1.0, k)
		tip.x *= s
		# 바퀴: 축 = Y
		rod("steel", tip + Vector3(0, -0.018, 0), tip + Vector3(0, 0.018, 0), 0.004, 0.004, 6, col("#c3c6c4"))
		lathe("steel", [[0.017, -0.0045], [0.018, -0.0035], [0.0145, 0.0], [0.018, 0.0035], [0.017, 0.0045]], 14, at(tip.x, tip.y + 0.0135, tip.z), col("#3c4044"))
		lathe("steel", [[0.017, -0.0045], [0.018, -0.0035], [0.0145, 0.0], [0.018, 0.0035], [0.017, 0.0045]], 14, at(tip.x, tip.y - 0.0135, tip.z), col("#3c4044"))
		# 시위: 바퀴 바깥에서 가운데로, 아래 줄은 반대쪽 뿌리로
		var from := tip + Vector3(s * 0.006, 0.0135, 0.014)
		var mid := Vector3(s * 0.012, RAIL + 0.006, string_z(k))
		strap("cloth", [from, mid], 0.0021, 0.0021, Vector3.UP, col("#c9c2ae"), 5)
		strap("cloth", [tip + Vector3(-s * 0.012, -0.0135, 0.01), HUB + Vector3(s * 0.03, -0.012, -0.006)], 0.0018, 0.0018, Vector3.UP, col("#3a3733"), 4)
	strap("cloth", [Vector3(-0.0125, RAIL + 0.006, string_z(k)), Vector3(0, RAIL + 0.006, string_z(k)), Vector3(0.0125, RAIL + 0.006, string_z(k))], 0.0032, 0.0032, Vector3.UP, col("#5a2a22"), 6)


func _crossbow() -> void:
	_body()
	_prod(0.0)


## 볼트. 화살과 같은 좌표: 원점 = 시위에 닿는 뒤끝, 끝(-Z)까지 0.36.
func _bolt(iron: bool) -> void:
	rod("board" if not iron else "gunmetal", Vector3.ZERO, Vector3(0, 0, -0.315), 0.0048, 0.0048, 7, col("#b89468") if not iron else col("#6a7175"))
	rod("steel", Vector3(0, 0, 0.004), Vector3(0, 0, -0.012), 0.0056, 0.0056, 7, col("#2d2f31"))
	if iron:
		var rows := [[0.0056, -0.306], [0.0056, -0.318], [0.0085, -0.322], [0.0068, -0.338], [0.0012, -0.366]]
		_tube("steel", rows, 4, Vector3.ZERO, col("#c4c9c8"))
	else:
		_tube("steel", [[0.0056, -0.3], [0.0066, -0.306], [0.006, -0.325], [0.0012, -0.358]], 6, Vector3.ZERO, col("#8b8a84"))
	for i in 3:
		var b := Basis(Vector3.BACK, TAU * i / 3.0)
		var c := (col("#c66a25") if i == 0 else col("#d8d2c0")) if not iron else (col("#2f6d8c") if i == 0 else col("#c9cdd0"))
		var p := [Vector3(0, 0.0045, -0.018), Vector3(0, 0.0165, -0.022), Vector3(0, 0.0165, -0.055), Vector3(0, 0.0045, -0.088)]
		quad("leaf", b * p[0], b * p[1], b * p[2], b * p[3], b * Vector3.RIGHT, c)
