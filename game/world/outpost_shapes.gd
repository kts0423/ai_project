## 안전 거점 건물 모양(순수 계산, FacilityShapes가 부름): 상인들의 시장 지붕, 자판기 처마. 형식과 기본 조각은 FacilityShapes와 같다. +Z = 앞면(트인 쪽).
class_name OutpostShapes
extends RefCounted

const T := FacilityShapes.T
const GREEN := Color(0.27, 0.42, 0.3)
const CLOTHS := [Color(0.5, 0.24, 0.18), Color(0.24, 0.36, 0.46), Color(0.55, 0.45, 0.2)]
const GOODS := [Color(0.42, 0.32, 0.22), Color(0.3, 0.36, 0.24), Color(0.5, 0.5, 0.46), Color(0.46, 0.22, 0.16), Color(0.22, 0.32, 0.4)]
const STALLS := [["고물상", -6.0], ["무기상", 0.0], ["요리사", 6.0]]
## 자판기가 서는 순서(shops.json)와 간격
const SHOPS := ["blueprints", "tools", "ammo", "medicine", "resources"]
const GAP := 2.6
## 계산대 높이: 상인의 가슴이 보이게 낮게
const COUNTER := 0.8


static func build(type: String, s: FacilityShapes) -> bool:
	match type:
		"market": _market(s)
		"vending_hall": _vending_hall(s)
		"recycle_stand":
			_shed(s, 5.4, 3.6, 3.1, 2.7, 2)
			IndustryShapes.recycler(s, Vector3(0, 0.03, -0.7), "outpost")
			_lamp(s, 0.0, 2.55, 0.6)
		_: return false
	return true


## 뒤가 높은 외쪽 지붕과 기둥, 뒷벽·옆벽.
static func _shed(s: FacilityShapes, w: float, d: float, front_h: float, back_h: float, posts: int) -> void:
	var zf := d * 0.5
	s.slab_floor(w - 0.1, d - 0.1)
	s.wall(Vector3(0, 0, -zf + T * 0.5), true, w, front_h, [], FacilityShapes.PLASTER)
	for e: float in [-1.0, 1.0]:
		s.wall(Vector3(e * (w * 0.5 - T * 0.5), 0, -d * 0.15), false, d * 0.7 - 2.0 * T, front_h, [], FacilityShapes.PLASTER)
	var run := d + 1.4
	var a := atan2(front_h - back_h, run)
	var b := Basis(Vector3.RIGHT, a)
	var mid := Vector3(0, (front_h + back_h) * 0.5 + 0.12, 0.2)
	s.boxes.append({"size": Vector3(w + 0.8, 0.1, run / cos(a)), "xform": Transform3D(b, mid), "mat": FacilityShapes.METAL, "color": Color.WHITE, "collide": true, "nav": false})
	s.deco(Vector3(w + 0.84, 0.26, 0.08), mid + b * Vector3(0, -0.06, run * 0.5), GREEN, b)
	for i in posts:
		var x := lerpf(-w * 0.5 + 0.2, w * 0.5 - 0.2, i / float(posts - 1))
		s.box(Vector3(0.18, back_h + 0.2, 0.18), Vector3(x, back_h * 0.5, zf - 0.1), FacilityShapes.FRAME)
		s.deco(Vector3(0.12, 0.16, d), Vector3(x, (front_h + back_h) * 0.5 - 0.02, 0), FacilityShapes.FRAMECOL, b)


static func _lamp(s: FacilityShapes, x: float, y: float, z: float) -> void:
	s.nodes.append({"kind": "lamp", "pos": Vector3(x, y, z), "mode": "always", "range": 8.0, "color": "#ffe2b4"})


static func _market(s: FacilityShapes) -> void:
	var w := 20.0
	var d := 8.0
	_shed(s, w, d, 3.5, 3.0, 4)
	var back := -d * 0.5 + T
	for i in STALLS.size():
		var x: float = STALLS[i][1]
		# 계산대: 나무 판과 앞 가림막
		s.box(Vector3(4.4, 0.08, 0.8), Vector3(x, COUNTER - 0.04, 0.6), "planks")
		s.box(Vector3(4.2, COUNTER - 0.08, 0.6), Vector3(x, COUNTER * 0.5 - 0.04, 0.6), FacilityShapes.DETAIL, true, FacilityShapes.WOOD.darkened(0.15))
		s.deco(Vector3(4.24, 0.5, 0.03), Vector3(x, 0.45, 0.93), CLOTHS[i])
		for k in 6:
			s.deco(Vector3(0.08, 0.52, 0.04), Vector3(x - 1.9 + k * 0.76, 0.45, 0.945), CLOTHS[i].darkened(0.25))
		# 간판
		s.deco(Vector3(2.6, 0.56, 0.08), Vector3(x, 2.62, 3.72), CLOTHS[i].darkened(0.2))
		s.nodes.append({"kind": "metro_sign", "pos": Vector3(x, 2.62, 3.78), "text": STALLS[i][0], "size": 0.42, "lit": true})
		_lamp(s, x, 2.86, 1.4)
		# 선반과 물건
		for y: float in [0.5, 1.15, 1.8]:
			s.deco(Vector3(4.4, 0.05, 0.5), Vector3(x, y, back + 0.3), FacilityShapes.WOOD)
			var u := -2.0
			while u < 1.9:
				var gw := s.rng.randf_range(0.22, 0.55)
				var gh := s.rng.randf_range(0.16, 0.44)
				if s.rng.randf() < 0.82:
					s.deco(Vector3(gw, gh, s.rng.randf_range(0.2, 0.36)), Vector3(x + u + gw * 0.5, y + 0.025 + gh * 0.5, back + 0.3), (GOODS[s.rng.randi() % GOODS.size()] as Color).darkened(s.rng.randf() * 0.25), Basis(Vector3.UP, s.rng.randf_range(-0.12, 0.12)))
				u += gw + s.rng.randf_range(0.05, 0.2)
		for e: float in [-1.0, 1.0]:
			s.deco(Vector3(0.07, 2.1, 0.5), Vector3(x + e * 2.2, 1.05, back + 0.3), FacilityShapes.WOOD.darkened(0.2))
		s.boxes.append({"size": Vector3(4.5, 2.1, 0.55), "xform": Transform3D(Basis(), Vector3(x, 1.05, back + 0.3)), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": true, "nav": true, "hidden": true})
	for x: float in [-3.0, 3.0]:  # 칸막이
		s.box(Vector3(0.1, 1.9, 4.4), Vector3(x, 0.95, -1.4), "planks")
	# 계산대 위의 물건: 저울, 총, 냄비
	s.deco(Vector3(0.5, 0.1, 0.36), Vector3(-7.4, COUNTER + 0.05, 0.6), FacilityShapes.FRAMECOL)
	s.deco(Vector3(0.44, 0.03, 0.3), Vector3(-7.4, COUNTER + 0.2, 0.6), Color(0.6, 0.6, 0.58))
	for k in 3:
		s.deco(Vector3(0.8, 0.05, 0.07), Vector3(-1.3 + k * 0.12, COUNTER + 0.03, 0.42 + k * 0.17), FacilityShapes.DARK, Basis(Vector3.UP, 0.12 * k))
	for k in 2:
		s.deco(Vector3(0.34, 0.26, 0.34), Vector3(4.6 + k * 0.5, COUNTER + 0.13, 0.55), Color(0.45, 0.46, 0.47), Basis(Vector3.UP, 0.78 * k))


static func _vending_hall(s: FacilityShapes) -> void:
	var w := 14.4
	var d := 4.4
	_shed(s, w, d, 3.3, 2.85, 4)
	for i in SHOPS.size():
		var at := Vector3((i - (SHOPS.size() - 1) * 0.5) * GAP, 0.03, -d * 0.5 + T + VendingMachine.SIZE.z * 0.5 + 0.06)
		s.nodes.append({"kind": "vending", "pos": at, "shop": SHOPS[i]})
		# 충돌은 자판기가 직접 갖고, 여기서는 길찾기에서만 막는다
		s.boxes.append({"size": VendingMachine.SIZE, "xform": Transform3D(Basis(), at + Vector3.UP * VendingMachine.SIZE.y * 0.5), "mat": FacilityShapes.DETAIL, "color": Color.WHITE, "collide": false, "nav": true, "hidden": true})
	for x: float in [-3.9, 0.0, 3.9]:
		_lamp(s, x, 2.75, 0.9)
