## 건축 부품 정의(data/structures.json)와 부품 모양·연결 지점(소켓).
## 모든 길이는 m. 격자 3m, 벽 높이 3m.
## 부품 기준점: 토대·바닥 = 윗면 가운데, 벽류·계단·가시 = 바닥 가운데, 문 = 경첩 쪽 아래.
extends Node

const DEFAULT_PATH := "res://data/structures.json"
const G := 3.0
const H := 3.0
const T := 0.2
const FLOOR_T := 0.2
const DOOR_W := 1.2
const DOOR_H := 2.2
const STAIR_STEPS := 10
const STAIR_W := 2.2
const CONVEYOR := "conveyor"

var pieces: Dictionary = {}
var tiers: Dictionary = {}
var tier_order: Array = []
var menu: Array = []
## 기계 메뉴(자동화). "conveyor"는 부품이 아니라 기계 사이 연결 도구.
var machine_menu: Array = []
var refund_ratio := 0.5
var repair_cost_ratio := 0.5
var load_errors: PackedStringArray = []


func _ready() -> void:
	if pieces.is_empty():
		load_from_dict(DataFiles.load_dict(DEFAULT_PATH))


func load_from_dict(d: Dictionary) -> bool:
	pieces.clear()
	tiers.clear()
	load_errors = []
	tier_order = d.get("tier_order", [])
	refund_ratio = float(d.get("refund_ratio", 0.5))
	repair_cost_ratio = float(d.get("repair_cost_ratio", 0.5))
	for t: String in d.get("tiers", {}):
		var td: Dictionary = d["tiers"][t]
		tiers[t] = {"name": str(td.get("name", t)), "hp_mult": float(td.get("hp_mult", 1.0)), "color": Color.from_string(str(td.get("color", "#888888")), Color.GRAY), "surface": str(td.get("surface", ""))}
	for t: Variant in tier_order:
		if not tiers.has(t):
			load_errors.append("tier_order에 정의 없는 등급 %s" % t)
	for id: String in d.get("pieces", {}):
		var p: Dictionary = d["pieces"][id]
		var cost: Dictionary = p.get("cost", {})
		var ok := not cost.is_empty() and float(p.get("base_hp", 0)) > 0.0
		if str(p.get("class", "")) == "machine" and not MachineDB.has_machine(id):
			load_errors.append("%s: machines.json에 정의 없음" % id)
			ok = false
		for t: String in cost:
			if not tiers.has(t):
				load_errors.append("%s: 없는 등급 %s" % [id, t])
				ok = false
			for item: String in cost[t]:
				if not ItemDB.has_item(item) or int(cost[t][item]) <= 0:
					load_errors.append("%s: 잘못된 재료 %s" % [id, item])
					ok = false
		if not ok:
			load_errors.append("잘못된 부품: %s" % id)
			continue
		pieces[id] = p
	menu = []
	for id: Variant in d.get("menu", []):
		if pieces.has(id):
			menu.append(id)
	machine_menu = []
	for id: Variant in d.get("machine_menu", []):
		if pieces.has(id) or (id == CONVEYOR and not MachineDB.conveyor.is_empty()):
			machine_menu.append(id)
	for e in load_errors:
		push_warning(e)
	return load_errors.is_empty()


func has_piece(type: String) -> bool:
	return pieces.has(type)


func piece_name(type: String) -> String:
	if type == CONVEYOR:
		return L.t(str(MachineDB.conveyor.get("name", "컨베이어")))
	if piece_class(type) == "machine":
		return MachineDB.machine_name(type)
	return L.t(str(pieces.get(type, {}).get("name", type)))


func piece_class(type: String) -> String:
	return str(pieces.get(type, {}).get("class", ""))


func piece_def(type: String) -> Dictionary:
	return pieces.get(type, {})


func tier_name(tier: String) -> String:
	return L.t(str(tiers.get(tier, {}).get("name", tier)))


func tier_color(tier: String) -> Color:
	return tiers.get(tier, {}).get("color", Color.GRAY)


## 등급의 텍스처 표면 이름(data/materials.json). 없으면 "".
func tier_surface(tier: String) -> String:
	return str(tiers.get(tier, {}).get("surface", ""))


## 이 부품이 가질 수 있는 등급(낮은 것부터).
func tiers_for(type: String) -> Array:
	var out: Array = []
	var cost: Dictionary = pieces.get(type, {}).get("cost", {})
	for t: Variant in tier_order:
		if cost.has(t):
			out.append(t)
	return out


func first_tier(type: String) -> String:
	var ts := tiers_for(type)
	return ts[0] if not ts.is_empty() else ""


func next_tier(type: String, tier: String) -> String:
	var ts := tiers_for(type)
	var i := ts.find(tier)
	return ts[i + 1] if i >= 0 and i + 1 < ts.size() else ""


func cost(type: String, tier: String) -> Dictionary:
	var c: Dictionary = pieces.get(type, {}).get("cost", {}).get(tier, {})
	var out := {}
	for k: String in c:
		out[k] = int(c[k])
	return out


func max_hp(type: String, tier: String) -> float:
	return float(pieces.get(type, {}).get("base_hp", 100)) * float(tiers.get(tier, {}).get("hp_mult", 1.0))


static func cost_text(c: Dictionary) -> String:
	var parts: PackedStringArray = []
	for k: String in c:
		parts.append("%s %d" % [ItemDB.get_display_name(k), int(c[k])])
	return ", ".join(parts)


## 부품 모양: 상자 목록 [{size, xform}] (부품 기준점 기준). depth는 토대 깊이.
func boxes(type: String, depth := 1.0) -> Array:
	match type:
		"foundation":
			return [_b(Vector3(G, depth, G), Vector3(0, -depth * 0.5, 0))]
		"wall":
			return [_b(Vector3(G, H, T), Vector3(0, H * 0.5, 0))]
		"doorway":
			var side := (G - DOOR_W) * 0.5
			return [
				_b(Vector3(side, H, T), Vector3(-(DOOR_W + side) * 0.5, H * 0.5, 0)),
				_b(Vector3(side, H, T), Vector3((DOOR_W + side) * 0.5, H * 0.5, 0)),
				_b(Vector3(DOOR_W, H - DOOR_H, T), Vector3(0, (H + DOOR_H) * 0.5, 0)),
			]
		"window":
			var side := (G - DOOR_W) * 0.5
			return [
				_b(Vector3(side, H, T), Vector3(-(DOOR_W + side) * 0.5, H * 0.5, 0)),
				_b(Vector3(side, H, T), Vector3((DOOR_W + side) * 0.5, H * 0.5, 0)),
				_b(Vector3(DOOR_W, 1.0, T), Vector3(0, 0.5, 0)),
				_b(Vector3(DOOR_W, 1.0, T), Vector3(0, 2.5, 0)),
			]
		"floor":
			return [_b(Vector3(G, FLOOR_T, G), Vector3(0, -FLOOR_T * 0.5, 0))]
		"stairs":
			var out: Array = []
			var step_h := H / STAIR_STEPS
			var step_d := G / STAIR_STEPS
			for i in STAIR_STEPS:
				var top := (i + 1) * step_h
				out.append(_b(Vector3(STAIR_W, top, step_d), Vector3(0, top * 0.5, G * 0.5 - (i + 0.5) * step_d)))
			return out
		"door":
			return [_b(Vector3(DOOR_W - 0.02, DOOR_H - 0.02, 0.08), Vector3((DOOR_W - 0.02) * 0.5 + 0.01, (DOOR_H - 0.02) * 0.5, 0))]
		"spikes":
			return [_b(Vector3(2.4, 0.9, 0.5), Vector3(0, 0.45, 0))]
	if piece_class(type) == "machine":
		return machine_boxes(type)
	return []


## 기계 충돌 상자(기준점 = 바닥 가운데).
func machine_boxes(type: String) -> Array:
	var sz := MachineDB.size_of(type)
	match type:
		"solar_panel":
			return [_b(Vector3(0.25, sz.y - 0.15, 0.25), Vector3(0, (sz.y - 0.15) * 0.5, 0)),
				_b(Vector3(sz.x, 0.12, sz.z), Vector3(0, sz.y - 0.06, 0))]
	return [_b(sz, Vector3(0, sz.y * 0.5, 0))]


## 겹침 검사용 상자(이웃 부품과 맞닿는 면은 피하도록 조금 줄임).
func query_box(type: String) -> Dictionary:
	match type:
		"foundation":
			return _b(Vector3(G - 0.1, 2.4, G - 0.1), Vector3(0, 1.25, 0))
		"wall", "doorway", "window":
			# 위쪽 0.3m는 비움(벽 위에 걸친 바닥과 닿지 않게)
			return _b(Vector3(G - 0.5, H - 0.4, T - 0.06), Vector3(0, (H - 0.3) * 0.5 + 0.05, 0))
		"floor":
			return _b(Vector3(G - 0.5, FLOOR_T - 0.06, G - 0.5), Vector3(0, -FLOOR_T * 0.5, 0))
		"stairs":
			return _b(Vector3(STAIR_W - 0.1, H - 0.2, G - 0.5), Vector3(0, H * 0.5, 0))
		"door":
			return _b(Vector3(DOOR_W - 0.1, DOOR_H - 0.1, 0.06), Vector3(DOOR_W * 0.5, DOOR_H * 0.5, 0))
		"spikes":
			return _b(Vector3(2.3, 0.6, 0.45), Vector3(0, 0.6, 0))
	if piece_class(type) == "machine":
		# 아래 0.45m는 비움(바닥·완만한 경사와 닿지 않게)
		var sz := MachineDB.size_of(type)
		var h := maxf(sz.y - 0.5, 0.2)
		return _b(Vector3(maxf(sz.x - 0.1, 0.2), h, maxf(sz.z - 0.1, 0.2)), Vector3(0, 0.45 + h * 0.5, 0))
	return {}


## 이 부품 위에 붙일 수 있는 자리: 부품 종류(class)별 [{"xform": 지역 Transform3D, "flip": 180도 회전 허용}]
func sockets(type: String, cls: String) -> Array:
	var out: Array = []
	var pc := piece_class(type)
	match pc:
		"foundation", "floor":
			if cls == pc:
				for v: Vector3 in [Vector3(G, 0, 0), Vector3(-G, 0, 0), Vector3(0, 0, G), Vector3(0, 0, -G)]:
					out.append({"xform": Transform3D(Basis(), v), "flip": false})
			elif cls == "wall":
				out.append({"xform": Transform3D(Basis(), Vector3(0, 0, G * 0.5)), "flip": true})
				out.append({"xform": Transform3D(Basis(), Vector3(0, 0, -G * 0.5)), "flip": true})
				out.append({"xform": Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(G * 0.5, 0, 0)), "flip": true})
				out.append({"xform": Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3(-G * 0.5, 0, 0)), "flip": true})
			elif cls == "stairs":
				for q in 4:
					out.append({"xform": Transform3D(Basis(Vector3.UP, q * PI * 0.5), Vector3.ZERO), "flip": false})
		"wall":
			if cls == "wall":
				out.append({"xform": Transform3D(Basis(), Vector3(0, H, 0)), "flip": true})
			elif cls == "floor":
				out.append({"xform": Transform3D(Basis(), Vector3(0, H, G * 0.5)), "flip": false})
				out.append({"xform": Transform3D(Basis(), Vector3(0, H, -G * 0.5)), "flip": false})
			elif cls == "door" and type == "doorway":
				out.append({"xform": Transform3D(Basis(), Vector3(-DOOR_W * 0.5, 0, 0)), "flip": false})
				out.append({"xform": Transform3D(Basis(Vector3.UP, PI), Vector3(DOOR_W * 0.5, 0, 0)), "flip": false})
	return out


## 지형(또는 건물이 아닌 바닥) 위에 자유롭게 놓을 수 있는 부품.
func is_free_placeable(type: String) -> bool:
	return piece_class(type) in ["foundation", "spikes", "machine"]


## 다른 부품의 지지 없이 서는 부품(땅에 박힘).
func is_grounded(type: String) -> bool:
	return piece_class(type) in ["foundation", "spikes"]


static func _b(size: Vector3, center: Vector3) -> Dictionary:
	return {"size": size, "xform": Transform3D(Basis(), center)}
