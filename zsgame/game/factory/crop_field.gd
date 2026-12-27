## 텃밭·재배 상자에 자라는 작물과 거둬 둔 것을 그린다. 같은 모양은 구역(CELL)마다 MultiMesh 하나로 묶어 그리기 부담을 줄이고,
## 모습이 달라진 구역만 다시 만든다.
class_name CropField
extends Node3D

const CELL := 24.0
const REACH := 75.0
const PILE_REACH := 30.0
const STEPS := 5  # 한 단계 안에서 크기가 바뀌는 횟수
## 단계마다 처음과 끝의 크기
const SCALES := [[0.8, 1.7], [0.62, 1.0], [0.85, 1.0]]
const PILE_MAX := 5
## 심는 자리(기계 기준 x, z)와 흙 높이, 거둔 것을 두는 자리. 재배 상자는 왼쪽부터 채운다.
const BEDS := {
	"garden": {"y": 0.375, "spots": [Vector2(-0.55, -0.45), Vector2(-0.55, 0.45), Vector2(0.0, -0.45), Vector2(0.0, 0.45), Vector2(0.55, -0.45), Vector2(0.55, 0.45)],
		"pile": Vector2(-0.7, -0.8)},
	"planter_long": {"y": 0.45, "spots": [Vector2(-1.2, -0.2), Vector2(-1.2, 0.2), Vector2(-0.6, -0.2), Vector2(-0.6, 0.2), Vector2(0.0, -0.2), Vector2(0.0, 0.2), Vector2(0.6, -0.2), Vector2(0.6, 0.2), Vector2(1.2, -0.2), Vector2(1.2, 0.2)],
		"pile": Vector2(-1.25, -0.36)},
}

static var _wet: StandardMaterial3D

var _beds: Dictionary = {}  # 기계 id -> {cell, key, put: [[모델, 자리], ...]}
var _cells: Dictionary = {}  # 구역 -> {모델: MultiMeshInstance3D}
var _dirty: Dictionary = {}


## 젖은 흙: 마른 흙 재질을 어둡게.
static func wet_soil() -> StandardMaterial3D:
	if _wet == null:
		_wet = (load("res://assets/materials/soil.tres") as StandardMaterial3D).duplicate()
		_wet.albedo_color = Color(_wet.albedo_color.r * 0.55, _wet.albedo_color.g * 0.55, _wet.albedo_color.b * 0.55)
		_wet.roughness = 0.7
	return _wet


## 이 텃밭의 모습을 맞춘다. 보이는 것이 그대로면 아무것도 하지 않는다. 바뀌었으면 true.
func show_bed(m: FactorySim.Machine, at: Transform3D) -> bool:
	var frac := Garden.ripeness(m)
	var stage := CropDB.stage(frac)
	var from := float(CropDB.cfg()["stages"][stage])
	var to := 1.0 if stage + 1 >= SCALES.size() else float(CropDB.cfg()["stages"][stage + 1])
	var step := roundi((frac - from) / (to - from) * STEPS)
	var key: Array = [m.crop if m.job else "", stage, step, m.sown, _pile_of(m)]
	var was: Dictionary = _beds.get(m.id, {})
	if was.get("key") == key:
		return false
	forget(m.id)
	var bed: Dictionary = BEDS[m.type]
	var put: Array = []
	if m.job:
		var spots: Array = bed["spots"]
		var model := str(CropDB.get_crop(m.crop)["models"][stage])
		var size := lerpf(SCALES[stage][0], SCALES[stage][1], float(step) / STEPS)
		for i in ceili(float(spots.size()) * m.sown / Garden.beds(m)):
			var turn := fposmod(m.id * 1.7 + i * 2.4, TAU)
			var s := size * (0.92 + 0.16 * fposmod(i * 0.618 + m.id * 0.37, 1.0))
			put.append([model, at * Transform3D(Basis(Vector3.UP, turn).scaled(Vector3.ONE * s), Vector3(spots[i].x, bed["y"], spots[i].y))])
	var pile: Vector2 = bed["pile"]
	var k := 0
	for e: Array in key[4]:
		for i in int(e[1]):
			put.append([e[0], at * Transform3D(Basis(Vector3.UP, k * 1.3), Vector3(pile.x + 0.17 * k, bed["y"], pile.y + 0.05 * (k % 2)))])
			k += 1
	var cell := Vector2i(floori(at.origin.x / CELL), floori(at.origin.z / CELL))
	_beds[m.id] = {"cell": cell, "key": key, "put": put}
	_dirty[cell] = true
	return true


## 쌓아 둔 수확물 [[모델, 개수], ...]
static func _pile_of(m: FactorySim.Machine) -> Array:
	var out: Array = []
	var left := PILE_MAX
	for id: String in CropDB.ids():
		var n := mini(left, int(m.outputs.get(str(CropDB.get_crop(id)["item"]), 0)))
		if n > 0:
			out.append([str(CropDB.get_crop(id)["pile"]), n])
			left -= n
	return out


func forget(id: int) -> void:
	if _beds.has(id):
		_dirty[_beds[id]["cell"]] = true
		_beds.erase(id)


func clear() -> void:
	for id: int in _beds.keys():
		forget(id)


## 이 텃밭에 보이는 것의 수 {모델: 개수}(시험·점검용).
func shown(id: int) -> Dictionary:
	var out := {}
	for e: Array in _beds.get(id, {}).get("put", []):
		out[e[0]] = int(out.get(e[0], 0)) + 1
	return out


## 달라진 구역만 다시 만든다.
func rebuild() -> void:
	for cell: Vector2i in _dirty:
		var groups := {}
		for id: int in _beds:
			if _beds[id]["cell"] == cell:
				for e: Array in _beds[id]["put"]:
					if not groups.has(e[0]):
						groups[e[0]] = []
					groups[e[0]].append(e[1])
		var nodes: Dictionary = _cells.get(cell, {})
		for model: String in nodes.keys():
			if not groups.has(model):
				nodes[model].queue_free()
				nodes.erase(model)
		var origin := Vector3((cell.x + 0.5) * CELL, 0, (cell.y + 0.5) * CELL)
		for model: String in groups:
			if not nodes.has(model):
				nodes[model] = _new_group(model, origin)
			var mm: MultiMesh = nodes[model].multimesh
			var all: Array = groups[model]
			mm.instance_count = all.size()
			for i in all.size():
				mm.set_instance_transform(i, Transform3D(Basis(), -origin) * (all[i] as Transform3D))
		if nodes.is_empty():
			_cells.erase(cell)
		else:
			_cells[cell] = nodes
	_dirty.clear()


func _new_group(model: String, origin: Vector3) -> MultiMeshInstance3D:
	var mi := MultiMeshInstance3D.new()
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = load(CropDB.MODELS + model + ".res")
	mi.multimesh = mm
	mi.position = origin
	var small := not model.contains("_") or model == "potato_tuber"  # 새싹과 거둔 것
	mi.visibility_range_end = PILE_REACH if small else REACH
	if small:
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(mi)
	return mi
