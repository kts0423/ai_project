## 채집 가능한 자원(나무·바위·고철 더미·덤불). 다 캐면 숨었다가 일정 시간 뒤 다시 생긴다.
## 모양은 kind에 따라 코드로 만든다(임시 도형, 모델은 이후 교체).
class_name ResourceNode
extends StaticBody3D

const KINDS := {
	"tree": {"item": "wood", "verb": "베기", "yield": 3, "capacity": 15, "respawn": 300.0},
	"rock": {"item": "stone", "verb": "캐기", "yield": 2, "capacity": 12, "respawn": 300.0},
	"scrap": {"item": "scrap_metal", "verb": "뒤지기", "yield": 1, "capacity": 6, "respawn": 600.0},
	"bush": {"item": "berries", "verb": "따기", "yield": 2, "capacity": 6, "respawn": 240.0},
}

signal remaining_changed(node: ResourceNode)

@export var node_id := ""
@export_enum("tree", "rock", "scrap", "bush") var kind := "tree"
## true면 모양을 스스로 만들지 않는다(청크가 MultiMesh로 한꺼번에 그림).
@export var external_visual := false
## 크기 배율(청크가 모양과 같은 배율을 줘서 충돌 크기가 보이는 크기와 맞게 한다).
@export var size_scale := 1.0

var item_id := ""
var yield_per_harvest := 1
var capacity := 1
var respawn_seconds := 300.0
var remaining := 0
var respawn_left := 0.0
var _pending_state: Dictionary = {}


func _ready() -> void:
	add_to_group("resource_nodes")
	collision_layer = 1 | 2
	collision_mask = 0
	var k: Dictionary = KINDS[kind]
	item_id = k["item"]
	yield_per_harvest = k["yield"]
	capacity = k["capacity"]
	respawn_seconds = k["respawn"]
	_build_shape()
	if remaining == 0 and _pending_state.is_empty():
		set_remaining(capacity)
	elif not _pending_state.is_empty():
		load_state(_pending_state)


func can_interact() -> bool:
	return remaining > 0


func get_interaction_prompt() -> String:
	return L.t("[E] %s %s (남은 양 %d)") % [ItemDB.get_display_name(item_id), L.t(KINDS[kind]["verb"]), remaining]


func interact(player: Node) -> void:
	GameCommands.request_harvest(player, self)


func take_yield(n: int) -> void:
	set_remaining(remaining - n)
	if remaining == 0:
		respawn_left = respawn_seconds


func set_remaining(n: int) -> void:
	remaining = clampi(n, 0, capacity)
	var active := remaining > 0
	visible = active
	collision_layer = (1 | 2) if active else 0
	set_physics_process(not active)
	remaining_changed.emit(self)


## 트리에 들어가기 전에 저장 상태를 넘겨 두면 _ready에서 적용한다(청크 로딩용).
func preset_state(d: Dictionary) -> void:
	_pending_state = d


func _physics_process(delta: float) -> void:
	respawn_left -= delta
	if respawn_left <= 0.0:
		respawn_left = 0.0
		set_remaining(capacity)


func save_state() -> Dictionary:
	return {"remaining": remaining, "respawn_left": respawn_left}


func load_state(d: Dictionary) -> void:
	set_remaining(int(d.get("remaining", capacity)))
	respawn_left = float(d.get("respawn_left", 0.0)) if remaining == 0 else 0.0


func is_changed() -> bool:
	return remaining != capacity


func _build_shape() -> void:
	var col := CollisionShape3D.new()
	add_child(col)
	match kind:
		"tree":
			var shape := CylinderShape3D.new()
			shape.radius = 0.4 * size_scale
			shape.height = 4.0
			col.shape = shape
			col.position.y = 2.0
		"rock":
			var shape := SphereShape3D.new()
			shape.radius = 0.8 * size_scale
			col.shape = shape
			col.position.y = 0.4 * size_scale
		"scrap":
			var shape := BoxShape3D.new()
			shape.size = Vector3(1.4, 0.7, 1.0)
			col.shape = shape
			col.position.y = 0.35
		"bush":
			var shape := SphereShape3D.new()
			shape.radius = 0.6
			col.shape = shape
			col.position.y = 0.5
	if not external_visual:
		var variants := visual_variants(kind)
		for part: Dictionary in variants[ModelLibrary.variant_index(node_id, variants.size())]:
			var mi := MeshInstance3D.new()
			mi.mesh = part["mesh"]
			mi.material_override = part.get("material")
			mi.transform = part["xform"]
			add_child(mi)


## 종류별 모양 후보들. 후보 하나 = 조각 배열 [{mesh, xform}]. 재질은 메시에 들어 있다.
## data/models.json에 모델이 있으면 그것을, 없으면 도형 모양 하나를 쓴다. 청크의 MultiMesh도 같은 조각을 쓴다.
static var _variants_cache: Dictionary = {}


static func visual_variants(k: String) -> Array:
	if _variants_cache.has(k):
		return _variants_cache[k]
	var out := ModelLibrary.resource_variants(k)
	if out.is_empty():
		var prim: Array = []
		for part: Dictionary in primitive_parts(k):
			prim.append({"mesh": part["mesh"], "xform": Transform3D(Basis(), part["offset"])})
		out = [prim]
	_variants_cache[k] = out
	return out


## 모델이 없을 때 쓰는 도형 모양 조각(메시, 위치).
static var _parts_cache: Dictionary = {}


static func primitive_parts(k: String) -> Array:
	if _parts_cache.has(k):
		return _parts_cache[k]
	var parts: Array = []
	match k:
		"tree":
			var trunk := CylinderMesh.new()
			trunk.top_radius = 0.22
			trunk.bottom_radius = 0.32
			trunk.height = 4.0
			trunk.radial_segments = 6
			trunk.rings = 1
			trunk.material = _flat_mat(Color("4a3524"))
			parts.append({"mesh": trunk, "offset": Vector3(0, 2.0, 0)})
			var crown := CylinderMesh.new()
			crown.top_radius = 0.0
			crown.bottom_radius = 1.6
			crown.height = 3.5
			crown.radial_segments = 7
			crown.rings = 1
			crown.material = _flat_mat(Color("2f4a2a"))
			parts.append({"mesh": crown, "offset": Vector3(0, 4.6, 0)})
		"rock":
			var sph := SphereMesh.new()
			sph.radius = 0.8
			sph.height = 1.2
			sph.radial_segments = 7
			sph.rings = 4
			sph.material = _flat_mat(Color("6d6d68"))
			parts.append({"mesh": sph, "offset": Vector3(0, 0.4, 0)})
		"scrap":
			var box := BoxMesh.new()
			box.size = Vector3(1.4, 0.7, 1.0)
			box.material = _flat_mat(Color("5a5f63"))
			parts.append({"mesh": box, "offset": Vector3(0, 0.35, 0)})
		"bush":
			var sph := SphereMesh.new()
			sph.radius = 0.6
			sph.height = 1.0
			sph.radial_segments = 7
			sph.rings = 4
			sph.material = _flat_mat(Color("3d5a32"))
			parts.append({"mesh": sph, "offset": Vector3(0, 0.5, 0)})
	_parts_cache[k] = parts
	return parts


static func _flat_mat(c: Color) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = 1.0
	return m

