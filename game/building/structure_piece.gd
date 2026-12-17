## 플레이어가 지은 건축 부품 하나(토대·벽·바닥·계단·문·가시 등).
## 모양은 StructureDB.boxes()로 만들고, 등급(나무·돌·철)에 따라 색과 내구도가 달라진다.
class_name StructurePiece
extends StaticBody3D

const LAYER_STRUCTURE := 16
const LAYER_INTERACT := 2

signal destroyed(piece: StructurePiece)

var piece_id := 0
var type := "wall"
var tier := "wood"
var hp := 1.0
var depth := 1.0  # 토대 깊이
var is_open := false  # 문
var supporters: Array[int] = []
var hops := 0  # 바닥이 벽에서 몇 칸 떨어져 지지되는가
var _shapes: Array[CollisionShape3D] = []
var _meshes: Array[MeshInstance3D] = []
var _closed_xforms: Array[Transform3D] = []
var _area: Area3D
var _tick_left := 0.0

static var _mat_cache: Dictionary = {}


func setup(p_id: int, p_type: String, p_tier: String, p_depth := 1.0) -> void:
	piece_id = p_id
	type = p_type
	tier = p_tier
	depth = p_depth
	hp = max_hp()
	name = "Piece_%d_%s" % [piece_id, type]


func _ready() -> void:
	add_to_group("structures")
	collision_layer = LAYER_STRUCTURE | (LAYER_INTERACT if type == "door" else 0)
	collision_mask = 0
	for b: Dictionary in StructureDB.boxes(type, depth):
		var shape := BoxShape3D.new()
		shape.size = b["size"]
		var cs := CollisionShape3D.new()
		cs.shape = shape
		cs.transform = b["xform"]
		add_child(cs)
		_shapes.append(cs)
		var mesh := BoxMesh.new()
		mesh.size = b["size"]
		var mi := MeshInstance3D.new()
		mi.mesh = mesh
		mi.transform = b["xform"]
		add_child(mi)
		_meshes.append(mi)
		_closed_xforms.append(b["xform"])
	if StructureDB.piece_class(type) == "spikes":
		_build_spikes()
	_update_look()
	_apply_door()


func max_hp() -> float:
	return StructureDB.max_hp(type, tier)


func display_name() -> String:
	return "%s %s" % [StructureDB.tier_name(tier), StructureDB.piece_name(type)]


func set_tier(new_tier: String) -> void:
	var frac := hp / max_hp() if max_hp() > 0.0 else 1.0
	tier = new_tier
	hp = max_hp() * frac
	_update_look()


func repair_full() -> void:
	hp = max_hp()
	_update_look()


## 피해를 받는다. 0이 되면 BuildingSystem이 부순다(destroyed 신호).
func apply_damage(amount: float) -> void:
	if hp <= 0.0 or amount <= 0.0:
		return
	hp = maxf(0.0, hp - amount)
	_update_look()
	if hp <= 0.0:
		destroyed.emit(self)


func _update_look() -> void:
	var c := StructureDB.tier_color(tier)
	if type == "door":
		c = c.darkened(0.15)
	# 많이 부서질수록 어둡게
	var dmg := 1.0 - (hp / max_hp() if max_hp() > 0.0 else 1.0)
	var key := "%s|%d" % [c.to_html(), int(dmg * 4.0)]
	if not _mat_cache.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c.darkened(int(dmg * 4.0) * 0.08)
		m.roughness = 0.9
		_mat_cache[key] = m
	for mi in _meshes:
		mi.material_override = _mat_cache[key]


# --- 문 ---

func can_interact() -> bool:
	return type == "door"


func get_interaction_prompt() -> String:
	if type != "door":
		return ""
	return "[E] 문 %s" % ("닫기" if is_open else "열기")


func interact(player: Node) -> void:
	GameCommands.request_toggle_door(player, self)


func set_open(open: bool) -> void:
	is_open = open
	_apply_door()


func _apply_door() -> void:
	if type != "door":
		return
	var rot := Transform3D(Basis(Vector3.UP, -PI * 0.5), Vector3.ZERO) if is_open else Transform3D.IDENTITY
	for i in _shapes.size():
		_shapes[i].transform = rot * _closed_xforms[i]
		_meshes[i].transform = rot * _closed_xforms[i]


# --- 가시 울타리: 닿은 좀비에게 주기적으로 피해, 그만큼 닳는다 ---

func _build_spikes() -> void:
	var def := StructureDB.piece_def(type)
	_area = Area3D.new()
	_area.collision_layer = 0
	_area.collision_mask = 8
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(2.9, 1.2, 1.3)
	cs.shape = box
	cs.position = Vector3(0, 0.6, 0)
	_area.add_child(cs)
	add_child(_area)
	_tick_left = float(def.get("interval", 0.5))
	# 뾰족한 말뚝 모양(보이기만 함)
	var stake := PrismMesh.new()
	stake.size = Vector3(0.18, 0.7, 0.18)
	for i in 6:
		for s: float in [-1.0, 1.0]:
			var mi := MeshInstance3D.new()
			mi.mesh = stake
			mi.transform = Transform3D(Basis(Vector3.RIGHT, s * 0.6), Vector3(-1.0 + i * 0.4, 0.85, s * 0.18))
			add_child(mi)
			_meshes.append(mi)


func _physics_process(delta: float) -> void:
	if _area == null:
		set_physics_process(false)
		return
	_tick_left -= delta
	if _tick_left > 0.0:
		return
	var def := StructureDB.piece_def(type)
	_tick_left = float(def.get("interval", 0.5))
	for b in _area.get_overlapping_bodies():
		if hp <= 0.0:
			return
		if b is Zombie and not b.is_dead() and b.is_active():
			b.take_damage(float(def.get("damage", 10.0)))
			apply_damage(float(def.get("wear_per_hit", 5.0)))


# --- 저장 ---

func save_state() -> Dictionary:
	var xf := global_transform
	return {
		"id": piece_id, "type": type, "tier": tier, "hp": hp, "depth": depth, "open": is_open,
		"basis": [xf.basis.x.x, xf.basis.x.y, xf.basis.x.z, xf.basis.y.x, xf.basis.y.y, xf.basis.y.z, xf.basis.z.x, xf.basis.z.y, xf.basis.z.z],
		"origin": [xf.origin.x, xf.origin.y, xf.origin.z],
	}


static func xform_from_state(d: Dictionary) -> Transform3D:
	var b: Array = d.get("basis", [1, 0, 0, 0, 1, 0, 0, 0, 1])
	var o: Array = d.get("origin", [0, 0, 0])
	if b.size() != 9 or o.size() != 3:
		return Transform3D.IDENTITY
	var basis := Basis(Vector3(b[0], b[1], b[2]), Vector3(b[3], b[4], b[5]), Vector3(b[6], b[7], b[8]))
	return Transform3D(basis.orthonormalized(), Vector3(o[0], o[1], o[2]))
