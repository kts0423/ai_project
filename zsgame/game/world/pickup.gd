## 바닥에 놓인 아이템. 줍기는 GameCommands를 거쳐 검증된 뒤에만 반영된다.
## 다 주우면 숨긴다. 장면에 놓아 둔 것은 불러오기로 되살릴 수 있게 남고, 실행 중에 생긴 것은 DynamicPickups가 곧 지운다.
class_name Pickup
extends StaticBody3D

const INTERACT_LAYER := 2

## 월드 안에서 유일해야 하는 저장용 id.
@export var pickup_id := ""
@export var item_id := "wood"
@export var quantity := 1
## 닳은 무기·도구의 남은 내구도(-1 = 새것 또는 내구도 없는 물건)
var durability := -1

## 버려 둔 전리품이 없어지기까지 남은 시간(초). -1 = 없어지지 않음(플레이어가 버린 것, 화살, 기계에서 나온 것)
var left_sec := -1.0

const PARCEL := Vector3(0.34, 0.26, 0.34)

var stuck := false  # 화살이 벽·나무에 박혀 있음(원점 = 촉 끝, -Z = 박힌 방향)
var toss: ItemToss = null  # 날아가거나 구르는 동안의 물리 몸
var _size := PARCEL
var _length := PARCEL.z  # 자르지 않은 앞뒤 길이(박힌 자리를 정할 때)

@onready var _mesh: MeshInstance3D = $Mesh
@onready var _shape: CollisionShape3D = $CollisionShape3D
static var _parcel_meshes: Dictionary = {}


func _ready() -> void:
	add_to_group("pickups")
	if ItemDB.has_item(item_id):
		_build_look()
	else:
		push_error("Pickup '%s': 알 수 없는 아이템 '%s'" % [pickup_id, item_id])
	set_remaining(quantity)


func can_interact() -> bool:
	return quantity > 0


func get_interaction_prompt() -> String:
	return L.t("[E] %s x%d 줍기") % [ItemDB.get_display_name(item_id), quantity]


func interact(player: Node) -> void:
	GameCommands.gather.request_pickup(player, self)


## 남은 수량을 정한다. 0이면 숨기고 충돌을 끈다.
func set_remaining(q: int) -> void:
	quantity = maxi(0, q)
	tell_changed()
	var active := quantity > 0
	visible = active
	collision_layer = INTERACT_LAYER if active else 0


## 함께 하는 사람들에게 알릴 것이 바뀌었다(생김·주움·던져짐·멈춤).
func tell_changed() -> void:
	if get_parent() != null and get_parent().is_in_group("dynamic_pickups_root"):
		Net.world.note(NetWorld.PICKUPS, pickup_id)


# ---------------------------------------------------------------- 겉모습

## 무기·도구는 손에 드는 모델 그대로 눕혀 놓고, 나머지는 물건 그림이 붙은 꾸러미로 보인다.
func _build_look() -> void:
	var parts := ModelLibrary.held_parts(item_id)
	if parts.is_empty():
		_mesh.mesh = parcel_mesh(item_id)
		_mesh.position = Vector3.ZERO
	else:
		_mesh.mesh = null
		var box := ModelLibrary.parts_aabb(parts)
		var lay := Transform3D(Basis(Vector3.BACK, PI / 2), Vector3.ZERO) if box.size.y > box.size.x else Transform3D()
		var laid := lay * box
		_length = laid.size.z
		_size = laid.size.clamp(Vector3(0.12, 0.08, 0.12), Vector3(1.2, 0.5, 1.2))
		for part: Dictionary in parts:
			var mi := MeshInstance3D.new()
			mi.mesh = part["mesh"]
			mi.material_override = part.get("material")
			mi.transform = Transform3D(Basis(), -laid.get_center()) * lay * (part["xform"] as Transform3D)
			_mesh.add_child(mi)
	var shape := BoxShape3D.new()
	shape.size = _size.max(Vector3(0.45, 0.4, 0.45))  # 작은 물건도 겨누기 쉽게
	_shape.shape = shape


## 바닥에 놓였을 때 차지하는 크기(m).
func solid_size() -> Vector3:
	return _size


## 꾸러미 메시: 면 0 = 상자, 면 1 = 윗면과 옆면에 붙은 물건 그림.
static func parcel_mesh(id: String) -> ArrayMesh:
	if _parcel_meshes.has(id):
		return _parcel_meshes[id]
	var mesh := ArrayMesh.new()
	var box := BoxMesh.new()
	box.size = PARCEL
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, box.get_mesh_arrays())
	var wrap := StandardMaterial3D.new()
	wrap.albedo_color = Color(0.62, 0.5, 0.35).lerp(ItemDB.get_color(id), 0.25)
	wrap.roughness = 0.95
	mesh.surface_set_material(0, wrap)
	var icon := ItemDB.get_icon(id)
	if icon != null:
		var pos := PackedVector3Array()
		var nor := PackedVector3Array()
		var uv := PackedVector2Array()
		var h := PARCEL * 0.5
		for face: Array in [[Vector3.UP, Vector3.RIGHT, h.y], [Vector3.BACK, Vector3.RIGHT, h.z], [Vector3.FORWARD, Vector3.LEFT, h.z], [Vector3.RIGHT, Vector3.FORWARD, h.x], [Vector3.LEFT, Vector3.BACK, h.x]]:
			var n: Vector3 = face[0]
			var r: Vector3 = face[1]
			var u := n.cross(r)
			var c := n * (float(face[2]) + 0.002)
			var q := 0.115 if n != Vector3.UP else 0.15
			for v: Vector2 in [Vector2(-1, 1), Vector2(1, 1), Vector2(1, -1), Vector2(-1, 1), Vector2(1, -1), Vector2(-1, -1)]:
				pos.append(c + r * v.x * q + u * v.y * q)
				nor.append(n)
				uv.append(Vector2(v.x * 0.5 + 0.5, 0.5 - v.y * 0.5))
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = pos
		arr[Mesh.ARRAY_NORMAL] = nor
		arr[Mesh.ARRAY_TEX_UV] = uv
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
		var m := StandardMaterial3D.new()
		m.albedo_texture = icon
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		m.alpha_scissor_threshold = 0.4
		m.roughness = 0.9
		mesh.surface_set_material(1, m)
	_parcel_meshes[id] = mesh
	return mesh


# ---------------------------------------------------------------- 박힌 화살

const STUCK_MASK := 1 | 16

func stick_at(xf: Transform3D) -> void:
	stuck = true
	global_transform = xf.orthonormalized()
	_place_look(Vector3(0, 0, _length * 0.5))
	var shape := BoxShape3D.new()
	shape.size = Vector3(0.24, 0.24, _length + 0.1)
	_shape.shape = shape


## 물건 모양과 겨누는 상자의 가운데를 옮긴다(놓인 물건은 가운데가 원점, 박힌 화살은 촉 끝이 원점).
func _place_look(center: Vector3) -> void:
	_mesh.position = center
	_shape.position = center


## 촉이 아직 무언가에 박혀 있는가.
func is_held_fast() -> bool:
	var dir := -global_basis.z
	var q := PhysicsRayQueryParameters3D.create(global_position - dir * 0.35, global_position + dir * 0.1, STUCK_MASK)
	q.hit_from_inside = true
	return not get_world_3d().direct_space_state.intersect_ray(q).is_empty()


# ---------------------------------------------------------------- 물리

## velocity로 던진다. 멈출 때까지 튀고 구른다.
func throw_with(velocity: Vector3, spin := Vector3.ZERO) -> void:
	if stuck:
		stuck = false
		global_position += global_basis.z * _length * 0.5
		_place_look(Vector3.ZERO)
	toss = ItemToss.start(self, velocity, spin)
	tell_changed()


func stop_toss() -> void:
	if toss != null and is_instance_valid(toss):
		toss.queue_free()
		tell_changed()
	toss = null


func is_moving() -> bool:
	return toss != null
