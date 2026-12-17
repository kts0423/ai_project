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

@export var node_id := ""
@export_enum("tree", "rock", "scrap", "bush") var kind := "tree"

var item_id := ""
var yield_per_harvest := 1
var capacity := 1
var respawn_seconds := 300.0
var remaining := 0
var respawn_left := 0.0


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
	set_remaining(capacity)


func can_interact() -> bool:
	return remaining > 0


func get_interaction_prompt() -> String:
	return "[E] %s %s (남은 양 %d)" % [ItemDB.get_display_name(item_id), KINDS[kind]["verb"], remaining]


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


func _build_shape() -> void:
	var col := CollisionShape3D.new()
	var mesh := MeshInstance3D.new()
	var mat := StandardMaterial3D.new()
	match kind:
		"tree":
			var shape := CylinderShape3D.new()
			shape.radius = 0.35
			shape.height = 4.0
			col.shape = shape
			col.position.y = 2.0
			var trunk := CylinderMesh.new()
			trunk.top_radius = 0.25
			trunk.bottom_radius = 0.35
			trunk.height = 4.0
			mesh.mesh = trunk
			mesh.position.y = 2.0
			mat.albedo_color = Color("4a3524")
			var crown := MeshInstance3D.new()
			var cone := CylinderMesh.new()
			cone.top_radius = 0.0
			cone.bottom_radius = 1.6
			cone.height = 3.5
			crown.mesh = cone
			crown.position.y = 4.6
			var cmat := StandardMaterial3D.new()
			cmat.albedo_color = Color("2f4a2a")
			crown.material_override = cmat
			add_child(crown)
		"rock":
			var shape := SphereShape3D.new()
			shape.radius = 0.8
			col.shape = shape
			col.position.y = 0.4
			var sph := SphereMesh.new()
			sph.radius = 0.8
			sph.height = 1.2
			mesh.mesh = sph
			mesh.position.y = 0.4
			mat.albedo_color = Color("6d6d68")
		"scrap":
			var shape := BoxShape3D.new()
			shape.size = Vector3(1.4, 0.7, 1.0)
			col.shape = shape
			col.position.y = 0.35
			var box := BoxMesh.new()
			box.size = Vector3(1.4, 0.7, 1.0)
			mesh.mesh = box
			mesh.position.y = 0.35
			mat.albedo_color = Color("5a5f63")
		"bush":
			var shape := SphereShape3D.new()
			shape.radius = 0.6
			col.shape = shape
			col.position.y = 0.5
			var sph := SphereMesh.new()
			sph.radius = 0.6
			sph.height = 1.0
			mesh.mesh = sph
			mesh.position.y = 0.5
			mat.albedo_color = Color("3d5a32")
	mesh.material_override = mat
	add_child(col)
	add_child(mesh)
