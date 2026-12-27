## 감시탑·등대 꼭대기의 쌍안경: 둘러보면 가까운 볼거리가 지도에 "?"로 드러난다(PlaceSystem).
class_name Lookout
extends StaticBody3D

const SIZE := Vector3(0.5, 1.45, 0.5)

var place := ""


func _ready() -> void:
	name = "Lookout"
	add_to_group("no_build")
	add_to_group(NetAsks.SITE_PARTS)
	collision_layer = 1 | 2
	collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = SIZE
	cs.shape = b
	cs.position.y = SIZE.y * 0.5
	add_child(cs)
	var steel := SurfaceMaterials.get_material("steel_frame")
	var body := SurfaceMaterials.get_material("steel_plate")
	for k in 3:  # 삼각대
		var a := TAU * k / 3.0
		add_child(FacilityNodes.box_mesh(Vector3(0.04, 1.08, 0.04), Vector3(sin(a) * 0.14, 0.52, cos(a) * 0.14), steel, Basis(Vector3.UP, a) * Basis(Vector3.RIGHT, -0.26)))
	add_child(FacilityNodes.box_mesh(Vector3(0.2, 0.08, 0.14), Vector3(0, 1.08, 0), body))
	for e: float in [-1.0, 1.0]:
		var tube := CylinderMesh.new()
		tube.top_radius = 0.045
		tube.bottom_radius = 0.065
		tube.height = 0.42
		tube.radial_segments = 12
		tube.rings = 1
		var mi := MeshInstance3D.new()
		mi.mesh = tube
		mi.material_override = steel
		mi.position = Vector3(e * 0.075, 1.2, 0)
		mi.rotation.x = -PI * 0.5
		add_child(mi)


func can_interact() -> bool:
	return true


func get_interaction_prompt() -> String:
	return L.t("[E] 쌍안경으로 둘레 살피기")


func interact(player: Node) -> void:
	GameCommands.sites.request_lookout(player, self)
