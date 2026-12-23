## 지형 건물에 붙은 고정 사다리(망루). 원점 = 꼭대기 바닥 높이의 구멍 가운데, 사다리는 -Z 쪽, 아래로 height(m).
## 오르내리기는 LadderClimb("ladders" 그룹)가 맡는다(지은 사다리 해치와 같은 규칙).
class_name FixedLadder
extends Node3D

const RAIL := 0.05
const RUNG_GAP := 0.32

var height := 3.0

static var _meshes: Dictionary = {}


func _ready() -> void:
	name = "Ladder"
	add_to_group("ladders")
	var z := -PieceShapes.HATCH_HOLE * 0.5 + 0.06
	var mi := MeshInstance3D.new()
	mi.mesh = _mesh(height)
	mi.position = Vector3(0, 0, z)
	mi.material_override = SurfaceMaterials.get_material("steel_frame")
	mi.visibility_range_end = 90.0
	add_child(mi)
	var body := FacilityNodes.solid(Vector3(0.52, height - 0.1, 0.08), Vector3(0, -height * 0.5 - 0.1, z), 1)
	body.add_to_group("no_build")
	add_child(body)


## 내려가는 길이(LadderClimb).
func climb_height() -> float:
	return height


static func _mesh(h: float) -> ArrayMesh:
	if _meshes.has(h):
		return _meshes[h]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var rail := BoxMesh.new()
	rail.size = Vector3(RAIL, h + 0.9, RAIL)
	for s: float in [-1.0, 1.0]:
		st.append_from(rail, 0, Transform3D(Basis(), Vector3(s * 0.25, -h * 0.5 + 0.45, 0)))
	var rung := BoxMesh.new()
	rung.size = Vector3(0.5, 0.035, 0.035)
	for i in int(h / RUNG_GAP):
		st.append_from(rung, 0, Transform3D(Basis(), Vector3(0, -h + 0.25 + i * RUNG_GAP, 0)))
	_meshes[h] = st.commit()
	return _meshes[h]
