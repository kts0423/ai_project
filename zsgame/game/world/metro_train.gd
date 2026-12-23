## 지하철 작업 열차의 몸: 모양·충돌·조작대·화구·발판·전조등·소리. 움직임과 상태는 MetroSystem이 맡는다.
## 앞뒤가 같은 모양이고 조작대가 양 끝에 있어, 잡은 조작대 쪽이 앞이 된다. 좌표: -Z = 노선의 앞 방향, y 0 = 선로 바닥.
class_name MetroTrain
extends AnimatableBody3D

const HALF_LEN := 3.5
const HALF_W := 1.3
const FLOOR_Y := 1.0
const ROOF_Y := 3.35
const DOOR_HALF := 1.15  # 옆문 반폭
const SEAT := Vector3(0.0, FLOOR_Y, 2.35)  # 조작대에 선 자리(z는 끝 방향에 따라 부호가 바뀜)
const BODY := Color(0.42, 0.3, 0.16)
const TRIM := Color(0.72, 0.56, 0.13)
const IRON := Color(0.16, 0.17, 0.18)

var _beams: Array[SpotLight3D] = []  # [앞(-Z), 뒤(+Z)]
var _lenses: Array[MeshInstance3D] = []
var _fire: OmniLight3D
var _run: AudioStreamPlayer3D
var solids: Array[CollisionShape3D] = []


func _ready() -> void:
	name = "MetroTrain"
	add_to_group("no_build")
	sync_to_physics = false  # 탄 사람과 같은 프레임에 움직이게
	collision_layer = 1
	collision_mask = 0
	_build_body()
	for e: float in [-1.0, 1.0]:
		_add_part("controls", Vector3(0, FLOOR_Y, e * 3.0), Vector3(1.0, 1.15, 0.36), e)
		_add_part("step", Vector3(e * (HALF_W - 0.14), 0.3, 0), Vector3(0.36, 0.68, DOOR_HALF * 2.0), e)
	_add_part("firebox", Vector3(-0.92, FLOOR_Y, -1.75), Vector3(0.62, 1.3, 0.8), 1.0)
	for e: float in [-1.0, 1.0]:
		var l := SpotLight3D.new()
		l.position = Vector3(0, 2.0, e * (HALF_LEN + 0.1))
		l.rotation = Vector3(-0.09, 0.0 if e < 0.0 else PI, 0)
		l.spot_range = 46.0
		l.spot_angle = 30.0
		l.spot_attenuation = 0.8
		l.light_color = Color(1.0, 0.93, 0.78)
		l.light_energy = 5.0
		l.shadow_enabled = false
		l.visible = false
		add_child(l)
		_beams.append(l)
		var lens := FacilityNodes.box_mesh(Vector3(0.34, 0.24, 0.05), Vector3(0, 1.42, e * (HALF_LEN + 0.06)), null)
		add_child(lens)
		_lenses.append(lens)
	_fire = OmniLight3D.new()
	_fire.position = Vector3(-0.4, 2.7, -0.6)
	_fire.omni_range = 5.0
	_fire.light_color = Color(1.0, 0.68, 0.38)
	_fire.light_energy = 0.8
	add_child(_fire)
	_run = Sfx.loop_at("train_run", self)
	show_state(0.0, 0.0)


func _build_body() -> void:
	var s := FacilityShapes.new()
	var steel := FacilityShapes.STEEL
	s.box(Vector3(HALF_W * 2.0, 0.16, HALF_LEN * 2.0), Vector3(0, FLOOR_Y - 0.08, 0), steel)
	s.box(Vector3(HALF_W * 2.0, 0.1, HALF_LEN * 2.0), Vector3(0, ROOF_Y, 0), steel)
	s.deco(Vector3(1.7, 0.14, HALF_LEN * 2.0 - 0.3), Vector3(0, ROOF_Y + 0.1, 0), IRON)
	for e: float in [-1.0, 1.0]:
		# 끝 벽: 허리 아래는 철판, 위는 앞이 보이는 창
		s.box(Vector3(HALF_W * 2.0, 1.0, 0.1), Vector3(0, FLOOR_Y + 0.5, e * (HALF_LEN - 0.05)), FacilityShapes.DETAIL, true, BODY)
		s.deco(Vector3(HALF_W * 2.0 + 0.02, 0.12, 0.12), Vector3(0, FLOOR_Y + 0.94, e * (HALF_LEN - 0.05)), TRIM)
		s.boxes.append({"size": Vector3(HALF_W * 2.0, 1.4, 0.08), "xform": Transform3D(Basis(), Vector3(0, FLOOR_Y + 1.7, e * (HALF_LEN - 0.05))), "mat": FacilityShapes.DETAIL, "color": IRON, "collide": true, "nav": false, "hidden": true})
		for x: float in [-0.43, 0.43]:
			s.deco(Vector3(0.05, 1.35, 0.06), Vector3(x, FLOOR_Y + 1.68, e * (HALF_LEN - 0.05)), IRON)
		for k in 5:  # 범퍼의 빗금
			s.deco(Vector3(0.24, 0.22, 0.03), Vector3(-0.96 + k * 0.48, 0.78, e * (HALF_LEN + 0.1)), TRIM if k % 2 == 0 else IRON)
		s.box(Vector3(2.4, 0.26, 0.16), Vector3(0, 0.78, e * HALF_LEN), FacilityShapes.DETAIL, true, IRON)
		for z: float in [-1.0, 1.0]:  # 옆벽: 문 양옆
			var w := HALF_LEN - DOOR_HALF
			var cz := z * (DOOR_HALF + w * 0.5)
			s.box(Vector3(0.08, 1.0, w), Vector3(e * (HALF_W - 0.04), FLOOR_Y + 0.5, cz), FacilityShapes.DETAIL, true, BODY)
			s.deco(Vector3(0.1, 0.12, w), Vector3(e * (HALF_W - 0.04), FLOOR_Y + 0.94, cz), TRIM)
			s.box(Vector3(0.09, ROOF_Y - FLOOR_Y, 0.09), Vector3(e * (HALF_W - 0.05), (ROOF_Y + FLOOR_Y) * 0.5, z * DOOR_HALF), FacilityShapes.FRAME)
			s.box(Vector3(0.09, ROOF_Y - FLOOR_Y, 0.09), Vector3(e * (HALF_W - 0.05), (ROOF_Y + FLOOR_Y) * 0.5, z * (HALF_LEN - 0.06)), FacilityShapes.FRAME)
			# 바퀴와 축 상자
			for off: float in [-0.5, 0.5]:
				PlantShapes.drum(s, Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(e * 0.75 + 0.06, MetroShapes.RAIL_TOP + 0.36, z * 2.3 + off)), 0.36, 0.12, 14, IRON)
			s.deco(Vector3(0.12, 0.3, 1.7), Vector3(e * 0.98, 0.62, z * 2.3), IRON.lightened(0.1))
		s.deco(Vector3(0.1, 0.05, DOOR_HALF * 2.0 - 0.1), Vector3(e * (HALF_W - 0.08), 0.42, 0), IRON.lightened(0.15))  # 발판
	# 화구와 굴뚝(긴 의자 맞은편)
	s.box(Vector3(0.6, 1.0, 0.76), Vector3(-0.92, FLOOR_Y + 0.5, -1.75), FacilityShapes.DETAIL, true, IRON)
	s.deco(Vector3(0.02, 0.3, 0.4), Vector3(-0.61, FLOOR_Y + 0.5, -1.75), Color(0.9, 0.36, 0.1))
	PlantShapes.drum(s, Transform3D(Basis(), Vector3(-0.98, FLOOR_Y + 1.0, -1.75)), 0.09, ROOF_Y - FLOOR_Y - 0.6, 10, IRON)
	s.box(Vector3(0.42, 0.44, 1.3), Vector3(0.98, FLOOR_Y + 0.22, 1.9), FacilityShapes.DETAIL, true, Color(0.35, 0.26, 0.17))
	s.box(Vector3(0.42, 0.44, 1.3), Vector3(0.98, FLOOR_Y + 0.22, -1.9), FacilityShapes.DETAIL, true, Color(0.35, 0.26, 0.17))
	var data := s.finish("metro_train", Transform3D.IDENTITY)
	for b: Dictionary in s.boxes:
		if not b["collide"]:
			continue
		var cs := CollisionShape3D.new()
		var shape := BoxShape3D.new()
		shape.size = b["size"]
		cs.shape = shape
		cs.transform = b["xform"]
		add_child(cs)
		solids.append(cs)
	var mi := MeshInstance3D.new()
	mi.name = "Mesh"
	mi.mesh = TerrainChunk.building_mesh(data)
	add_child(mi)


func _add_part(kind: String, at: Vector3, size: Vector3, way: float) -> void:
	var p := MetroTrainPart.new()
	p.setup(kind, size, way)
	p.position = at
	add_child(p)


## 조작대에 선 자리(way = 앞이 되는 쪽, 1 = 노선의 앞).
func seat(way: float) -> Vector3:
	return global_transform * Vector3(SEAT.x, SEAT.y, -way * SEAT.z)


## 이 점이 열차 칸 안인지.
func is_inside(p: Vector3) -> bool:
	var q := global_transform.affine_inverse() * p
	return absf(q.x) < HALF_W + 0.05 and absf(q.z) < HALF_LEN and q.y > FLOOR_Y - 0.4 and q.y < ROOF_Y


## 달리는 모습: 가는 쪽 전조등과 달리는 소리(빠를수록 크고 높게). heading = 켤 전조등 쪽(0이면 끔).
func show_state(speed: float, heading: float) -> void:
	for i in 2:
		var lit := heading != 0.0 and (heading > 0.0) == (i == 0)
		_beams[i].visible = lit
		_lenses[i].material_override = FacilityNodes.lamp_material(Color(1.0, 0.92, 0.75) if lit else Color(0.5, 0.48, 0.44), 4.0 if lit else 0.0)
	if _run != null:
		var k := clampf(speed / 14.0, 0.0, 1.0)
		_run.volume_db = lerpf(-28.0, -3.0, sqrt(k)) if speed > 0.1 else -80.0
		_run.pitch_scale = lerpf(0.6, 1.15, k)
