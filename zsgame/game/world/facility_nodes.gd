## 큰 시설 건물에 붙는 노드 만들기: 고정 사다리, 비상 발전기, 무기고 셔터, 철탑 경고등, 조작 장치·굴뚝 연기·터빈 소리, 지하의 천장등·유리 통·층 숨기기, 지하철역의 호출기·역 이름판.
class_name FacilityNodes
extends RefCounted


static func make(spec: Dictionary) -> Node3D:
	var n: Node3D
	match str(spec["kind"]):
		"ladder":
			n = FixedLadder.new()
			(n as FixedLadder).height = float(spec["height"])
		"shutter":
			n = FacilityShutter.new()
			(n as FacilityShutter).setup(spec)
		"crew_shutter":
			n = CrewShutter.new()
			(n as CrewShutter).setup(spec)
		"generator":
			n = FacilityGenerator.new()
			(n as FacilityGenerator).setup(spec)
		"secure_door":
			n = SecureDoor.new()
			(n as SecureDoor).setup(spec)
		"beacon":
			n = _beacon()
		"device":
			n = FacilityDevice.new()
			(n as FacilityDevice).setup(spec)
		"smoke":
			n = FacilityPlume.new()
			(n as FacilityPlume).setup(spec)
		"lamp":
			n = FacilityLamp.new()
			(n as FacilityLamp).setup(spec)
		"depths":
			n = FacilityDepths.new()
			(n as FacilityDepths).setup(spec)
		"tank", "vat":
			n = FacilityTank.new()
			(n as FacilityTank).setup(spec)
		"lookout":
			n = Lookout.new()
			(n as Lookout).place = str(spec.get("facility", ""))
		"light_beam":
			n = LighthouseLamp.new()
		"plant_hum":
			n = FacilityHum.new()
			(n as FacilityHum).setup(spec)
		"bucket_wheel":
			n = BucketWheel.new()
			(n as BucketWheel).setup(spec)
		"ore_belt":
			n = OreBelt.new()
			(n as OreBelt).setup(spec)
		"vending":
			n = VendingMachine.new()
			(n as VendingMachine).setup(spec)
		"recycler":
			n = Recycler.new()
			(n as Recycler).setup(spec)
		"cave_glow":
			n = CaveGlow.new()
			(n as CaveGlow).look = str(spec["look"])
		"metro_call":
			n = MetroCall.new()
			(n as MetroCall).station = str(spec.get("facility", ""))
		"metro_sign":
			n = MetroSign.new()
			(n as MetroSign).setup(spec)
	n.position = spec["pos"]
	if spec.has("basis"):
		n.basis = spec["basis"]
	else:
		n.rotation.y = float(spec.get("yaw", 0.0))
	return n


## 철탑 꼭대기의 붉은 등(보이기만).
static func _beacon() -> Node3D:
	var mi := MeshInstance3D.new()
	var s := SphereMesh.new()
	s.radius = 0.16
	s.height = 0.32
	s.radial_segments = 10
	s.rings = 5
	mi.mesh = s
	mi.name = "Beacon"
	mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	mi.material_override = lamp_material(Color(1.0, 0.16, 0.1), 3.0)
	return mi


static var _lamps: Dictionary = {}


static func lamp_material(c: Color, energy: float) -> StandardMaterial3D:
	var key := "%s|%.2f" % [c.to_html(), energy]
	if not _lamps.has(key):
		var m := StandardMaterial3D.new()
		m.albedo_color = c.darkened(0.3)
		m.emission_enabled = energy > 0.0
		m.emission = c
		m.emission_energy_multiplier = energy
		_lamps[key] = m
	return _lamps[key]


static func solid(size: Vector3, pos: Vector3, layer: int) -> StaticBody3D:
	var body := StaticBody3D.new()
	body.collision_layer = layer
	body.collision_mask = 0
	var cs := CollisionShape3D.new()
	var b := BoxShape3D.new()
	b.size = size
	cs.shape = b
	cs.position = pos
	body.add_child(cs)
	return body


static func box_mesh(size: Vector3, pos: Vector3, mat: Material, basis := Basis()) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	var b := BoxMesh.new()
	b.size = size
	mi.mesh = b
	mi.transform = Transform3D(basis, pos)
	mi.material_override = mat
	mi.visibility_range_end = 120.0
	return mi
