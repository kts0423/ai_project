## 차의 겉모습: 차체·유리·등·핸들·바퀴 조각(tools/art/build_vehicles.py --drive)과 앞등 불빛, 짐칸에 보이는 짐.
class_name VehicleView
extends Node3D

const DIR := "res://assets/models/vehicles/"
const VIEW_DISTANCE := 190.0
const INSIDE_DISTANCE := 40.0  # 핸들처럼 작은 조각
const MOTOR_AT := Vector3(0, 0.6, -2.34)
const CARGO_MODELS := ["props/wood_chest", "props/carton", "props/mil_crate"]
const CARGO_AT := [0.02, 0.3, 0.65]  # 짐이 이만큼 차면 하나씩 더 보인다

const RIM := 0.186  # 핸들 테 반지름
const HANDS_TURN := 1.25  # 손이 핸들을 따라 도는 한계(라디안). 더 돌리면 테가 손 안에서 미끄러진다
const ELBOW := Vector3(0.3, -0.42, 0.02)  # 팔꿈치가 있을 만한 곳(눈 기준, 오른팔). 손이 테를 감는 각도를 여기에 맞춘다
const ARM := 0.53  # 어깨에서 핸들까지 편하게 닿는 거리(m)

static var _parts: Dictionary = {}  # 모델 -> {조각 이름: Mesh}
static var _mats: Dictionary = {}

var def: Dictionary
var wheels: Array[Node3D] = []  # Vehicle.wheels와 같은 순서
var _steer: Node3D
var _steer_rest := Basis.IDENTITY
var _motor: Node3D
var _lamp: MeshInstance3D
var _tail: MeshInstance3D
var _beam: SpotLight3D
var _cargo: Array[Node3D] = []
var _hands: Dictionary = {}  # "right"/"left" -> ArmRig. 직접 모는 사람의 눈에만 보이는 팔
var _rider: Node3D  # 모는 사람의 눈(앞 = -Z). 두 팔이 여기에 달린다
var _hands_key := ""
var _lean := Vector3.ZERO  # 핸들이 팔보다 멀면 몸을 숙여 어깨가 나간 만큼
var _turned := 0.0  # 핸들이 돌아간 각


## 모델 조각 {이름: Mesh}. 파일이 없으면 {}.
static func load_parts(model: String) -> Dictionary:
	if not _parts.has(model):
		var out := {}
		var path := DIR + model + ".glb"
		var scene: PackedScene = load(path) if ResourceLoader.exists(path) else null
		if scene != null:
			var root := scene.instantiate()
			for n: MeshInstance3D in root.find_children("*", "MeshInstance3D", true, false):
				out[str(n.name)] = n.mesh
			root.free()
		_parts[model] = out
	return _parts[model]


## 몰기 시작할 때 읽느라 멈칫하지 않게 미리 읽는다.
static func preload_models() -> void:
	for kind: String in VehicleDB.kinds() + VehicleDB.boat_kinds() + VehicleDB.heli_kinds():
		var model: String = VehicleDB.get_def(kind)["model"]
		load_parts(model)
		material(model, "body")
	HeliView.preload_discs()


## 조각의 재질: 차체는 구운 그림, 유리는 때 낀 투명, 등은 켰을 때 빛남.
static func material(model: String, look: String) -> Material:
	var key := "%s|%s" % [model, look]
	if _mats.has(key):
		return _mats[key]
	var m: StandardMaterial3D
	match look:
		"glass":
			m = StandardMaterial3D.new()
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			m.albedo_color = Color(0.5, 0.56, 0.55, 0.13)
			m.roughness = 0.12
			m.metallic_specular = 0.6
			m.cull_mode = BaseMaterial3D.CULL_DISABLED
		"lamp_on", "tail_on", "brake_on":
			m = (material(model, "body") as StandardMaterial3D).duplicate()
			m.emission_enabled = true
			m.emission = Color(1.0, 0.93, 0.78) if look == "lamp_on" else Color(1.0, 0.09, 0.05)
			m.emission_energy_multiplier = {"lamp_on": 3.5, "tail_on": 0.8, "brake_on": 2.6}[look]
		_:
			m = ModelLibrary.vehicle_material(model)
	_mats[key] = m
	return m


func setup(p_def: Dictionary, wheel_list: Array) -> void:
	def = p_def
	name = "View"
	var model: String = def["model"]
	var parts := load_parts(model)
	_piece(self, parts["body"], material(model, "body"), VIEW_DISTANCE)
	if parts.has("glass"):
		_piece(self, parts["glass"], material(model, "glass"), VIEW_DISTANCE).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if parts.has("lamp"):
		_lamp = _piece(self, parts["lamp"], material(model, "body"), VIEW_DISTANCE)
		_tail = _piece(self, parts["tail"], material(model, "body"), VIEW_DISTANCE)
	if parts.has("motor"):  # 배 뒤에 매단 엔진
		_motor = Node3D.new()
		_motor.position = MOTOR_AT
		add_child(_motor)
		_piece(_motor, parts["motor"], material(model, "body"), VIEW_DISTANCE)
	_steer = Node3D.new()
	var at: Array = def["steer_wheel"]
	_steer.position = Vector3(at[0], at[1], at[2])
	_steer_rest = Basis(Vector3.RIGHT, deg_to_rad(float(def["steer_tilt"])))
	_steer.basis = _steer_rest
	add_child(_steer)
	_piece(_steer, parts["steer"], material(model, "body"), INSIDE_DISTANCE)
	for w: Dictionary in wheel_list:
		var hub := Node3D.new()
		hub.position = Vector3(w["x"], w["r"], w["z"])
		add_child(hub)
		var mi := _piece(hub, parts[w["mesh"]], material(model, "body"), VIEW_DISTANCE)
		if w["x"] < 0.0:
			mi.rotation.y = PI  # 휠 바깥 면이 밖을 보게
		wheels.append(hub)
	_beam = SpotLight3D.new()
	var l: Array = def["lights"]
	_beam.position = Vector3(0.0, l[1], l[2])
	_beam.rotation_degrees = Vector3(-4.0, 180.0, 0.0)
	_beam.spot_range = 70.0
	_beam.spot_angle = 34.0
	_beam.spot_angle_attenuation = 1.4
	_beam.spot_attenuation = 0.55
	_beam.light_energy = 16.0
	_beam.light_color = Color(1.0, 0.94, 0.82)
	_beam.light_volumetric_fog_energy = 0.0
	_beam.visible = false
	add_child(_beam)
	for i in (def["cargo"] as Array).size():
		var c: Array = def["cargo"][i]
		var box := Node3D.new()
		box.position = Vector3(c[0], c[1], c[2])
		box.rotation.y = [0.12, -0.2, 1.62][i]
		box.visible = false
		add_child(box)
		for p: Dictionary in ModelLibrary.build({"parts": [{"mesh": CARGO_MODELS[i]}], "fit": Vector3(0.62, 0.42, 0.62)}):
			var mi := _piece(box, p["mesh"], p["material"], INSIDE_DISTANCE * 2.0)
			mi.transform = p["xform"]
		_cargo.append(box)


func _piece(parent: Node3D, mesh: Mesh, mat: Material, far: float) -> MeshInstance3D:
	var mi := MeshInstance3D.new()
	mi.mesh = mesh
	mi.material_override = mat
	mi.visibility_range_end = far
	parent.add_child(mi)
	return mi


func show_lights(on: bool, braking: bool) -> void:
	var model: String = def["model"]
	_beam.visible = on
	if _lamp == null:
		return
	_lamp.material_override = material(model, "lamp_on" if on else "body")
	_tail.material_override = material(model, "brake_on" if braking else ("tail_on" if on else "body"))


func show_cargo(share: float) -> void:
	for i in _cargo.size():
		_cargo[i].visible = share >= CARGO_AT[i]


## i번째 바퀴: 달려 있는가, 높이(차 기준), 조향각, 굴러간 각도.
func pose_wheel(i: int, fitted: bool, y: float, steer: float, roll: float) -> void:
	var hub := wheels[i]
	hub.visible = fitted
	hub.position.y = y
	hub.basis = Basis(Vector3.UP, steer) * Basis(Vector3.RIGHT, roll)


func pose_steer(angle: float) -> void:
	_turned = angle
	_steer.basis = _steer_rest * Basis(Vector3.BACK, angle)
	_place_hands()


## 배의 엔진을 키 각도만큼 돌린다.
func pose_motor(angle: float) -> void:
	if _motor != null:
		_motor.rotation.y = -angle


## 모는 사람의 손을 핸들(뗏목은 노)에 얹는다. sides = 얹을 손, look = 입은 장갑과 소매(WornGear.look).
func show_hands(sides: Array, look: Dictionary) -> void:
	var key := "%s%s" % [sides, look]
	if key == _hands_key:
		return
	_hands_key = key
	if _rider == null:
		if sides.is_empty():
			return
		var e: Array = def["eye"]
		_rider = Node3D.new()
		_rider.name = "Rider"
		_rider.transform = Transform3D(Basis(Vector3.UP, PI), Vector3(e[0], e[1], e[2]))  # 차 앞은 +Z
		add_child(_rider)
		_lean = _lean_to(_rider.transform.affine_inverse() * (_steer.position - Vector3(RIM, 0, 0)))
		for side: String in ["right", "left"]:
			_hands[side] = ArmRig.new(side, false)
			_rider.add_child(_hands[side])
	for side: String in _hands:
		_hands[side].visible = sides.has(side)
		_hands[side].wear(look)
	_place_hands()


func hand_shown(side: String) -> bool:
	return _hands.has(side) and _hands[side].visible


func _place_hands() -> void:
	for side: String in _hands:
		var out := 1.0 if side == "left" else -1.0  # 차 앞이 +Z라 왼쪽이 +X
		var turn := HANDS_TURN * tanh(_turned / HANDS_TURN)
		_hold(side, "rim", Transform3D(_steer_rest * Basis(Vector3.BACK, turn), _steer.position), Vector3(out * RIM, 0.0, 0.0), Vector3.UP)


## 오른손이 p(눈 기준)에 닿게 숙이는 만큼.
static func _lean_to(p: Vector3) -> Vector3:
	var way := p - ArmRig.SHOULDER + Vector3(0, 0.04, 0)
	var far := -way.z - sqrt(maxf(ARM * ARM - way.x * way.x - way.y * way.y, 0.0))
	return Vector3(0, -0.04, -far) if far > 0.0 else Vector3.ZERO


## 막대(핸들 테 rim, 노·조종간 pole)를 쥔다. at = 쥘 곳, up = 엄지가 향하는 쪽(잡은 물건 기준), elbow·lean = 팔꿈치가 있는 쪽과 어깨가 나간 만큼(오른팔, 눈 기준).
func _hold(side: String, bar: String, thing: Transform3D, at: Vector3, up: Vector3, elbow := ELBOW, lean := _lean) -> void:
	var arm: ArmRig = _hands[side]
	if not arm.visible:
		return
	var seen := _rider.transform.affine_inverse() * thing
	var mirror := HandPose.MIRROR if arm.left else Vector3.ONE
	arm.shoulder = ArmRig.SHOULDER + lean
	arm.budget = 1.0
	arm.put(HandPose.of(bar, "right").around(seen * at * mirror, seen.basis * up * mirror, elbow + Vector3(0, 0, lean.z)))
