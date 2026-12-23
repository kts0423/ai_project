## 차의 겉모습: 차체·유리·등·핸들·바퀴 조각(tools/art/build_vehicles.py --drive)과 앞등 불빛, 짐칸에 보이는 짐.
class_name VehicleView
extends Node3D

const DIR := "res://assets/models/vehicles/"
const VIEW_DISTANCE := 190.0
const INSIDE_DISTANCE := 40.0  # 핸들처럼 작은 조각
const MOTOR_AT := Vector3(0, 0.6, -2.34)
const CARGO_MODELS := ["props/wood_chest", "props/carton", "props/mil_crate"]
const CARGO_AT := [0.02, 0.3, 0.65]  # 짐이 이만큼 차면 하나씩 더 보인다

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
	for kind: String in VehicleDB.kinds() + VehicleDB.boat_kinds():
		var model: String = VehicleDB.get_def(kind)["model"]
		load_parts(model)
		material(model, "body")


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
	_steer.basis = _steer_rest * Basis(Vector3.BACK, angle)


## 배의 엔진을 키 각도만큼 돌린다.
func pose_motor(angle: float) -> void:
	if _motor != null:
		_motor.rotation.y = -angle


## 노 젓기: phase는 저은 만큼(π마다 반대쪽), push는 힘(0이면 가만히 걸쳐 둠).
func pose_paddle(phase: float, push: float) -> void:
	var side := 1.0 if fposmod(phase, TAU) < PI else -1.0
	var k := sin(fposmod(phase, PI))
	_steer.position = Vector3(side * 0.78, 0.95 + (1.0 - k) * 0.22, 0.42 - cos(fposmod(phase, PI)) * 0.42 * push)
	_steer.basis = Basis(Vector3.BACK, side * 0.62) * Basis(Vector3.RIGHT, -cos(fposmod(phase, PI)) * 0.5 * push)
