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
const WRIST := 0.7  # 손목이 꺾이는 몫(0 = 늘 테와 직각)
const PADDLE_LOW := 0.0  # 노를 잡는 두 손의 높이(노 기준)
const PADDLE_HIGH := 0.56
const PADDLE_PULL := 0.68  # 노 젓는 한 번에서 물을 미는 몫. 나머지는 반대쪽으로 넘기는 동안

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
var _hands: Dictionary = {}  # "right"/"left" -> MeshInstance3D. 직접 모는 사람의 눈에만 보이는 손
var _hands_key := ""
var _turned := 0.0  # 핸들이 돌아간 각
var _paddle_side := 1.0  # 노가 있는 쪽: 왼쪽 +1 ↔ 오른쪽 -1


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


## 노 젓기: phase는 저은 만큼(π마다 반대쪽), push는 힘(0이면 가만히 걸쳐 둠).
## 한쪽에서 앞에서 뒤로 물을 밀고, 노깃을 뱃머리 위로 들어 반대쪽으로 넘긴다.
func pose_paddle(phase: float, push: float) -> void:
	var side := 1.0 if fposmod(phase, TAU) < PI else -1.0
	var u := fposmod(phase, PI) / PI
	var reach := cos(PI * u / PADDLE_PULL)  # 노깃이 앞 +1 → 뒤 -1
	var lift := 0.0
	_paddle_side = side
	if u > PADDLE_PULL:
		var t := smoothstep(0.0, 1.0, (u - PADDLE_PULL) / (1.0 - PADDLE_PULL))
		reach = lerpf(-1.0, 1.0, t)
		lift = sin(PI * t)
		_paddle_side = side * (1.0 - 2.0 * t)
	_steer.position = Vector3(_paddle_side * 0.72, 0.92 + lift * 0.1, 0.16)
	_steer.basis = Basis(Vector3.BACK, _paddle_side * 0.62) * Basis(Vector3.RIGHT, -reach * 0.42 * push - lift * 1.25)
	_place_hands()


## 모는 사람의 손을 핸들(뗏목은 노)에 얹는다. sides = 얹을 손, look = 입은 장갑과 소매(WornGear.look).
func show_hands(sides: Array, look: Dictionary) -> void:
	var key := "%s%s" % [sides, look]
	if key == _hands_key:
		return
	_hands_key = key
	for side: String in ["right", "left"]:
		if not sides.has(side):
			if _hands.has(side):
				_hands[side].visible = false
			continue
		if not _hands.has(side):
			var mi := MeshInstance3D.new()
			mi.name = side.capitalize() + "Hand"
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			mi.layers = ViewModel.NEAR_LAYER
			add_child(mi)
			_hands[side] = mi
		_hands[side].mesh = ArmMesh.mesh_for(side, "grip", look)
		_hands[side].visible = true
	_place_hands()


func hand_shown(side: String) -> bool:
	return _hands.has(side) and _hands[side].visible


func _place_hands() -> void:
	if _hands.is_empty():
		return
	var e: Array = def["eye"]
	for side: String in _hands:
		var out := 1.0 if side == "left" else -1.0  # 차 앞이 +Z라 왼쪽이 +X
		var elbow := Vector3(e[0], e[1], e[2]) + Vector3(out * 0.34, -0.5, 0.02)
		var hold: Transform3D
		var at: Vector3
		if bool(def.get("row", false)):
			hold = _steer.transform
			at = Vector3(0.0, lerpf(PADDLE_HIGH, PADDLE_LOW, (out * _paddle_side + 1.0) * 0.5), 0.0)
		else:
			hold = Transform3D(_steer_rest * Basis(Vector3.BACK, HANDS_TURN * tanh(_turned / HANDS_TURN)), _steer.position)
			at = Vector3(out * RIM, 0.0, 0.0)
		var to := (elbow - hold * at).normalized()
		var t := ModelLibrary.arm_transform({"at": at, "thumb": Vector3.UP}, hold, to)
		var z := t.basis.z.slerp(to, WRIST)  # 손목을 조금 꺾어 팔꿈치가 몸 쪽에 남는다
		var x := t.basis.y.cross(z).normalized()
		_hands[side].transform = Transform3D(Basis(x, z.cross(x), z), t.origin)
