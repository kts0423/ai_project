## 헬기의 겉모습: 도는 큰 날개와 꼬리 날개(빠르면 흐린 원판으로 바뀐다), 기우는 조종간, 당기는 상승 레버, 그 위에 얹은 두 손.
class_name HeliView
extends VehicleView

const BLUR_AT := 0.62  # 이보다 빨리 돌면 날개 대신 원판이 보인다
const SPIN_FAST := 26.0  # 다 돌 때의 빠르기(라디안/초)
const TAIL_FAST := 47.0
const BLUR_SLOW := 0.23  # 원판의 무늬는 이만큼 느리게 돌아 깜빡이지 않는다
const STICK_LEAN := 0.6  # 기울기 1라디안에 조종간이 눕는 각
const LEVER_PULL := 0.3
const DISC_PX := 128

static var _discs: Dictionary = {}  # 날개 수 -> ImageTexture

var _lever: Node3D
var _spins: Array[Dictionary] = []  # {hub, blades, disc, axis, fast}


static func preload_discs() -> void:
	for kind: String in VehicleDB.heli_kinds():
		var r: Dictionary = VehicleDB.get_def(kind)
		disc_texture(int(r["blades"][0]))
		disc_texture(int(r["blades"][1]))


func setup(p_def: Dictionary, wheel_list: Array) -> void:
	super(p_def, wheel_list)
	var model: String = def["model"]
	var parts := load_parts(model)
	var r: Array = def["rotor"]
	var t: Array = def["tail_rotor"]
	_add_spin(parts["rotor"], Vector3(r[0], r[1], r[2]), float(r[3]), Vector3.UP, SPIN_FAST, int(def["blades"][0]))
	_add_spin(parts["tail_rotor"], Vector3(t[0], t[1], t[2]), float(t[3]), Vector3.RIGHT, TAIL_FAST, int(def["blades"][1]))
	_lever = Node3D.new()
	var l: Array = def["lever"]
	_lever.position = Vector3(l[0], l[1], l[2])
	add_child(_lever)
	_piece(_lever, parts["lever"], material(model, "body"), INSIDE_DISTANCE)


func _add_spin(mesh: Mesh, at: Vector3, radius: float, axis: Vector3, fast: float, count: int) -> void:
	var hub := Node3D.new()
	hub.position = at
	add_child(hub)
	var blades := _piece(hub, mesh, material(def["model"], "body"), VIEW_DISTANCE)
	var plane := PlaneMesh.new()
	plane.size = Vector2.ONE * radius * 2.0
	var disc := _piece(hub, plane, _disc_material(count), VIEW_DISTANCE)
	if axis == Vector3.RIGHT:
		disc.basis = Basis(Vector3.BACK, PI * 0.5)
	disc.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	disc.visible = false
	_spins.append({"hub": hub, "blades": blades, "disc": disc, "axis": axis, "fast": fast, "angle": 0.0})


static func _disc_material(count: int) -> StandardMaterial3D:
	var key := "disc|%d" % count
	if not _mats.has(key):
		var m := StandardMaterial3D.new()
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.albedo_texture = disc_texture(count)
		m.roughness = 0.8
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		_mats[key] = m
	return _mats[key]


## 빠르게 도는 날개가 남기는 흐린 원판: 날개마다 옅어지는 꼬리, 노란 끝, 가운데 축.
static func disc_texture(count: int) -> ImageTexture:
	if _discs.has(count):
		return _discs[count]
	var img := Image.create_empty(DISC_PX, DISC_PX, true, Image.FORMAT_RGBA8)
	var mid := (DISC_PX - 1) * 0.5
	for y in DISC_PX:
		for x in DISC_PX:
			var d := Vector2(x - mid, y - mid) / mid
			var r := d.length()
			var a := 0.0
			var c := Color(0.05, 0.052, 0.056)
			if r < 0.045:
				a = 0.95
			elif r < 1.0:
				var tail := fposmod(d.angle() * count / TAU, 1.0)
				a = (0.1 + 0.2 * tail * tail) * smoothstep(0.03, 0.12, r) * smoothstep(1.0, 0.97, r)
				if r > 0.93:
					c = Color(0.42, 0.31, 0.05)
			img.set_pixel(x, y, Color(c, a))
	img.generate_mipmaps()
	_discs[count] = ImageTexture.create_from_image(img)
	return _discs[count]


## 날개 회전(0~1), 원하는 기울기, 상승 레버, 방향 페달을 겉모습에 옮긴다.
func fly(delta: float, rotor: float, lean: Vector2, throttle: float, _pedal: float) -> void:
	var blur := rotor > BLUR_AT
	for s in _spins:
		var hub: Node3D = s["hub"]
		if rotor > 0.004:
			s["angle"] = fposmod(float(s["angle"]) + delta * rotor * float(s["fast"]) * (BLUR_SLOW if blur else 1.0), TAU)
			hub.basis = Basis(s["axis"], s["angle"])
		var blades: MeshInstance3D = s["blades"]
		var disc: MeshInstance3D = s["disc"]
		if disc.visible != blur:
			disc.visible = blur
			blades.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_SHADOWS_ONLY if blur else GeometryInstance3D.SHADOW_CASTING_SETTING_ON
	var k := 1.0 - exp(-12.0 * delta)
	_steer.basis = _steer.basis.orthonormalized().slerp(Basis(Vector3.RIGHT, lean.y * STICK_LEAN) * Basis(Vector3.BACK, lean.x * STICK_LEAN), k)
	_lever.rotation.x = lerpf(_lever.rotation.x, -throttle * LEVER_PULL, k)
	_place_hands()


func pose_steer(_angle: float) -> void:
	pass


## 오른손은 조종간 끝, 왼손은 상승 레버.
func _place_hands() -> void:
	if _hands.is_empty():
		return
	var e: Array = def["eye"]
	for side: String in _hands:
		var out := 1.0 if side == "left" else -1.0
		var elbow := Vector3(e[0], e[1], e[2]) + Vector3(out * 0.3, -0.62, -0.06)
		var hold := _lever.transform if side == "left" else _steer.transform
		var at := Vector3(0.0, 0.123, 0.335) if side == "left" else Vector3(0.0, float(def["grip"]) - 0.02, 0.0)
		var to := (elbow - hold * at).normalized()
		var t := ModelLibrary.arm_transform({"at": at, "thumb": Vector3(0, 0.345, 0.939) if side == "left" else Vector3.UP}, hold, to)
		var z := t.basis.z.slerp(to, WRIST)
		var x := t.basis.y.cross(z).normalized()
		_hands[side].transform = Transform3D(Basis(x, z.cross(x), z), t.origin)
