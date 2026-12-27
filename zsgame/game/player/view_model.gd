## 1인칭 화면의 손·팔과 든 물건. 카메라 자식으로, 자세를 한곳에서 합친다:
## 물건의 기본 자세(data/models.json held.view) + 꺼내기 + 걸음 흔들림 + 휘두르기 + 반동 + 재장전.
## 손은 든 물건에 붙어 따라가고(held.hands), 맨손이면 주먹 두 개가 화면 아래에 보인다.
class_name ViewModel
extends Node3D

const NEAR_LAYER := 2  # 눈앞의 손과 든 물건의 그리기 층. 손전등의 센 빛에서 빼서 하얗게 타지 않게 한다
const DRAW_TIME := 0.28  # 물건을 꺼내 드는 시간(초)
const DRAW_DROP := 0.32  # 꺼내기 시작할 때 화면 아래로 내려간 거리(m)
const RECOIL_TIME := 0.12
const SWING_COOLDOWN_RATIO := 0.9  # 휘두르기 동작은 공격 간격 안에 끝난다
const SWING_MAX_TIME := 0.6
const RELOAD_TILT := Vector3(16.0, 8.0, -34.0)  # 재장전 때 총을 기울이는 각도(도)
const RELOAD_DROP := Vector3(-0.05, 0.05, -0.05)
const QUIVER := Vector3(0.24, -0.5, -0.2)  # 새 화살을 꺼내는 오른손 위치(카메라 기준, 화면 아래)
const POUCH := Vector3(-0.12, -0.52, -0.36)  # 새 탄창을 꺼내는 왼손 위치(카메라 기준, 화면 아래)

## 휘두르기 동작표: [진행도, 앞뒤 기울기(도), 좌우(도), 비틀기(도), 이동(m), 팔꿈치를 옆으로 내리는 정도(0~1)]. 어깨(SWING_PIVOT)를 중심으로 돈다.
const SWING_PIVOT := Vector3(0.24, -0.38, -0.02)
const SWINGS := {
	"chop": [
		[0.0, 0.0, 0.0, 0.0, Vector3.ZERO, 0.0],
		[0.16, 14.0, -16.0, -8.0, Vector3(0.02, 0.03, 0.02), 0.0],
		[0.38, -42.0, 26.0, 16.0, Vector3(-0.04, 0.32, -0.14), 1.0],
		[0.52, -54.0, 34.0, 22.0, Vector3(-0.07, 0.33, -0.12), 1.0],
		[1.0, 0.0, 0.0, 0.0, Vector3.ZERO, 0.0],
	],
	"throw": [
		[0.0, 0.0, 0.0, 0.0, Vector3.ZERO, 0.0],
		[0.12, 26.0, -8.0, 0.0, Vector3(0.02, 0.05, 0.1), 0.0],
		[0.34, -48.0, 14.0, 0.0, Vector3(-0.04, 0.22, -0.26), 1.0],
		[0.6, -70.0, 18.0, 0.0, Vector3(-0.05, 0.05, -0.2), 1.0],
		[1.0, -80.0, 0.0, 0.0, Vector3(0, -0.4, 0.05), 1.0],
	],
	"thrust": [
		[0.0, 0.0, 0.0, 0.0, Vector3.ZERO, 0.0],
		[0.18, 3.0, -4.0, 0.0, Vector3(0.02, -0.01, 0.08), 0.0],
		[0.40, -34.0, 10.0, 0.0, Vector3(-0.08, 0.17, -0.24), 1.0],
		[0.52, -34.0, 10.0, 0.0, Vector3(-0.08, 0.17, -0.22), 1.0],
		[1.0, 0.0, 0.0, 0.0, Vector3.ZERO, 0.0],
	],
}
const SWING_ELBOW := {"right": Vector3(0.6, -0.75, -0.1), "left": Vector3(-0.6, -0.75, -0.1)}  # 다 휘둘렀을 때 팔꿈치 방향(카메라 기준)
## 주먹 지르기: 지르는 손의 [진행도, 이동(m)]
const PUNCH := [[0.0, Vector3.ZERO], [0.15, Vector3(0.03, -0.03, 0.08)], [0.38, Vector3(-0.17, 0.13, -0.30)], [0.5, Vector3(-0.17, 0.13, -0.28)], [1.0, Vector3.ZERO]]
## 재장전 중 왼손: [진행도, 어디에]. grip = 원래 잡던 곳, mag = 탄창, pouch = 주머니(화면 아래)
const RELOAD_LEFT := [[0.0, "grip"], [0.16, "mag"], [0.28, "mag"], [0.46, "pouch"], [0.54, "pouch"], [0.74, "mag"], [0.84, "mag"], [1.0, "grip"]]

@onready var weapon: MeshInstance3D = $WeaponView

var unseen := false  # 다른 화면의 사람의 손: 아무도 보지 않으므로 만들지 않는다
var item_id := ""
var bob := Vector3.ZERO
var arms: Dictionary = {}  # "right"/"left" -> MeshInstance3D

var _box_mesh: Mesh
var _rest := Transform3D.IDENTITY  # 지금 든 물건의 기본 자세
var _hands: Dictionary = {}  # 손 -> {at, thumb, elbow}(ModelLibrary.held_hands)
var _mag_hand: Dictionary = {}  # 탄창을 잡은 왼손
var _draw_left := 0.0
var _swing := -1.0  # 진행도 0~1, 음수 = 안 휘두름
var _swing_time := 0.4
var _swing_keys: Array = []
var _punch_hand := "left"
var _kick := 0.0  # 반동 1 → 0
var _kick_amount := 0.0
var _reload := -1.0  # 진행도 0~1, 음수 = 재장전 아님
var _look: Dictionary = {}  # 입은 장갑·옷의 색(WornGear.look)
var bow: BowView  # 활을 들었을 때만
var crossbow: CrossbowView  # 석궁을 들었을 때만
var fitted: Array = []  # 든 총에 단 부착물(다음 show_item부터 보임)
var _aim := Transform3D.IDENTITY  # 활·총을 겨눈 자세
var _pull := 0.0
var _aim_amount := 0.0  # 총을 눈앞으로 올린 정도 0~1
var _nock := -1.0  # 쏜 뒤 다음 화살을 거는 진행도 0~1, 음수 = 아님
var _nock_time := 0.5
var _nock_from := Vector3.ZERO  # 놓은 순간 오른손이 있던 곳(물건 기준)
var _has_arrow := false
var _thrown := false  # 던진 직후: 손이 비었다가 다음 것을 꺼낸다


func _ready() -> void:
	set_process(not unseen)
	visible = not unseen
	_box_mesh = weapon.mesh
	weapon.layers = NEAR_LAYER
	for side: String in ["right", "left"]:
		var mi := MeshInstance3D.new()
		mi.name = side.capitalize() + "Arm"
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.layers = NEAR_LAYER
		add_child(mi)
		arms[side] = mi
	show_item("", false)


func _process(delta: float) -> void:
	if is_idle():
		return
	_draw_left = maxf(0.0, _draw_left - delta)
	_kick = maxf(0.0, _kick - delta / RECOIL_TIME)
	if _nock >= 0.0:
		_nock += delta / _nock_time
		if _nock >= 1.0:
			_nock = -1.0
	if _swing >= 0.0:
		_swing += delta / _swing_time
		if _swing >= 1.0:
			_swing = -1.0
			if _thrown:
				show_item(item_id)
	apply_pose()


## 움직이는 동작이 없음(자세가 걸음 흔들림에만 따름).
func is_idle() -> bool:
	return _draw_left <= 0.0 and _kick <= 0.0 and _swing < 0.0 and _nock < 0.0


## 입은 장갑과 소매를 손에 보인다. 빈 Dictionary = 맨팔에 걷은 소매.
func set_look(look: Dictionary) -> void:
	if unseen or look == _look:
		return
	_look = look
	_dress_arms()


## 쥐는 자세와 입은 것에 맞는 팔 모양.
func _dress_arms() -> void:
	for side: String in _hands:
		(arms[side] as MeshInstance3D).mesh = ArmMesh.mesh_for(side, _hands[side]["pose"], _look)


## 든 물건 바꾸기. 빈 문자열 = 맨손. draw = 아래에서 꺼내 드는 동작.
func show_item(id: String, draw := true) -> void:
	item_id = id
	if unseen:
		return
	_swing = -1.0
	_kick = 0.0
	_reload = -1.0
	_thrown = false
	_nock = -1.0
	_pull = 0.0
	bow = null
	crossbow = null
	_draw_left = DRAW_TIME if draw else 0.0
	_rest = ModelLibrary.held_view(id)
	_aim = ModelLibrary.fitted_aim(id, fitted)
	_aim_amount = 0.0
	_hands = ModelLibrary.held_hands(id)
	_mag_hand = ModelLibrary.held_magazine_hand(id)
	_dress_arms()
	for side: String in arms:
		arms[side].visible = _hands.has(side)
	weapon.visible = not id.is_empty()
	for c in weapon.get_children():
		if c.name.begins_with("Held"):
			c.free()
	if weapon.visible:
		_build_weapon()
	apply_pose()


func _build_weapon() -> void:
	if not ItemDB.get_bow(item_id).is_empty():
		weapon.mesh = null
		weapon.material_override = null
		bow = BowView.new()
		bow.name = "HeldBow"
		weapon.add_child(bow)
		return
	if bool(ModelLibrary.cfg["held"].get(item_id, {}).get("crossbow", false)):
		weapon.mesh = null
		weapon.material_override = null
		crossbow = CrossbowView.new()
		crossbow.name = "HeldCrossbow"
		weapon.add_child(crossbow)
		_add_parts(ModelLibrary.fitted_parts(item_id, fitted))
		return
	var parts := ModelLibrary.held_parts(item_id)
	if parts.is_empty():
		# 모델이 없는 물건은 색칠한 막대로 표시
		weapon.mesh = _box_mesh
		var mat := StandardMaterial3D.new()
		mat.albedo_color = ItemDB.get_color(item_id)
		weapon.material_override = mat
		return
	weapon.mesh = null
	weapon.material_override = null
	_add_parts(parts + ModelLibrary.fitted_parts(item_id, fitted))


func _add_parts(parts: Array) -> void:
	for i in parts.size():
		var mi := MeshInstance3D.new()
		mi.name = "Held%d" % i
		mi.mesh = parts[i]["mesh"]
		if parts[i].get("material") != null:
			mi.material_override = ModelLibrary.view_material(parts[i]["material"])
		else:
			for surface in mi.mesh.get_surface_count():
				mi.set_surface_override_material(surface, ModelLibrary.view_material(mi.mesh.surface_get_material(surface)))
		mi.transform = parts[i]["xform"]
		mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		mi.layers = NEAR_LAYER
		weapon.add_child(mi)


## 근접 공격 동작. cooldown = 이 무기의 공격 간격(초).
func play_attack(cooldown: float) -> void:
	_kick = 0.0
	_draw_left = 0.0
	_swing = 0.0
	_swing_time = minf(cooldown * SWING_COOLDOWN_RATIO, SWING_MAX_TIME)
	_swing_keys = SWINGS.get(ModelLibrary.held_swing(item_id), SWINGS["chop"])
	if item_id.is_empty():
		_punch_hand = "left" if _punch_hand == "right" else "right"
	apply_pose()


## 던지기: 팔을 앞으로 뻗으며 물건이 손을 떠나고, 동작이 끝나면 다음 것을 꺼낸다.
func play_throw(cooldown: float) -> void:
	_draw_left = 0.0
	_kick = 0.0
	_swing = 0.12  # 물건은 이미 떠났으므로 뒤로 젖히는 앞부분은 건너뛴다
	_swing_time = maxf(cooldown * 0.6, 0.3)
	_swing_keys = SWINGS["throw"]
	_thrown = true
	weapon.visible = false
	apply_pose()


## 사격 반동: 뒤로 밀리고 총구가 들렸다가 돌아온다.
func play_recoil(amount: float) -> void:
	_swing = -1.0
	_draw_left = 0.0
	_kick = 1.0
	_kick_amount = amount
	apply_pose()


## 활: 당긴 정도(0~1)와 시위에 건 화살(""이면 없음).
func set_bow(draw: float, arrow: String) -> void:
	_has_arrow = not arrow.is_empty()
	bow.set_arrow(arrow)
	if is_equal_approx(draw, bow.draw):
		return
	if draw <= 0.0 and _nock < 0.0:
		bow.set_draw(0.0)
	elif draw > 0.0:
		_nock = -1.0
		bow.set_draw(draw)
	apply_pose()


## 쏜 직후: 시위가 튕겨 돌아오고, 오른손이 새 화살을 꺼내 건다.
func play_loose(cooldown: float) -> void:
	if bow == null:
		return
	_draw_left = 0.0
	_nock_from = BowView.nock(bow.draw)
	_nock = 0.0
	_nock_time = maxf(cooldown, 0.2)
	_kick = 1.0
	_kick_amount = 0.03
	bow.set_draw(0.0)
	apply_pose()


## 재장전 진행도(0~1). 음수면 재장전 자세를 푼다.
func set_reload(progress: float) -> void:
	if progress < 0.0 and _reload < 0.0:
		return
	_reload = progress
	apply_pose()


## 석궁에 장전된 볼트와 넣고 있는 볼트.
func set_bolt(loaded: String, next: String) -> void:
	crossbow.follow(loaded, _reload, next)


## 총을 눈앞으로 올린 정도(0~1).
func set_aim(amount: float) -> void:
	if is_equal_approx(amount, _aim_amount):
		return
	_aim_amount = amount
	apply_pose()


## 낚싯대가 당겨지는 정도(0~1): 끝이 아래로 휘청인다.
func set_pull(amount: float) -> void:
	if is_equal_approx(amount, _pull):
		return
	_pull = amount
	apply_pose()


func set_bob(offset: Vector3) -> void:
	bob = offset
	apply_pose()


## 모든 동작을 합쳐 물건과 손을 놓는다.
func apply_pose() -> void:
	var body := Transform3D(Basis.IDENTITY, bob * (1.0 - 0.8 * _aim_amount))
	if _draw_left > 0.0:
		var k := ease(_draw_left / DRAW_TIME, 2.0)
		body.origin.y -= DRAW_DROP * k
		body = body * _about(SWING_PIVOT, Vector3(-30.0 * k, 0, 0), Vector3.ZERO)
	if item_id.is_empty():
		_pose_fists(body)
		return
	var elbow_drop := 0.0
	if _swing >= 0.0:
		var key := _sample_swing(_swing)
		body = body * _about(SWING_PIVOT, key[0], key[1])
		elbow_drop = key[2]
	var pose := _rest.interpolate_with(_aim, _bow_raise() if bow != null else smoothstep(0.0, 1.0, _aim_amount))
	var t := body * pose
	if _reload >= 0.0:
		var k := smoothstep(0.0, 0.16, _reload) * (1.0 - smoothstep(0.84, 1.0, _reload))
		t = body * Transform3D(Basis.IDENTITY, RELOAD_DROP * k) * pose * Transform3D(_euler(RELOAD_TILT * k), Vector3.ZERO)
	if _kick > 0.0:
		var kick := _kick * _kick * _kick_amount
		t = t * Transform3D(Basis(Vector3.RIGHT, kick * 2.5), Vector3(0, 0, kick))
	if _pull > 0.0:
		t = t * Transform3D(Basis(Vector3.RIGHT, -0.3 * _pull + 0.02 * _pull * sin(Time.get_ticks_msec() * 0.03)), Vector3.ZERO)
	weapon.transform = t
	for side: String in _hands:
		if side == "left" and _reload >= 0.0:
			arms[side].transform = _reload_hand(t)
		elif side == "right" and bow != null:
			arms[side].transform = _string_hand(t)
		else:
			arms[side].transform = _held_arm(side, t, elbow_drop)


## 활을 얼마나 들어 겨눴는가(0 = 옆에 내림). 쏜 뒤에는 천천히 내린다.
func _bow_raise() -> float:
	if _nock >= 0.0:
		return 1.0 - smoothstep(0.1, 0.7, _nock)
	return smoothstep(0.0, 0.35, bow.draw)


## 시위를 당기는 오른손. 쏜 뒤에는 아래로 내려가 새 화살을 꺼내 온다(화살은 손을 따라온다).
func _string_hand(weapon_xf: Transform3D) -> Transform3D:
	var hand: Dictionary = _hands["right"]
	var grip: Vector3 = hand["at"]
	var home := ModelLibrary.arm_transform({"at": BowView.nock(bow.draw) + grip, "thumb": hand["thumb"]}, weapon_xf, hand["elbow"])
	if _nock < 0.0:
		bow.arrow.position = BowView.nock(bow.draw)
		arms["right"].visible = _has_arrow
		return home
	var back := ModelLibrary.arm_transform({"at": _nock_from + grip, "thumb": hand["thumb"]}, weapon_xf, hand["elbow"])
	var down := Transform3D(home.basis, QUIVER)
	var out := back.interpolate_with(down, smoothstep(0.0, 0.45, _nock)) if _nock < 0.5 else down.interpolate_with(home, smoothstep(0.5, 1.0, _nock))
	arms["right"].visible = _nock < 0.5 or _has_arrow
	bow.arrow.visible = _nock >= 0.5 and _has_arrow
	bow.arrow.position = weapon_xf.affine_inverse() * out.origin - grip
	return out


## 물건을 쥔 팔. 휘두를 때는 팔이 무기와 함께 돌면서 팔꿈치만 drop(0~1)만큼 SWING_ELBOW 쪽으로 내려간다.
func _held_arm(side: String, weapon_xf: Transform3D, drop: float) -> Transform3D:
	var hand: Dictionary = _hands[side]
	if _swing < 0.0:
		return ModelLibrary.arm_transform(hand, weapon_xf, hand["elbow"])
	var carried := weapon_xf * _rest.affine_inverse() * ModelLibrary.arm_transform(hand, _rest, hand["elbow"])
	var dropped := ModelLibrary.arm_transform(hand, weapon_xf, SWING_ELBOW[side])
	return carried.interpolate_with(dropped, drop)


func _pose_fists(body: Transform3D) -> void:
	for side: String in _hands:
		var t := ModelLibrary.arm_transform(_hands[side], Transform3D.IDENTITY, _hands[side]["elbow"])
		if side == _punch_hand and _swing >= 0.0:
			var off := _sample_vec(PUNCH, _swing)
			t.origin += Vector3(off.x if side == "right" else -off.x, off.y, off.z)
		arms[side].transform = body * t


func _reload_hand(weapon_xf: Transform3D) -> Transform3D:
	var spots := {"grip": ModelLibrary.arm_transform(_hands["left"], weapon_xf, _hands["left"]["elbow"]), "mag": ModelLibrary.arm_transform(_mag_hand, weapon_xf, _mag_hand["elbow"])}
	spots["pouch"] = Transform3D((spots["mag"] as Transform3D).basis, POUCH)
	for i in range(1, RELOAD_LEFT.size()):
		var b: Array = RELOAD_LEFT[i]
		if _reload <= float(b[0]):
			var a: Array = RELOAD_LEFT[i - 1]
			return (spots[a[1]] as Transform3D).interpolate_with(spots[b[1]], smoothstep(float(a[0]), float(b[0]), _reload))
	return spots["grip"]


## [각도(도), 이동, 팔꿈치 정도]
func _sample_swing(p: float) -> Array:
	for i in range(1, _swing_keys.size()):
		var b: Array = _swing_keys[i]
		if p <= float(b[0]):
			var a: Array = _swing_keys[i - 1]
			var k := smoothstep(float(a[0]), float(b[0]), p)
			return [Vector3(a[1], a[2], a[3]).lerp(Vector3(b[1], b[2], b[3]), k), (a[4] as Vector3).lerp(b[4], k), lerpf(a[5], b[5], k)]
	return [Vector3.ZERO, Vector3.ZERO, 0.0]


static func _sample_vec(keys: Array, p: float) -> Vector3:
	for i in range(1, keys.size()):
		if p <= float(keys[i][0]):
			return (keys[i - 1][1] as Vector3).lerp(keys[i][1], smoothstep(float(keys[i - 1][0]), float(keys[i][0]), p))
	return Vector3.ZERO


static func _euler(deg: Vector3) -> Basis:
	return Basis.from_euler(deg * (PI / 180.0))


## 한 점을 중심으로 돌리고 옮기는 변환.
static func _about(pivot: Vector3, deg: Vector3, offset: Vector3) -> Transform3D:
	var b := _euler(deg)
	return Transform3D(b, pivot - b * pivot + offset)
