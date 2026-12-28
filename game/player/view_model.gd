## 1인칭 화면의 손·팔과 든 물건. 카메라 자식으로, 자세를 한곳에서 합친다:
## 물건의 기본 자세(data/models.json held.view) → 겨누기·달리는 자세·휘두르기(Swings)·재장전 → 몸을 따라 흔들림과 반동(HandSway).
## 손은 든 물건에 붙어 따라가고(held.hands), 팔은 어깨까지 관절로 이어진다(ArmRig). 맨손이면 주먹 두 개가 보인다.
class_name ViewModel
extends Node3D

signal sounded(sound: String)  ## 손에서 나는 소리(노리쇠·펌프). 듣는 것은 Player.hear

const NEAR_LAYER := 2  # 눈앞의 손과 든 물건의 그리기 층. 손전등의 센 빛에서 빼서 하얗게 타지 않게 한다
const DRAW_TIME := 0.36  # 물건을 꺼내 드는 시간(초)
const DRAW_FROM := Vector3(0.05, -0.34, 0.1)  # 꺼내기 시작할 때의 자리(든 자세에서, m)
const DRAW_TURN := Vector3(-46.0, -14.0, 22.0)  # 그때의 기울기(도)
const DRAW_OVER := 1.1  # 든 자세를 살짝 지나쳤다가 돌아오는 정도
const SWAY_PIVOT := Vector3(0.14, -0.26, -0.26)  # 흔들림이 도는 중심
const RELOAD_TILT := Vector3(16.0, 8.0, -34.0)  # 재장전 때 총을 기울이는 각도(도)
const RELOAD_DROP := Vector3(-0.05, 0.05, -0.05)
const QUIVER := Vector3(0.24, -0.5, -0.2)  # 새 화살을 꺼내는 오른손 위치(카메라 기준, 화면 아래)
const POUCH := Vector3(-0.12, -0.52, -0.36)  # 새 탄창을 꺼내는 왼손 위치(카메라 기준, 화면 아래)
## 재장전 중 왼손: [진행도, 어디에]. grip = 원래 잡던 곳, mag = 탄창, pull = 탄창을 뽑아 내린 곳, pouch = 주머니(화면 아래)
const RELOAD_LEFT := [[0.0, "grip"], [0.15, "mag"], [0.22, "mag"], [0.3, "pull"], [0.44, "pouch"], [0.54, "pouch"], [0.68, "pull"], [0.74, "mag"], [0.84, "mag"], [1.0, "grip"]]
const MAG_PULL := Vector3(-0.02, -0.16, 0.02)  # 탄창을 뽑는 쪽(총 기준)
## 재장전 중 총이 받는 힘: [진행도, 이동, 회전]
const RELOAD_JOLTS := [[0.22, Vector3(0, -0.35, 0.05), Vector3(-0.6, 0, -0.5)], [0.74, Vector3(0, 0.5, 0.05), Vector3(1.0, 0, 0.7)], [0.92, Vector3(0, -0.12, 0.45), Vector3(0.5, 0.5, 0)]]
## 달리는 자세: [이동(m), 기울기(도)]. 쥔 손을 중심으로 돈다.
const RUN_POSES := {
	"long": [Vector3(-0.05, -0.055, 0.05), Vector3(16.0, 44.0, 14.0)],
	"pistol": [Vector3(0.03, -0.05, 0.08), Vector3(-34.0, 16.0, 0.0)],
	"two": [Vector3(0.0, -0.06, 0.05), Vector3(-10.0, 30.0, 22.0)],
	"one": [Vector3(0.03, -0.045, 0.06), Vector3(8.0, -10.0, -6.0)],
	"other": [Vector3(0.0, -0.05, 0.02), Vector3(-6.0, 0.0, 0.0)],
}
const PUMP := Vector3(-0.05, 0.075, -0.12)  # 달리며 팔을 흔드는 폭(앞으로 나갈 때 안쪽·위·앞)
## 쏜 뒤 다음 탄을 넣는 손: [진행도, 손이 손잡이로 간 정도, 손잡이를 들어 올린 정도, 당긴 정도].
## 총마다의 값은 models.json held의 cycle = {hand, at(손잡이), pull(당기는 길이), from·sec(초), turn(기울임: 위로·왼쪽으로·옆으로, 라디안), lift[각도, 축 x, y]}
## hand가 없으면 스스로 튕기는 슬라이드·노리쇠.
const CYCLE := [[0.0, 0, 0, 0], [0.22, 1, 0, 0], [0.32, 1, 1, 0], [0.48, 1, 1, 1], [0.56, 1, 1, 1], [0.7, 1, 1, 0], [0.8, 1, 0, 0], [1.0, 0, 0, 0]]
const FIST_LOOSE := 0.75  # 빈손일 때 손목을 편한 쪽으로 푸는 정도
const GUN_SHOULDER := Vector3(0, 0.02, 0.1)  # 총을 겨눌 때는 팔꿈치가 뒤로 빠져 손목이 펴진다
const CYCLE_CLICKS := [0.3, 0.57]  # 당기는 소리와 미는 소리가 시작하는 진행도

@onready var weapon: MeshInstance3D = $WeaponView

var unseen := false  # 다른 화면의 사람의 손: 아무도 보지 않으므로 만들지 않는다
var item_id := ""
var bob := Vector3.ZERO  # 말·배를 탔을 때의 흔들림
var arms: Dictionary = {}  # "right"/"left" -> ArmRig
var swing := Swings.new()  ## 지금 휘두르는 동작
var sway := HandSway.new()  ## 걸음·시선·반동을 따르는 흔들림
## 몸의 움직임(PlayerSight가 매 물리 프레임 적음): 빠르기, 달리는 중, 옆으로·위로 가는 속도
var pace := 0.0
var sprinting := false
var side_pace := 0.0
var rise := 0.0

var _box_mesh: Mesh
var _rest := Transform3D.IDENTITY  # 지금 든 물건의 기본 자세
var _hands: Dictionary = {}  # 손 -> {at, thumb, elbow}(ModelLibrary.held_hands)
var _mag_hand: Dictionary = {}  # 탄창을 잡은 왼손
var _draw_left := 0.0
var _settling := false  # 흔들림이 막 멎었으면 제자리에 한 번 더 놓는다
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
var _run_pose: Array = RUN_POSES["other"]
var _spare: Dictionary = {}  # 한 손 물건을 들고 달릴 때 흔드는 빈 왼손
var _cycle := -1.0  # 쏜 뒤 다음 탄을 넣기까지 지난 시간(초), 음수 = 아님
var _cycle_spec: Dictionary = {}
var _moving: MeshInstance3D  # 든 총의 움직이는 부분
var _looked := Vector2.INF  # 앞 프레임의 시선(좌우, 위아래)
var _thrown := false  # 던진 직후: 손이 비었다가 다음 것을 꺼낸다


func _ready() -> void:
	set_process(not unseen)
	visible = not unseen
	_box_mesh = weapon.mesh
	weapon.layers = NEAR_LAYER
	for side: String in ["right", "left"]:
		var arm := ArmRig.new(side)
		arm.layers = NEAR_LAYER
		add_child(arm)
		arms[side] = arm
	show_item("", false)


func _process(delta: float) -> void:
	if delta > 0.0:
		_follow_body(delta)
	if is_idle():
		return
	_draw_left = maxf(0.0, _draw_left - delta)
	if _nock >= 0.0:
		_nock += delta / _nock_time
		if _nock >= 1.0:
			_nock = -1.0
	if _cycle >= 0.0:
		var from := _cycle_part()
		_cycle += delta
		if _cycle_spec.has("sounds"):
			for i in 2:
				if from < CYCLE_CLICKS[i] and _cycle_part() >= CYCLE_CLICKS[i]:
					sounded.emit(_cycle_spec["sounds"][i])
					sway.bump.push(Vector3(0.0, -0.08, 0.3 if i == 0 else -0.35))
		if _cycle_part() >= 1.0:
			_cycle = -1.0
	if swing.active():
		swing.step(delta)
		if not swing.active() and _thrown:
			show_item(item_id)
	for side: String in arms:
		(arms[side] as ArmRig).budget = ArmRig.ROLL_RATE * delta
	apply_pose()
	for side: String in arms:
		(arms[side] as ArmRig).budget = 0.0


## 시선이 돈 빠르기와 걸음을 흔들림에 알린다.
func _follow_body(delta: float) -> void:
	var b := global_basis
	var now := Vector2(atan2(-b.z.x, -b.z.z), asin(clampf(-b.z.y, -1.0, 1.0)))
	var look := Vector2.ZERO
	if _looked != Vector2.INF:
		look = Vector2(angle_difference(_looked.x, now.x), now.y - _looked.y) / delta
	_looked = now
	if look.length() > 25.0 or look.length() < 0.002:  # 자리를 옮긴 것은 돌아본 것이 아니다
		look = Vector2.ZERO
	var busy := swing.active() or _aim_amount > 0.0 or _reload >= 0.0 or (bow != null and bow.draw > 0.0)
	sway.step(delta, pace, sprinting and not busy, look, side_pace, rise)


## 움직이는 동작이 없음(든 자세 그대로).
func is_idle() -> bool:
	return _draw_left <= 0.0 and not swing.active() and _nock < 0.0 and _cycle < 0.0 and sway.is_still() and not _settling


## 입은 장갑과 소매를 손에 보인다. 빈 Dictionary = 맨팔에 걷은 소매.
func set_look(look: Dictionary) -> void:
	if unseen or look == _look:
		return
	_look = look
	_dress_arms()


## 쥐는 자세와 입은 것에 맞는 팔 모양.
func _dress_arms() -> void:
	for side: String in _hands:
		(arms[side] as ArmRig).wear(ArmMesh.mesh_for(side, _hands[side]["pose"], _look))
	if not _spare.is_empty():
		(arms["left"] as ArmRig).wear(ArmMesh.mesh_for("left", "fist", _look))


## 든 물건 바꾸기. 빈 문자열 = 맨손. draw = 아래에서 꺼내 드는 동작.
func show_item(id: String, draw := true) -> void:
	item_id = id
	if unseen:
		return
	swing.stop()
	_cycle = -1.0
	_reload = -1.0
	sway.bump.stop()
	sway.twist.stop()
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
	_spare = ModelLibrary.held_hands("")["left"] if not _hands.has("left") else {}
	for hand: Dictionary in _hands.values() + [_mag_hand]:  # 물건과 함께 도는 손목의 쪽
		hand["side"] = _rest.basis.inverse() * (hand["elbow"] as Vector3).normalized() if not id.is_empty() else hand["elbow"]
	_run_pose = RUN_POSES[_run_kind()]
	_cycle_spec = ModelLibrary.cfg["held"].get(id, {}).get("cycle", {}) if not id.is_empty() else {}
	_dress_arms()
	for side: String in arms:
		arms[side].visible = _hands.has(side)
		arms[side].fresh = true
	weapon.visible = not id.is_empty()
	_moving = null
	for c in weapon.get_children():
		if c.name.begins_with("Held"):
			c.free()
	if weapon.visible:
		_build_weapon()
	apply_pose()


func _run_kind() -> String:
	if ItemDB.is_gun(item_id):
		return "pistol" if item_id == "pistol" else "long"
	if not ItemDB.get_bow(item_id).is_empty():
		return "other"
	if _hands.size() == 1:
		return "one"
	return "two" if not ItemDB.get_weapon(item_id).is_empty() else "other"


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
		if parts[i].get("moving", false):
			_moving = mi


## 근접 공격 동작. cooldown = 이 무기의 공격 간격(초). 닿는 순간은 swing.strike초 뒤이고 그때 land로 결과를 알린다.
func play_attack(cooldown: float) -> void:
	_draw_left = 0.0
	swing.start("punch" if item_id.is_empty() else ModelLibrary.held_swing(item_id), cooldown, _rest)
	apply_pose()


## 휘두른 것이 닿은 순간: 맞았으면 멈칫하고 손이 울린다.
func land(hit: bool) -> void:
	if not swing.active():
		return
	swing.land(hit)
	if hit:
		sway.bump.push(Vector3(0.0, -0.12, 0.5))
		sway.twist.push(Vector3(randf_range(0.8, 1.6), randf_range(-0.7, 0.7), randf_range(-1.4, 1.4)))


## 던지기: 팔을 앞으로 뻗으며 물건이 손을 떠나고, 동작이 끝나면 다음 것을 꺼낸다.
func play_throw(cooldown: float) -> void:
	_draw_left = 0.0
	swing.start("throw", maxf(cooldown * 0.6, 0.35), _rest)
	swing.time = swing.strike * 0.4  # 물건은 이미 떠났으므로 뒤로 젖히는 앞부분은 건너뛴다
	_thrown = true
	weapon.visible = false
	apply_pose()


## 사격 반동: 총이 뒤로 밀리고 총구가 들리며 조금씩 다르게 비틀렸다가, 손이 버티며 제자리로 돌아온다.
func play_recoil(amount: float) -> void:
	swing.stop()
	_draw_left = 0.0
	var hold := 1.0 - 0.45 * _aim_amount
	sway.bump.push(Vector3(randf_range(-0.12, 0.12), 0.15, clampf(amount * 16.0, 0.5, 3.2)) * hold)
	sway.twist.push(Vector3(clampf(amount * 40.0, 1.8, 7.5), randf_range(-0.25, 0.25) * amount * 18.0, randf_range(-1.0, 1.0) * (0.35 + amount * 6.0)) * hold)
	if not _cycle_spec.is_empty():
		_cycle = 0.0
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
	sway.bump.push(Vector3(0, 0.05, 0.45))
	sway.twist.push(Vector3(0.6, 0, 0.8))
	bow.set_draw(0.0)
	apply_pose()


## 재장전 진행도(0~1). 음수면 재장전 자세를 푼다.
func set_reload(progress: float) -> void:
	if progress < 0.0 and _reload < 0.0:
		return
	for j: Array in RELOAD_JOLTS:
		if _reload >= 0.0 and _reload < float(j[0]) and progress >= float(j[0]):
			sway.bump.push(j[1])
			sway.twist.push(j[2])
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
	if offset == bob:
		return
	bob = offset
	apply_pose()


## 모든 동작을 합쳐 물건과 손을 놓는다.
func apply_pose() -> void:
	var hold := 1.0 - 0.85 * _aim_amount
	var body := Transform3D(Basis.IDENTITY, bob * hold) * _about(SWAY_PIVOT, sway.turn(hold), sway.offset(hold))
	_settling = not sway.is_still()
	var long_reach := ItemDB.is_gun(item_id)
	for side: String in arms:
		var arm := arms[side] as ArmRig
		arm.shoulder = body * (arm.home() + (GUN_SHOULDER if long_reach else Vector3.ZERO)) if not item_id.is_empty() or not swing.active() else _punch_shoulder(body, side)
	if item_id.is_empty():
		_pose_fists(body * _drawing(SWAY_PIVOT))
		return
	var grip: Vector3 = _hands["right"]["at"] if _hands.has("right") else Vector3.ZERO
	var pose := _rest.interpolate_with(_aim, _bow_raise() if bow != null else smoothstep(0.0, 1.0, _aim_amount))
	if swing.active():
		pose = swing.pose()
	elif sway.run > 0.0:
		pose = _running(pose, grip)
	if _reload >= 0.0:
		var k := smoothstep(0.0, 0.14, _reload) * (1.0 - smoothstep(0.86, 1.0, _reload))
		pose = Transform3D(Basis.IDENTITY, RELOAD_DROP * k) * pose * Transform3D(_euler(RELOAD_TILT * k), Vector3.ZERO)
	var cycled := _cycled()
	if _moving != null:
		_moving.transform = _action(cycled)
	if cycled.x > 0.0:
		var tilt := smoothstep(0.0, 1.0, cycled.x) * (1.0 - _aim_amount)
		var turn: Array = _cycle_spec["turn"]
		pose = pose * _about(grip, Vector3(float(turn[0]) * (0.4 + 0.6 * cycled.z), turn[1], turn[2]) * tilt, Vector3(0, 0, 0.03 * cycled.z) * tilt)
	pose = body * _drawing(pose * grip) * pose
	var t := pose * _about(grip, sway.twist.x, Vector3.ZERO)
	if _pull > 0.0:
		t = t * Transform3D(Basis(Vector3.RIGHT, -0.3 * _pull + 0.02 * _pull * sin(Time.get_ticks_msec() * 0.03)), Vector3.ZERO)
	weapon.transform = t
	for side: String in _hands:
		var arm := arms[side] as ArmRig
		if side == "left" and _reload >= 0.0:
			_put(arm, _reload_hand(t))
		elif side == "right" and bow != null:
			_string_hand(arm, t)
		elif cycled.x > 0.0 and side == str(_cycle_spec["hand"]):
			var spot := _cycle_hand(side, t, cycled)
			arm.put(spot[0], spot[1], spot[2], cycled.x * 0.7 if side == "right" else 0.0)
		else:
			arm.grab(_hands[side], t)
	if not _spare.is_empty():
		_swing_spare(body)


## 꺼내 드는 움직임: 아래에서 올라와 든 자세를 살짝 지나쳤다가 자리를 잡는다.
func _drawing(pivot: Vector3) -> Transform3D:
	if _draw_left <= 0.0:
		return Transform3D.IDENTITY
	var p := -_draw_left / DRAW_TIME  # -1 → 0
	var k := -(p * p * p * (DRAW_OVER + 1.0) + p * p * DRAW_OVER)
	return _about(pivot, DRAW_TURN * k * (PI / 180.0), DRAW_FROM * k)


## 달리는 자세. 한 손에 든 것은 팔을 흔드는 대로 앞뒤로 오간다.
func _running(pose: Transform3D, grip: Vector3) -> Transform3D:
	var k := sway.run
	var at := pose * grip
	var move: Vector3 = _run_pose[0] * k
	var turn: Vector3 = _run_pose[1] * k * (PI / 180.0)
	if _hands.size() == 1:
		var s := sway.swing() * sway.amount
		move += PUMP * s * k
		turn += Vector3(0.22 * s, 0.06 * s, 0.0) * k
	return _about(at, turn, move) * pose


## 한 손에 물건을 들고 달리면 빈 왼손도 반대로 흔든다.
func _swing_spare(body: Transform3D) -> void:
	var arm := arms["left"] as ArmRig
	arm.visible = sway.run > 0.03 and not swing.active()
	if arm.visible:
		var at: Vector3 = _spare["at"]
		var s := -sway.swing() * sway.amount
		var from := Vector3(0, -0.34 * (1.0 - sway.run), 0.1)
		arm.put(body * (at + from + PUMP * Vector3(-1, 1, 1) * s), _spare["thumb"], _spare["elbow"], FIST_LOOSE)


## 활을 얼마나 들어 겨눴는가(0 = 옆에 내림). 쏜 뒤에는 천천히 내린다.
func _bow_raise() -> float:
	if _nock >= 0.0:
		return 1.0 - smoothstep(0.1, 0.7, _nock)
	return smoothstep(0.0, 0.35, bow.draw)


## 손이 있을 곳: [자리, 엄지 쪽, 손목 쪽](카메라 기준).
func _spot(hand: Dictionary, held: Transform3D) -> Array[Vector3]:
	return [held * (hand["at"] as Vector3), held.basis * (hand["thumb"] as Vector3), held.basis * ModelLibrary.arm_side(hand)]


static func _between(a: Array[Vector3], b: Array[Vector3], k: float) -> Array[Vector3]:
	return [a[0].lerp(b[0], k), a[1].lerp(b[1], k), a[2].lerp(b[2], k)]


static func _put(arm: ArmRig, spot: Array[Vector3]) -> void:
	arm.put(spot[0], spot[1], spot[2])


## 시위를 당기는 오른손. 쏜 뒤에는 아래로 내려가 새 화살을 꺼내 온다(화살은 손을 따라온다).
func _string_hand(arm: ArmRig, weapon_xf: Transform3D) -> void:
	var hand: Dictionary = _hands["right"].duplicate()
	var grip: Vector3 = hand["at"]
	hand["at"] = BowView.nock(bow.draw) + grip
	var home := _spot(hand, weapon_xf)
	if _nock < 0.0:
		bow.arrow.position = BowView.nock(bow.draw)
		arm.visible = _has_arrow
		_put(arm, home)
		return
	hand["at"] = _nock_from + grip
	var back := _spot(hand, weapon_xf)
	var down: Array[Vector3] = [QUIVER, home[1], home[2]]
	var out := _between(back, down, smoothstep(0.0, 0.45, _nock)) if _nock < 0.5 else _between(down, home, smoothstep(0.5, 1.0, _nock))
	arm.visible = _nock < 0.5 or _has_arrow
	_put(arm, out)
	bow.arrow.visible = _nock >= 0.5 and _has_arrow
	bow.arrow.position = weapon_xf.affine_inverse() * out[0] - grip


## 맨손: 지를 때는 어깨가 함께 나가고, 달릴 때는 두 팔을 번갈아 흔든다.
func _pose_fists(body: Transform3D) -> void:
	var lead := "right" if swing.turn % 2 == 0 else "left"
	for side: String in _hands:
		var hand: Dictionary = _hands[side]
		var flip := Vector3(1, 1, 1) if side == "right" else Vector3(-1, 1, 1)
		var at: Vector3 = hand["at"]
		var thumb: Vector3 = hand["thumb"]
		if swing.active():
			var both := swing.fists((_hands["right"]["at"] as Vector3))
			at = both[0] * flip if side == lead else both[1] * (flip * Vector3(-1, 1, 1))
			var out := clampf((-at.z - 0.42) / 0.28, 0.0, 1.0)  # 뻗을수록 손등이 위로 돈다
			thumb = thumb.lerp(Vector3(-1.0 * flip.x, 0.25, -0.1), out)
		elif sway.run > 0.0:
			var s := sway.swing() * sway.amount * flip.x
			at += (Vector3(0.0, -0.045, 0.05) + PUMP * flip * s) * sway.run
		(arms[side] as ArmRig).put(body * at, body.basis * thumb, body.basis * (hand["elbow"] as Vector3), 0.0 if swing.active() else FIST_LOOSE)


func _punch_shoulder(body: Transform3D, side: String) -> Vector3:
	var arm := arms[side] as ArmRig
	var lead := "right" if swing.turn % 2 == 0 else "left"
	var p := swing.progress()
	var out := smoothstep(0.4, 1.0, p) * (1.0 - smoothstep(1.2, 1.8, p))
	return body * (arm.home() + Vector3(0, 0.03, -0.16 if side == lead else 0.08) * out)


func _reload_hand(weapon_xf: Transform3D) -> Array[Vector3]:
	var mag := _spot(_mag_hand, weapon_xf)
	var spots := {"grip": _spot(_hands["left"], weapon_xf), "mag": mag}
	spots["pull"] = [mag[0] + weapon_xf.basis * MAG_PULL, mag[1], mag[2]] as Array[Vector3]
	spots["pouch"] = [POUCH, mag[1], mag[2]] as Array[Vector3]
	for i in range(1, RELOAD_LEFT.size()):
		var b: Array = RELOAD_LEFT[i]
		if _reload <= float(b[0]):
			var a: Array = RELOAD_LEFT[i - 1]
			return _between(spots[a[1]], spots[b[1]], smoothstep(float(a[0]), float(b[0]), _reload))
	return spots["grip"]


# --- 쏜 뒤 다음 탄 넣기(펌프·노리쇠) ---

## 지금 손이 손잡이로 간 정도(x), 들어 올린 정도(y), 당긴 정도(z).
func _cycled() -> Vector3:
	if _cycle < 0.0:
		return Vector3.ZERO
	var p := _cycle_part()
	if not _cycle_spec.has("hand"):  # 가스로 튕겨 나갔다가 용수철로 돌아온다
		return Vector3(0, 0, clampf(p * 5.0, 0.0, 1.0) if p < 0.4 else 1.0 - smoothstep(0.4, 1.0, p))
	for i in range(1, CYCLE.size()):
		var b: Array = CYCLE[i]
		if p <= float(b[0]):
			var a: Array = CYCLE[i - 1]
			return Vector3(a[1], a[2], a[3]).lerp(Vector3(b[1], b[2], b[3]), smoothstep(float(a[0]), float(b[0]), p))
	return Vector3.ZERO


func _cycle_part() -> float:
	return (_cycle - float(_cycle_spec.get("from", 0.0))) / float(_cycle_spec["sec"])


## 움직이는 부분의 자리(총 기준).
func _action(cycled: Vector3) -> Transform3D:
	if cycled.y <= 0.0 and cycled.z <= 0.0:
		return Transform3D.IDENTITY
	var back := Vector3(0, 0, float(_cycle_spec["pull"]) * cycled.z)
	if not _cycle_spec.has("lift"):
		return Transform3D(Basis.IDENTITY, back)
	var lift: Array = _cycle_spec["lift"]
	return _about(Vector3(lift[1], lift[2], 0), Vector3(0, 0, deg_to_rad(float(lift[0])) * cycled.y), back)


func _cycle_hand(side: String, weapon_xf: Transform3D, cycled: Vector3) -> Array[Vector3]:
	var home := _spot(_hands[side], weapon_xf)
	var at: Array = _cycle_spec["at"]
	var knob := weapon_xf * _action(cycled) * Vector3(at[0], at[1], at[2])
	return [home[0].lerp(knob, cycled.x), home[1], home[2]]


static func _euler(deg: Vector3) -> Basis:
	return Basis.from_euler(deg * (PI / 180.0))


## 한 점을 중심으로 돌리고(라디안) 옮기는 변환.
static func _about(pivot: Vector3, turn: Vector3, offset: Vector3) -> Transform3D:
	var b := Basis.from_euler(turn)
	return Transform3D(b, pivot - b * pivot + offset)
