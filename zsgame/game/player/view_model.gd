## 1인칭 화면의 손·팔과 든 물건. 카메라 자식으로, 자세를 한곳에서 합친다:
## 물건의 기본 자세(data/models.json held.view) → 겨누기·달리는 자세·휘두르기(Swings)·재장전 → 몸을 따라 흔들림과 반동(HandSway).
## 손은 물건마다 계산해 둔 모양으로 쥔 채 따라가고(HandPose, data/grips.json), 팔은 어깨까지 관절로 이어진다(ArmRig).
class_name ViewModel
extends Node3D

signal sounded(sound: String)  ## 손에서 나는 소리(노리쇠·펌프). 듣는 것은 Player.hear

const FOV := 62.0  # 손과 든 물건만의 시야각. 세상보다 좁아서 눈앞의 손이 늘어나 보이지 않고, 설정의 시야각을 바꿔도 같은 크기로 보인다
const NEAR_LAYER := 2  # 눈앞의 손과 든 물건의 그리기 층. 손전등의 센 빛에서 빼서 하얗게 타지 않게 한다
const DRAW_TIME := 0.36  # 물건을 꺼내 드는 시간(초)
const DRAW_TURN := Vector3(-0.72, -0.14, 0.0)  # 꺼내기 시작할 때 팔이 어깨를 축으로 내려가 있는 각(라디안)
const DRAW_FROM := Vector3(0.02, -0.12, 0.05)  # 그때 어깨가 내려간 만큼(m)
const DRAW_PIVOT := Vector3(0.0, -0.32, 0.06)  # 두 어깨의 가운데
const DRAW_OVER := 1.1  # 든 자세를 살짝 지나쳤다가 돌아오는 정도
const SETTLE_TIME := 0.4  # 자세가 바뀐 뒤 팔꿈치가 자리를 잡는 시간(초)
const SWAY_PIVOT := Vector3(0.2, -0.26, -0.26)  # 흔들림이 도는 중심(든 물건이 있는 오른쪽)
const TRIGGER := Vector3(3.0, 9.0, 5.0)  # 쏠 때 검지가 더 굽는 각도(도)
const TRIGGER_TIME := 0.2  # 방아쇠를 당긴 손가락이 돌아오는 시간(초)
const TUG := Vector2(-0.1, -0.2)  # 물고기가 당길 때 낚싯대가 숙는 각(라디안): 어깨에서 팔째, 손에서
const QUIVER := Vector3(0.15, -0.44, -0.16)  # 새 화살을 꺼내는 오른 손목(카메라 기준, 화면 아래)
const AWAY := Vector3(0.12, -0.5, -0.46)  # 빈 왼 손목이 내려가 있는 곳(뒤집은 값, 화면 아래)
const SHELL := preload("res://assets/models/gunparts/shell.res")
## 달리는 자세: [이동(m), 기울기(도), 오른 어깨·왼 어깨가 움직인 만큼]. 쥔 손을 중심으로 돈다. 앞이 보이게 긴 총과 창은 조준점 아래로 비스듬히 내려 든다.
const RUN_POSES := {
	"long": [Vector3(-0.019, -0.106, 0.07), Vector3(-5.7, 26.0, 18.4), Vector3(0.03, 0.05, 0.01), Vector3(0.04, 0.01, 0.01)],
	"pistol": [Vector3(0.0, -0.024, 0.061), Vector3(22.0, 5.5, 0.0), Vector3.ZERO, Vector3.ZERO],
	"two": [Vector3(0.0, -0.022, 0.023), Vector3(-2.9, -5.1, -8.8), Vector3.ZERO, Vector3(0.01, 0.05, 0.04)],
	"one": [Vector3(0.002, -0.019, 0.027), Vector3(-8.0, -4.7, -10.7), Vector3(0.01, 0.01, 0.01), Vector3.ZERO],
	"spear": [Vector3(0.023, -0.016, 0.04), Vector3(-8.0, -21.0, -2.0), Vector3(0.01, 0.02, 0.02), Vector3.ZERO],
	"bow": [Vector3(0.0, -0.025, 0.02), Vector3(-4.0, 0.0, -6.0), Vector3.ZERO, Vector3.ZERO],
	"plan": [Vector3(0.0, -0.025, 0.02), Vector3(-4.0, 0.0, 0.0), Vector3.ZERO, Vector3.ZERO],
}
const SPARE := Vector3(0.235, -0.3, -0.4)  # 달리며 흔드는 빈 손목이 오가는 가운데(왼손은 뒤집은 값). 화면 아래 구석에서만 보인다
const PUMP := Vector3(-0.04, 0.06, -0.12)  # 그 폭(앞으로 나갈 때 안쪽·위·앞)
## 한 손에 든 팔은 어깨를 축으로 팔째 흔들린다(손목은 그대로): 도는 각(라디안)과 어깨가 앞으로 나오는 만큼
const PUMP_TURN := Vector3(0.17, 0.1, 0.0)
const PUMP_MOVE := Vector3(0.0, 0.0, -0.045)
## 맨손은 평소 화면 아래로 내려 두고, 지를 때 겨눈 자세(Swings.GUARD)로 올렸다가 잠시 뒤 다시 내린다: 내려간 만큼(m), 올리고 내리는 시간·들고 있는 시간(초)
const FISTS_DOWN := Vector3(0.05, -0.2, 0.06)
const FISTS_RISE := 0.12
const FISTS_SINK := 0.45
const FISTS_STAY := 1.5
## 선 자세: 어깨의 자리 [오른쪽, 왼쪽, 겨눌 때 오른쪽, 겨눌 때 왼쪽](카메라 기준 m, 왼쪽은 좌우를 뒤집은 값).
## 물건은 화면 오른쪽 3분의 1에 들어 가운데를 비운다. 긴 총과 두 손 도구는 왼 어깨를 앞으로 내고 비스듬히 서고, 활은 당기는 만큼 오른 어깨가 뒤로 간다.
const STANCES := {
	"long": [Vector3(0.34, -0.222, 0.168), Vector3(0.193, -0.382, -0.366), Vector3(0.28, -0.18, 0.24), Vector3(0.27, -0.33, -0.12)],
	"pistol": [Vector3(0.3, -0.25, 0.02), Vector3(0.16, -0.34, 0.05), Vector3(0.28, -0.23, 0.06), Vector3(0.31, -0.2, 0.06)],
	"bow": [Vector3(0.303, -0.242, 0.025), Vector3(0.106, -0.309, -0.103), Vector3(0.281, -0.205, 0.239), Vector3(0.167, -0.278, -0.082)],
	"spear": [Vector3(0.3, -0.25, 0.02), Vector3(0.21, -0.3, 0.04), Vector3(0.28, -0.26, -0.06), Vector3(0.18, -0.34, -0.12)],
	"two": [Vector3(0.3, -0.25, 0.02), Vector3(0.054, -0.298, -0.11)],
	"one": [Vector3(0.3, -0.25, 0.02), Vector3(0.21, -0.3, 0.04)],
	"plan": [Vector3(0.31, -0.362, 0.027), Vector3(0.04, -0.37, -0.017)],
	"bare": [Vector3(0.21, -0.315, 0.03), Vector3(0.21, -0.315, 0.03)],
}

@onready var weapon: MeshInstance3D = $WeaponView

var unseen := false  # 다른 화면의 사람의 손: 아무도 보지 않으므로 만들지 않는다
var item_id := ""
var bob := Vector3.ZERO  # 말·배를 탔을 때의 흔들림
var arms: Dictionary = {}  # "right"/"left" -> ArmRig
var swing := Swings.new()  ## 지금 휘두르는 동작
var sway := HandSway.new()  ## 걸음·시선·반동을 따르는 흔들림
var guns := GunHands.new()  ## 재장전과 노리쇠
## 몸의 움직임(PlayerSight가 매 물리 프레임 적음): 빠르기, 달리는 중, 옆으로·위로 가는 속도
var pace := 0.0
var sprinting := false
var side_pace := 0.0
var rise := 0.0

var _box_mesh: Mesh
var _rest := Transform3D.IDENTITY  # 지금 든 물건의 기본 자세
var _hands: Dictionary = {}  # 손 -> HandPose(물건 기준). 맨손이면 비어 있다
var _grip := Vector3.ZERO  # 오른손이 쥔 곳(물건 기준)
var _overhand: HandPose  # 던지려고 고쳐 쥔 오른손(창만)
var _left_free := false  # 왼손이 비어 있음: 한 손에 드는 물건과, 겨눌 때만 왼손으로 받치는 총(held.one_hand)
var _fists := 0.0  # 맨손을 겨눈 자세로 올린 정도 0~1
var _calm := 99.0  # 마지막으로 주먹을 지른 뒤 지난 시간(초)
var _draw_left := 0.0
var _settling := false  # 흔들림이 막 멎었으면 제자리에 한 번 더 놓는다
var _unrest := 0.0  # 팔꿈치가 자리를 잡을 때까지 남은 시간
var _look: Dictionary = {}  # 입은 장갑·옷의 색(WornGear.look)
var bow: BowView  # 활을 들었을 때만
var crossbow: CrossbowView  # 석궁을 들었을 때만
var fitted: Array = []  # 든 총에 단 부착물(다음 show_item부터 보임)
var _aim := Transform3D.IDENTITY  # 활·총을 겨눈 자세
var _pull := 0.0
var _aim_amount := 0.0  # 총을 눈앞으로 올린 정도 0~1
var _nock := -1.0  # 쏜 뒤 다음 화살을 거는 진행도 0~1, 음수 = 아님
var _nock_time := 0.5
var _nock_from := Vector3.ZERO  # 놓은 순간 시위가 있던 곳(물건 기준)
var _loosed := 0.0  # 놓은 순간 당긴 정도
var _has_arrow := false
var _kind := "bare"  # 선 자세와 달리는 자세의 이름
var _moving: MeshInstance3D  # 든 총의 움직이는 부분
var _magazine: Array = []  # 재장전할 때 왼손을 따라가는 조각 [MeshInstance3D, 제자리]. 산탄은 손에 들었을 때만 보인다
var _looked := Vector2.INF  # 앞 프레임의 시선(좌우, 위아래)
var _shot := 99.0  # 쏜 뒤 지난 시간(초)
var _thrown := false  # 던진 직후: 손이 비었다가 다음 것을 꺼낸다


func _ready() -> void:
	set_process(not unseen)
	visible = not unseen
	_box_mesh = weapon.mesh
	weapon.layers = NEAR_LAYER
	if not unseen:
		for side: String in ["right", "left"]:
			var arm := ArmRig.new(side)
			add_child(arm)
			arm.wear(_look)
			arms[side] = arm
	show_item("", false)


func _process(delta: float) -> void:
	if delta > 0.0:
		_follow_body(delta)
	if is_idle():
		return
	_draw_left = maxf(0.0, _draw_left - delta)
	_unrest = maxf(0.0, _unrest - delta)
	_shot += delta
	if _nock >= 0.0:
		_nock += delta / _nock_time
		if _nock >= 1.0:
			_nock = -1.0
	if guns.spent >= 0.0:
		var from := guns.part()
		guns.spent += delta
		if guns.cycle.has("sounds"):
			for i in 2:
				if from < GunHands.CLICKS[i] and guns.part() >= GunHands.CLICKS[i]:
					sounded.emit(guns.cycle["sounds"][i])
					sway.bump.push(Vector3(0.0, -0.08, 0.3 if i == 0 else -0.35))
		if guns.part() >= 1.0:
			guns.spent = -1.0
	if swing.active():
		swing.step(delta)
		if not swing.active() and _thrown:
			show_item(item_id)
	if item_id.is_empty():
		_calm += delta
		var raised := swing.active() or _calm < FISTS_STAY
		_fists = move_toward(_fists, 1.0 if raised else 0.0, delta / (FISTS_RISE if raised else FISTS_SINK))
	for side: String in arms:
		(arms[side] as ArmRig).budget = ArmRig.SWIVEL_RATE * delta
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
	var busy := swing.active() or _aim_amount > 0.0 or guns.reload >= 0.0 or (bow != null and bow.draw > 0.0)
	sway.step(delta, pace, sprinting and not busy, look, side_pace, rise)


## 움직이는 동작이 없음(든 자세 그대로).
func is_idle() -> bool:
	return _draw_left <= 0.0 and _unrest <= 0.0 and not swing.active() and _nock < 0.0 and guns.spent < 0.0 and _fists <= 0.0 and sway.is_still() and not _settling


## 입은 장갑과 소매를 손에 보인다. 빈 Dictionary = 맨팔에 걷은 소매.
func set_look(look: Dictionary) -> void:
	if unseen or look == _look:
		return
	_look = look
	for side: String in arms:
		(arms[side] as ArmRig).wear(look)


## 손의 시야각으로 그린 점(카메라 기준)과 화면에서 겹쳐 보이는 세상의 자리. 총구 불꽃이나 낚싯줄이 시작하는 곳.
func seen_at(p: Vector3) -> Vector3:
	var cam := get_parent() as Camera3D
	var k := tan(deg_to_rad(cam.fov) * 0.5) / tan(deg_to_rad(FOV) * 0.5) if cam != null else 1.0
	return global_transform * Vector3(p.x * k, p.y * k, p.z)


## 든 물건 바꾸기. 빈 문자열 = 맨손. draw = 아래에서 꺼내 드는 동작.
func show_item(id: String, draw := true) -> void:
	item_id = id
	if unseen:
		return
	swing.stop()
	guns.hold(id)
	sway.bump.stop()
	sway.twist.stop()
	_thrown = false
	_shot = 99.0
	_nock = -1.0
	_pull = 0.0
	bow = null
	crossbow = null
	_draw_left = DRAW_TIME if draw else 0.0
	_rest = ModelLibrary.held_view(id)
	_aim = ModelLibrary.fitted_aim(id, fitted)
	_aim_amount = 0.0
	_hands = {}
	var at := ModelLibrary.held_hands(id)
	_grip = at.get("right", Vector3.ZERO)
	for side: String in at:
		var grip := HandPose.of(id, side)
		if grip != null:
			_hands[side] = grip
	_overhand = HandPose.of(id, "throw") if not id.is_empty() else null
	_left_free = not id.is_empty() and (not _hands.has("left") or bool(ModelLibrary.cfg["held"][id].get("one_hand", false)))
	_fists = 0.0
	_calm = 99.0
	_kind = _stance()
	for side: String in arms:
		arms[side].visible = _hands.has(side) and not (_left_free and side == "left")
		arms[side].fresh = true
	weapon.visible = not id.is_empty()
	_moving = null
	_magazine = []
	for c in weapon.get_children():
		if c.name.begins_with("Held"):
			c.free()
	if weapon.visible:
		_build_weapon()
	apply_pose()


func _stance() -> String:
	if item_id.is_empty():
		return "bare"
	if ItemDB.is_gun(item_id):
		return "pistol" if item_id == "pistol" else "long"
	if not ItemDB.get_bow(item_id).is_empty():
		return "bow"
	if _overhand != null:
		return "spear"
	if _hands.size() == 1:
		return "one"
	return "two" if not ItemDB.get_weapon(item_id).is_empty() else "plan"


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
		weapon.material_override = ModelLibrary.view_material(mat)
		return
	weapon.mesh = null
	weapon.material_override = null
	if guns.how.get("way", "") == "shells":
		parts = parts + [{"mesh": SHELL, "xform": Transform3D.IDENTITY, "magazine": true}]
	_add_parts(parts + ModelLibrary.fitted_parts(item_id, fitted))
	_carry(Transform3D.IDENTITY, Transform3D.IDENTITY)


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
		if parts[i].get("magazine", false):
			_magazine.append([mi, mi.transform])


## 근접 공격 동작. cooldown = 이 무기의 공격 간격(초). 닿는 순간은 swing.strike초 뒤이고 그때 land로 결과를 알린다.
func play_attack(cooldown: float) -> void:
	_draw_left = 0.0
	_calm = 0.0
	swing.start("punch" if item_id.is_empty() else ModelLibrary.held_swing(item_id), cooldown, _rest, _hands.size())
	apply_pose()


## 휘두른 것이 닿은 순간: 맞았으면 멈칫하고 손이 울린다.
func land(hit: bool) -> void:
	if not swing.active():
		return
	swing.land(hit)
	if hit:
		sway.bump.push(Vector3(0.0, -0.12, 0.5))
		sway.twist.push(Vector3(randf_range(0.8, 1.6), randf_range(-0.7, 0.7), randf_range(-1.4, 1.4)))


## 던지기: 팔을 앞으로 뻗으며 물건이 손을 떠나고, 동작이 끝나면 다음 것을 꺼낸다. 창은 어깨 위로 든 자세에서 나간다.
func play_throw(cooldown: float) -> void:
	_draw_left = 0.0
	if _overhand != null:
		swing.start("hurl", maxf(cooldown * 0.6, 0.35), _aim)
	else:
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
	if not guns.cycle.is_empty():
		guns.spent = 0.0
	_shot = 0.0
	_shift()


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
	_shift()


## 쏜 직후: 시위가 튕겨 돌아오고, 오른손이 새 화살을 꺼내 건다.
func play_loose(cooldown: float) -> void:
	if bow == null:
		return
	_draw_left = 0.0
	_nock_from = BowView.nock(bow.draw)
	_loosed = bow.draw
	_nock = 0.0
	_nock_time = maxf(cooldown, 0.2)
	sway.bump.push(Vector3(0, 0.05, 0.45))
	sway.twist.push(Vector3(0.6, 0, 0.8))
	bow.set_draw(0.0)
	apply_pose()


## 재장전 진행도(0~1). 음수면 재장전 자세를 푼다.
func set_reload(progress: float) -> void:
	if progress < 0.0 and guns.reload < 0.0:
		return
	for j: Array in GunHands.JOLTS[guns.how["way"]]:
		if guns.reload >= 0.0 and guns.reload < float(j[0]) and progress >= float(j[0]):
			sway.bump.push(j[1])
			sway.twist.push(j[2])
	guns.reload = progress
	if progress < 0.0:
		_carry(Transform3D.IDENTITY, Transform3D.IDENTITY)
	_shift()


## 왼손에 든 탄창·산탄·볼트를 손에 붙인다. 안 들었으면 총에 끼워진 자리로.
func _carry(held: Transform3D, hand: Transform3D) -> void:
	var on := guns.carrying()
	var away := guns.carried(held, hand) if on else Transform3D.IDENTITY
	if crossbow != null:
		crossbow.place_bolt(away)
	for m: Array in _magazine:
		(m[0] as MeshInstance3D).transform = away * (m[1] as Transform3D)
		(m[0] as MeshInstance3D).visible = on or guns.how["way"] != "shells"


## 석궁에 장전된 볼트와 넣고 있는 볼트.
func set_bolt(loaded: String, next: String) -> void:
	crossbow.follow(loaded, guns.reload, next)


## 총을 눈앞으로 올린 정도(0~1).
func set_aim(amount: float) -> void:
	if is_equal_approx(amount, _aim_amount):
		return
	_aim_amount = amount
	_shift()


## 낚싯대가 당겨지는 정도(0~1): 끝이 아래로 휘청인다.
func set_pull(amount: float) -> void:
	if is_equal_approx(amount, _pull):
		return
	_pull = amount
	_shift()


func set_bob(offset: Vector3) -> void:
	if offset == bob:
		return
	bob = offset
	_shift()


## 밖에서 바꾼 자세(겨누기·당기기·재장전)를 바로 보인다. 팔꿈치가 따라와 자리를 잡을 때까지는 매 프레임 이어 푼다.
func _shift() -> void:
	_unrest = SETTLE_TIME
	apply_pose()


## 모든 동작을 합쳐 물건과 손을 놓는다.
func apply_pose() -> void:
	if arms.is_empty():
		return
	var hold := 1.0 - 0.85 * _aim_amount
	var body := Transform3D(Basis.IDENTITY, bob * hold) * about(SWAY_PIVOT, sway.turn(hold), sway.offset(hold))
	_settling = not sway.is_still()
	if _draw_left > 0.0:
		body = body * _drawing()
	_stand(body)
	if item_id.is_empty():
		_pose_fists(body)
		return
	var pose := _rest.interpolate_with(_aim, _bow_raise() if bow != null else smoothstep(0.0, 1.0, _aim_amount))
	if swing.active():
		pose = swing.pose()
	if sway.run > 0.0:
		pose = _running(pose)
	if guns.reload >= 0.0:
		pose = guns.leaned(pose)
	var cycled := guns.cycled()
	if _moving != null:
		_moving.transform = guns.action(cycled)
	if cycled.x > 0.0:
		var tilt := smoothstep(0.0, 1.0, cycled.x) * (1.0 - _aim_amount)
		var turn: Array = guns.cycle["turn"]
		pose = pose * about(_grip, Vector3(float(turn[0]) * (0.4 + 0.6 * cycled.z), turn[1], turn[2]) * tilt, Vector3(0, 0, 0.03 * cycled.z) * tilt)
	pose = body * pose
	var t := pose * about(_grip, sway.twist.x, Vector3.ZERO)
	if _pull > 0.0:
		t = _tugged(t)
	weapon.transform = t
	for side: String in _hands:
		var arm := arms[side] as ArmRig
		var grip: HandPose = _hands[side]
		if side == "left" and (_left_free or guns.reload >= 0.0):
			_support(arm, t, grip, body)
		elif side == "right" and bow != null:
			_string_hand(arm, t)
		elif _overhand != null and _raised() > 0.0:
			arm.put(_let_go(_overhand.on(t)) if _thrown else grip.on(t).mix(_overhand.on(t), smoothstep(0.15, 0.85, _raised())))
		elif cycled.x > 0.0 and side == str(guns.cycle["hand"]):
			arm.put(guns.cycling(side, t, grip, cycled))
		elif _thrown:
			arm.put(_let_go(grip.on(t)))
		elif swing.active():
			arm.put(swing.regrip(grip, arm.left).on(t, arm.left))
		else:
			arm.put((_firing(grip, arm.left) if _shot < TRIGGER_TIME else grip).on(t, arm.left))
	if _left_free and not _hands.has("left"):
		var spare := arms["left"] as ArmRig
		spare.visible = sway.run > 0.03
		if spare.visible:
			spare.put(_spare(spare, body))


## 쏘는 순간의 손: 검지가 방아쇠를 당기고, 두 손이 반동을 버티며 꽉 쥔다.
func _firing(grip: HandPose, left: bool) -> HandPose:
	var k := 1.0 - smoothstep(0.03, TRIGGER_TIME, _shot)
	return grip.gripped(0.8 * k) if left else grip.gripped(0.6 * k).bent(1, TRIGGER * k)


## 어깨의 자리. 휘두를 때는 몸통이 함께 돈다.
func _stand(body: Transform3D) -> void:
	var turn := swing.lean()
	for side: String in arms:
		var arm := arms[side] as ArmRig
		var i := 1 if arm.left else 0
		arm.shoulder = (HandPose.flipped(body) if arm.left else body) * (_shoulder(i) + turn[i])


## 선 자세에 맞는 어깨(0 = 오른쪽, 1 = 왼쪽): 겨누거나 당기는 만큼, 달리는 만큼 옮겨 간다.
func _shoulder(i: int) -> Vector3:
	var stance: Array = STANCES[_kind]
	var at: Vector3 = stance[i]
	var k := _pulled() if bow != null else smoothstep(0.0, 1.0, _raised())
	if k > 0.0 and stance.size() > 2:
		at = at.lerp(stance[i + 2], k)
	at += guns.shoulder("right" if i == 0 else "left")
	if sway.run > 0.0 and RUN_POSES.has(_kind):
		at += RUN_POSES[_kind][i + 2] * sway.run
		if i == 0 and _left_free:
			at += PUMP_MOVE * _stride()
	return at


## 달리며 팔을 흔드는 정도 −1~1.
func _stride() -> float:
	return sway.swing() * sway.amount * sway.run


## 꺼내 드는 움직임: 팔이 어깨를 축으로 아래에서 올라와 든 자세를 살짝 지나쳤다가 자리를 잡는다. 팔째 돌아 손목은 그대로다.
func _drawing() -> Transform3D:
	var p := -_draw_left / DRAW_TIME  # -1 → 0
	var k := -(p * p * p * (DRAW_OVER + 1.0) + p * p * DRAW_OVER)
	return about(DRAW_PIVOT, DRAW_TURN * k, DRAW_FROM * k)


## 달리는 자세. 한 손에 든 것은 팔을 흔드는 대로 앞뒤로 오간다.
func _running(pose: Transform3D) -> Transform3D:
	var shape: Array = RUN_POSES[_kind]
	var out := about(pose * _grip, shape[1] * sway.run * (PI / 180.0), shape[0] * sway.run) * pose
	if _left_free:
		out = about(_shoulder(0) - PUMP_MOVE * _stride(), PUMP_TURN * _stride(), PUMP_MOVE * _stride()) * out
	return out


## 물고기가 당기는 낚싯대: 팔째 조금 끌려 내려가고, 손에서 더 숙으며 떨린다.
func _tugged(held: Transform3D) -> Transform3D:
	var shake := 0.02 * sin(Time.get_ticks_msec() * 0.03)
	return about(_shoulder(0), Vector3(TUG.x * _pull, 0, 0), Vector3.ZERO) * held * about(_grip, Vector3((TUG.y + shake) * _pull, 0, 0), Vector3.ZERO)


## 빈 왼손: 화면 아래에 내려가 있다가, 달리면 구석에서 오른손과 엇갈려 흔들린다.
func _spare(arm: ArmRig, body: Transform3D) -> HandPose:
	var at := AWAY.lerp(SPARE - PUMP * _stride(), sway.run)
	return HandPose.of("", "loose").at(arm.eased(HandPose.flipped(body) * at, Vector3(-20, 4, 4)))


## 총에 간 왼손: 재장전하는 동안, 그리고 한 손으로 드는 총을 겨눌 때 아래에서 올라와 받친다.
func _support(arm: ArmRig, held: Transform3D, grip: HandPose, body: Transform3D) -> void:
	var home := (_firing(grip, true) if _shot < TRIGGER_TIME else grip).on(held, true)
	if _left_free:
		var up := smoothstep(0.0, 0.7, _aim_amount)
		arm.visible = up > 0.0 or sway.run > 0.03 or guns.reload >= 0.0
		home = _spare(arm, body).mix(home, up)
	if guns.reload >= 0.0:
		arm.put(guns.reloading(held, home, arm))
		_carry(held, arm.hand)
	else:
		arm.put(home)


## 활을 얼마나 들어 겨눴는가(0 = 옆에 내림). 쏜 뒤에는 천천히 내린다.
func _bow_raise() -> float:
	if _nock >= 0.0:
		return 1.0 - smoothstep(0.1, 0.7, _nock)
	return smoothstep(0.0, 0.35, bow.draw)


## 겨눈 정도 0~1. 창을 던지는 동안에는 든 채로 있다.
func _raised() -> float:
	return 1.0 if _thrown and _overhand != null else _aim_amount


## 활을 당겨 오른 어깨가 뒤로 간 정도. 쏜 뒤에는 천천히 돌아온다.
func _pulled() -> float:
	return bow.draw if _nock < 0.0 else _loosed * (1.0 - smoothstep(0.0, 0.45, _nock))


## 던진 손: 쥔 모양에서 손가락이 펴진다.
func _let_go(hand: HandPose) -> HandPose:
	return hand.mix(HandPose.of("", "loose").gripped(-1.4).at(hand.place), smoothstep(0.4, 0.75, swing.progress()))


## 시위를 당기는 오른손. 쏜 뒤에는 아래로 내려가 새 화살을 꺼내 온다(화살은 손을 따라온다).
func _string_hand(arm: ArmRig, held: Transform3D) -> void:
	var grip: HandPose = _hands["right"]
	var home := grip.on(held * Transform3D(Basis.IDENTITY, BowView.nock(bow.draw)))
	if _nock < 0.0:
		bow.arrow.transform = BowView.nocked(bow.draw)
		arm.visible = _has_arrow
		arm.put(home)
		return
	var back := grip.on(held * Transform3D(Basis.IDENTITY, _nock_from))
	var down := home.at(Transform3D(home.place.basis, QUIVER))
	var now := back.mix(down, smoothstep(0.0, 0.45, _nock)) if _nock < 0.5 else down.mix(home, smoothstep(0.5, 1.0, _nock))
	arm.visible = _nock < 0.5 or _has_arrow
	if _nock < 0.5:  # 놓은 손가락이 펴진다
		now = now.mix(HandPose.of("", "loose").at(now.place), smoothstep(0.0, 0.1, _nock))
	arm.put(now)
	bow.arrow.visible = _nock >= 0.5 and _has_arrow
	bow.arrow.transform = held.affine_inverse() * now.place * home.place.affine_inverse() * held * BowView.nocked(bow.draw)


## 맨손: 평소에는 화면 아래에 내려 두고, 지를 때 올라와 어깨가 함께 나간다. 달릴 때는 아래 구석에서 두 팔을 번갈아 흔든다.
func _pose_fists(body: Transform3D) -> void:
	var fist := HandPose.of("", "fist")
	var loose := HandPose.of("", "loose")
	var down := 1.0 - smoothstep(0.0, 1.0, _fists)
	var run := sway.run * down
	for side: String in arms:
		var arm := arms[side] as ArmRig
		arm.visible = down < 1.0 or run > 0.03
		var guard: Array = Swings.GUARD[1 if arm.left else 0]
		var at: Vector3 = guard[0]
		var turn: Vector3 = guard[1]
		if swing.active():
			var k := swing.fist(arm.left)
			at = k[0]
			turn = k[1]
		at = (at + FISTS_DOWN * down).lerp(SPARE + PUMP * _stride() * (-1.0 if arm.left else 1.0), run)
		arm.reach((HandPose.flipped(body) if arm.left else body) * at, turn, fist.mix(loose, lerpf(0.0 if swing.active() else 0.06, 0.35, run)))


## 한 점을 중심으로 돌리고(라디안) 옮기는 변환.
static func about(pivot: Vector3, turn: Vector3, offset: Vector3) -> Transform3D:
	var b := Basis.from_euler(turn)
	return Transform3D(b, pivot - b * pivot + offset)
