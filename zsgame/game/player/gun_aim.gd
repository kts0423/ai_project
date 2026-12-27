## 총 겨누기: 오른쪽 버튼을 누르고 있으면 총을 눈앞으로 올려 덜 퍼지게 쏜다. 조준경이 달린 총은 크게 확대해 본다.
## 조준경은 숨과 손떨림으로 흔들리고, 달리기 버튼으로 숨을 참으면(스태미나) 거의 멎는다. 팔이 부러지면 더 흔들린다.
## 총마다 다른 값은 data/items.json gun.aim {zoom, time, spread, scope, sway_deg, dot}. 부착물이 바꾼 값은 GunKit.stats. 창은 hurl.aim(들어 올려 던질 자세).
class_name GunAim
extends RefCounted

const WALK := 0.55  # 겨눈 채 걷는 빠르기
const SCOPE_AT := 0.9  # 이만큼 올리면 눈이 조준경에 닿는다
const HOLD_STAMINA := 14.0  # 숨 참기(초당)
const HOLD_SWAY := 0.08
const MOVE_SWAY := 3.0
const ARM_SWAY := 3.0
const ARM_SPREAD := 2.2
const ARM_SHAKE_DEG := 0.35  # 팔을 다치면 조준경이 없는 총도 이만큼 떨린다
const KICK_SEC := 0.45
const HURL_AT := 0.6  # 창을 이만큼 들어 올리면 던질 수 있다
const DOT_AT := 0.8  # 이만큼 올리면 조준기의 붉은 점이 보인다

## 겨누려고 버튼을 누르고 있는가(사람 입력 또는 시험)
var held := false
## 숨을 참으려고 하는가
var hold_breath := false
## 총을 눈앞으로 올린 정도 0~1
var amount := 0.0
## 지금 시점이 흔들린 각도(라디안, x = 좌우, y = 위아래). 겨눈 방향에 그대로 더해진다.
var sway := Vector2.ZERO
var steady := false
var _winded := false  # 숨이 차면 버튼을 뗐다가 다시 눌러야 참을 수 있다
var _calm := 1.0
var _time := 0.0
var _kick := 0.0
var _kick_size := 0.0


static func spec(gun: Dictionary) -> Dictionary:
	return gun.get("aim", {})


## 매 물리 프레임. arm = 팔 부상으로 불편한 정도(0~1).
func update(p: Player, delta: float) -> void:
	var s := p.arms.aim_spec()
	var up := held and not s.is_empty() and not p.stats.dead and not p.build.active and not p.water.swimming and not p.arms.is_reloading()
	amount = move_toward(amount, 1.0 if up else 0.0, delta / maxf(float(s.get("time", 0.2)), 0.05))
	_kick = maxf(0.0, _kick - delta / KICK_SEC)
	_hold(p, s, delta)
	if amount <= 0.0:
		sway = Vector2.ZERO
		return
	_time += delta
	var arm: float = p.stats.arm_penalty()
	var deg := float(s.get("sway_deg", 0.0)) * lerpf(1.0, ARM_SWAY, arm) + ARM_SHAKE_DEG * arm
	if Vector2(p.velocity.x, p.velocity.z).length() > 0.5:
		deg *= MOVE_SWAY
	_calm = lerpf(_calm, HOLD_SWAY if steady else 1.0, 1.0 - exp(-7.0 * delta))
	var size := deg_to_rad(deg) * amount * _calm
	# 느린 숨 위에 잔떨림을 얹는다(주기가 서로 맞지 않아 되풀이가 눈에 띄지 않는다)
	sway = Vector2(sin(_time * 0.9) + 0.35 * sin(_time * 2.3 + 1.0), 0.8 * sin(_time * 1.7) + 0.3 * sin(_time * 3.1 + 2.0)) * size
	sway.y += _kick * _kick * _kick_size


func _hold(p: Player, s: Dictionary, delta: float) -> void:
	if not hold_breath:
		_winded = false
	steady = false
	if hold_breath and not _winded and is_scoped(s):
		steady = p.stats.spend_stamina(HOLD_STAMINA * delta)
		_winded = not steady


## 지금 조준경을 들여다보고 있는가.
func is_scoped(s: Dictionary) -> bool:
	return amount >= SCOPE_AT and bool(s.get("scope", false))


## 붉은 점 조준기로 겨누고 있는가.
func shows_dot(s: Dictionary) -> bool:
	return amount >= DOT_AT and bool(s.get("dot", false))


## 탄이 퍼지는 각도에 곱할 값.
func spread_multiplier(gun: Dictionary, arm: float) -> float:
	return lerpf(1.0, float(spec(gun).get("spread", 0.5)), amount) * lerpf(1.0, ARM_SPREAD, arm)


## 겨눈 만큼 좁아진 시야각.
func fov(base: float, s: Dictionary) -> float:
	if amount <= 0.0 or s.is_empty():
		return base
	if bool(s.get("scope", false)):
		return zoom_fov(base, float(s["zoom"])) if is_scoped(s) else base
	return lerpf(base, zoom_fov(base, float(s["zoom"])), smoothstep(0.0, 1.0, amount))


## 화면이 zoom배 커 보이는 시야각.
static func zoom_fov(base: float, zoom: float) -> float:
	return rad_to_deg(2.0 * atan(tan(deg_to_rad(base) * 0.5) / maxf(zoom, 1.0)))


## 쏜 뒤 시점이 위로 튀었다가 돌아온다.
func kick(recoil: float) -> void:
	if amount > 0.5:
		_kick = 1.0
		_kick_size = recoil * 0.12


## 무기를 바꾸거나 창을 열었을 때 바로 내린다.
func drop() -> void:
	amount = 0.0
	sway = Vector2.ZERO
	steady = false
	_kick = 0.0
