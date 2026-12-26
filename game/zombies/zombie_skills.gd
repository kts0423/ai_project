## 특수 좀비의 기술(data/zombies.json "special"의 ranged·slam·armor·enrage·lunge·light·regen). 좀비 한 마리분.
## - ranged: 멈춰서 준비한 뒤 산성 침·돌을 던진다. 플레이어가 벽 뒤에 있으면 가린 건축물을 노린다(습격 좀비만).
## - slam: 앞을 내려쳐 둘레의 플레이어와 건축물에 피해를 준다.
## - armor: 앞에서 맞은 피해를 판이 대신 받는다. 머리·뒤·가시·폭발은 막지 못한다.
## - enrage: 체력이 줄면 빨라지고 주변 좀비를 부른다.
## - lunge: 가까워지면 잠깐 매우 빠르게 달려든다.
## - light: 밝은 곳(햇빛·전등·모닥불·가로등)에서는 느리고 약해지고, 햇빛을 바로 받으면 탄다.
## - regen: 잠시(delay) 맞지 않으면 체력이 다시 찬다.
## 기술이 없는 좀비는 enabled가 꺼져 있어 매 프레임 드는 비용이 없다.
class_name ZombieSkills
extends RefCounted

const AIM_LOCK_SEC := 0.25  # 던지기 직전에는 겨냥을 고정한다(이때 옆으로 움직이면 피할 수 있다)
const CAST_HEIGHT := 1.5
const SLAM_FORWARD := 1.4  # 내려치는 곳(몸 앞, m)
const SLAM_HEIGHT := 0.8
const SLAM_NOISE := 14.0
const KNOCKBACK_UP := 0.45  # 밀려날 때 위로 뜨는 비율
const SPIT_GLOW := Color(0.12, 0.28, 0.02)
const SLAM_GLOW := Color(0.4, 0.12, 0.02)
const RAGE_GLOW := Color(0.22, 0.02, 0.0)

const BURN_STEP := 0.5  # 햇빛에 타는 피해를 주는 간격(초)
const LIGHT_CHECK_SEC := 0.4
const DAYLIGHT_BELOW := 0.35  # 어둠(WorldTime.darkness)이 이보다 옅으면 햇빛이 해롭다

var zombie: Zombie
## 매 프레임 볼 기술(ranged·slam)이 있는가
var enabled := false
var ranged: Dictionary = {}
var slam: Dictionary = {}
var enrage: Dictionary = {}
var armor_cfg: Dictionary = {}
var lunge: Dictionary = {}
var light: Dictionary = {}
var regen: Dictionary = {}
var _regen_wait := 0.0  # 다시 아물기까지 남은 시간
## 달려드는 중인 남은 시간, 다시 달려들 때까지 남은 시간
var lunge_time := 0.0
var lunge_left := 0.0
## 밝은 곳에 있는가, 그 가운데 햇빛에 타는 중인가
var lit := false
var burning := false
var _light_left := 0.0
var _burn_left := 0.0
## 준비 중인 기술("", "ranged", "slam")과 남은 시간
var cast := ""
var cast_left := 0.0
var cast_target := Vector3.ZERO
var ranged_left := 0.0
## 던지기 좋은 거리라 다가가지 않고 서 있는 중
var holding := false
var enraged := false
## 남은 방어판 내구도
var armor := 0.0
## 마지막으로 맞은 피해를 판이 막았는가(소리·불꽃 고르기)
var last_blocked := false
var _tracks_player := false


func _init(p_zombie: Zombie) -> void:
	zombie = p_zombie


## 좀비를 세울 때(재사용 포함) 처음 상태로.
func setup(special: Dictionary, rng: RandomNumberGenerator) -> void:
	ranged = special.get("ranged", {})
	slam = special.get("slam", {})
	enrage = special.get("enrage", {})
	armor_cfg = special.get("armor", {})
	lunge = special.get("lunge", {})
	light = special.get("light", {})
	regen = special.get("regen", {})
	_regen_wait = 0.0
	enabled = not (ranged.is_empty() and slam.is_empty() and lunge.is_empty() and light.is_empty() and regen.is_empty())
	lunge_time = 0.0
	lunge_left = 0.0
	lit = false
	burning = false
	_light_left = 0.0
	_burn_left = BURN_STEP
	cancel()
	holding = false
	enraged = false
	last_blocked = false
	armor = float(armor_cfg.get("health", 0.0))
	ranged_left = rng.randf_range(0.5, 1.5) if not ranged.is_empty() else 0.0  # 여럿이 한꺼번에 던지지 않게


func cancel() -> void:
	cast = ""
	cast_left = 0.0


func speed_multiplier() -> float:
	var m := float(enrage.get("speed", 1.0)) if enraged else 1.0
	if lunge_time > 0.0:
		m *= float(lunge["speed"])
	return m * float(light["speed"]) if lit else m


## 할퀴는 피해에 곱할 값.
func damage_multiplier() -> float:
	return float(light["damage"]) if lit else 1.0


func cooldown_multiplier() -> float:
	return float(enrage.get("cooldown", 1.0)) if enraged else 1.0


## 지금 몸에 비칠 빛(없으면 투명).
func glow() -> Color:
	match cast:
		"ranged":
			return SPIT_GLOW if str(ranged.get("kind", "")) == "acid" else SLAM_GLOW
		"slam":
			return SLAM_GLOW
	return RAGE_GLOW if enraged else Zombie.NO_GLOW


# --- 던지기·내려치기 ---

## 좀비가 판단할 때마다: 던질 곳이 있으면 준비를 시작하고, 거리가 알맞으면 그 자리에 선다.
func think(p: Node3D, dist: float, sees: bool) -> void:
	holding = false
	if not lunge.is_empty() and sees and not lit and lunge_left <= 0.0 and dist <= float(lunge["range"]) and dist >= float(lunge.get("min_range", 0.0)):
		lunge_time = float(lunge["time"])
		lunge_left = float(lunge["cooldown"])
		Net.world.sound(str(lunge.get("sound", "zombie_attack")), zombie.global_position + Vector3.UP * CAST_HEIGHT)
	if ranged.is_empty() or dist > float(ranged["range"]):
		return
	var aim := p.global_position + Vector3.UP * AreaHit.PLAYER_CENTER
	if not sees:
		if not zombie.hunting:
			return
		var wall: Variant = _structure_toward(aim)
		if wall == null:
			return
		aim = wall
	var d := zombie.global_position.distance_to(aim)
	if d < float(ranged.get("min_range", 0.0)):
		return
	holding = d <= float(ranged.get("hold_range", 0.0))
	if ranged_left <= 0.0:
		_begin("ranged", aim, float(ranged.get("windup", 0.7)), sees)


## 플레이어를 가린 건축물에서 맞을 자리. 가린 것이 땅·건물이거나 없으면 null.
func _structure_toward(aim: Vector3) -> Variant:
	var eye := zombie.global_position + Vector3.UP * Zombie.EYE_HEIGHT
	var hit := zombie.get_world_3d().direct_space_state.intersect_ray(
		PhysicsRayQueryParameters3D.create(eye, aim, AreaHit.LAYER_WORLD | AreaHit.LAYER_STRUCTURE))
	return hit["position"] if hit.get("collider") is StructurePiece else null


func start_slam(target: Vector3) -> void:
	if cast == "":
		_begin("slam", target, float(slam.get("windup", 0.8)), false)


func _begin(kind: String, target: Vector3, windup: float, tracks_player: bool) -> void:
	cast = kind
	cast_target = target
	cast_left = windup
	_tracks_player = tracks_player
	zombie.figure.attack_anim = 1.0
	zombie.figure.refresh_look()
	Net.world.sound(str((ranged if kind == "ranged" else slam).get("windup_sound", "zombie_attack")), zombie.global_position + Vector3.UP * CAST_HEIGHT)


## 매 물리 프레임. 준비 중이면 true(좀비는 그 자리에 선다).
func tick(delta: float, p: Node3D) -> bool:
	ranged_left = maxf(0.0, ranged_left - delta)
	lunge_time = maxf(0.0, lunge_time - delta)
	lunge_left = maxf(0.0, lunge_left - delta)
	if not light.is_empty():
		_feel_light(delta)
	if not regen.is_empty():
		_regen_wait = maxf(0.0, _regen_wait - delta)
		if _regen_wait <= 0.0:
			zombie.health = minf(zombie.max_health, zombie.health + float(regen["per_sec"]) * delta)
	if cast == "":
		return false
	cast_left -= delta
	if _tracks_player and p != null and cast_left > AIM_LOCK_SEC:
		cast_target = p.global_position + Vector3.UP * AreaHit.PLAYER_CENTER
	zombie.face(cast_target)
	if cast_left <= 0.0:
		var kind := cast
		cancel()
		zombie.figure.refresh_look()
		if kind == "ranged":
			_throw()
		else:
			_slam(p)
	return true


func _throw() -> void:
	ranged_left = float(ranged.get("cooldown", 4.0)) * cooldown_multiplier()
	var projectiles := zombie.projectiles()
	if projectiles == null:
		return
	var size := zombie.visual.scale.y
	var from := zombie.global_position + Vector3.UP * CAST_HEIGHT * size - zombie.global_transform.basis.z * 0.6
	Net.fight.spit(zombie, from, projectiles.launch(from, cast_target, ranged))


func _slam(p: Node3D) -> void:
	zombie.attack_left = float(zombie.cfg["attack_cooldown"]) * cooldown_multiplier()
	var at := zombie.global_position - zombie.global_transform.basis.z * SLAM_FORWARD
	var center := at + Vector3.UP * SLAM_HEIGHT
	var radius := float(slam.get("radius", 3.0))
	Net.world.sound(str(slam.get("sound", "explosion")), center)
	Net.world.burst("debris", at)
	Net.world.burst("dust", at)
	var cfg := zombie.cfg
	for who: Node3D in Players.all() if p is Player else [p]:  # 사람을 노렸으면 곁의 사람도 함께 맞는다
		if AreaHit.damage_player(who, center, radius, float(cfg["damage"]), "slam", zombie.roll(float(cfg["bleed_chance"])), zombie.roll(float(cfg.get("infect_chance", 0.0)))):
			var away := who.global_position - zombie.global_position
			away.y = 0.0
			if who.has_method("push"):
				who.push((away.normalized() + Vector3.UP * KNOCKBACK_UP) * float(slam.get("knockback", 0.0)))
	if AreaHit.damage_structures(zombie.get_world_3d().direct_space_state, center, radius, float(slam.get("structure_damage", 0.0))) > 0:
		EventBus.zombie_bash_noise.emit(zombie.global_position, SLAM_NOISE, zombie.last_known_pos, zombie)


# --- 빛 ---

func _feel_light(delta: float) -> void:
	_light_left -= delta
	if _light_left <= 0.0:
		_light_left = LIGHT_CHECK_SEC
		burning = WorldTime.darkness() < DAYLIGHT_BELOW and _under_sky()
		lit = burning or LightMap.is_lit(zombie.get_tree(), zombie.global_position)
	if not burning:
		return
	_burn_left -= delta
	if _burn_left <= 0.0:
		_burn_left = BURN_STEP
		Net.world.burst("smoulder", zombie.global_position + Vector3.UP * 1.3)
		zombie.take_damage(float(light["burn_per_sec"]) * BURN_STEP)


func _under_sky() -> bool:
	var from := zombie.global_position + Vector3.UP * CAST_HEIGHT
	return zombie.get_world_3d().direct_space_state.intersect_ray(
		PhysicsRayQueryParameters3D.create(from, from + Vector3.UP * 30.0, AreaHit.LAYER_WORLD | AreaHit.LAYER_STRUCTURE)).is_empty()


# --- 맞을 때 ---

## 방어판이 막고 난 뒤 몸에 들어가는 피해. pierce = amount 가운데 판이 못 막는 몫(머리에 맞은 탄).
func absorb(amount: float, source: Node3D, pierce: float) -> float:
	last_blocked = false
	if armor <= 0.0 or source == null or not _is_in_front(source.global_position):
		return amount
	var blocked := minf((amount - pierce) * float(armor_cfg.get("block", 0.8)), armor)
	if blocked <= 0.0:
		return amount
	last_blocked = true
	armor -= blocked
	if armor <= 0.0:
		armor = 0.0
		zombie.figure.show_armor(false)
		var at := zombie.global_position + Vector3.UP * 1.1
		Net.world.sound("armor_break", at)
		Net.world.burst("chips_metal", at)
		Net.world.burst("debris", at)
	return amount - blocked


func _is_in_front(pos: Vector3) -> bool:
	var to := pos - zombie.global_position
	to.y = 0.0
	return rad_to_deg((-zombie.global_transform.basis.z).angle_to(to)) <= float(armor_cfg.get("front_deg", 150.0)) * 0.5


## 살아남은 채 피해를 입은 뒤: 체력이 기준 아래면 한 번 격분한다.
func on_hurt() -> void:
	if not regen.is_empty():
		_regen_wait = float(regen["delay"])
	if enraged or enrage.is_empty() or zombie.health > zombie.max_health * float(enrage.get("at", 0.5)):
		return
	enraged = true
	zombie.figure.scream_anim = 1.0
	zombie.figure.refresh_look()
	EventBus.zombie_screamed.emit(zombie.global_position, int(enrage.get("calls", 0)), zombie)


# --- 저장 ---

func save_into(d: Dictionary) -> void:
	if not armor_cfg.is_empty():
		d["armor"] = armor
	if enraged:
		d["enraged"] = true


func load_from(d: Dictionary) -> void:
	if not armor_cfg.is_empty():
		armor = clampf(float(d.get("armor", armor)), 0.0, armor)
		zombie.figure.show_armor(armor > 0.0)
	enraged = bool(d.get("enraged", false)) and not enrage.is_empty()
	zombie.figure.refresh_look()
