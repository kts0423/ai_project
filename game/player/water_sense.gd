## 플레이어 둘레의 물(바다·강): 얼마나 잠겼는지, 헤엄치는 중인지, 바라보는 물을 마실 수 있는지.
## 물에는 충돌체가 없고 TerrainGen의 수면 높이로만 정한다. 상호작용 대상(interact)으로도 쓰인다.
class_name WaterSense
extends RefCounted

## 이만큼(m) 잠기면 헤엄치기 시작하고, 이보다 얕아지면 걷는다
const SWIM_START := 1.25
const SWIM_STOP := 1.1
## 떠 있을 때 발이 수면 아래에 있는 깊이(눈은 물 밖)
const FLOAT_DEPTH := 1.24
const SWIM_SPEED := 0.6  ## 걷기 속도의 배율
const SWIM_SPRINT := 1.0
## 물에서 나온 뒤 이 시간(초) 동안 젖어 있다
const WET_SEC := 25.0
const DRINK_REACH := 2.6
const SWIM_COLD_C := 9.0  ## 헤엄칠 때 바깥 기온보다 이만큼 춥게 느낀다
const WADE_COLD_C := 3.0

var depth := 0.0  ## 발에서 수면까지(m, 물 밖이면 0)
var swimming := false
var wet_left := 0.0
var level := -INF
var shore := 0.0  ## 파도 소리 크기(바닷가 1 → 90m 안쪽 0)
var stream := 0.0  ## 강물 소리 크기(물가 1 → 35m 밖 0)
var _listen_left := 0.0
var _drink_salt := false


func gen_of(player: Node3D) -> TerrainGen:
	var cm := player.get_tree().get_first_node_in_group("chunk_manager") as ChunkManager
	return cm.gen if cm != null and cm.gen != null and cm.gen.island != null else null


## 물리 프레임마다. 물에 막 들어갔으면 "enter", 막 나왔으면 "leave", 아니면 "".
func update(player: Node3D, delta: float) -> String:
	var g := gen_of(player)
	var p := player.global_position
	level = g.water_level(p.x, p.z) if g != null and p.y < 70.0 and g.atlas.basement_at(p).is_empty() else -INF
	_listen_left -= delta
	if _listen_left <= 0.0:
		_listen_left = 0.4
		_listen(g if g == null or g.atlas.basement_at(p).is_empty() else null, p)
	var was := depth
	depth = maxf(level - p.y, 0.0) if level > -INF else 0.0
	swimming = depth > (SWIM_STOP if swimming else SWIM_START)
	if depth > 0.5:
		wet_left = WET_SEC
	else:
		wet_left = maxf(wet_left - delta, 0.0)
	if was < 0.35 and depth >= 0.35:
		return "enter"
	return "leave" if was >= 0.35 and depth < 0.35 else ""


func _listen(g: TerrainGen, p: Vector3) -> void:
	shore = 0.0
	stream = 0.0
	if g == null:
		return
	shore = clampf(1.0 - maxf(g.island.inland(p.x, p.z), 0.0) / 90.0, 0.0, 1.0)
	for e: Array in g.island.rivers.near(p.x, p.z):
		stream = maxf(stream, 1.0 - clampf((e[1] - 6.0) / 29.0, 0.0, 1.0))


## 위아래 속도: 헤엄 중이면 수면에 떠오르게, 아니면 그대로.
func float_velocity(vy: float, gravity: float, up_wanted: bool, delta: float) -> float:
	var want := clampf((depth - FLOAT_DEPTH) * 3.5, -1.6, 2.4) + (0.9 if up_wanted else 0.0)
	return move_toward(vy, want, (gravity + absf(vy) * 4.0) * delta)


## 걷거나 헤엄치는 속도 배율.
func speed_factor(sprinting: bool) -> float:
	if swimming:
		return SWIM_SPRINT if sprinting else SWIM_SPEED
	return 1.0 - clampf((depth - 0.3) / 1.0, 0.0, 1.0) * 0.4


func chill() -> float:
	return SWIM_COLD_C if swimming else (WADE_COLD_C if depth > 0.5 else 0.0)


# ---------------------------------------------------------------- 마시기

## 눈에서 바라보는 방향의 물이 손 닿는 곳에 있으면 true(다른 대상이 없을 때 Player가 물어봄).
func look(player: Node3D, eye: Vector3, dir: Vector3) -> bool:
	var g := gen_of(player)
	if g == null or dir.y > -0.12 or not g.atlas.basement_at(eye).is_empty():
		return false
	for step: float in [0.6, 1.2, 1.8, DRINK_REACH]:
		var p := eye + dir * step
		var w := g.water_level(p.x, p.z)
		if w > -INF and p.y <= w and g.height(p.x, p.z) < w - 0.05:
			_drink_salt = g.island.river_surface(p.x, p.z) == -INF
			return true
	return false


func get_interaction_prompt() -> String:
	return L.t("바닷물은 짜서 마실 수 없습니다") if _drink_salt else L.t("[E] 강물 마시기")


func interact(player: Node) -> void:
	if not _drink_salt:
		GameCommands.gather.request_drink_river(player)
