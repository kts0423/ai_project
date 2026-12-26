## 둘레를 느끼는 일: 기온·비·아늑함, 서 있는 지역, 허기와 갈증 알림.
class_name PlayerSenses
extends RefCounted

var player: Player

const COMFORT_SCAN_SEC := 0.5
var _comfort_wait := 0.0
const GROUND_SCAN_SEC := 0.5
const NEED_LOW := 30.0
const NEED_OK := 45.0
var _needs_told: Array = []
var _ground_wait := 0.0
var lit := 1.0  ## 과학자에게 보이는 정도(어둠·손전등)와 그것을 잰 프레임(Scientist.light_on)
var lit_at := -1000
var regions_met: Array = []  ## 들어서 본 기후 지역("cold"·"dry")


func _init(p: Player) -> void:
	player = p


## 주변 모닥불에서 받는 온기(°C).
func warmth() -> float:
	var fs := player.get_tree().get_first_node_in_group("factory_system") as FactorySystem
	return fs.warmth_at(player.global_position) if fs != null else 0.0


## 둘레 공기(독한 정도)와 가구의 아늑함(0.5초마다 다시 셈).
func update_comfort(delta: float) -> void:
	player.breathing.update(player, delta)
	_comfort_wait -= delta
	if _comfort_wait <= 0.0:
		_comfort_wait = COMFORT_SCAN_SEC
		refresh_comfort()


func refresh_comfort() -> void:
	var fs := player.get_tree().get_first_node_in_group("factory_system") as FactorySystem
	var before := player.stats.is_home()
	player.stats.comfort = fs.comfort_at(player.global_position, is_sheltered()) if fs != null and not player.seat.is_mounted() else 0.0
	if player.stats.is_home() and not before:
		player.on_screen(EventBus.came_home, player.stats.comfort)


## 서 있는 곳의 기온(°C): 하루 기온·날씨 + 높은 산의 추위 - 찬물.
func local_temperature() -> float:
	var g := player.water.gen_of(player)
	var cellar: Dictionary = g.atlas.basement_at(player.global_position) if g != null else {}
	if not cellar.is_empty():  # 지하는 낮밤·날씨와 상관없이 늘 같다
		return float(cellar["temp_c"])
	if g == null:
		return WorldTime.ambient_temperature() - player.water.chill()
	var heat := g.heat_at(player.global_position.x, player.global_position.z, WorldTime.darkness())
	if heat > 0.0 and is_sheltered():
		heat = maxf(0.0, heat - float(player.stats.cfg["temperature"]["shade_c"]))
	return WorldTime.ambient_temperature() - g.cold_at(player.global_position.x, player.global_position.z) + heat - player.water.chill()


## 서 있는 땅에 비가 무엇으로 내리는지 날씨에 알린다(눈 지대의 눈, 마른 땅의 모래바람). 굴이나 지하에서도 위의 땅을 따른다.
func update_ground(delta: float) -> void:
	_ground_wait -= delta
	if _ground_wait > 0.0:
		return
	_ground_wait = GROUND_SCAN_SEC
	if not player.mirror:
		_warn_needs()
	var g := player.water.gen_of(player)
	if player.is_local:  # 날씨가 보이는 모습은 이 화면의 사람이 선 땅을 따른다
		WorldTime.ground = g.falls_as(player.global_position.x, player.global_position.z) if g != null else "rain"
	if g != null and g.has_climate() and not player.mirror:
		_warn_region(g.climate(player.global_position.x, player.global_position.z))


## 목이 마르거나 배가 고프기 시작하면(NEED_LOW) 무엇을 하면 되는지 한 번 알려 준다. 채워지면(NEED_OK) 다음에 또 알린다.
func _warn_needs() -> void:
	if player.stats.dead:
		return
	for need: Array in [["thirst", player.stats.thirst], ["hunger", player.stats.hunger]]:
		if need[1] > NEED_OK:
			_needs_told.erase(need[0])
		elif need[1] < NEED_LOW and not _needs_told.has(need[0]):
			_needs_told.append(need[0])
			player.tell(InputSetup.fill_keys(L.t("목이 마릅니다. 마을의 손 펌프나 강에서 {interact}로 물을 마실 수 있습니다. 마을과 강은 지도({toggle_map})에 보입니다"))
				if need[0] == "thirst" else L.t("배가 고픕니다. 굶으면 다친 몸이 낫지 않으니 산딸기 덤불이나 찬장을 찾고, 짐승을 잡아 모닥불에 구워 드세요"))


## 눈 지대나 마른 땅에 처음 들어서면 무엇을 챙겨야 하는지 한 번 알려 준다.
func _warn_region(c: Vector2) -> void:
	var id := "cold" if c.x > 0.5 else ("dry" if c.y > 0.5 else "")
	if id.is_empty() or regions_met.has(id):
		return
	regions_met.append(id)
	player.tell(L.t("눈 지대입니다. 따뜻한 옷과 모닥불 없이 오래 머물면 몸이 얼어붙습니다") if id == "cold"
		else L.t("마른 땅입니다. 낮에는 뜨거우니 물을 챙기고, 그늘에서 쉬며 두꺼운 옷은 벗으세요"))


func is_underground() -> bool:
	var g := player.water.gen_of(player)
	return g != null and not g.atlas.basement_at(player.global_position).is_empty()


## 젖은 정도 0~1: 물에 빠지면 흠뻑, 비는 옷이 막는 만큼 덜 젖는다.
func wetness() -> float:
	if player.water.wet_left > 0.0:
		return 1.0
	return (1.0 - player.gear.rain_guard()) * WorldTime.wetness() if WorldTime.is_wet() and not is_sheltered() else 0.0


## 몸이 느끼는 기온(°C): 서 있는 곳 + 모닥불 + 입은 옷.
func felt_temperature(wet := 0.0) -> float:
	return feel(local_temperature(), warmth(), wet)


## 기온 c인 곳에서 온기 warm을 쬐며 느끼는 기온. 모닥불은 추위만 녹이고 더위를 보태지는 않는다.
func feel(c: float, warm: float, wet := 0.0) -> float:
	var t: Dictionary = player.stats.cfg["temperature"]
	return player.gear.felt_temperature(maxf(c, minf(c + warm, float(t["warm_top_c"]))), float(t["comfort_low_c"]), wet, float(t["comfort_high_c"]))


## 머리 위에 막는 것이 있으면 비를 피한다(Phase 4 건축 지붕도 같은 방식으로 인정).
func is_sheltered() -> bool:
	if player.seat.in_cab():
		return true
	var from := player.global_position + Vector3.UP * 1.0
	var q := PhysicsRayQueryParameters3D.create(from, from + Vector3.UP * 30.0, 1 | 16, [player.get_rid()])
	return not player.get_world_3d().direct_space_state.intersect_ray(q).is_empty()
