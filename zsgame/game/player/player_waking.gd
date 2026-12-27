## 쓰러진 까닭과, 쓰러진 뒤 일어날 곳.
class_name PlayerWaking
extends RefCounted

var player: Player

## 쓰러진 뒤 이만큼은 일어날 곳을 고르지 못한다(s): 싸우며 누르던 재장전·점프·클릭으로 저절로 골라지지 않게
const WAKE_GUARD := 0.8
const WAKE_CLEAR_ZOMBIES := 30.0
const WAKE_CLEAR_ANIMALS := 50.0
const WAKE_SHY_SEC := 45.0
var spawn_position := Vector3.ZERO
## 쓰러진 까닭: 맞은 방식(survival.json armor.hits) → 글
const DEATH_CAUSES := {"bite": "물어뜯겨 쓰러졌습니다", "bullet": "총에 맞았습니다", "blast": "폭발에 휘말렸습니다", "crush": "무너지거나 쓰러지는 것에 깔렸습니다", "swing": "동료에게 맞았습니다", "arrow": "화살에 맞았습니다", "fall": "세게 떨어지거나 부딪혔습니다",
	"slam": "강한 내려치기에 맞았습니다", "rock": "날아온 돌에 맞았습니다", "acid": "산을 뒤집어썼습니다", "acid_pool": "산 웅덩이에서 녹아내렸습니다", "wheel": "굴착기 바퀴에 휘말렸습니다", "hurt": "큰 상처를 입었습니다"}
var death_hit := ""
var home_bed := 0  # 쓰러지면 일어날 침대의 건축물 번호(0 = 정하지 않음)


func _init(p: Player) -> void:
	player = p


func respawn() -> void:
	if player.mirror:  # 방장이 자리를 정해 준다
		return
	player.seat.get_off()
	player.global_position = spawn_position
	player.velocity = Vector3.ZERO


## 쓰러지면 일어날 침대: 마지막으로 놓거나 잔 침대, 그것이 없어졌으면 가장 나중에 놓은 침대. 없으면 null.
func home_bed_piece() -> StructurePiece:
	var bs := player.get_tree().get_first_node_in_group("building_system") as BuildingSystem if player.is_inside_tree() else null
	if bs == null:
		return null
	var best := bs.get_piece(home_bed)
	if best != null and best.is_bed():
		return best
	best = null
	for p: StructurePiece in bs.pieces.values():
		if p.is_bed() and (best == null or p.piece_id > best.piece_id):
			best = p
	return best


## 쓰러진 뒤 일어나는 자리(침대 위, 침대가 없으면 처음 시작한 곳).
func wake_point() -> Vector3:
	var bed := home_bed_piece()
	return bed.wake_spot() if bed != null else spawn_position


## 사망 후 부활: 침대(없으면 시작 위치)에서 지친 채로 깨어난다(SurvivalStats.revive). 인벤토리는 유지(Phase 2 기준, 이후 규칙 결정).
## bed_id = 고른 잠자리의 건축물 번호(0 = 마지막으로 잔 곳).
func respawn_after_death(bed_id := 0) -> void:
	if player.mirror:
		Net.body.ask_wake(bed_id)
		return
	var bs := player.get_tree().get_first_node_in_group("building_system") as BuildingSystem
	var bed := bs.get_piece(bed_id) if bs != null and bed_id > 0 else null
	player.stats.revive()
	respawn()
	player.global_position = bed.wake_spot() if bed != null and bed.is_bed() else wake_point()
	_clear_waking_place()
	player.on_screen(EventBus.player_respawned)
	EventBus.person_woke.emit(player)


## 깨어나는 자리에 있던 떠도는 좀비와 짐승이 일어나자마자 다시 쓰러뜨리는 일이 되풀이되지 않게 물린다.
## 습격으로 온 무리도 곁의 것은 흩어진다(침대에서 일어날 때마다 다시 쓰러지던 것). 남은 웨이브는 그대로 오지만 두 번 쓰러지면 습격이 끝난다. 마지막 습격은 곁에서도 물러서지 않고, 세 번 쓰러지면 구조 신호를 잃는다(Endgame).
func _clear_waking_place() -> void:
	var raid := player.get_tree().get_first_node_in_group("raid_director") as RaidDirector
	var spawner := player.get_tree().get_first_node_in_group("zombie_spawner") as ZombieSpawner
	if spawner != null and (raid == null or not raid.active or not raid.final_raid):
		for z in spawner.get_active():
			if not z.is_dead() and z.global_position.distance_to(player.global_position) < WAKE_CLEAR_ZOMBIES:
				if z.hunting and raid != null:
					raid.left_early += 1
				z.deactivate()
	if raid != null and not player.unnoticed:  # 쓰러진 채 나갔다 돌아온 사람은 이번 습격에서 쓰러진 것이 아니다
		raid.on_player_woke()
	for a: Animal in Animal.everyone.duplicate():
		if a.global_position.distance_to(player.global_position) < WAKE_CLEAR_ANIMALS:
			a.mind.back_off(player.global_position, WAKE_SHY_SEC)


## 쓰러진 까닭 한 줄. 맞아서가 아니면 몸 상태에서 고른다.
func death_cause() -> String:
	if not death_hit.is_empty():
		return L.t(DEATH_CAUSES.get(death_hit, DEATH_CAUSES["hurt"]))
	if player.stats.bleeding:
		return L.t("피를 너무 많이 흘렸습니다")
	if player.stats.is_hypothermic():
		return L.t("추위에 얼어붙었습니다")
	if player.stats.is_heatstruck():
		return L.t("더위를 이기지 못했습니다")
	if player.stats.thirst <= 0.0:
		return L.t("목이 말라 쓰러졌습니다")
	if player.stats.hunger <= 0.0:
		return L.t("굶주려 쓰러졌습니다")
	if player.stats.is_infected():
		return L.t("감염을 이기지 못했습니다")
	return L.t(DEATH_CAUSES["hurt"])
