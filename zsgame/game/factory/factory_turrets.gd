## 자동 포탑: 노릴 적을 고르고 쏜다.
class_name FactoryTurrets
extends RefCounted

var fs: FactorySystem

## 자폭꾼 거리 점수 배율(작을수록 먼저 노림): 2배 거리까지는 자폭꾼 우선
const TURRET_BLOATER_PRIORITY := 0.25
const TURRET_SCAN_SEC := 0.25
const TURRET_SIGHT_MASK := 1 | 16
const FLASH_SEC := 0.06
var shots_fired := 0
var aimed: Dictionary = {}  # piece id -> {"cool", "scan", "target", "flash"}


func _init(f: FactorySystem) -> void:
	fs = f


# --- 포탑 ---

func update_turrets(delta: float) -> void:
	for id: int in fs.sim.machines:
		var m: FactorySim.Machine = fs.sim.machines[id]
		if not m.def.has("ammo"):
			continue
		var piece := fs.machine_piece(id)
		if piece == null or piece.turret_head == null:
			continue
		if not aimed.has(id):
			aimed[id] = {"cool": 0.0, "scan": 0.0, "target": null, "flash": 0.0}
		var st: Dictionary = aimed[id]
		st["cool"] = maxf(0.0, float(st["cool"]) - delta)
		st["scan"] = float(st["scan"]) - delta
		_fade(st, piece, delta)
		if not fs.sim.turret_ready(m):
			st["target"] = null
			continue
		var range_m := float(m.def.get("range", 18.0))
		if float(st["scan"]) <= 0.0:
			st["scan"] = TURRET_SCAN_SEC
			st["target"] = _find_target(piece, range_m)
		var z: Creature = st["target"] as Creature if is_instance_valid(st["target"]) else null
		if z == null or z.is_dead() or not z.is_active():
			st["target"] = null
			continue
		var aim := z.global_position + Vector3.UP * z.aim_height()
		_aim_head(piece, aim)
		if float(st["cool"]) > 0.0:
			continue
		if piece.turret_head.global_position.distance_to(aim) > range_m + 0.5 or not _clear_shot(piece, aim):
			st["target"] = null
			continue
		if fs.sim.turret_consume(m):
			st["cool"] = fs.sim.turret_interval(m)
			shots_fired += 1
			Sfx.play("turret_shot", piece.turret_head.global_position)
			Net.fight.turret(piece, aim)
			z.take_damage(float(m.def.get("damage", 15.0)), piece)
			z.hit_fx(aim, (piece.turret_head.global_position - aim).normalized(), false)
			if piece.muzzle_flash != null:
				piece.muzzle_flash.visible = true
				st["flash"] = FLASH_SEC
			EventBus.noise_emitted.emit(piece.global_position, float(m.def.get("noise", 12.0)))


func _fade(st: Dictionary, piece: StructurePiece, delta: float) -> void:
	if float(st["flash"]) > 0.0:
		st["flash"] = float(st["flash"]) - delta
		if float(st["flash"]) <= 0.0 and piece.muzzle_flash != null:
			piece.muzzle_flash.visible = false


## 손님의 화면: 방장의 포탑이 aim을 쐈다.
func show_shot(piece: StructurePiece, aim: Vector3) -> void:
	if piece.turret_head == null:
		return
	_aim_head(piece, aim)
	Sfx.play("turret_shot", piece.turret_head.global_position)
	if piece.muzzle_flash != null:
		piece.muzzle_flash.visible = true
		aimed[piece.piece_id] = {"cool": 0.0, "scan": 0.0, "target": null, "flash": FLASH_SEC}


## 손님의 화면: 보인 불꽃을 끈다.
func fade_flashes(delta: float) -> void:
	for id: int in aimed.keys():
		var piece := fs.machine_piece(id)
		if piece == null:
			aimed.erase(id)
		else:
			_fade(aimed[id], piece, delta)


func _find_target(piece: StructurePiece, range_m: float) -> Creature:
	var best: Creature = null
	var max_d := range_m * range_m
	var best_score := INF
	var eye := piece.turret_head.global_position
	for n in fs.get_tree().get_nodes_in_group(Creature.GROUP):
		var z := n as Creature
		if z == null or z.is_dead() or not z.is_active() or not z.is_threat():
			continue
		var aim := z.global_position + Vector3.UP * z.aim_height()
		var d := eye.distance_squared_to(aim)
		if d > max_d:
			continue
		# 자폭꾼을 먼저 쏜다(멀리서 터뜨리면 곁의 좀비까지 다친다)
		var score := d * (TURRET_BLOATER_PRIORITY if z is Zombie and (z as Zombie).special_kind() == "explode" else 1.0)
		if score >= best_score:
			continue
		if _clear_shot(piece, aim):
			best = z
			best_score = score
	return best


func _clear_shot(piece: StructurePiece, aim: Vector3) -> bool:
	var q := PhysicsRayQueryParameters3D.create(piece.turret_head.global_position, aim, TURRET_SIGHT_MASK, [piece.get_rid()])
	return fs.get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func _aim_head(piece: StructurePiece, aim: Vector3) -> void:
	var local := piece.to_local(aim) - piece.turret_head.position
	piece.turret_head.rotation.y = atan2(-local.x, -local.z)
