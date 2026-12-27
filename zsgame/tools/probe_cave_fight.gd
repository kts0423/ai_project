## 적이 있는 동굴 측정(개발용): probe_fight의 봇이 동굴마다 상자를 뒤지고 광맥을 모두 캐고 나온다.
## 위험(다친 정도·쓰러짐·쓴 약과 탄)과 보상(캔 것·주운 것)·걸린 시간을 한 줄로 적는다.
## 인자: --cave=cave_small|cave_mine|cave_deep(비우면 모두) --each=종류마다 몇 곳 --gear= --seed= --aim= --minutes= --hour= --bright(어둠을 무시) --log
extends "res://tools/probe_fight.gd"

var cave_kind := ""
var each := 1
var got := {}
var start_hour := 9.0
var see_all := false


func _ready() -> void:
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--cave="):
			cave_kind = a.substr(7)
		elif a.begins_with("--each="):
			each = int(a.substr(7))
		elif a.begins_with("--hour="):
			start_hour = float(a.substr(7))
		elif a == "--bright":  # 어두워도 다 보는 봇
			see_all = true
	EventBus.item_picked_up.connect(func(id: String, n: int) -> void: got[id] = int(got.get(id, 0)) + n)
	await super()


func _pick_places(_list: Array) -> Array:
	var n := {}
	var out: Array = []
	for f: Dictionary in cm.gen.atlas.caves():
		if cave_kind in ["", f["kind"]] and int(n.get(f["kind"], 0)) < each:
			n[f["kind"]] = int(n.get(f["kind"], 0)) + 1
			out.append(f)
	return out


func _tour() -> void:
	got = {}
	WorldTime.set_hour(start_hour)  # 앞 동굴에서 시간이 지나 밤이 되지 않게
	await super()
	var ores := _ores()
	var mined := 0
	while not ores.is_empty() and not _over():
		await _revive()
		ores.sort_custom(func(a: ResourceNode, b: ResourceNode) -> bool: return a.global_position.distance_to(player.global_position) > b.global_position.distance_to(player.global_position))
		var r: ResourceNode = ores.pop_back()
		where_now = "광맥 " + r.kind
		if not await _reach(r.global_position, 1.9, r.kind):
			continue
		mined += 1 if await _mine(r) else 0
	where_now = "나가기"
	await _reach((f["xform"] as Transform3D) * Vector3(0, 0.1, 8.0), 2.0, "입구")
	print("  %s 광맥 %d 얻음 %s" % [f["id"], mined, got])


func _ores() -> Array:
	return get_tree().get_nodes_in_group("resource_nodes").filter(func(n: Node) -> bool:
		return n is ResourceNode and n.can_interact() and n.global_position.y < float(f["pad_h"]) - 1.5 and CaveGen.inside(f["cave"], (f["xform"] as Transform3D).affine_inverse() * n.global_position))


func _mine(r: ResourceNode) -> bool:
	for i in 300:
		if not is_instance_valid(r) or not r.can_interact():
			return true
		if player.stats.dead or _over():
			return false
		var foe := _threat(9.0)
		if foe != null:
			_say("캐다가 %s" % foe.type_id)
			await _fight(foe)
			if not await _go(r.global_position, 1.9, "이동"):
				return false
		_equip("stone_pickaxe")
		_look(r.to_global(r.weak_pos) if r.weak_active and rng.randf() < 0.6 else r.global_position + Vector3.UP * 0.9, 0.0)
		GameCommands.gather.request_harvest(player, r)
		await _ticks(int(60.0 * float(player.arms.get_weapon_stats()["cooldown"])) + 3, "채집")
		_trim()
	return false


## 가방에서 뺄 때 곡괭이는 남긴다(캔 광석은 got에 적었으니 버린다).
func _next_box() -> LootContainer:
	var best: LootContainer = null
	var bd := INF
	for n in get_tree().get_nodes_in_group("loot_containers"):
		var c := n as LootContainer
		if c.searched or tries.has(c.node_id) or not CaveGen.inside(f["cave"], (f["xform"] as Transform3D).affine_inverse() * c.global_position):
			continue
		var d := c.global_position.distance_to(player.global_position)
		if d < bd:
			bd = d
			best = c
	return best


## 굴은 어둡다: 손전등이 비추는 곳(시선에서 31도, 26m)과 아주 가까운 곳만 보인다. 소리 내는 좀비는 6m에서 알아챈다.
func _sees(c: Creature) -> bool:
	if not super(c):
		return false
	if see_all or not player.senses.is_underground():
		return true
	var to := c.global_position + Vector3.UP - player.get_eye_position()
	var near := 2.5 if c is Zombie and (c as Zombie).cfg.get("silent", false) else 6.0
	return to.length() < near or to.length() < Flashlight.RANGE and rad_to_deg(player.get_aim_direction().angle_to(to)) < 31.0
