## 근접 공격·총·활·석궁·던지기와 총 부착물 요청.
class_name CombatCommands
extends CommandGroup

# --- 던지기·버리기 ---

const THROW_UP := 0.12  # 겨눈 곳보다 조금 위로 던진다
# --- 총 ---

const GUN_PUSH_MAX := 130.0  # 산탄 한 발이 몸을 미는 힘의 위 한계(피해로 셈)

## 산탄 퍼짐용 난수(시험에서 시드 고정 가능)
var shoot_rng := RandomNumberGenerator.new()

# --- 활 ---

const ARROW_FROM := 0.35  # 눈앞 이만큼에서 화살이 나간다(벽에 붙어 서면 눈에서)
const DRAW_NOISE := 2.0


## 근접 공격. 쿨다운·스태미나 검사 후 조준 방향으로 광선 판정. 나무·바위·광맥을 맞히면 캔다(harvested = 얻은 개수).
func request_melee(player: Node) -> Dictionary:
	if Net.body.asks(player, &"request_melee", []):
		return {"attacked": false, "hit": false, "target": null, "damage": 0.0, "harvested": 0}
	var result := {"attacked": false, "hit": false, "target": null, "damage": 0.0, "harvested": 0}
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return result
	var w: Dictionary = player.arms.get_weapon_stats()
	var from: Vector3 = player.get_eye_position()
	var to: Vector3 = from + player.get_aim_direction() * float(w["range"])
	var q := PhysicsRayQueryParameters3D.create(from, to, LAYER_WORLD | LAYER_ZOMBIE | LAYER_STRUCTURE | ZombieHitbox.LAYER, player.own_rids())
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(q)
	var node := hit.get("collider") as ResourceNode
	if node != null and node.is_strike():  # 스태미나는 채집 쪽 값으로 쓴다
		player.attack_cooldown_left = float(w["cooldown"])
		result["attacked"] = true
		result["harvested"] = GameCommands.gather.request_harvest(player, node)
		return result
	if not player.stats.spend_stamina(float(w["stamina"])):
		return result
	player.attack_cooldown_left = float(w["cooldown"])
	result["attacked"] = true
	EventBus.noise_emitted.emit(player.global_position, float(w["noise"]))
	push_loose(player, from, to if hit.is_empty() else hit["position"], float(w["damage"]) * Creature.HIT_PUSH)
	if hit.is_empty():
		return result
	provoke(player, hit["collider"])
	var target := ZombieHitbox.owner_of(hit["collider"])
	if target != null and target.has_method("take_damage"):
		if target is Creature:
			(target as Creature).note_hit(hit["position"], player.get_aim_direction() * float(w["damage"]) * Creature.HIT_PUSH)
		var dmg: float = target.take_damage(float(w["damage"]) * player.stats.arm_strength(), player)
		target.hit_fx(hit["position"], hit["normal"])
		result["hit"] = true
		result["target"] = target
		result["damage"] = dmg
		GameCommands.items.wear_equipped(player)
	return result


## 든 물건(사제 폭탄)을 던진다. 몸이 움직이던 속도가 더해진다. 던졌으면 그 몸체.
func request_throw(player: Node) -> ThrownBomb:
	if Net.body.asks(player, &"request_throw", []):
		return null
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return null
	var id: String = player.equipped_id
	var t := ItemDB.get_throwable(id)
	if t.is_empty() or player.inventory.count_item(id) <= 0:
		return null
	if not player.stats.spend_stamina(float(t.get("stamina", 8.0))):
		return null
	player.attack_cooldown_left = float(t.get("cooldown", 1.1))
	var eye: Vector3 = player.get_eye_position()
	var dir: Vector3 = (player.get_aim_direction() + Vector3.UP * THROW_UP).normalized()
	var from := eye + dir * 0.45
	if AreaHit.is_covered(player.get_world_3d().direct_space_state, eye, from):  # 벽에 붙어 서면 손앞에서 떨어뜨린다
		from = eye
	var bomb := ThrownBomb.throw(player.get_parent(), id, from, dir * float(t.get("speed", 14.0)) + player.velocity * 0.7, player)
	player.inventory.remove_item(id, 1)
	return bomb


## 사격. 결과: fired(쐈는지), hits(맞힌 좀비 수), damage(준 피해 합), headshots(머리 맞힌 탄 수),
## empty(탄약이 아예 없음), reloading(탄창이 비어 재장전 시작).
## 벽·지형·나무에 막히고, 피해는 좀비에게만 준다. 총소리는 멀리까지 들려 좀비를 끌어모은다.
func request_shoot(player: Node) -> Dictionary:
	if Net.body.asks(player, &"request_shoot", []):
		return {"fired": false, "hits": 0, "damage": 0.0, "headshots": 0, "empty": false, "reloading": false}
	var result := {"fired": false, "hits": 0, "damage": 0.0, "headshots": 0, "empty": false, "reloading": false}
	if not _alive(player):
		return result
	var id: String = player.equipped_id
	var g: Dictionary = player.arms.kit.stats(id)
	if g.is_empty() or player.attack_cooldown_left > 0.0 or player.arms.is_reloading():
		return result
	if player.arms.get_mag(id) <= 0:
		if request_reload(player):
			result["reloading"] = true
		else:
			result["empty"] = true
			player.attack_cooldown_left = 0.3
			player.hear("dry_fire")
			player.tell(L.t("탄약 없음: %s") % ItemDB.get_display_name(player.arms.gun_ammo(id)))
		return result
	player.arms.set_mag(id, player.arms.get_mag(id) - 1)
	player.attack_cooldown_left = float(g["cooldown"])
	result["fired"] = true
	var from: Vector3 = player.get_eye_position()
	var aim: Vector3 = player.get_aim_direction()
	var space: PhysicsDirectSpaceState3D = player.get_world_3d().direct_space_state
	var spread := deg_to_rad(float(g.get("spread_deg", 0.0))) * float(player.aiming.spread_multiplier(g, player.stats.arm_penalty()))
	if g.has("bolts"):
		_shoot_bolt(player, g, _spread_dir(aim, spread))
		return result
	var per_target := {}  # 맞은 몸 -> [피해 합, 처음 맞은 곳, 법선, 그중 머리에 맞은 피해]
	for i in int(g.get("pellets", 1)):
		var dir := _spread_dir(aim, spread)
		var q := PhysicsRayQueryParameters3D.create(from, from + dir * float(g["range"]), LAYER_WORLD | LAYER_ZOMBIE | LAYER_STRUCTURE | ZombieHitbox.LAYER, player.own_rids())
		var hit := space.intersect_ray(q)
		push_loose(player, from, q.to if hit.is_empty() else hit["position"], float(g["damage"]) * Creature.HIT_PUSH)
		if hit.is_empty():
			continue
		var target := ZombieHitbox.owner_of(hit["collider"])
		if target != null and target.has_method("take_damage") and target.has_method("is_head_hit"):
			var dmg := float(g["damage"]) * GunKit.reach_ratio(g, from.distance_to(hit["position"]))
			if not per_target.has(target):
				per_target[target] = [0.0, hit["position"], hit["normal"], 0.0]
			if target.is_head_hit(hit["position"]):
				dmg *= float(g.get("headshot", 1.0))
				result["headshots"] += 1
				per_target[target][3] += dmg
			per_target[target][0] += dmg
		else:
			provoke(player, hit["collider"])
			Fx.burst("impact", hit["position"], hit["normal"])
	for target: Object in per_target:
		var e: Array = per_target[target]
		result["hits"] += 1
		if target is Creature:
			(target as Creature).note_hit(e[1], aim * minf(e[0], GUN_PUSH_MAX) * Creature.HIT_PUSH)
		result["damage"] += target.take_damage(e[0], player, e[3])
		target.hit_fx(e[1], e[2])
	Sfx.play(str(g.get("sound", "turret_shot")), from)
	EventBus.noise_emitted.emit(player.global_position, float(g["noise"]))
	GameCommands.items.wear_equipped(player)
	return result


## 활을 당기기 시작해도 되는가: 화살과 스태미나가 있어야 한다. 쓸 화살 id, 안 되면 "".
func request_draw(player: Node) -> String:
	if Net.body.asks(player, &"request_draw", []):
		return ""
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return ""
	var b := ItemDB.get_bow(player.equipped_id)
	if b.is_empty():
		return ""
	var id: String = player.arms.current_arrow()
	if id.is_empty():
		player.hear("dry_fire", -4.0)
		player.tell(L.t("화살 없음: 제작 창에서 만들 수 있습니다"))
		return ""
	if not player.stats.spend_stamina(float(b["stamina"])):
		return ""
	player.hear("bow_draw")
	EventBus.noise_emitted.emit(player.global_position, DRAW_NOISE)
	return id


## 당긴 활을 놓는다. draw = 당긴 정도(0~1): 약하게 당기면 느리고 약하고 덜 정확하다. 날아가는 화살, 못 쏘면 null.
func request_loose(player: Node, draw: float) -> Arrow:
	if Net.body.asks(player, &"request_loose", [draw]):
		return null
	if not _alive(player):
		return null
	var b := ItemDB.get_bow(player.equipped_id)
	var id: String = player.arms.current_arrow()
	if b.is_empty() or id.is_empty() or draw < float(b["min_draw"]):
		return null
	player.attack_cooldown_left = float(b["cooldown"])
	player.inventory.remove_item(id, 1)
	var k := clampf(draw, 0.0, 1.0)
	var aim: Vector3 = player.get_aim_direction()
	var from := _launch_point(player)
	var dir := _spread_dir(aim, deg_to_rad(float(b.get("spread_deg", 0.0))) * (1.0 - k))
	var arrow := Arrow.shoot(player.get_parent(), id, from, dir * float(b["speed"]) * lerpf(0.4, 1.0, k), player, shoot_rng, lerpf(0.3, 1.0, k), float(b.get("headshot", 1.0)))
	player.hear("bow_shot")
	EventBus.noise_emitted.emit(player.global_position, float(b["noise"]))
	GameCommands.items.wear_equipped(player)
	return arrow


## 가진 화살 가운데 다음 종류를 쓴다. 바뀐 화살 id(하나뿐이면 그대로).
func request_switch_arrow(player: Node) -> String:
	if Net.body.asks(player, &"request_switch_arrow", []):
		return ""
	if not _alive(player):
		return ""
	var have: Array = player.arms.usable_arrows()
	if have.is_empty():
		return ""
	var next: String = have[(have.find(player.arms.current_arrow()) + 1) % have.size()]
	if next != player.arms.current_arrow():
		player.arms.set_arrow(next)
		player.hear("pickup", -6.0)
		player.tell(L.t("쓸 화살: %s") % ItemDB.get_display_name(next))
	return next


## 총알·휘두르기가 지나간 길에 있는 조각·시체·바닥 물건을 민다(막지는 않는다).
func push_loose(player: Node, from: Vector3, to: Vector3, impulse: float) -> void:
	var hit: Dictionary = player.get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(from, to, Blast.PUSH_MASK))
	var b := hit.get("collider") as RigidBody3D
	if b != null and not b.freeze:
		b.sleeping = false
		b.apply_impulse((to - from).normalized() * minf(impulse, b.mass * 6.0), hit["position"] - b.global_position)


## 조준 방향에서 최대 spread(라디안)만큼 무작위로 벗어난 방향.
func _spread_dir(aim: Vector3, spread: float) -> Vector3:
	if spread <= 0.0:
		return aim
	var side := aim.cross(Vector3.UP)
	if side.length() < 0.01:
		side = aim.cross(Vector3.RIGHT)
	side = side.normalized()
	var up := side.cross(aim).normalized()
	var r := spread * sqrt(shoot_rng.randf())  # 원 안에 고르게
	var a := shoot_rng.randf() * TAU
	return (aim + (side * cos(a) + up * sin(a)) * tan(r)).normalized()


## 재장전 시작. 시작했으면 true(탄창이 가득 찼거나 탄약이 없으면 false). 끝나는 처리는 complete_reload.
func request_reload(player: Node) -> bool:
	if Net.body.asks(player, &"request_reload", []):
		return false
	if not _alive(player) or player.arms.is_reloading():
		return false
	var id: String = player.equipped_id
	var g: Dictionary = player.arms.kit.stats(id)
	if g.is_empty() or player.arms.get_mag(id) >= int(g["magazine"]):
		return false
	var ammo: String = player.arms.gun_ammo(id)
	if player.inventory.count_item(ammo) <= 0:
		player.tell(L.t("탄약 없음: %s") % ItemDB.get_display_name(ammo))
		return false
	player.arms.start_reload(id, float(g["reload"]) * player.stats.arm_slowdown())
	player.hear(str(g.get("reload_sound", "reload")))
	EventBus.noise_emitted.emit(player.global_position, 3.0)
	return true


## 재장전 시간이 다 되면 Player가 부른다: 인벤토리 탄약을 탄창으로 옮긴다. 옮긴 수.
func complete_reload(player: Node, id: String) -> int:
	var g: Dictionary = player.arms.kit.stats(id)
	if g.is_empty() or not _alive(player) or player.equipped_id != id:
		return 0
	var ammo: String = player.arms.gun_ammo(id)
	var take := mini(int(g["magazine"]) - player.arms.get_mag(id), player.inventory.count_item(ammo))
	if take <= 0:
		return 0
	if g.has("bolts"):
		player.arms.loaded_bolt = ammo
	player.inventory.remove_item(ammo, take)
	player.arms.set_mag(id, player.arms.get_mag(id) + take)
	return take


# --- 석궁·던지는 창 ---

func _shoot_bolt(player: Node, g: Dictionary, dir: Vector3) -> void:
	var id: String = player.arms.loaded_bolt if not player.arms.loaded_bolt.is_empty() else str(g["ammo"])
	player.arms.loaded_bolt = ""
	Arrow.shoot(player.get_parent(), id, _launch_point(player), dir * float(g["speed"]), player, shoot_rng, 1.0, float(g.get("headshot", 1.0)))
	Sfx.play(str(g["sound"]), player.get_eye_position())
	EventBus.noise_emitted.emit(player.global_position, float(g["noise"]))
	GameCommands.items.wear_equipped(player)


## 눈앞의 쏘는 자리(벽에 붙어 서면 눈).
func _launch_point(player: Node) -> Vector3:
	var eye: Vector3 = player.get_eye_position()
	var from: Vector3 = eye + player.get_aim_direction() * ARROW_FROM
	return eye if AreaHit.is_covered(player.get_world_3d().direct_space_state, eye, from) else from


## 장전된 석궁의 볼트를 다른 종류로 바꾼다: 든 것을 가방에 돌려놓고 새로 당긴다. 시작했으면 true.
func request_switch_bolt(player: Node) -> bool:
	if Net.body.asks(player, &"request_switch_bolt", []):
		return false
	var id: String = player.equipped_id
	if not _alive(player) or player.arms.is_reloading() or player.arms.get_mag(id) <= 0 or not ItemDB.get_gun(id).has("bolts"):
		return false
	var others: Array = player.arms.usable_bolts(id).filter(func(b: String) -> bool: return b != player.arms.loaded_bolt)
	if others.is_empty():
		return false
	player.arms.set_mag(id, 0)
	player.arms.bolt_id = others[0]
	_give_or_drop(player, {player.arms.loaded_bolt: 1}, player.get_eye_position())
	player.arms.loaded_bolt = ""
	player.tell(L.t("쓸 볼트: %s") % ItemDB.get_display_name(player.arms.bolt_id))
	return request_reload(player)


## 든 창을 던진다. 맞으면 닳고, 박히거나 떨어져 다시 주울 수 있다. 날아가는 창, 못 던지면 null.
func request_hurl(player: Node) -> Arrow:
	if Net.body.asks(player, &"request_hurl", []):
		return null
	if not _alive(player) or player.attack_cooldown_left > 0.0:
		return null
	var id: String = player.equipped_id
	var h := ItemDB.get_hurl(id)
	var slot: int = player.inventory.first_slot_of(id)
	if h.is_empty() or slot < 0 or not player.stats.spend_stamina(float(h["stamina"])):
		return null
	player.attack_cooldown_left = float(h["cooldown"])
	var dur: int = player.inventory.get_durability(slot) - int(h["wear"])
	var spear := Arrow.shoot(player.get_parent(), id, _launch_point(player), player.get_aim_direction() * float(h["speed"]) * player.stats.arm_strength() + player.velocity * 0.5, player, shoot_rng, player.stats.arm_strength(), float(h["headshot"]))
	spear.durability = maxi(dur, 1)
	spear.last_throw = dur <= 0
	player.inventory.take_from_slot(slot, 1)
	player.hear("spear_throw")
	EventBus.noise_emitted.emit(player.global_position, float(h["noise"]))
	return spear


# --- 총 부착물 ---

## 가방의 부착물을 총에 단다. 그 자리에 있던 것은 가방으로 돌아온다. 달았으면 true.
func request_fit(player: Node, gun: String, part: String) -> bool:
	if Net.body.asks(player, &"request_fit", [gun, part]):
		return false
	if not _alive(player) or not GunKit.fits(gun, part) or player.inventory.count_item(gun) <= 0:
		return false
	if player.arms.kit.get_part(gun, GunKit.slot_of(part)) == part or not player.inventory.remove_item(part, 1):
		return false
	var before: String = player.arms.kit.put(gun, GunKit.slot_of(part), part)
	_after_fit(player, gun, [] if before.is_empty() else [before])
	player.hear("attach_part")
	player.tell(L.t("%s에 달았습니다: %s") % [ItemDB.get_display_name(gun), ItemDB.get_display_name(part)])
	return true


## 총에서 떼어 가방에 넣는다. 뗐으면 true.
func request_unfit(player: Node, gun: String, slot: String) -> bool:
	if Net.body.asks(player, &"request_unfit", [gun, slot]):
		return false
	if not _alive(player) or player.arms.kit.get_part(gun, slot).is_empty():
		return false
	var part: String = player.arms.kit.put(gun, slot, "")
	_after_fit(player, gun, [part])
	player.hear("attach_part")
	player.tell(L.t("뗐습니다: %s") % ItemDB.get_display_name(part))
	return true


## 부착물을 쓰면: 든 총에 맞으면 그 총에, 아니면 가방에서 그 자리가 빈 총에 단다.
func _fit_from_bag(player: Node, part: String) -> bool:
	var guns: Array = []
	for s: Variant in player.inventory.slots:
		if s != null and GunKit.fits(s["id"], part) and player.arms.kit.get_part(s["id"], GunKit.slot_of(part)) != part and not guns.has(s["id"]):
			guns.append(s["id"])
	if guns.is_empty():
		player.tell(L.t("이것을 달 수 있는 총이 가방에 없습니다: %s") % ItemDB.get_display_name(part))
		return false
	var empty := guns.filter(func(g: String) -> bool: return player.arms.kit.get_part(g, GunKit.slot_of(part)).is_empty())
	var gun: String = player.equipped_id if guns.has(player.equipped_id) else str((empty if not empty.is_empty() else guns)[0])
	return request_fit(player, gun, part)


## 총이 가방에서 없어졌을 때(버림·보관·부서짐): 달려 있던 것은 가방에 남는다.
func keep_parts(player: Node, gun: String) -> void:
	var off: Array = player.arms.kit.strip(gun)
	_after_fit(player, gun, off)
	player.tell(L.t("부착물을 떼어 두었습니다: %s") % ", ".join(off.map(func(id: String) -> String: return ItemDB.get_display_name(id))))


## 뗀 것을 돌려주고, 작아진 탄창에서 넘치는 탄을 가방으로 옮긴다.
func _after_fit(player: Node, gun: String, off: Array) -> void:
	var back := {}
	for id: String in off:
		back[id] = int(back.get(id, 0)) + 1
	var g: Dictionary = player.arms.kit.stats(gun)
	var over: int = player.arms.get_mag(gun) - int(g["magazine"])
	if over > 0:
		player.arms.set_mag(gun, int(g["magazine"]))
		back[str(g["ammo"])] = over
	player.arms.refit(gun)
	_give_or_drop(player, back, player.get_eye_position() + Vector3.DOWN * 0.3)


## 플레이어가 상인·자판기를 때리거나 쐈다(경비를 맞힌 것은 Scientist가 스스로 안다).
func provoke(player: Player, collider: Object) -> void:
	if collider is Survivor or collider is VendingMachine:
		collider.on_attacked_by(player)
