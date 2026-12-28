## v0.96: 함께 싸우기. 적의 모습 묶음과 사이 채우기, 손님이 맞혔다는 말의 확인, 먼저 한 일 다시 하기, 화살, 폭발, 사람 수에 맞춘 습격.
## 게임 두 개로 하는 점검은 tools/net_play.py의 fight·raid.
extends TestCase

var arena: Node3D
var player: Player
var guest: Player
var spawner: ZombieSpawner
var p: NetPerson


func after_each() -> void:
	Net.foes.clear()
	Net.body.clear()
	Net.asking = null
	Net.role = NetSession.Role.SOLO
	Net.people = {}
	NetClaim.believed = 0
	NetClaim.doubted = {}


## 방장의 월드: 방장은 (0, 6), 손님은 at에 선다. 통신은 없다(손님에게 가는 말은 버려진다).
func _field(at := Vector3(2, 0.05, 6)) -> void:
	var a := TestHelpers.make_nav_arena(self, [], 60.0)
	arena = a["root"]
	player = a["player"]
	spawner = a["spawner"]
	player.global_position = Vector3(0, 0.05, 6)
	guest = Players.add_body(arena, "Guest", at)
	guest.post = GuestBody.new(guest)
	p = NetPerson.new()
	p.seat = 1
	p.body = guest
	p.here = true
	Net.role = NetSession.Role.HOST
	Net.people = {0: NetPerson.new(), 1: p}
	await physics_frames(5)


func _still(type: String, at: Vector3) -> Zombie:
	var z := spawner.spawn(type, at, 3)
	z.stun_left = 1e6
	return z


func _wall(at: Vector3) -> void:
	var wall := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(4, 4, 0.2)
	cs.shape = box
	wall.add_child(cs)
	arena.add_child(wall)
	wall.global_position = at


func _claim(z: Zombie, at: Vector3, head := false) -> NetClaim:
	var c := NetClaim.new()
	c.eye = guest.get_eye_position()
	c.seen = Time.get_ticks_msec()
	c.hits = [[z.net_id, at, Vector3.BACK, head]]
	return NetClaim.read(c.words())


# ---------------------------------------------------------------- 모습

func test_pose_travels_in_twelve_bytes() -> void:
	var s := FoePose.new()
	s.id = 51234
	s.at = Vector3(1012.34, 21.5, -873.21)
	s.yaw = -2.0
	s.look = 0b10110101
	s.act = 19 << 3 | FoePose.HIT
	s.lean = 201
	var b := PackedByteArray()
	b.resize(FoePose.BYTES)
	s.write(b, 0, Vector3(1000, 20, -900))
	var t := FoePose.read(b, 0, Vector3(1000, 20, -900))
	assert_eq([t.id, t.look, t.act, t.lean], [s.id, s.look, s.act, s.lean])
	assert_lt(t.at.distance_to(s.at), 0.02)
	assert_lt(absf(angle_difference(t.yaw, s.yaw)), 0.015)


func test_puppet_fills_the_gaps() -> void:
	var node := Node3D.new()
	add_child(node)
	var pup := FoePuppet.new(node)
	var pose := func(x: float) -> FoePose:
		var s := FoePose.new()
		s.at = Vector3(x, 0, 0)
		return s
	pup.add(1.0, pose.call(0.0))
	pup.add(1.1, pose.call(1.0))
	pup.add(1.3, pose.call(3.0))  # 하나가 빠졌다
	pup.add(1.2, pose.call(9.0))  # 늦게 온 것은 버린다
	assert_almost(pup.at(0.5).at.x, 0.0, 0.01)
	assert_almost(pup.at(1.05).at.x, 0.5, 0.01)
	assert_almost(pup.at(1.2).at.x, 2.0, 0.01)
	assert_almost(pup.at(1.35).at.x, 3.5, 0.01, "새 소식이 없으면 조금 더 가 보고")
	assert_almost(pup.at(9.0).at.x, 3.0 + FoePuppet.COAST * 10.0, 0.01, "거기서 멈춘다")
	# 가만히 있던 것이 움직이기 시작하면 뜸했던 동안에 걸쳐 끌지 않는다
	pup.add(2.0, pose.call(3.0))
	pup.add(2.5, pose.call(3.2))
	assert_almost(pup.at(2.4).at.x, 3.0, 0.01)
	# 멀리 옮겨진 것은 미끄러지지 않는다
	pup.add(2.6, pose.call(40.0))
	assert_almost(pup.at(2.55).at.x, 40.0, 0.01)
	node.free()


func test_host_numbers_and_cards() -> void:
	await _field()
	var z := _still("brute", Vector3(0, 0.05, -4))
	var a := _still("walker", Vector3(3, 0.05, -4))
	await physics_frames(2)
	Net.foes._look_around(1000)
	assert_true(z.net_id > 0 and a.net_id > 0 and z.net_id != a.net_id)
	assert_eq(Net.foes.body_of(z.net_id), z)
	var card: Dictionary = (Net.foes.notes[z.net_id] as NetFoes.Note).card()
	assert_eq([card["type"], card["kind"], card["dead"], card["lean"]], ["brute", NetFoes.Kind.ZOMBIE, false, 255])
	Net.foes._tell(p, 1000)
	assert_eq(p.foes.size(), 2)
	guest.global_position = Vector3(NetFoes.LOSE + 6.0, 0.05, 0)
	Net.foes._tell(p, 1066)
	assert_eq(p.foes.size(), 0, "멀어지면 잊는다")
	var before := z.net_id
	z.deactivate()
	Net.foes._look_around(1100)
	assert_eq(Net.foes.body_of(before), null)
	assert_false(Net.foes.notes.has(before))


## 손님의 월드: 알려 준 대로 서고, 때려도 스스로 다치지 않고, 쓰러졌다고 하면 쓰러진다.
func test_guest_stands_what_the_host_says() -> void:
	await _field()
	var z := _still("walker", Vector3(0, 0.05, -4))
	await physics_frames(2)
	Net.foes._look_around(1000)
	var card: Dictionary = (Net.foes.notes[z.net_id] as NetFoes.Note).card()
	z.deactivate()
	Net.foes.clear()
	Net.role = NetSession.Role.GUEST
	player.mirror = true
	Net.foes._born(1000, [card, {"id": 3}, card.merged({"id": 9, "type": "없음"}, true)])
	assert_eq(Net.foes.shown.keys(), [card["id"]], "모르는 것은 세우지 않는다")
	var it := Net.foes.shown[card["id"]] as Zombie
	await physics_frames(3)
	assert_lt(it.global_position.distance_to(Vector3(0, 0.05, -4)), 0.1)
	it.take_damage(500.0, player)
	assert_false(it.is_dead())
	Net.foes._fell(card["id"], it.global_position, Vector3.BACK)
	assert_true(it.is_dead())
	Net.foes._gone(PackedInt32Array([card["id"]]))
	assert_false(it.is_active())
	assert_eq(it.puppet, null)
	Net.foes._born(1000, [card.merged({"id": 5, "dead": true}, true)])
	assert_true((Net.foes.shown[5] as Zombie).is_dead(), "들어왔을 때 이미 쓰러져 있던 것")
	Net.foes._let_go(5)
	player.mirror = false


## 함께 사는 생존자와 짐승, 과학자도 종류마다 선다.
func test_settler_view_follows_the_pose() -> void:
	await _field()
	var v := SettlerView.new("", SurvivorDB.characters()[0], Color.WHITE)
	arena.add_child(v)
	await physics_frames(1)
	v.show_as(SettlerBody.ANIMS.keys().find("chop"), SettlerView.TOOLS.find("stone_axe"), 0.0, 0.02)
	assert_eq([v.current_action(), v.in_hand()], ["work_chop", "stone_axe"])
	v.show_as(SettlerBody.ANIMS.keys().find("carry"), 0, 1.4, 0.02)
	assert_eq([v.current_action(), v.in_hand()], ["work_carry", ""])


# ---------------------------------------------------------------- 맞혔다는 말

func test_claims_are_checked_against_the_past() -> void:
	await _field()
	var z := _still("walker", Vector3(2, 0.05, 0))
	await physics_frames(2)
	var chest := Vector3(2, 1.2, 0.3)
	Net.foes._look_around(Time.get_ticks_msec())
	assert_eq(_claim(z, chest).accepted(guest, 30.0, 1).size(), 1)
	assert_eq(_claim(z, chest).accepted(guest, 3.0, 1).size(), 0, "총이 닿지 않는 거리")
	assert_eq(_claim(z, chest + Vector3(3, 0, 0)).accepted(guest, 30.0, 1).size(), 0, "거기에 없었다")
	assert_eq(_claim(z, chest + Vector3(0, 9, 0)).accepted(guest, 30.0, 1).size(), 0)
	assert_eq(_claim(z, chest, true).accepted(guest, 30.0, 1)[0]["head"], false, "가슴은 머리가 아니다")
	assert_eq(_claim(z, Vector3(2, 1.65, 0.1), true).accepted(guest, 30.0, 1)[0]["head"], true)
	# 조금 전 자리를 맞힌 말은 지금 자리로 옮겨 받는다
	var old := _claim(z, chest)
	await _wait_ms(120)
	z.global_position = Vector3(5, 0.05, 0)
	Net.foes._look_around(Time.get_ticks_msec())
	var got: Array = old.accepted(guest, 30.0, 1)
	assert_eq(got.size(), 1)
	assert_almost((got[0]["position"] as Vector3).x, 5.0, 0.2)
	assert_eq(_claim(z, chest).accepted(guest, 30.0, 1).size(), 0, "지금은 거기에 없다")
	# 같은 때에 두 번 적혀도 나중 자리로 안다
	var note: NetFoes.Note = Net.foes.notes[z.net_id]
	var now := Time.get_ticks_msec()
	note.past_ms.append_array([now, now])
	note.past_at.append_array([Vector3(2, 0.05, 0), Vector3(5, 0.05, 0)])
	assert_almost(note.place_at(now).x, 5.0, 0.001)
	# 벽
	z.global_position = Vector3(2, 0.05, 0)
	await _wait_ms(80)
	Net.foes._look_around(Time.get_ticks_msec())
	_wall(Vector3(2, 1.5, 3))
	await physics_frames(2)
	var hidden := _claim(z, chest)
	assert_eq(hidden.accepted(guest, 30.0, 1).size(), 0)
	hidden.eye = Vector3(2, 1.6, 2.0)
	assert_eq(hidden.accepted(guest, 30.0, 1).size(), 0, "벽 너머에 눈이 있다고 해도")
	z.take_damage(9999.0)
	assert_eq(_claim(z, chest).accepted(guest, 30.0, 1).size(), 0)


func _wait_ms(ms: int) -> void:
	await get_tree().create_timer(ms / 1000.0, true, false, true).timeout


func test_odd_claims_are_not_read() -> void:
	var good := NetClaim.new().words()
	assert_true(NetClaim.read(good) != null)
	var many: Array = []
	many.resize(NetClaim.MOST_HITS + 1)
	many.fill([0, Vector3.ZERO, Vector3.UP, false])
	for bad: Variant in [null, 3, [], good.slice(1), [Vector3(NAN, 0, 0), 0, [], Vector3.ZERO, Vector3.ZERO], [Vector3.ZERO, 0.5, [], Vector3.ZERO, Vector3.ZERO],
			[Vector3.ZERO, 0, [[1, Vector3.ZERO]], Vector3.ZERO, Vector3.ZERO], [Vector3.ZERO, 0, [["1", Vector3.ZERO, Vector3.UP, false]], Vector3.ZERO, Vector3.ZERO], [Vector3.ZERO, 0, many, Vector3.ZERO, Vector3.ZERO]]:
		assert_true(NetClaim.read(bad) == null, str(bad).left(60))


func test_guest_shot_hurts_and_keeps_the_pace_of_the_gun() -> void:
	await _field()
	var z := _still("tyrant", Vector3(2, 0.05, 0))
	await physics_frames(2)
	Net.foes._look_around(Time.get_ticks_msec())
	guest.inventory.add_item("pistol", 1)
	guest.set_equipped("pistol")
	guest.arms.set_mag("pistol", 12)
	Net.asking = p
	var most := z.health
	for i in 12:
		p.asked = i + 1
		GameCommands.combat.request_shoot(guest, _claim(z, Vector3(2, 1.2, 0.5)))
	var spent := 12 - guest.arms.get_mag("pistol")
	var cooldown := float(ItemDB.get_gun("pistol")["cooldown"])
	assert_eq(spent, floori(CombatCommands.DEBT / cooldown) + 1, "한꺼번에 와도 앞당길 수 있는 만큼만")
	assert_eq([z.health, p.shots.size()], [most, spent], "닿았다는 말이 와야 다친다")
	GameCommands.combat.request_bullet_hit(guest, 1, _claim(z, Vector3(2, 1.2, 0.5)))
	assert_almost(z.health, most - 34.0, 0.01)
	GameCommands.combat.request_bullet_hit(guest, 1, _claim(z, Vector3(2, 1.2, 0.5)))
	GameCommands.combat.request_bullet_hit(guest, 12, _claim(z, Vector3(2, 1.2, 0.5)))
	assert_almost(z.health, most - 34.0, 0.01, "한 발은 한 번만, 쏘지 않은 것은 없던 일")
	# 탄이 없으면 맞혔다는 말도 소용없다
	guest.arms.set_mag("pistol", 0)
	guest.attack_cooldown_left = 0.0
	most = z.health
	p.asked = 13
	assert_false(GameCommands.combat.request_shoot(guest, _claim(z, Vector3(2, 1.2, 0.5)))["fired"])
	GameCommands.combat.request_bullet_hit(guest, 13, _claim(z, Vector3(2, 1.2, 0.5)))
	assert_eq(z.health, most)


## 총알이 나는 동안 손님이 벽 뒤로 숨어도 쏜 자리에서 셈하고, 너무 늦은 말은 받지 않는다.
func test_guest_bullet_is_judged_from_where_it_was_fired() -> void:
	await _field(Vector3(2, 0.05, 6))
	var z := _still("tyrant", Vector3(2, 0.05, -20))
	await physics_frames(2)
	Net.foes._look_around(Time.get_ticks_msec())
	guest.inventory.add_item("shotgun", 1)
	guest.set_equipped("shotgun")
	guest.arms.set_mag("shotgun", 6)
	Net.asking = p
	p.asked = 1
	GameCommands.combat.request_shoot(guest, _claim(z, Vector3(2, 1.2, -19.5)))
	_wall(Vector3(7, 2, 4))
	guest.global_position = Vector3(7, 0.05, 6)
	await physics_frames(2)
	var most := z.health
	var c := _claim(z, Vector3(2, 1.2, -19.5))
	for i in 5:
		c.hits.append(c.hits[0])
	GameCommands.combat.request_bullet_hit(guest, 1, c)
	var each := 12.0 * GunKit.reach_ratio(ItemDB.get_gun("shotgun"), 25.5)
	assert_almost(most - z.health, each * 6.0, 0.4, "산탄 여섯 알")
	most = z.health
	GameCommands.combat.request_bullet_hit(guest, 1, c)
	assert_almost(most - z.health, each * 2.0, 0.4, "여덟 알까지만")
	guest.attack_cooldown_left = 0.0
	p.asked = 2
	GameCommands.combat.request_shoot(guest, _claim(z, Vector3(2, 1.2, -19.5)))
	(p.shots[2] as CombatCommands.Shot).until = Time.get_ticks_msec() - 1
	most = z.health
	GameCommands.combat.request_bullet_hit(guest, 2, _claim(z, Vector3(2, 1.2, -19.5)))
	assert_eq(z.health, most, "늦은 말")
	guest.attack_cooldown_left = 0.0
	p.asked = 3
	GameCommands.combat.request_shoot(guest, _claim(z, Vector3(2, 1.2, -19.5)))
	assert_eq(p.shots.keys(), [1, 3], "지난 것은 치운다")


func test_melee_claim_and_guest_is_seen() -> void:
	await _field(Vector3(2, 0.05, 1.5))
	var z := _still("walker", Vector3(2, 0.05, 0.3))
	await physics_frames(2)
	Net.foes._look_around(Time.get_ticks_msec())
	Net.asking = p
	guest.stats.stamina = 1.0
	assert_true(GameCommands.combat.request_melee(guest, _claim(z, Vector3(2, 1.2, 0.5)))["hit"], "힘은 손님 화면이 먼저 안다")
	assert_lt(z.health, z.max_health)
	assert_true(Players.living().has(guest))
	guest.apply_damage(20.0, false, false, "bite")
	assert_lt(guest.stats.health, 90.0)


# ---------------------------------------------------------------- 화살과 폭탄

func test_waiting_arrow_needs_a_word_on_its_path() -> void:
	await _field()
	var z := _still("walker", Vector3(2, 0.05, -2))
	await physics_frames(2)
	Net.foes._look_around(Time.get_ticks_msec())
	guest.inventory.add_item("bow", 1)
	guest.inventory.add_item("stone_arrow", 5)
	guest.set_equipped("bow")
	Net.asking = p
	p.asked = 7
	var c := NetClaim.new()
	c.eye = guest.get_eye_position()
	c.from = c.eye + Vector3(0, 0, -0.35)
	c.velocity = Vector3(0, 0, -30)
	var arrow := GameCommands.combat.request_loose(guest, 1.0, c)
	assert_eq([arrow.part, guest.inventory.count_item("stone_arrow")], [Arrow.Part.WAIT, 4])
	assert_eq(p.flights[7], arrow)
	await physics_frames(25)
	assert_almost(z.health, z.max_health, 0.01, "말이 없으면 적은 지나친다")
	GameCommands.combat.request_arrow_hit(guest, 6, _claim(z, Vector3(2, 1.3, -1.8)))
	assert_almost(z.health, z.max_health, 0.01, "그런 화살은 없다")
	GameCommands.combat.request_arrow_hit(guest, 7, _claim(z, Vector3(2, 1.3, -1.8)))
	assert_lt(z.health, z.max_health)
	var hurt := z.health
	GameCommands.combat.request_arrow_hit(guest, 7, _claim(z, Vector3(2, 1.3, -1.8)))
	assert_eq(z.health, hurt, "한 화살은 한 번만")
	# 터무니없이 빠른 화살은 방장이 아는 활의 빠르기로 날린다
	guest.attack_cooldown_left = 0.0
	p.asked = 8
	c.velocity = Vector3(0, 0, -900)
	arrow = GameCommands.combat.request_loose(guest, 1.0, c)
	assert_lt(arrow.velocity.length(), 100.0)
	arrow.free()


func test_friends_bomb_does_not_hurt() -> void:
	await _field()
	var z := _still("walker", Vector3(1, 0.05, 4))
	await physics_frames(2)
	Blast.explode(arena, Vector3(1, 0.5, 5.5), {"radius": 5.0, "player_damage": 40.0, "zombie_damage": 30.0}, null, player)
	assert_lt(player.stats.health, 90.0, "던진 사람은 다친다")
	assert_almost(guest.stats.health, 100.0, 0.5)
	assert_lt(z.health, z.max_health)
	Blast.explode(arena, Vector3(1, 0.5, 5.5), {"radius": 5.0, "player_damage": 40.0})
	assert_lt(guest.stats.health, 90.0, "적이 터뜨린 것은 모두 다친다")


# ---------------------------------------------------------------- 먼저 한 일

func test_early_shots_stay_counted_until_the_host_knows() -> void:
	await _field()
	player.inventory.add_item("pistol", 1)
	player.inventory.add_item("pistol_ammo", 30)
	player.set_equipped("pistol")
	player.arms.set_mag("pistol", 5)
	var state := player.things_state()
	Net.role = NetSession.Role.GUEST
	player.mirror = true
	var shoot := func(n: int) -> void:
		player.arms.set_mag("pistol", player.arms.get_mag("pistol") - 1)
		Net.body._guesses.append([n, 0, 0.0, func() -> void: player.arms.set_mag("pistol", player.arms.get_mag("pistol") - 1)])
	shoot.call(1)
	shoot.call(2)
	Net.body._things(state, 0, 0)
	assert_eq(player.arms.get_mag("pistol"), 3, "방장이 아직 모르는 두 발")
	state["gun_mag"] = {"pistol": 4}
	Net.body._things(state, 1, 0)
	assert_eq(player.arms.get_mag("pistol"), 3)
	state["gun_mag"] = {"pistol": 3}
	Net.body._things(state, 2, 0)
	assert_eq([player.arms.get_mag("pistol"), Net.body._guesses.size()], [3, 0])
	# 내 화면에서 먼저 끝난 재장전
	player.arms.start_reload("pistol", 0.01)
	player.arms.finish_reload()
	var full := player.arms.get_mag("pistol")
	assert_gt(full, 3)
	Net.body._things(state, 2, 0)
	assert_eq(player.arms.get_mag("pistol"), full, "방장의 것이 끝나기 전에 온 소식")
	Net.body._guesses[0][2] = 0.0
	Net.body._things(state, 2, 0)
	assert_eq([player.arms.get_mag("pistol"), player.arms.reloads], [3, 0], "방장에게서는 끝나지 않은 재장전이었다")
	# 그 뒤로 방장의 소식이 없어도 오래 틀린 채로 있지 않는다
	player.arms.start_reload("pistol", 0.01)
	player.arms.finish_reload()
	Net.body.tick(0.1)
	assert_eq(player.arms.get_mag("pistol"), full, "아직 믿고 기다린다")
	var left := player.inventory.count_item("pistol_ammo")
	Net.body._guesses[0][2] = 0.0
	Net.body.tick(0.1)
	assert_eq([player.arms.get_mag("pistol"), player.arms.reloads, Net.body._guesses.size()], [3, 0, 0])
	assert_eq(player.inventory.count_item("pistol_ammo"), left + full - 3)
	player.mirror = false


# ---------------------------------------------------------------- 싸우다 나간 사람

## 쫓던 사람이 방을 나가 몸이 사라져도 적은 멈추거나 다른 사람을 찾는다(남은 사람이 살아 있든 쓰러져 있든).
func test_foes_let_go_of_someone_who_left() -> void:
	await _field(Vector3(2, 0.05, 0))
	player.global_position = Vector3(0, 0.05, 27)
	player.stats.dead = true  # 방장은 쓰러져 있어 쫓을 사람이 나간 손님뿐
	var beasts := AnimalSystem.new()
	beasts.enabled = false
	arena.add_child(beasts)
	var squads := ScientistSystem.new()
	arena.add_child(squads)
	var pack: Array[Animal] = []
	for at: Vector3 in [Vector3(-4, 0.1, -3), Vector3(-5, 0.1, 0), Vector3(-4, 0.1, 3)]:
		var type := "bear" if pack.size() == 2 else "wolf"
		var wolf := beasts.spawn(type, at, 7 + pack.size() / 2, 90 + pack.size())
		wolf._sated = 1000.0
		wolf.mind.hunt(guest)
		pack.append(wolf)
	var zombies := [spawner.spawn("walker", Vector3(8, 0.05, 2), 1), spawner.spawn("spitter", Vector3(9, 0.05, -4), 2)]
	var sci := squads.spawn("guard", {"key": "t#0", "pos": Vector3(2, 0.1, -12), "yaw": PI, "patrol": [], "fixed": false}, squads.squad_of("t"), 77)
	var arrow := Arrow.shoot(arena, "stone_arrow", Vector3(2, 14, 0), Vector3(0, 0, -6), guest, GameCommands.combat.shoot_rng)
	for i in 45:
		guest.stats.health = 100.0
		await get_tree().physics_frame
	assert_eq(pack.filter(func(a: Animal) -> bool: return a.state == Animal.State.HUNT and a.prey == guest).size(), 3, "모두 쫓는 중")
	guest.queue_free()
	guest.remove_from_group(Players.GROUP)
	Net.people.erase(1)
	await physics_frames(240)
	assert_eq(pack.filter(func(a: Animal) -> bool: return a.state == Animal.State.HUNT and not is_instance_valid(a.prey)).size(), 0, "나간 사람을 놓아준다(가까운 좀비와 싸울 수는 있다)")
	assert_true(not is_instance_valid(arrow) or not arrow.outcome.is_empty(), "쏜 사람이 없어도 화살은 떨어진다")
	# 차례를 맡아 쏘던 분대원이 섬의 먼 곳이 내려가며 사라져도 분대는 이어 간다
	var mate := squads.spawn("guard", {"key": "t#1", "pos": Vector3(4, 0.1, -12), "yaw": PI, "patrol": [], "fixed": false}, sci.squad, 78)
	sci.squad._shooters.assign([mate, sci])
	mate.free()
	sci.squad.tick(0.1)
	assert_eq(sci.squad._shooters.size(), 1)
	assert_true(zombies.all(func(z: Zombie) -> bool: return is_instance_valid(z)) and is_instance_valid(sci))


# ---------------------------------------------------------------- 습격

func test_raid_grows_with_the_people_at_one_place() -> void:
	await _field()
	var rd := RaidDirector.new()
	rd.enabled = false
	arena.add_child(rd)
	WorldTime.day = 5
	rd.start_raid()
	var two := rd.wave_size
	assert_eq(rd._band.size(), 2)
	rd.end_raid("dawn")
	guest.global_position = Vector3(300, 0.05, 0)
	rd.start_raid()
	assert_eq(two, roundi(rd.wave_size * 1.5))
	assert_eq(rd._band.size(), 1, "따로 떨어진 사람은 세지 않는다")
	for i in 4:
		assert_eq(rd._next_person(), rd._band[0])
	rd.end_raid("dawn")


func test_guest_screen_follows_the_raid() -> void:
	await _field()
	var rd := RaidDirector.new()
	rd.enabled = false
	arena.add_child(rd)
	var steps: Array[String] = []
	var hear := func(s: String) -> void: steps.append(s)
	EventBus.raid_state_changed.connect(hear)
	Net.role = NetSession.Role.GUEST
	player.mirror = true
	for s: Array in [[false, 0, 0, 5, 0, 0], [true, 0, 2, 5, 5, 0], [true, 1, 2, 5, 5, 9], [true, 1, 2, 5, 5, 4], [true, 2, 2, 5, 5, 9], [false, 2, 2, 5, 5, 0]]:
		Net.fight._raid_is(s)
		if s[5] == 4:
			assert_true(rd.hud_text().contains("4"), rd.hud_text())
	Net.fight._raid_is([true, "x", 0, 0, 0, 0])
	assert_eq(steps, ["warning", "started", "wave", "wave", "ended"] as Array[String])
	EventBus.raid_state_changed.disconnect(hear)
	player.mirror = false
