## 다시 찾아갈 까닭(v0.82)을 실제 섬에서 차례로 돌려 보는 도구(개발용): 시설 사건, 보안 창고, 보급품, 상자 다시 채움, 저장·불러오기.
## 실행: godot [--headless --fixed-fps 60] --path . res://tools/play_revisit.tscn -- [--seed=N] [--out=화면을 저장할 폴더] [--only=cargo,swarm,vault,drop,restock,map,ui] [--lang=en]
## 결과는 "RV 이름 …" 줄. 플레이어 체력은 계속 채운다(적과 싸우는 난이도는 재지 않는다).
extends Node

var out := ""
var only: PackedStringArray = []
var world: Node
var pl: Player
var cm: ChunkManager
var _alive := true


func _ready() -> void:
	var seed_v := 20261217
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--seed="):
			seed_v = int(a.substr(7))
		elif a.begins_with("--lang="):
			Settings.set_value("language", a.substr(7))
	SaveSystem.pending_new_game = true
	SaveSystem.pending_seed = seed_v
	world = load("res://game/world/open_world.tscn").instantiate()
	world.autosave_sec = 0.0
	add_child(world)
	pl = world.get_node("Player")
	cm = world.get_node("ChunkManager")
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(11.0)
	WorldTime.force_weather("clear")
	RenderingServer.render_loop_enabled = out.is_empty()
	await _wait(1.0)
	for step: String in ["cargo", "swarm", "vault", "drop", "restock", "map", "ui"]:
		if only.is_empty() or only.has(step):
			await call("_" + step)
	get_tree().quit()


func _physics_process(_d: float) -> void:
	if pl != null and _alive:
		pl.stats.health = 100.0
		pl.stats.bleeding = false


func _wait(sec: float) -> void:
	for i in int(sec * 60.0):
		await get_tree().physics_frame


func _shot(label: String) -> void:
	if out.is_empty():
		return
	RenderingServer.render_loop_enabled = true  # 찍을 때만 그린다(소프트웨어 렌더러는 느리다)
	for i in 4:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s.png" % [out, label])
	RenderingServer.render_loop_enabled = false


func _go(p: Vector3, look: Vector3) -> void:
	cm.load_around_now(p, 1)
	pl.global_position = p + Vector3.UP * 0.1
	pl.velocity = Vector3.ZERO
	_look(look)
	await _wait(0.3)


func _look(at: Vector3) -> void:
	var d := at - pl.get_eye_position()
	pl.rotation.y = atan2(-d.x, -d.z)
	pl.head.rotation.x = atan2(d.y, Vector2(d.x, d.z).length())


func _f(kind: String) -> Dictionary:
	for f: Dictionary in cm.gen.atlas.facilities():
		if f["kind"] == kind:
			return f
	return {}


func _at(f: Dictionary, x: float, z: float) -> Vector3:
	var w := FacilityGen.to_world(f, Vector2(x, z))
	return Vector3(w.x, float(f["pad_h"]), w.y)


func _guards(id: String) -> int:
	return ScientistSystem.find(get_tree()).active().filter(func(s: Scientist) -> bool: return str(s.post["key"]).begins_with(id + "#")).size()


func _cargo() -> void:
	for kind: String in ["military", "power_plant", "research_lab", "city", "industrial", "strip_mine"]:
		var ev := SiteEvents.find(get_tree())
		var f := _f(kind)
		if not ev.now.is_empty():
			ev.end()
		ev.begin(cm.gen, pl.global_position, "cargo", f["id"])
		await _go(ev.at() + Vector3(0, 0, 48), ev.at())
		await _wait(14.0)
		var g := _guards(ev.site_id())
		if out != "" and kind == "military":
			await _go(ev.at() + Vector3(2.5, 0, 5.0), ev.at() + Vector3.UP * 0.6)
			await _shot("cargo")
			return
		await _go(ev.at() + Vector3(0, 0, 1.6), ev.at())
		var before := world.get_node("ZombieSpawner").active_count() as int
		var ok := ev._box != null and GameCommands.sites.request_unlock_crate(pl, ev._box)
		var most := 0
		for i in 71:
			await _wait(1.0)
			most = maxi(most, world.get_node("ZombieSpawner").active_count())
			if i == 20 and kind == "military":  # 잠그는 도중에 저장하고 불러온다
				SaveSystem.save_game("probe_revisit", true)
				SaveSystem.load_game("probe_revisit")
				await _wait(0.5)
				print("RV save kind=%s left=%.0f guards=%d" % [ev.now.get("kind", "-"), float(ev.now.get("left", -9)), _guards(ev.site_id())])
			if kind != "military":
				break
		if kind == "military":
			await _go(ev.at() + Vector3(0, 0, 1.6), ev.at())
			print("RV open looted=%d zombies %d→%d" % [GameCommands.gather.request_loot(pl, ev._box), before, most])
		print("RV cargo %s guards=%d/4 unlock=%s ground=%.2f" % [kind, g, ok, cm.gen.height(ev.at().x, ev.at().z) - ev.at().y])
		(world.get_node("ZombieSpawner") as ZombieSpawner).despawn_all()


func _swarm() -> void:
	for kind: String in ["military", "power_plant", "research_lab", "city", "industrial", "strip_mine"]:
		var ev := SiteEvents.find(get_tree())
		if not ev.now.is_empty():
			ev.end()
		ev.begin(cm.gen, pl.global_position, "swarm", _f(kind)["id"])
		await _go(ev.at() + Vector3(0, 0, 45), ev.at())
		await _wait(18.0)
		print("RV swarm %s zombies=%d/12" % [kind, FacilitySystem.find(get_tree()).garrison_count(ev.site_id())])
		(world.get_node("ZombieSpawner") as ZombieSpawner).despawn_all()
	SiteEvents.find(get_tree()).end()


func _vault() -> void:
	for f: Dictionary in cm.gen.atlas.facilities():
		for b: Dictionary in f["def"]["buildings"]:
			if not SecureShapes.TIERS.has(b["type"]):
				continue
			var turn := deg_to_rad(float(b["yaw_deg"]))
			var c := Vector2(b["pos"][0], b["pos"][1])
			var spot := func(x: float, z: float) -> Vector3:
				var v := Vector2(x, z).rotated(-turn) + c
				return _at(f, v.x, v.y)
			await _go(spot.call(3.2, 9.5), spot.call(0.0, 2.0) + Vector3.UP * 1.6)
			await _shot("vault_%s" % f["kind"])
			await _go(spot.call(1.2, 4.4), spot.call(1.7, 3.0) + Vector3.UP * 1.4)
			var door: SecureDoor = null
			for d: SecureDoor in get_tree().get_nodes_in_group(SecureDoor.GROUP):
				if d.facility == f["id"]:
					door = d
			var refused := not GameCommands.sites.request_open_vault(pl, door)
			pl.inventory.add_item(door.card(), 1)
			await _wait(0.2)
			var aimed: Variant = pl.get_focused()
			var opened := GameCommands.sites.request_open_vault(pl, door)
			await _wait(2.0)
			# 걸어 들어가 본다
			await _go(spot.call(0.0, 5.0), spot.call(0.0, 0.0) + Vector3.UP * 1.5)
			Input.action_press("move_forward")
			await _wait(1.2)
			Input.action_release("move_forward")
			var inside: Vector3 = pl.global_position
			var dist := inside.distance_to(spot.call(0.0, 0.0))
			_look(spot.call(0.0, -2.6) + Vector3.UP * 1.1)
			await _shot("vault_in_%s" % f["kind"])
			var got := {}
			for lc: LootContainer in get_tree().get_nodes_in_group("loot_containers"):
				if lc.global_position.distance_to(spot.call(0.0, 0.0)) < 4.5:
					for e: Dictionary in LootDB.roll_for_container(lc.kind, lc.loot_seed):
						got[e["item"]] = int(got.get(e["item"], 0)) + int(e["qty"])
			print("RV vault %s %s refused=%s aimed=%s opened=%s inside=%.1fm loot=%s" % [f["kind"], door.tier, refused, aimed == door, opened, dist, got])


func _drop() -> void:
	var ad := AirDrops.find(get_tree())
	await _go(Vector3(0, cm.gen.height(0, 0), 0), Vector3(0, 0, -30))
	var t0 := Time.get_ticks_usec()
	var tries := 0
	for i in 20:
		ad.count = 100 + i
		tries += 1 if ad.pick_spot(cm.gen, Vector2.ZERO) != Vector2.INF else 0
	print("RV spots %d/20, %.1f ms each" % [tries, (Time.get_ticks_usec() - t0) / 20000.0])
	ad.count = 0
	var at2 := ad.pick_spot(cm.gen, Vector2.ZERO)
	var at := Vector3(at2.x, cm.gen.height(at2.x, at2.y), at2.y)
	var eye := at + Vector3(0, 0, 45)
	eye.y = cm.gen.height(eye.x, eye.z)
	await _go(eye, at + Vector3.UP * 60)
	var d := ad.call_plane(at)
	d["t"] = 14.0
	await _wait(0.6)
	_look(AirDrops.plane_position(d))
	await _shot("plane")
	d["t"] = 28.0
	await _wait(0.6)
	_look(at + Vector3.UP * AirDrops.height_of(d) * 0.6)
	await _shot("chute")
	await _wait(18.0)
	_look(at + Vector3.UP * 4)
	await _shot("landed")
	await _wait(8.0)
	print("RV drop landed=%s guards=%d/3" % [AirDrops.is_landed(d), _guards(AirDrops.site_id(d))])
	await _go(at + Vector3(0, 0.3, 2.0), at + Vector3.UP * 0.6)
	await _shot("crate")
	await _wait(0.5)
	print("RV drop aimed=%s looted=%d zombies=%d" % [str(pl.get_focused()), GameCommands.gather.request_loot(pl, ad._looks[1]["box"]), world.get_node("ZombieSpawner").active_count()])


func _restock() -> void:
	var rs := Restock.find(get_tree())
	var f := _f("military")
	await _go(_at(f, 0, 0), _at(f, 0, -20))
	await _wait(3.0)
	var ids := {}
	for lc: LootContainer in get_tree().get_nodes_in_group("loot_containers"):
		if Restock.site_of(lc.node_id) == f["id"]:
			lc.ensure_rolled()
			lc.set_items([])
			ids[lc.node_id] = true
	var power := FacilitySystem.find(get_tree())
	power.state_of(f["id"])["power"] = FacilitySystem.POWER_ON
	power.state_of(f["id"])["ran"] = true
	WorldTime.day += 6
	await _wait(3.0)
	var near := rs.round_of(f["id"])
	var far := _f("research_lab")
	await _go(_at(far, 0, 30), _at(far, 0, 0))
	await _wait(3.0)
	await _go(_at(f, 0, 0), _at(f, 0, -20))
	await _wait(3.0)
	var full := 0
	for lc: LootContainer in get_tree().get_nodes_in_group("loot_containers"):
		full += 1 if ids.has(lc.node_id) and not lc.searched else 0
	print("RV restock boxes=%d near_round=%d round=%d full=%d power=%s" % [ids.size(), near, rs.round_of(f["id"]), full, power.power(f["id"])])


func _map() -> void:
	SiteEvents.find(get_tree()).begin(cm.gen, pl.global_position)
	AirDrops.find(get_tree()).call_plane(Vector3(300, 5, -400))
	Restock.find(get_tree()).refill("f_city")
	world.get_node("HUD").set_map_open(true)
	var t := Time.get_ticks_msec()
	while Time.get_ticks_msec() - t < 25000:
		await get_tree().process_frame
	await _shot("map")


func _ui() -> void:
	var hud: Node = world.get_node("HUD")
	await _go(Vector3(0, cm.gen.height(0, 0), 0), Vector3(0, 0, -30))
	(world.get_node("ZombieSpawner") as ZombieSpawner).enabled = false
	pl.gear.put_on({"id": "pack_army"})
	for id: String in ["keycard_guard", "keycard_admin", "keycard_control", "signal_smoke", "pack_small", "pack_hiker", "wood", "stone"]:
		pl.inventory.add_item(id, 1)
	pl.set_equipped("signal_smoke")
	await _wait(1.0)
	await _shot("held")
	hud.set_inventory_open(true)
	await _shot("bag")
	hud.set_inventory_open(false)
	DeathBags.find(get_tree()).drop_on_death = true
	_alive = false
	pl.stats.take_damage(9999.0)
	await _wait(0.5)
	await _shot("dead")
	pl.waking.respawn_after_death()
	_alive = true
	var bag := DeathBags.find(get_tree()).bags()[0]
	await _go(bag.global_position + Vector3(0, 0, 1.4), bag.global_position)
	await _shot("bag_drop")
	print("RV bag aimed=%s got=%d left=%d" % [str(pl.get_focused()), GameCommands.gather.request_take_bag(pl, bag), DeathBags.find(get_tree()).bags().size()])
	var layer := CanvasLayer.new()
	layer.layer = 50
	add_child(layer)
	var np := NewGamePanel.new()
	np.theme = load("res://assets/ui_theme.tres")
	np.position = Vector2(150, 90)
	layer.add_child(np)
	np.open()
	await _wait(4.0)
	await _shot("new_game")
