## 밸런스 규칙(v0.59): 총 희귀도와 값, 먹을 것의 양, 날마다 늘어나는 좀비, 쓰러진 뒤의 상태.
extends TestCase


## 표에서 한 번 굴릴 때 그 물건이 나올 비율.
func _share(table: String, item: String) -> float:
	var total := 0.0
	var mine := 0.0
	for e: Dictionary in LootDB.table_entries(table):
		total += float(e["weight"])
		mine += float(e["weight"]) if e["item"] == item else 0.0
	return mine / total


func test_better_guns_are_rarer_in_homes() -> void:
	var p := _share("wardrobe", "pistol")
	assert_gt(p, _share("wardrobe", "shotgun"), "권총이 산탄총보다 흔함")
	assert_gt(_share("wardrobe", "shotgun"), _share("wardrobe", "rifle"), "산탄총이 소총보다 흔함")
	assert_gt(_share("wardrobe", "rifle"), _share("wardrobe", "sniper_rifle"), "소총이 저격총보다 흔함")
	assert_lt(_share("crate", "smg"), 0.02, "길가 상자의 기관단총은 드물다")
	assert_gt(_share("armory", "smg"), 0.1, "무기고에는 많다")


## 마을 정비공에게 바꾸는 총이 직접 만드는 재료보다 싸면 설계도와 무기상이 쓸모없어진다.
func test_traded_guns_cost_more_than_their_parts() -> void:
	var seen := 0
	for o: Dictionary in SurvivorDB.role("mechanic")["offers"]:
		for gun: String in ["shotgun", "rifle"]:
			if (o["get"] as Dictionary).has(gun):
				seen += 1
				var parts: Dictionary = CraftingDB.get_recipe(gun)["inputs"]
				assert_gt(float(o["give"]["metal_plate"]), float(parts["metal_plate"]) + float(parts["scrap_metal"]) * 0.5, gun)
	assert_eq(seen, 2)


## 덤불만으로도 버틸 수는 있지만 하루에 여러 곳을 돌아야 한다.
func test_berries_alone_need_a_long_walk() -> void:
	var cfg := DataFiles.load_dict(SurvivalStats.CONFIG_PATH)
	var day := float(WorldTime.cfg["time"]["day_length_sec"])
	var bush := HarvestDB.def("bush")
	var per_bush := float(bush["capacity"]) * float(ItemDB.get_use_effects("berries")["hunger"])
	var bushes := float(cfg["hunger"]["decay_per_sec"]) * day / per_bush
	assert_gt(bushes, 4.0, "하루에 필요한 덤불 %.1f" % bushes)
	assert_lt(bushes, 10.0, "하루에 필요한 덤불 %.1f" % bushes)
	assert_gt(float(bush["respawn"]), day * 0.5, "같은 덤불만 되풀이해 따지 못함")


func test_wandering_zombies_grow_with_days() -> void:
	assert_almost(ZombieSpawner.day_multiplier(1), 0.6, 0.001)
	assert_almost(ZombieSpawner.day_multiplier(2), 0.7333, 0.001)
	assert_almost(ZombieSpawner.day_multiplier(4), 1.0, 0.001)
	assert_almost(ZombieSpawner.day_multiplier(50), 1.0, 0.001, "탐험을 막지 않게 더는 늘지 않음")
	for d in range(1, 20):
		assert_true(ZombieSpawner.day_multiplier(d + 1) >= ZombieSpawner.day_multiplier(d), "%d일" % d)
	var sp := ZombieSpawner.new()
	sp.enabled = false
	add_child(sp)
	WorldTime.set_hour(12.0)
	WorldTime.day = 1
	assert_eq(sp.current_max(), 10, "켜지 않으면 그대로")
	sp.grows_by_day = true
	assert_eq(sp.current_max(), 6)
	WorldTime.day = 12
	assert_eq(sp.current_max(), 10)
	var text := FileAccess.get_file_as_string("res://game/world/open_world.tscn")
	assert_true(text.contains("grows_by_day = true"), "오픈월드에서 켜짐")


func test_first_day_has_no_hard_wanderers() -> void:
	var rng := RandomNumberGenerator.new()
	rng.seed = 5
	for night: bool in [false, true]:
		for i in 400:
			assert_true(ZombieDB.pick_weighted(rng, night, ZombieSpawner.late_types(1)) in ["walker", "runner"], "첫날")
	assert_true(ZombieSpawner.late_types(2).is_empty(), "둘째 날부터는 모두")
	for id: String in DataFiles.load_dict(RaidDirector.PATH)["wandering"]["from_day"]:
		assert_true(ZombieDB.types().has(id), id)


func test_dying_is_not_a_free_meal() -> void:
	var s := SurvivalStats.new()
	s.hunger = 4.0
	s.thirst = 70.0
	s.fatigue = 66.0
	s.infection = 40.0
	s.fracture("leg")
	s.take_damage(1000.0, true)
	assert_true(s.dead)
	s.revive()
	assert_false(s.dead or s.bleeding)
	assert_almost(s.health, 100.0, 0.01)
	assert_almost(s.hunger, 35.0, 0.01, "굶주려 죽어도 버틸 만큼만")
	assert_almost(s.thirst, 70.0, 0.01, "남아 있던 것은 그대로")
	assert_almost(s.fatigue, 66.0, 0.01, "피로는 이어짐")
	assert_almost(s.infection, 20.0, 0.01)
	assert_true(s.fractures.is_empty())
	s.infection = 100.0
	s.take_damage(1000.0)
	s.revive()
	assert_lt(s.infection_drain(), 0.1, "감염으로 쓰러져도 곧바로 다시 죽지 않음")
	assert_true(s.is_infected() and not s.is_fevered(), "감염은 남지만 열이 내려 체력이 다시 회복됨")


## 건축 등급은 단단해질수록 재료도 더 든다(같은 재료끼리 비교). 철은 광석만으로 올릴 수 있다.
func test_tier_cost_rises_with_strength() -> void:
	var pieces: Dictionary = DataFiles.load_dict("res://data/structures.json")["pieces"]
	var checked := 0
	for id: String in pieces:
		var cost: Dictionary = pieces[id]["cost"]
		if not (cost.has("metal") and cost.has("steel")):
			continue
		checked += 1
		assert_false((cost["metal"] as Dictionary).has("scrap_metal"), "%s: 철 등급은 고철 없이" % id)
		assert_true(float(cost["steel"]["metal_plate"]) >= float(cost["metal"]["metal_plate"]) * 1.4, "%s: 강철이 더 비쌈" % id)
	assert_gt(checked, 15)


## 습격은 곁가지: 첫 습격까지 기지를 지을 날이 충분하다.
func test_raids_leave_time_to_build() -> void:
	var rc: Dictionary = DataFiles.load_dict("res://data/raids.json")["raid"]
	assert_true(int(rc["every_days"]) >= 5)
