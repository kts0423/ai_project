## 오픈월드: 청크 지형 스트리밍 위에서 플레이한다.
## 시작·불러오기 직후에는 주변 지형을 즉시 만들어 떨어지지 않게 하고, 혹시 지형 아래로 빠지면 다시 올린다.
extends Node3D

@onready var chunks: ChunkManager = $ChunkManager
@onready var player: Player = $Player
@onready var spawner: ZombieSpawner = $ZombieSpawner

var start_load_ms := 0.0
var rescued_count := 0


## 자동 저장 간격(실제 초). 0이면 끔.
@export var autosave_sec := 300.0
var _autosave_left := 300.0

func _ready() -> void:
	var start := Vector3(0.0, chunks.gen.height(0.0, 0.0) + 0.1, 0.0)
	player.global_position = start
	player.waking.spawn_position = start
	var t0 := Time.get_ticks_usec()
	chunks.load_around_now(start, 1)
	ModelLibrary.preload_zombie_models()  # 첫 좀비가 나올 때 모델 읽기로 멈칫하지 않게
	ModelLibrary.preload_survivor_models()
	ModelLibrary.preload_scientist_models()
	AnimalDB.preload_models()
	add_child(ShaderWarmup.new())
	start_load_ms = (Time.get_ticks_usec() - t0) / 1000.0
	EventBus.game_loaded.connect(_on_game_loaded)
	Music.enter_world()
	Settings.changed.connect(_apply_settings)
	_apply_settings()
	# 시작 메뉴의 "새 게임"이면 기술 진행·첫 목표를 켜고, "이어하기"면 저장을 불러온다
	if SaveSystem.pending_new_game:
		SaveSystem.pending_new_game = false
		SaveSystem.begin_run()
		start_new_game()
	if not SaveSystem.pending_island.is_empty():
		Net.unpack_island.call_deferred(self)
	elif not SaveSystem.pending_load_slot.is_empty():
		var slot := SaveSystem.pending_load_slot
		SaveSystem.pending_load_slot = ""
		SaveSystem.load_game.call_deferred(slot)
	if OS.get_cmdline_user_args().has("--selfcheck"):
		_run_selfcheck.call_deferred()


func _apply_settings() -> void:
	var sun := get_node_or_null("Sun") as DirectionalLight3D
	if sun != null:
		sun.shadow_enabled = bool(Settings.get_value("shadows"))


func _exit_tree() -> void:
	Net.world_gone()


## 자동 저장: 실제 시간 AUTOSAVE_SEC마다, 살아 있고 창이 열려 있지 않을 때.
func _process(delta: float) -> void:
	SaveSystem.play_sec += delta
	if autosave_sec <= 0.0 or player.stats.dead or Net.is_guest():
		return
	_autosave_left -= delta
	if _autosave_left <= 0.0:
		_autosave_left = autosave_sec
		SaveSystem.save_game(SaveSystem.AUTOSAVE_SLOT, true)


func _on_game_loaded(_slot: String, ok: bool) -> void:
	if ok:
		chunks.load_around_now(player.global_position, 1)


func _physics_process(_delta: float) -> void:
	var pos := player.global_position
	if not chunks.is_ready_around(pos):
		# 서 있는 칸이 아직 없으면(순간이동·아주 빠른 이동) 그 자리만 바로 만든다
		chunks.load_around_now(pos, 0)
	var ground := chunks.gen.height(pos.x, pos.z)
	if pos.y < ground - 3.0 and chunks.gen.atlas.basement_at(pos).is_empty():
		player.global_position = Vector3(pos.x, ground + 0.5, pos.z)
		player.velocity = Vector3.ZERO
		rescued_count += 1


## 새 게임: 기술은 기초만, 첫 목표 안내 시작.
func start_new_game() -> void:
	WorldTime.reset()  # 하던 게임에서 시작 메뉴로 나왔다가 새로 시작해도 첫날 아침부터
	var player := get_node_or_null("Player") as Player
	if player != null:
		var bags := DeathBags.find(get_tree())
		if bags != null:
			bags.drop_on_death = SaveSystem.pending_drop_on_death
		SaveSystem.pending_drop_on_death = false
		player.tech.start_new()
		player.objectives.start_new()


## 지금 위치의 바이옴 이름(HUD 표시용).
func biome_name_at(pos: Vector3) -> String:
	return chunks.gen.biome_name(chunks.gen.biome(pos.x, pos.z))


## 자체 점검: 에셋 설정·파일이 내보낸 빌드에 들어 있고 좀비·상자가 실제 모델을 쓰는가.
func _selfcheck_art() -> String:
	var errs := ModelLibrary.validate()
	errs.append_array(SurfaceMaterials.validate())
	var zombie_model := false
	for z in get_tree().get_nodes_in_group("zombies"):  # 풀에 있는 좀비 포함
		zombie_model = zombie_model or (z as Zombie).figure.has_model()
	var container_models := 0
	for lc in get_tree().get_nodes_in_group("loot_containers"):
		if not (lc as LootContainer)._model_meshes.is_empty():
			container_models += 1
	var held_models := 0  # 손에 든 무기 모델(원기둥 포함)
	for id: String in ModelLibrary.cfg.get("held", {}):
		if not id.begins_with("_") and not ModelLibrary.held_parts(id).is_empty():
			held_models += 1
	if not errs.is_empty():
		return "FAIL(%s)" % ", ".join(errs)
	var machine_models := 0  # 모델을 쓰는 기계(작업대·모닥불)
	for t: String in ModelLibrary.cfg.get("machines", {}):
		if not t.begins_with("_") and not ModelLibrary.machine_parts(t).is_empty():
			machine_models += 1
	var icons := 0  # 아이템 아이콘(내보낸 파일에 들어 있는지)
	for id in ItemDB.get_all_ids():
		if ItemDB.get_icon(id) != null:
			icons += 1
	var n_items := ItemDB.get_all_ids().size()
	if not zombie_model or container_models == 0 or held_models == 0 or machine_models == 0 or icons != n_items:
		return "FAIL(zombie_model=%s containers=%d held=%d machines=%d icons=%d/%d)" % [zombie_model, container_models, held_models, machine_models, icons, n_items]
	return "OK(zombie model, %d container models, %d held models, %d machine models, %d item icons)" % [container_models, held_models, machine_models, icons]


## 도로·마을 점검: 올라온 청크에 도로 메시가 있고, 차량이 실제 모델로 보이는지.
func _selfcheck_world() -> String:
	var road_chunks := 0
	var vehicles := 0
	var vehicle_models := 0
	var props := 0
	for c: Vector2i in chunks.chunks:
		var ch: TerrainChunk = chunks.chunks[c]
		if ch.road_mesh != null:
			road_chunks += 1
		props += ch.prop_count
		for v in ch.vehicles:
			vehicles += 1
			if not v._model_meshes.is_empty():
				vehicle_models += 1
	var town := chunks.gen.atlas.in_town(170.0, -62.0)  # 첫 마을(시작 집 뒤 도로 동쪽) 한가운데
	if chunks.gen.roads == null or road_chunks == 0 or vehicle_models != vehicles or not town:
		return "FAIL(world %d, road chunks %d, vehicles %d/%d, first town %s)" % [chunks.gen.world_version, road_chunks, vehicle_models, vehicles, town]
	return "OK(world %d, %d road chunks, %d vehicles, %d props)" % [chunks.gen.world_version, road_chunks, vehicles, props]


## 큰 시설 점검: 자리가 정해졌고, 건물 조각·상자 모델·병사 좀비 모델이 내보낸 파일에 들어 있는지.
func _selfcheck_facility() -> String:
	var list := chunks.gen.atlas.facilities()
	if list.is_empty():
		return "FAIL(no facility, world %d)" % chunks.gen.world_version
	var boxes := 0
	var no_model: PackedStringArray = []
	for f: Dictionary in list:
		for b: Dictionary in f["def"]["buildings"]:
			for c: Dictionary in FacilityShapes.build(b["type"], 1, "check_", Transform3D())["containers"]:
				boxes += 1
				if ModelLibrary.container_parts(c["kind"], LootDB.container_def(c["kind"])["size"]).is_empty() and not no_model.has(c["kind"]):
					no_model.append(c["kind"])
	if not no_model.is_empty() or boxes == 0 or not ModelLibrary.has_zombie_model("soldier") or FacilitySystem.find(get_tree()) == null:
		return "FAIL(%d containers, no model: %s)" % [boxes, ", ".join(no_model)]
	return "OK(%d facility, %d containers)" % [list.size(), boxes]


## 볼거리 점검: 종류마다 하나 이상 있고, 상자 모델과 발견 소리가 내보낸 파일에 들어 있는지.
func _selfcheck_places() -> String:
	var errors := PlaceGen.validate()
	var list := chunks.gen.atlas.places()
	var kinds := {}
	for f: Dictionary in list:
		kinds[f["kind"]] = true
	if not errors.is_empty() or kinds.size() < 5 or PlaceSystem.find(get_tree()) == null:
		return "FAIL(%d places, %d kinds: %s)" % [list.size(), kinds.size(), ", ".join(errors)]
	return "OK(%d places, %d kinds)" % [list.size(), kinds.size()]


## 지하철 점검: 노선·역이 시설 수만큼 있고, 역·옆방의 상자 모델과 열차 소리가 내보낸 파일에 들어 있는지.
func _selfcheck_metro() -> String:
	var map := chunks.gen.atlas.metro()
	var ms := MetroSystem.find(get_tree())
	if map == null or ms == null or not ms.ensure_ready() or map.stations.size() != chunks.gen.atlas.facilities().size():
		return "FAIL(no line, world %d)" % chunks.gen.world_version
	var kinds := {}
	for i in 2:
		for c: Dictionary in Underground.build_level(MetroMap.station_def("#ffffff"), i, 1, "check_", Transform3D())["containers"]:
			kinds[c["kind"]] = true
	for r: Dictionary in map.rooms:
		for e: Array in MetroMap.cfg()["rooms"][r["kind"]]["loot"]:
			kinds[e[0]] = true
	for k: String in kinds:
		if ModelLibrary.container_parts(k, LootDB.container_def(k)["size"]).is_empty():
			return "FAIL(no model: %s)" % k
	if not Sfx.has_sound("train_run") or not Sfx.has_sound("train_bell") or ms.train.solids.is_empty():
		return "FAIL(train)"
	return "OK(%d stations, %.1f km, %d rooms)" % [map.stations.size(), map.line.length() / 1000.0, map.rooms.size()]


## 가로등 점검: 관리 노드·발광 셰이더가 내보낸 파일에 들어 있고, 올라온 마을 청크의 가로등이 등록됐는지.
func _selfcheck_scientists() -> String:
	var errors := ScientistDB.validate()
	for id: String in ScientistDB.types():
		var m := ModelLibrary.make_scientist_model(id)
		if m.is_empty() or m["weapon"] == null:
			errors.append("모델 %s" % id)
		if not m.is_empty():
			(m["root"] as Node).free()
	var posts := 0
	for f: Dictionary in chunks.gen.atlas.facilities() + chunks.gen.atlas.metro_stations():
		posts += (f["def"].get("guards", []) as Array).size()
	if ScientistSystem.find(get_tree()) == null or posts == 0:
		errors.append("자리 없음")
	return "OK(%d types, %d posts)" % [ScientistDB.types().size(), posts] if errors.is_empty() else "FAIL(%s)" % ", ".join(errors)


func _selfcheck_animals() -> String:
	var errors := AnimalDB.validate()
	var sys := AnimalSystem.find(get_tree())
	if sys == null:
		return "FAIL(no AnimalSystem)"
	for id: String in AnimalDB.types():
		var a := sys.spawn(id, player.global_position + Vector3(0, 0.1, 8))
		if a.figure.current_action() == "" or not a.is_active():
			errors.append("모델 %s" % id)
		a.deactivate()
	return "OK(%d types)" % AnimalDB.types().size() if errors.is_empty() else "FAIL(%s)" % ", ".join(errors)


func _selfcheck_vehicles() -> String:
	var errors := VehicleDB.validate()
	if VehicleSystem.find(get_tree()) == null:
		errors.append("no VehicleSystem")
	return "OK(%d kinds)" % VehicleDB.kinds().size() if errors.is_empty() else "FAIL(%s)" % ", ".join(errors)


func _selfcheck_lamps() -> String:
	var sl := get_node_or_null("StreetLights") as StreetLights
	var shader_ok := StreetLights.GLOW_SHADER != null and StreetLights.GLOW_SHADER.code.contains("INSTANCE_CUSTOM")
	var lamps := 0
	var working := 0
	for c in get_tree().get_nodes_in_group(StreetLights.GROUP):
		for lamp: Dictionary in (c as TerrainChunk).lamps:
			lamps += 1
			if lamp["state"] != StreetLights.BROKEN:
				working += 1
	if sl == null or not shader_ok or sl.lights.size() != StreetLights.MAX_LIGHTS:
		return "FAIL(manager=%s, shader=%s, lights=%d)" % [sl != null, shader_ok, sl.lights.size() if sl != null else 0]
	return "OK(%d lamps loaded, %d working, %d lights)" % [lamps, working, sl.lights.size()]


## 플레이어 둘레(풀을 만드는 거리 안) 청크 중 풀이 다 만들어진 청크 수. 설정이 끄기면 1(기다리지 않음).
func _grass_near_built() -> int:
	if int(Settings.get_value("grass")) <= 0:
		return 1
	var built := 0
	for c: Vector2i in chunks.chunks:
		if chunks._chunk_distance(c, player.global_position) <= ChunkManager.GRASS_NEAR:
			if (chunks.chunks[c] as TerrainChunk).grass_state != TerrainChunk.GRASS_BUILT:
				return 0
			built += 1
	return built


## 풀 점검: 셰이더가 내보낸 파일에 들어 있고, 플레이어 둘레 청크에 풀이 만들어졌는지(설정이 끄기면 만들지 않는 것이 맞음).
func _selfcheck_grass() -> String:
	var level := int(Settings.get_value("grass"))
	var shader_ok := Grass.SHADER != null and Grass.SHADER.code.contains("fade_end")
	var built := 0
	var clumps := 0
	var shown := 0
	for c: Vector2i in chunks.chunks:
		var ch: TerrainChunk = chunks.chunks[c]
		if ch.grass_state == TerrainChunk.GRASS_BUILT:
			built += 1
			clumps += ch.grass_count()
			for t: Dictionary in ch.grass_tiles:
				var mmi: MultiMeshInstance3D = t["mmi"]
				if mmi.visible:
					var v := mmi.multimesh.visible_instance_count
					shown += int(t["count"]) if v < 0 else v
	var near := _grass_near_built()
	if not shader_ok or (level > 0 and (near == 0 or shown == 0)) or (level == 0 and (built > 0 or shown > 0)):
		return "FAIL(shader=%s, level %d, near built %d, %d chunks, %d clumps, %d shown)" % [shader_ok, level, near, built, clumps, shown]
	return "OK(level %d, %d chunks, %d clumps, %d shown)" % [level, built, clumps, shown]


## 음악 점검: 곡 파일이 내보낸 파일에 들어 있고 길이가 맞는지, 월드 상황으로 바뀌었는지.
func _selfcheck_music() -> String:
	var errors := Music.validate()
	var tracks: Dictionary = Music.cfg.get("tracks", {})
	var total := 0.0
	for id: String in tracks:
		var s: AudioStream = Music._streams.get(id)
		if s == null or not (s is AudioStreamOggVorbis) or s.get_length() < 20.0:
			errors.append("%s 길이 %.1f" % [id, s.get_length() if s != null else 0.0])
		else:
			total += s.get_length()
	if Music.mode != "world":
		errors.append("상황 %s" % Music.mode)
	if not errors.is_empty() or tracks.is_empty():
		return "FAIL(%s)" % ", ".join(errors)
	return "OK(%d tracks, %.0fs, mode %s, playing %s)" % [tracks.size(), total, Music.mode, Music.current if Music.current != "" else "-"]


## 생존자 점검: 데이터가 맞고, 모델 4종이 무기 하나·동작과 함께 만들어지는지, 가까운 마을(첫 마을)에 생존자가 서 있는지.
func _selfcheck_survivors() -> String:
	var errors := SurvivorDB.validate() + SettlerDB.validate() + ShopDB.validate() + BlueprintDB.validate() + RecycleDB.validate()
	for id: String in SurvivorDB.characters():
		var m := ModelLibrary.make_survivor_model(id)
		if m.is_empty() or m["weapon"] == null or not (m["anims"] as Dictionary).has("idle") or not (m["anims"] as Dictionary).has("wave"):
			errors.append("모델 %s" % id)
		if not m.is_empty():
			(m["root"] as Node).free()
	var standing := get_tree().get_nodes_in_group(Survivor.GROUP)
	if chunks.gen.world_version >= 2 and standing.is_empty():
		errors.append("서 있는 생존자 없음")
	if not errors.is_empty():
		return "FAIL(%s)" % ", ".join(errors)
	var names: PackedStringArray = []
	for s: Node in standing:
		names.append((s as Survivor).display_name())
	return "OK(%d models, %d standing: %s)" % [SurvivorDB.characters().size(), standing.size(), ", ".join(names)]


## 건물 외형 점검(v0.21): 올라온 건물마다 장식 면(정점 색 + 텍스처 재질)이 있는지, 벽 색이 바뀐 건물 수.
func _selfcheck_buildings() -> String:
	var total := 0
	var detailed := 0
	var tinted := 0
	var plain_wall := SurfaceMaterials.get_material("plaster")
	for c: Vector2i in chunks.chunks:
		var ch: TerrainChunk = chunks.chunks[c]
		for b: Node3D in ch.buildings:
			total += 1
			var mi := b.get_node_or_null("Mesh") as MeshInstance3D
			if mi == null or mi.mesh == null:
				continue
			var has_detail := false
			for i in mi.mesh.get_surface_count():
				var m := mi.mesh.surface_get_material(i) as StandardMaterial3D
				if m == null:
					continue
				if m.vertex_color_use_as_albedo and m.albedo_texture != null:
					has_detail = true
				elif m.albedo_texture != null and plain_wall != null and m.albedo_texture == plain_wall.albedo_texture and m != plain_wall:
					tinted += 1
			if has_detail:
				detailed += 1
	if total == 0 or detailed != total:
		return "FAIL(%d/%d buildings with details)" % [detailed, total]
	return "OK(%d buildings with details, %d tinted walls)" % [detailed, tinted]


## 최종 목표 점검(v0.22): 데이터가 이어지고(부품→기술→무전기→얻을 곳), 진행 노드·엔딩 화면이 있는지.
func _selfcheck_endgame() -> String:
	var eg := get_tree().get_first_node_in_group(Endgame.GROUP) as Endgame
	if eg == null:
		return "FAIL(Endgame 노드 없음)"
	var errors := Endgame.validate(eg.cfg)
	if get_tree().get_first_node_in_group("ending_screen") == null:
		errors.append("엔딩 화면 없음")
	if not errors.is_empty():
		return "FAIL(%s)" % ", ".join(errors)
	return "OK(stage %s, wait %ds, parts %d)" % [eg.stage(), roundi(eg.wait_sec()), eg.parts_needed()]


## 기지 자급 점검(계산만, 월드는 안 바꿈): 비 40초에 빗물 받이가 1개 모으고, 텃밭이 물 1개로 감자를 심어 자라는가.
func _selfcheck_farm() -> String:
	var sim := FactorySim.new()
	var c := sim.add_machine(1, "rain_collector", Vector3.ZERO)
	var g := sim.add_machine(2, "garden", Vector3(4, 0, 0))
	if c.def.is_empty() or g.def.is_empty():
		return "FAIL(기계 정의 없음)"
	sim.insert(g, "potato", 1)
	sim.insert(g, "rain_water", 1)
	var grow := float(CropDB.get_crop("potato").get("grow_sec", 0.0))
	var per := float(c.def["rain"].get("sec_per_item", 0.0))
	for i in ceili(per):
		sim.tick(1.0, 1.0, 1.0)
	var water := int(c.outputs.get("rain_water", 0))
	sim.tick(grow, 1.0, 1.0)
	var potatoes := int(g.outputs.get("potato", 0))
	var errors: PackedStringArray = []
	if water != 1:
		errors.append("빗물 %d" % water)
	if potatoes != int(CropDB.get_crop("potato").get("yield", 0)):
		errors.append("감자 %d" % potatoes)
	if not MachineDB.recipes_for("campfire").has("boiled_water"):
		errors.append("끓이기 없음")
	errors.append_array(CropDB.validate())
	if not MachineDB.recipes_for("pot_tripod").has("meat_stew"):
		errors.append("섞는 요리 없음")
	if not errors.is_empty():
		return "FAIL(%s)" % ", ".join(errors)
	return "OK(rain_water %d in %ds, potato x%d in %ds)" % [water, roundi(per), potatoes, roundi(grow)]


## 전력 저장 점검(계산만): 바람이 남기면 배터리가 차고, 바람이 멎으면 배터리로 버티는가.
func _selfcheck_power() -> String:
	var sim := FactorySim.new()
	sim.add_machine(1, "wind_turbine", Vector3.ZERO)
	var b := sim.add_machine(2, "battery", Vector3(2, 0, 0))
	var lamp := sim.add_machine(3, "light", Vector3(4, 0, 0))
	for i in 100:
		sim.tick(1.0, 0.0, 0.0, 1.0)
	var stored := b.charge
	for i in 20:
		sim.tick(1.0, 0.0, 0.0, 0.0)
	if stored <= 0.0 or b.charge >= stored or lamp.power < 0.999:
		return "FAIL(charge %.0f -> %.0f, lamp %.2f)" % [stored, b.charge, lamp.power]
	return "OK(stored %d in 100s, lamp on without wind)" % roundi(stored)


## 입력 배치 점검: 게임패드 기본 배치, 메뉴용 A/B, 바꾼 키 수.
func _selfcheck_input() -> String:
	var pad := 0
	for action: String in InputSetup.DEFAULT_PAD:
		for ev in InputMap.action_get_events(action):
			if ev is InputEventJoypadButton or ev is InputEventJoypadMotion:
				pad += 1
				break
	var ui_a := false
	for ev in InputMap.action_get_events("ui_accept"):
		ui_a = ui_a or (ev is InputEventJoypadButton and ev.button_index == JOY_BUTTON_A)
	if pad != InputSetup.DEFAULT_PAD.size() or not ui_a:
		return "FAIL(pad %d/%d, ui_accept_A=%s)" % [pad, InputSetup.DEFAULT_PAD.size(), ui_a]
	return "OK(pad %d actions, %d rebound keys)" % [pad, Settings.key_overrides.size()]


## 번역 점검: 내보낸 파일에 en.po가 들어 있고 영어로 바뀌는지(지금 언어는 그대로 둠).
func _selfcheck_lang() -> String:
	var tr := load("res://locale/en.po") as Translation
	var now := TranslationServer.get_locale()
	TranslationServer.set_locale("en")
	var en := String(TranslationServer.translate("설정"))
	TranslationServer.set_locale("ko")
	var ko := String(TranslationServer.translate("설정"))
	TranslationServer.set_locale(now)
	var count := tr.get_message_count() if tr != null else 0
	if tr == null or en != "Settings" or ko != "설정" or count < 300:
		return "FAIL(po=%s, en=%s, ko=%s, %d msgs)" % [tr != null, en, ko, count]
	return "OK(en %d msgs, now %s)" % [count, now]


## 진행 요소 데이터(기술·첫 목표) 점검.
func _selfcheck_progress() -> String:
	var errs := TechDB.validate()
	errs.append_array(Objectives.validate())
	if not errs.is_empty():
		return "FAIL(%s)" % ", ".join(errs)
	return "OK(%d techs, %d objectives)" % [TechDB.order.size(), Objectives.list().size()]


## 내보낸 실행 파일 자체 점검: 게임 -- --selfcheck
## 최소 4초 돌린 뒤, 길찾기·좀비가 준비되면(최대 20초) 결과를 출력하고 user://selfcheck.txt에 남긴다.
func _run_selfcheck() -> void:
	for i in 240:
		await get_tree().physics_frame
	var t0 := Time.get_ticks_msec()
	var center: TerrainChunk = null
	while Time.get_ticks_msec() - t0 < 20000:
		center = chunks.chunks.get(chunks.gen.chunk_of(player.global_position))
		if center != null and center.is_nav_on_map() and spawner.active_count() > 0 \
				and (int(Settings.get_value("grass")) == 0 or _grass_near_built() > 0):
			break
		await get_tree().physics_frame
	var buildings := 0
	var containers := 0
	for c: Vector2i in chunks.chunks:
		var ch: TerrainChunk = chunks.chunks[c]
		if ch.building != null:
			buildings += 1
		containers += ch.containers.size()
	var nav_ok := center != null and center.is_nav_on_map()
	var build_result := _selfcheck_build()
	var factory_result := _selfcheck_factory()
	var raid_result := _selfcheck_raid()
	var art_result := _selfcheck_art()
	var progress_result := _selfcheck_progress()
	var input_result := _selfcheck_input()
	var lang_result := _selfcheck_lang()
	var world_result := _selfcheck_world()
	var facility_result := _selfcheck_facility()
	var places_result := _selfcheck_places()
	var scientists_result := _selfcheck_scientists()
	var animals_result := _selfcheck_animals()
	var vehicles_result := _selfcheck_vehicles()
	var metro_result := _selfcheck_metro()
	var lamps_result := _selfcheck_lamps()
	var grass_result := _selfcheck_grass()
	var music_result := _selfcheck_music()
	var survivors_result := _selfcheck_survivors()
	var buildings_result := _selfcheck_buildings()
	var endgame_result := _selfcheck_endgame()
	var farm_result := _selfcheck_farm()
	var power_result := _selfcheck_power()
	var lines: PackedStringArray = [
		"engine=%s" % Engine.get_version_info()["string"],
		"scene=open_world",
		"renderer=%s/%s" % [RenderingServer.get_current_rendering_method(), RenderingServer.get_current_rendering_driver_name()],
		"gpu=%s" % RenderingServer.get_video_adapter_name(),
		"items=%d" % ItemDB.get_all_ids().size(),
		"data_errors=%d" % (ItemDB.load_errors.size() + CraftingDB.load_errors.size() + LootDB.load_errors.size() + StructureDB.load_errors.size() + MachineDB.load_errors.size() + ZombieDB.validate().size()),
		"chunks=%d" % chunks.chunks.size(),
		"start_load_ms=%.1f" % start_load_ms,
		"buildings=%d" % buildings,
		"loot_containers=%d" % containers,
		"nav_on_map=%s" % nav_ok,
		"zombies=%d" % spawner.active_count(),
		"player_on_floor=%s" % player.is_on_floor(),
		"biome=%s" % biome_name_at(player.global_position),
		"build=%s" % build_result,
		"factory=%s" % factory_result,
		"raid=%s" % raid_result,
		"art=%s" % art_result,
		"progress=%s" % progress_result,
		"input=%s" % input_result,
		"lang=%s" % lang_result,
		"world=%s" % world_result,
		"facility=%s" % facility_result,
		"places=%s" % places_result,
		"scientists=%s" % scientists_result,
		"animals=%s" % animals_result,
		"vehicles=%s" % vehicles_result,
		"metro=%s" % metro_result,
		"lamps=%s" % lamps_result,
		"grass=%s" % grass_result,
		"music=%s" % music_result,
		"survivors=%s" % survivors_result,
		"buildings_look=%s" % buildings_result,
		"endgame=%s" % endgame_result,
		"farm=%s" % farm_result,
		"power=%s" % power_result,
		"audio=%s" % ("OK(%d sounds)" % Sfx.cfg.get("sounds", {}).size() if Sfx.validate().is_empty() else "FAIL(%s)" % ", ".join(Sfx.validate())),
		"native=%s" % NativeStatus.describe(),
		"dev=%s" % ("on" if DevMode.enabled() else "off"),  # 시험용 기능(F7 등). 출시 실행은 off, -- --dev면 on
		"fps=%d" % Engine.get_frames_per_second(),
	]
	var ok: bool = player.is_on_floor() and ItemDB.get_all_ids().size() > 0 \
		and ItemDB.load_errors.is_empty() and CraftingDB.load_errors.is_empty() and LootDB.load_errors.is_empty() \
		and StructureDB.load_errors.is_empty() and build_result.begins_with("OK") \
		and MachineDB.load_errors.is_empty() and factory_result.begins_with("OK") and raid_result.begins_with("OK") and Sfx.validate().is_empty() and art_result.begins_with("OK") and progress_result.begins_with("OK") and input_result.begins_with("OK") and lang_result.begins_with("OK") and world_result.begins_with("OK") and facility_result.begins_with("OK") and places_result.begins_with("OK") and scientists_result.begins_with("OK") and animals_result.begins_with("OK") and vehicles_result.begins_with("OK") and metro_result.begins_with("OK") and lamps_result.begins_with("OK") and grass_result.begins_with("OK") and music_result.begins_with("OK") and survivors_result.begins_with("OK") and buildings_result.begins_with("OK") and endgame_result.begins_with("OK") and farm_result.begins_with("OK") and power_result.begins_with("OK") \
		and chunks.chunks.size() >= 9 and nav_ok and spawner.active_count() > 0 and buildings > 0
	lines.append("RESULT=%s" % ("PASS" if ok else "FAIL"))
	var text := "\n".join(lines)
	print("SELFCHECK\n" + text)
	var f := FileAccess.open("user://selfcheck.txt", FileAccess.WRITE)
	if f != null:
		f.store_string(text + "\n")
		f.close()
	Sfx.quit_game(0 if ok else 1)


## 자체 점검용 건축: 플레이어 주변 땅에 토대→벽을 짓고, 토대를 철거해 벽이 함께 무너지는지 본 뒤 모두 지운다.
func _selfcheck_build() -> String:
	var bs: BuildingSystem = get_node_or_null("BuildingSystem")
	if bs == null:
		return "FAIL(no BuildingSystem)"
	var space := get_world_3d().direct_space_state
	var base := player.global_position
	var last_reason := "no spot"
	for off: Vector3 in [Vector3(0, 0, 6), Vector3(6, 0, 0), Vector3(-6, 0, 0), Vector3(0, 0, -6), Vector3(8, 0, 8), Vector3(-8, 0, -8)]:
		var p := base + off
		var q := PhysicsRayQueryParameters3D.create(Vector3(p.x, 80, p.z), Vector3(p.x, -80, p.z), 1)
		var hit := space.intersect_ray(q)
		if hit.is_empty():
			continue
		var ev := bs.placer.evaluate("foundation", hit, base, 0.0)
		if not ev["ok"]:
			last_reason = String(ev["reason"])
			continue
		var f := bs.place("foundation", ev["xform"], ev["depth"])
		var aim := {"collider": f, "position": f.global_position + Vector3(0, 0.1, -1.3), "normal": Vector3.UP}
		var ew := bs.placer.evaluate("wall", aim, f.global_position + Vector3(0, 1.6, 8), 0.0)
		if not ew["ok"]:
			bs.clear_all()
			return "FAIL(wall: %s)" % ew["reason"]
		bs.place("wall", ew["xform"], ew["depth"])
		var placed := bs.pieces.size()
		var collapsed := bs.destroy(f)
		bs.clear_all()
		if collapsed < 1:
			return "FAIL(no collapse)"
		return "OK(placed %d, collapsed %d)" % [placed, collapsed]
	return "FAIL(%s)" % last_reason


## 자체 점검용 자동화: 발전기·채굴기·보관함을 놓고 컨베이어로 이어 60초 분량을 계산한 뒤 모두 지운다.
## 습격: 웨이브 생성(습격 좀비), 보스 등장, 자폭꾼 폭발을 확인하고 정리한다.
func _selfcheck_raid() -> String:
	var rd: RaidDirector = get_node_or_null("RaidDirector")
	if rd == null:
		return "FAIL(no RaidDirector)"
	var errs := RaidDirector.validate(rd.cfg)
	errs.append_array(ZombieDB.validate())
	if not errs.is_empty():
		return "FAIL(data: %s)" % ", ".join(errs)
	var was_enabled := rd.enabled
	rd.enabled = false
	rd.start_raid_now()
	rd.boss_pending = 1
	var n := rd.spawn_wave()
	var hunters := rd.alive_raiders()
	var boss := get_tree().get_first_node_in_group(Zombie.BOSS_GROUP) as Zombie
	var boss_ok := boss != null and boss.figure.has_model() and boss.hunting and boss.skills.enabled
	var p := player.global_position + Vector3(0, 0, -30)
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(p.x, 80, p.z), Vector3(p.x, -80, p.z), 1))
	var bloater_ok := false
	if not hit.is_empty():
		var b := spawner.spawn("bloater", hit["position"] + Vector3.UP * 0.05)
		b.explode()
		bloater_ok = b.exploded and b.is_dead()
		b.deactivate()
	for z in spawner.get_active():
		if z.hunting:
			z.deactivate()
	rd.end_raid("timeout")
	rd.raid_day = 0
	rd.last_result = ""
	rd.enabled = was_enabled
	if n <= 0 or hunters != n:
		return "FAIL(wave %d, hunters %d)" % [n, hunters]
	if not bloater_ok:
		return "FAIL(bloater)"
	if not boss_ok:
		return "FAIL(boss)"
	return "OK(wave %d, boss, bloater exploded)" % n


func _selfcheck_factory() -> String:
	var bs: BuildingSystem = get_node_or_null("BuildingSystem")
	var fs: FactorySystem = get_node_or_null("FactorySystem")
	if bs == null or fs == null:
		return "FAIL(no FactorySystem)"
	var space := get_world_3d().direct_space_state
	var placed: Dictionary = {}
	for type: String in ["generator", "drill", "storage"]:
		for off: Vector3 in [Vector3(-6, 0, 6), Vector3(-3, 0, 6), Vector3(0, 0, 6), Vector3(3, 0, 6), Vector3(6, 0, 6), Vector3(-6, 0, 9), Vector3(-3, 0, 9), Vector3(0, 0, 9), Vector3(3, 0, 9), Vector3(6, 0, 9)]:
			var p := player.global_position + off
			var hit := space.intersect_ray(PhysicsRayQueryParameters3D.create(Vector3(p.x, 80, p.z), Vector3(p.x, -80, p.z), 1))
			if hit.is_empty():
				continue
			var ev := bs.placer.evaluate(type, hit, player.global_position, 0.0)
			if ev["ok"]:
				placed[type] = bs.place(type, ev["xform"], ev["depth"], "", 0, ev["grounded"])
				break
		if not placed.has(type):
			bs.clear_all()
			return "FAIL(%s 놓을 곳 없음)" % type
	var gen: StructurePiece = placed["generator"]
	var drill: StructurePiece = placed["drill"]
	var store: StructurePiece = placed["storage"]
	var gm := fs.sim.get_machine(gen.piece_id)
	var dm := fs.sim.get_machine(drill.piece_id)
	var sm := fs.sim.get_machine(store.piece_id)
	if gm == null or dm == null or sm == null:
		bs.clear_all()
		return "FAIL(not registered)"
	fs.sim.add_link(drill.piece_id, store.piece_id, 3.0)
	fs.sim.insert(gm, "wood", 5)
	# 발전기와 채굴기가 멀면 전선주 없이는 연결 안 되므로 같은 망인지도 본다
	var same_net := fs.sim.network_of(gm) == fs.sim.network_of(dm)
	for i in 600:
		fs.sim.tick(0.1, 1.0)
	var stone := int(sm.inputs.get("stone", 0))
	bs.clear_all()
	var left := fs.sim.machines.size()
	if not same_net:
		return "FAIL(전력망 분리)"
	if stone < 5 or left != 0:
		return "FAIL(stone %d, left %d)" % [stone, left]
	return "OK(stone %d in 60s)" % stone
