## 오픈월드: 청크 지형 스트리밍 위에서 플레이한다.
## 시작·불러오기 직후에는 주변 지형을 즉시 만들어 떨어지지 않게 하고, 혹시 지형 아래로 빠지면 다시 올린다.
extends Node3D

@onready var chunks: ChunkManager = $ChunkManager
@onready var player: Player = $Player
@onready var spawner: ZombieSpawner = $ZombieSpawner

var start_load_ms := 0.0
var rescued_count := 0


func _ready() -> void:
	var start := Vector3(0.0, chunks.gen.height(0.0, 0.0) + 0.1, 0.0)
	player.global_position = start
	player.spawn_position = start
	var t0 := Time.get_ticks_usec()
	chunks.load_around_now(start, 1)
	start_load_ms = (Time.get_ticks_usec() - t0) / 1000.0
	EventBus.game_loaded.connect(_on_game_loaded)
	if OS.get_cmdline_user_args().has("--selfcheck"):
		_run_selfcheck.call_deferred()


func _on_game_loaded(_slot: String, ok: bool) -> void:
	if ok:
		chunks.load_around_now(player.global_position, 1)


func _physics_process(_delta: float) -> void:
	var pos := player.global_position
	if not chunks.is_ready_around(pos):
		# 서 있는 칸이 아직 없으면(순간이동·아주 빠른 이동) 그 자리만 바로 만든다
		chunks.load_around_now(pos, 0)
	var ground := chunks.gen.height(pos.x, pos.z)
	if pos.y < ground - 3.0:
		player.global_position = Vector3(pos.x, ground + 0.5, pos.z)
		player.velocity = Vector3.ZERO
		rescued_count += 1


## 지금 위치의 바이옴 이름(HUD 표시용).
func biome_name_at(pos: Vector3) -> String:
	return chunks.gen.biome_name(chunks.gen.biome(pos.x, pos.z))


## 내보낸 실행 파일 자체 점검: 게임 -- --selfcheck
## 최소 4초 돌린 뒤, 길찾기·좀비가 준비되면(최대 20초) 결과를 출력하고 user://selfcheck.txt에 남긴다.
func _run_selfcheck() -> void:
	for i in 240:
		await get_tree().physics_frame
	var t0 := Time.get_ticks_msec()
	var center: TerrainChunk = null
	while Time.get_ticks_msec() - t0 < 20000:
		center = chunks.chunks.get(chunks.gen.chunk_of(player.global_position))
		if center != null and center.is_nav_on_map() and spawner.active_count() > 0:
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
	var lines: PackedStringArray = [
		"engine=%s" % Engine.get_version_info()["string"],
		"scene=open_world",
		"renderer=%s/%s" % [RenderingServer.get_current_rendering_method(), RenderingServer.get_current_rendering_driver_name()],
		"gpu=%s" % RenderingServer.get_video_adapter_name(),
		"items=%d" % ItemDB.get_all_ids().size(),
		"data_errors=%d" % (ItemDB.load_errors.size() + CraftingDB.load_errors.size() + LootDB.load_errors.size() + StructureDB.load_errors.size()),
		"chunks=%d" % chunks.chunks.size(),
		"start_load_ms=%.1f" % start_load_ms,
		"buildings=%d" % buildings,
		"loot_containers=%d" % containers,
		"nav_on_map=%s" % nav_ok,
		"zombies=%d" % spawner.active_count(),
		"player_on_floor=%s" % player.is_on_floor(),
		"biome=%s" % biome_name_at(player.global_position),
		"build=%s" % build_result,
		"native=%s" % NativeStatus.describe(),
		"fps=%d" % Engine.get_frames_per_second(),
	]
	var ok: bool = player.is_on_floor() and ItemDB.get_all_ids().size() > 0 \
		and ItemDB.load_errors.is_empty() and CraftingDB.load_errors.is_empty() and LootDB.load_errors.is_empty() \
		and StructureDB.load_errors.is_empty() and build_result.begins_with("OK") \
		and chunks.chunks.size() >= 9 and nav_ok and spawner.active_count() > 0 and buildings > 0
	lines.append("RESULT=%s" % ("PASS" if ok else "FAIL"))
	var text := "\n".join(lines)
	print("SELFCHECK\n" + text)
	var f := FileAccess.open("user://selfcheck.txt", FileAccess.WRITE)
	if f != null:
		f.store_string(text + "\n")
		f.close()
	get_tree().quit(0 if ok else 1)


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
		var ev := bs.evaluate("foundation", hit, base, 0.0)
		if not ev["ok"]:
			last_reason = String(ev["reason"])
			continue
		var f := bs.place("foundation", ev["xform"], ev["depth"])
		var aim := {"collider": f, "position": f.global_position + Vector3(0, 0.1, -1.3), "normal": Vector3.UP}
		var ew := bs.evaluate("wall", aim, f.global_position + Vector3(0, 1.6, 8), 0.0)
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
