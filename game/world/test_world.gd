## Phase 1 테스트 월드. 빠른 저장/불러오기 입력과 월드 상태(주운 아이템) 저장을 맡는다.
extends Node3D

const PERSIST_KEY := "world"


func _ready() -> void:
	add_to_group("persist")
	var seen := {}
	for p in get_tree().get_nodes_in_group("pickups"):
		if p.pickup_id.is_empty() or seen.has(p.pickup_id):
			push_error("pickup_id가 비었거나 중복: '%s' (%s)" % [p.pickup_id, p.get_path()])
		seen[p.pickup_id] = true
	if OS.get_cmdline_user_args().has("--selfcheck"):
		_run_selfcheck.call_deferred()


func _unhandled_input(event: InputEvent) -> void:
	if event.is_action_pressed("quick_save"):
		SaveSystem.save_game("quicksave")
	elif event.is_action_pressed("quick_load"):
		SaveSystem.load_game("quicksave")


func get_persist_key() -> String:
	return PERSIST_KEY


func save_state() -> Dictionary:
	var pickups := {}
	for p in get_tree().get_nodes_in_group("pickups"):
		if is_ancestor_of(p):
			pickups[p.pickup_id] = p.quantity
	return {"pickups": pickups}


func load_state(data: Dictionary) -> void:
	var pickups: Variant = data.get("pickups", {})
	if typeof(pickups) != TYPE_DICTIONARY:
		return
	for p in get_tree().get_nodes_in_group("pickups"):
		if is_ancestor_of(p) and pickups.has(p.pickup_id):
			p.set_remaining(int(pickups[p.pickup_id]))


## 내보낸 실행 파일 자체 점검: 게임 -- --selfcheck
## 2초 동안 실제 게임을 돌린 뒤 결과를 출력하고 user://selfcheck.txt에 남긴 다음 종료한다.
func _run_selfcheck() -> void:
	for i in 120:
		await get_tree().physics_frame
	var player := get_node_or_null("Player") as Player
	var lines: PackedStringArray = [
		"engine=%s" % Engine.get_version_info()["string"],
		"renderer=%s/%s" % [RenderingServer.get_current_rendering_method(), RenderingServer.get_current_rendering_driver_name()],
		"gpu=%s" % RenderingServer.get_video_adapter_name(),
		"items=%d" % ItemDB.get_all_ids().size(),
		"item_errors=%d" % ItemDB.load_errors.size(),
		"pickups=%d" % get_tree().get_nodes_in_group("pickups").size(),
		"player_on_floor=%s" % (player != null and player.is_on_floor()),
		"native=%s" % NativeStatus.describe(),
		"fps=%d" % Engine.get_frames_per_second(),
	]
	var ok := player != null and player.is_on_floor() and ItemDB.load_errors.is_empty() and ItemDB.get_all_ids().size() > 0
	lines.append("RESULT=%s" % ("PASS" if ok else "FAIL"))
	var text := "\n".join(lines)
	print("SELFCHECK\n" + text)
	var f := FileAccess.open("user://selfcheck.txt", FileAccess.WRITE)
	if f != null:
		f.store_string(text + "\n")
		f.close()
	get_tree().quit(0 if ok else 1)
