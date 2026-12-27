extends TestCase
## 코드 모양: 파일 하나가 다시 너무 커지지 않는지, 상태 변경 요청 묶음이 노드 경로를 가지는지.

const MAX_LINES := 1000


func test_no_game_file_grows_past_the_limit() -> void:
	var seen := 0
	var stack: Array[String] = ["res://game"]
	while not stack.is_empty():
		var dir: String = stack.pop_back()
		for sub in DirAccess.get_directories_at(dir):
			stack.append(dir.path_join(sub))
		for file in DirAccess.get_files_at(dir):
			if file.ends_with(".gd"):
				seen += 1
				var lines := FileAccess.get_file_as_string(dir.path_join(file)).count("\n")
				assert_true(lines <= MAX_LINES, "%s %d줄" % [file, lines])
	assert_gt(seen, 100, "게임 코드 파일을 찾음")


## 여러 사람이 있는 월드: 사람은 Players로만 찾고, 알림과 소리는 그 사람을 거쳐 보낸다(v0.93).
func test_no_game_code_assumes_a_single_player() -> void:
	var banned := {
		'get_first_node_in_group("player")': [],
		"EventBus.notification.emit": ["players.gd", "player.gd", "save_system.gd"],
		"Sfx.play_ui": ["players.gd", "player.gd"],
	}
	var stack: Array[String] = ["res://game"]
	while not stack.is_empty():
		var dir: String = stack.pop_back()
		for sub in DirAccess.get_directories_at(dir):
			stack.append(dir.path_join(sub))
		if dir.ends_with("/ui"):  # 화면은 이 컴퓨터의 사람 것
			continue
		for file in DirAccess.get_files_at(dir):
			if file.ends_with(".gd"):
				var code := FileAccess.get_file_as_string(dir.path_join(file))
				for word: String in banned:
					assert_true(file in banned[word] or not code.contains(word), "%s: %s" % [file, word])


func test_command_groups_are_reachable_by_path() -> void:
	assert_eq(GameCommands.get_child_count(), 10)
	for group in GameCommands.get_children():
		assert_true(group is CommandGroup, group.name)
		assert_eq(get_node_or_null("/root/GameCommands/" + String(group.name)), group)
