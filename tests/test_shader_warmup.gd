extends TestCase
## 셰이더 미리 준비: 목록의 모양이 실제로 같은 점 형식·재질 조건으로 만들어지는지.


func test_every_look_is_rebuilt_the_same() -> void:
	var looks := ShaderWarmup.looks()
	assert_true(looks.size() > 40, "목록 %d개" % looks.size())
	for look: Dictionary in looks:
		var piece := ShaderWarmup.make(look)
		assert_true(piece != null, "만들 수 있음(셰이더 파일이 있음): %s" % [look])
		if piece == null:
			continue
		var again := ShaderWarmup.looks_of(piece)
		assert_eq(again.size(), 1)
		var want := look.duplicate(true)
		want["form"] = int(look["form"])
		for k: String in want.get("set", {}):
			want["set"][k] = int(want["set"][k])
		assert_eq(JSON.stringify(again[0], "", true), JSON.stringify(want, "", true))
		piece.free()


func test_pieces_leave_after_loading() -> void:
	var w := ShaderWarmup.new()
	add_child(w)
	assert_eq(w.get_child_count(), ShaderWarmup.looks().size())
	await process_frames(ShaderWarmup.FRAMES + 3)
	assert_true(not is_instance_valid(w), "몇 번 그린 뒤 치움")
	assert_eq(ShaderWarmup._kept.size(), ShaderWarmup.looks().size(), "재질은 들고 있음(준비한 셰이더가 버려지지 않게)")
