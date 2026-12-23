## 환경음 갱신에 드는 시간(개발용): 실제 섬에서 매 프레임 드는 평균·최대(µs)를 적는다.
extends Node


func _ready() -> void:
	SaveSystem.pending_new_game = true
	SaveSystem.pending_seed = 1
	var world: Node3D = load("res://game/world/open_world.tscn").instantiate()
	add_child(world)
	await get_tree().create_timer(2.0).timeout
	var all: Array[float] = []
	for i in 2000:
		var t := Time.get_ticks_usec()
		Sfx.ambience.update(1.0 / 60.0)
		all.append(Time.get_ticks_usec() - t)
	all.sort()
	print("환경음 갱신 평균 %.1fµs 중앙 %.0f 느린 1%% %.0f 최대 %.0f" % [all.reduce(func(a: float, b: float) -> float: return a + b, 0.0) / all.size(), all[1000], all[1980], all[1999]])
	Sfx.quit_game(0)
