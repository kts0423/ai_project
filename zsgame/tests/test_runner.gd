## 자동 테스트 실행기.
## 실행: godot --headless --fixed-fps 60 --path . res://tests/test_runner.tscn [-- --filter=이름] [--shard=1/3]
## --shard=i/n: 시험 파일을 n묶음으로 나눠 i번째만 실행(CI에서 나눠 돌리기). 저장 폴더가 겹치지 않게 XDG_DATA_HOME을 따로 준다.
## 종료 코드 0 = 전부 통과, 1 = 실패 있음, 2 = 시간 초과.
extends Node

const TEST_DIR := "res://tests/"
## 실제 경과 시간 기준 제한. --fixed-fps에서는 프레임이 실제보다 훨씬 빨리 돌아
## 게임 시간 타이머를 쓰면 몇 초 만에 "시간 초과"가 나므로 실제 시계로 잰다.
const TIMEOUT_MSEC := 900000

var _t0 := 0
var _timed_out := false


func _ready() -> void:
	_t0 = Time.get_ticks_msec()
	process_mode = Node.PROCESS_MODE_ALWAYS
	_run.call_deferred()


func _process(_delta: float) -> void:
	if not _timed_out and Time.get_ticks_msec() - _t0 > TIMEOUT_MSEC:
		_timed_out = true
		printerr("[테스트] 시간 초과")
		get_tree().quit(2)


func _run() -> void:
	var filter := ""
	var shard := PackedFloat64Array([1, 1])
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--filter="):
			filter = arg.substr(9)
		elif arg.begins_with("--shard="):
			shard = arg.substr(8).split_floats("/")
			if shard.size() != 2 or shard[1] < 1 or shard[0] < 1 or shard[0] > shard[1]:
				printerr("[테스트] --shard는 1/3처럼 씁니다: %s" % arg)
				get_tree().quit(1)
				return
	var files: Array[String] = []
	for f in DirAccess.get_files_at(TEST_DIR):
		if f.begins_with("test_") and f.ends_with(".gd") and f != "test_runner.gd" and f != "test_case.gd":
			files.append(f)
	files.sort()
	if int(shard[1]) > 1:
		var part: Array[String] = []
		for i in files.size():
			if i % int(shard[1]) == int(shard[0]) - 1:
				part.append(files[i])
		files = part
	var total := 0
	var failed := 0
	var all_failures: PackedStringArray = []
	var started := Time.get_ticks_msec()
	var errors := ScriptErrorCounter.new()
	OS.add_logger(errors)
	for f in files:
		var script: GDScript = load(TEST_DIR + f)
		# 문법 오류가 있는 파일은 null이 아니어도 인스턴스를 만들 수 없다(조용히 0개로 넘어가지 않게)
		if script == null or not script.can_instantiate():
			all_failures.append("%s: 스크립트 로드 실패" % f)
			failed += 1
			total += 1
			continue
		var methods: Array[String] = []
		for m in script.get_script_method_list():
			var mname: String = m["name"]
			if mname.begins_with("test_") and not methods.has(mname):
				if filter.is_empty() or mname.contains(filter) or f.contains(filter):
					methods.append(mname)
		for mname in methods:
			# 시간·날씨를 고정해 테스트가 우연에 흔들리지 않게 한다(필요한 테스트가 직접 바꿈)
			WorldTime.reset(4242)
			ScientistSystem.allowed = false  # 총 쏘는 과학자는 그 시험에서만 켠다
			AnimalSystem.allowed = false  # 돌아다니는 동물도 마찬가지
			WorldTime.force_weather("clear")
			WorldTime.set_hour(12.0)
			WorldTime.time_scale = 0.0
			Settings.reset_to_defaults()
			var tc: TestCase = script.new()
			add_child(tc)
			tc._current = "%s::%s" % [f.get_basename(), mname]
			var err0 := errors.count()
			# 소리 시험이 아니면 엔진의 소리 섞기를 멈춘다(AudioServer.lock = 소리 스레드가 섞기 전에 기다림).
			# Godot 4.7.2 소리 스레드가 헤드리스의 아주 빠른 프레임에서 가끔 강제 종료됐다(test_structure_nav 15번 중 3번,
			# 백트레이스는 소리 스레드의 재생 버스 정보 복사). 멈춘 채로는 10번 모두 정상. 게임 실행에는 영향 없음.
			var mute_mix := not f.begins_with("test_audio")
			if mute_mix:
				AudioServer.lock()
			await tc.before_each()
			await tc.call(mname)
			await tc.after_each()
			if mute_mix:
				AudioServer.unlock()
			total += 1
			if errors.count() > err0:
				tc._failures.append("%s: 실행 중 스크립트 오류 %d건 (마지막: %s)" % [tc._current, errors.count() - err0, errors.last_message])
			if tc._failures.is_empty():
				print("  통과  %s" % tc._current)
			else:
				failed += 1
				print("  실패  %s" % tc._current)
				for msg in tc._failures:
					print("        - " + msg)
				all_failures.append_array(tc._failures)
			tc.queue_free()
			await get_tree().process_frame
	var secs := (Time.get_ticks_msec() - started) / 1000.0
	print("")
	print("[테스트] 총 %d개, 통과 %d개, 실패 %d개 (%.1f초)" % [total, total - failed, failed, secs])
	OS.remove_logger(errors)
	# 재생 중 소리를 정리하고 끝낸다(바로 quit하면 종료 시 누수 경고가 뜬다).
	Sfx.quit_game(0 if failed == 0 and total > 0 else 1)
