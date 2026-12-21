## 음악 재생 확인(개발용, 게임에 포함 안 됨): 엔진이 실제로 섞은 소리를 Music 버스에서 녹음해 WAV로 남긴다.
## 실행: godot --path . res://tools/record_music.tscn -- --out=/경로
## 1) menu.wav: 시작 메뉴 곡 처음 6초(Music autoload, 서서히 커짐 포함)
## 2) raid_seam.wav: 습격 곡 끝 2초 전부터 4초(반복 이음매를 엔진이 매끄럽게 잇는지)
extends Node

var out_dir := "user://music_rec"


func _ready() -> void:
	for arg in OS.get_cmdline_user_args():
		if arg.begins_with("--out="):
			out_dir = arg.substr(6)
	DirAccess.make_dir_recursive_absolute(out_dir)
	var bus := AudioServer.get_bus_index("Music")
	var rec := AudioEffectRecord.new()
	AudioServer.add_bus_effect(bus, rec)
	Settings.set_value("music_volume", 1.0)
	print("MIX_RATE ", AudioServer.get_mix_rate(), " DRIVER ", AudioServer.get_driver_name() if AudioServer.has_method("get_driver_name") else "?")
	rec.set_recording_active(true)
	Music.enter_menu()
	await _wait(6.0)
	rec.set_recording_active(false)
	rec.get_recording().save_to_wav(out_dir + "/menu.wav")
	Music.enabled = false
	Music.shutdown()
	var p := AudioStreamPlayer.new()
	p.bus = "Music"
	p.stream = Music._streams["raid_pulse"]
	add_child(p)
	var length: float = p.stream.get_length()
	rec.set_recording_active(true)
	p.play(length - 2.0)
	await _wait(4.0)
	rec.set_recording_active(false)
	p.stop()
	rec.get_recording().save_to_wav(out_dir + "/raid_seam.wav")
	print("RAID_LENGTH ", length)
	print("RECORD_DONE ", ProjectSettings.globalize_path(out_dir))
	Sfx.quit_game(0)


func _wait(seconds: float) -> void:
	var until := Time.get_ticks_msec() + int(seconds * 1000.0)
	while Time.get_ticks_msec() < until:
		await get_tree().process_frame
