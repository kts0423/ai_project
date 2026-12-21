extends Node
## 헤드리스 점검: 효과음·배경음악 합성 결과(무음/클리핑 여부). 인자로 폴더를 주면 wav로 저장.
## 실행: godot --headless --path . res://tests/sound_test.tscn [-- <폴더>]

var t := 0.0
var errors: Array[String] = []


func _stats(w: AudioStreamWAV) -> Array:
	var d := w.data
	var n := d.size() / 2
	var peak := 0
	var clip := 0
	for i in range(0, n, 3):
		var v := absi(d.decode_s16(i * 2))
		peak = maxi(peak, v)
		if v >= 32000:
			clip += 1
	return [peak, clip, n]


func _process(delta: float) -> void:
	t += delta
	if Sound.tracks.size() < 2 and t < 20.0:
		return
	var args := OS.get_cmdline_user_args()
	var all := Sound.sfx.duplicate()
	for k in Sound.tracks:
		all["bgm_" + k] = Sound.tracks[k]
	for k in all:
		var st := _stats(all[k])
		print("%s peak %d clip %d len %.2fs" % [k, st[0], st[1], st[2] / float(Sound.RATE)])
		if st[0] < 3000:
			errors.append(k + " 너무 작음")
		if st[1] > 0:
			errors.append(k + " 클리핑")
		if args.size() > 0:
			all[k].save_to_wav(args[0].path_join(k + ".wav"))
	Sound.play("coin")
	Sound.music("battle")
	print("RESULT OK" if errors.is_empty() and Sound.tracks.size() == 2 else "RESULT FAIL %s" % str(errors))
	get_tree().quit()
