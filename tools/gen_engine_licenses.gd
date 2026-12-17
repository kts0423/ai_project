## Godot 엔진과 엔진에 포함된 서드파티 구성요소의 라이선스 전문을 파일로 뽑는다.
## 실행: godot --headless --script res://tools/gen_engine_licenses.gd -- <출력 파일>
extends SceneTree


func _init() -> void:
	var out := "GODOT_ENGINE_LICENSES.txt"
	var args := OS.get_cmdline_user_args()
	if args.size() > 0:
		out = args[0]
	var t := "Godot Engine %s\n\n" % Engine.get_version_info()["string"]
	t += Engine.get_license_text() + "\n\n"
	t += "==== Third-party components ====\n\n"
	for c: Dictionary in Engine.get_copyright_info():
		t += "- %s\n" % c["name"]
		for p: Dictionary in c["parts"]:
			t += "  files: %s\n  license: %s\n" % [", ".join(p["files"]), p["license"]]
			for cr: String in p["copyright"]:
				t += "  (c) %s\n" % cr
		t += "\n"
	t += "\n==== License texts ====\n\n"
	var info := Engine.get_license_info()
	for k: String in info:
		t += "---- %s ----\n%s\n\n" % [k, info[k]]
	var f := FileAccess.open(out, FileAccess.WRITE)
	f.store_string(t)
	f.close()
	print("written ", out, " ", t.length())
	quit()
