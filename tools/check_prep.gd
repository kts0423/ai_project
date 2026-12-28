## 미리 만든 에셋(assets/models/drop·outer·power·farm·gunparts, assets/prep, assets/textures/signs)이 게임 방식으로 읽히는지 확인한다(개발용).
## 실행: godot --headless --path . res://tools/check_prep.tscn
extends Node

const DIRS := {"res://assets/models/drop/": 2000, "res://assets/models/outer/": 1700, "res://assets/models/power/": 1700, "res://assets/models/farm/": 2100, "res://assets/models/gunparts/": 1500, "res://assets/prep/held/": 2200}
var bad := 0


func _ready() -> void:
	var looks := {}
	var count := 0
	for d: String in DIRS:
		for f in ResourceLoader.list_directory(d):
			if not f.ends_with(".res"):
				continue
			count += 1
			var m := load(d + f) as ArrayMesh
			var tris := 0
			var lods := 0
			for i in m.get_surface_count():
				var mat := m.surface_get_material(i) as StandardMaterial3D
				_ok(mat != null and mat.albedo_texture != null, f + " 재질 그림")
				_ok(mat != null and mat.resource_path.begins_with("res://assets/materials/"), f + " 함께 쓰는 재질")
				if mat != null:
					looks[mat.resource_path] = true
				tris += m.surface_get_array_index_len(i) / 3
				lods += (RenderingServer.mesh_get_surface(m.get_rid(), i).get("lods", []) as Array).size()
			_ok(tris < int(DIRS[d]), "%s 삼각형 %d" % [f, tris])
			_ok(m.get_surface_count() <= 4, "%s 면 %d" % [f, m.get_surface_count()])
			_ok(lods > 0 or tris < 200, "%s 거리별 단계 %d" % [f, lods])
			if d.contains("models"):  # models.json parts의 {"mesh": …}와 같은 길
				var path := (d + f).trim_prefix("res://assets/models/").get_basename()
				var parts: Array = ModelLibrary.build({"parts": [{"mesh": path}]})
				_ok(parts.size() == 1, f + " ModelLibrary.build")
	# 문짝이 문틀에 맞는지: 닫았을 때 두 짝이 만나고, 폭이 구멍을 넘지 않는다
	for g: Array in [["wood", 2.38], ["stone", 2.18]]:
		var l := (load("res://assets/models/outer/gate_%s_left.res" % g[0]) as Mesh).get_aabb()
		var r := (load("res://assets/models/outer/gate_%s_right.res" % g[0]) as Mesh).get_aabb()
		_ok(absf(-g[1] + minf(l.end.x, 2.36) - (g[1] + r.position.x)) < 0.08, "대문 %s 가운데 틈" % g[0])
	# 단계가 있는 작물은 자랄수록 커지고, 석궁은 놓은 활과 당긴 활의 시위 자리가 다르다
	for c: String in ["corn", "tomato", "carrot", "cabbage"]:
		var young := (load("res://assets/models/farm/%s_grown.res" % c) as Mesh).get_aabb().size
		_ok((load("res://assets/models/farm/%s_ripe.res" % c) as Mesh).get_aabb().size.y > young.y, c + " 자란 크기")
	_ok((load("res://assets/models/gunparts/crossbow_bow_8.res") as Mesh).get_aabb().end.z > (load("res://assets/models/gunparts/crossbow_bow_0.res") as Mesh).get_aabb().end.z + 0.2, "석궁 시위 당김")
	var snd := 0
	for f in DirAccess.get_files_at("res://assets/prep/sfx/"):
		if f.ends_with(".wav"):
			snd += 1
			var s := load("res://assets/prep/sfx/" + f) as AudioStreamWAV
			_ok(s != null and (s.loop_mode == AudioStreamWAV.LOOP_FORWARD) == f.contains("_loop"), f + " 반복 설정")
	var icons := 0
	for k: Array in [["items", 64], ["pieces", 96]]:
		for f in DirAccess.get_files_at("res://assets/prep/icons/%s/" % k[0]):
			if f.ends_with(".png"):
				icons += 1
				var r: Resource = load("res://assets/prep/icons/%s/%s" % [k[0], f])
				var img: Image = r if r is Image else (r as Texture2D).get_image()
				_ok((r is Image) == (k[0] == "items"), f + " 가져오기 방식")
				_ok(img.get_width() == k[1], f + " 크기")
				if img.is_compressed():
					img.decompress()
				var full := 0
				for y in img.get_height():
					for x in img.get_width():
						full += int(img.get_pixel(x, y).a > 0.5)
				_ok(full > img.get_width() * img.get_height() * 0.08, "%s 채움 %d" % [f, full])
	print("모델 %d, 재질 %d, 소리 %d, 아이콘 %d, 문제 %d" % [count, looks.size(), snd, icons, bad])
	get_tree().quit(1 if bad > 0 else 0)


func _ok(cond: bool, what: String) -> void:
	if not cond:
		bad += 1
		print("  문제: ", what)
