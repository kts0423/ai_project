## 총에서 따로 움직이는 부분을 떼어 <id>_moving.res(노리쇠·펌프·슬라이드)와 <id>_magazine.res(탄창)로 저장한다. build_held.gd로 총을 다시 만든 뒤에 한 번 돌린다.
## 이어진 덩어리가 통째로 상자 안에 들어 있으면 그 부분으로 본다. 권총 탄창은 손잡이 안이라 원래 모델에 없어 build_gunparts.gd가 만든다.
## 실행: godot --headless --path . -s res://tools/art/split_held.gd
extends SceneTree

const BOXES := {
	"moving": {
		"rifle": [Vector3(-0.012, 0.050, -0.203), Vector3(0.043, 0.0985, -0.074)],
		"sniper_rifle": [Vector3(-0.012, 0.050, -0.203), Vector3(0.043, 0.0985, -0.074)],
		"pistol": [Vector3(-0.018, 0.0410, -0.132), Vector3(0.015, 0.0765, 0.0130)],
		"shotgun": [Vector3(-0.024, 0.022, -0.408), Vector3(0.024, 0.070, -0.242)],
		"smg": [Vector3(0.014, 0.069, -0.090), Vector3(0.048, 0.087, -0.070)],
	},
	"magazine": {
		"rifle": [Vector3(-0.0095, -0.0035, -0.192), Vector3(0.0095, 0.0495, -0.1105)],
		"sniper_rifle": [Vector3(-0.0095, -0.0035, -0.192), Vector3(0.0095, 0.0495, -0.1105)],
		"smg": [Vector3(-0.0145, -0.132, -0.162), Vector3(0.0145, 0.040, -0.102)],
	},
}
const DIR := "res://assets/models/held/%s.res"


func _init() -> void:
	for part: String in BOXES:
		for id: String in BOXES[part]:
			var src: ArrayMesh = ResourceLoader.load(DIR % id, "", ResourceLoader.CACHE_MODE_REPLACE)
			var corners: Array = BOXES[part][id]
			var box := AABB(corners[0], corners[1] - corners[0])
			var still := ArrayMesh.new()
			var moving := ArrayMesh.new()
			for s in src.get_surface_count():
				_split(src, s, box, still, moving)
			if moving.get_surface_count() == 0:
				print(id, " ", part, ": 이미 나뉨")
				continue
			var flags := ResourceSaver.FLAG_COMPRESS
			ResourceSaver.save(moving, DIR % (id + "_" + part), flags)
			ResourceSaver.save(still, DIR % id, flags)
			print(id, " ", part, " ", moving.get_aabb(), " 삼각형 ", moving.get_faces().size() / 3)
	quit()


func _split(src: ArrayMesh, s: int, box: AABB, still: ArrayMesh, moving: ArrayMesh) -> void:
	var a := src.surface_get_arrays(s)
	var at: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
	var ix: PackedInt32Array = a[Mesh.ARRAY_INDEX]
	var up := PackedInt32Array()  # 합쳐 찾기(union-find): 같은 자리의 점은 하나로 본다
	var seen := {}
	up.resize(at.size())
	for i in at.size():
		var k := (at[i] * 5000.0).round()
		if not seen.has(k):
			seen[k] = i
		up[i] = seen[k]
	var root := func(x: int) -> int:
		while up[x] != x:
			up[x] = up[up[x]]
			x = up[x]
		return x
	for t in range(0, ix.size(), 3):
		var r: int = root.call(ix[t])
		up[root.call(ix[t + 1])] = r
		up[root.call(ix[t + 2])] = r
	var outside := {}
	for i in ix:
		if not box.has_point(at[i]):
			outside[root.call(i)] = true
	var keep := PackedInt32Array()
	var move := PackedInt32Array()
	for t in range(0, ix.size(), 3):
		var part := ix.slice(t, t + 3)
		if outside.has(root.call(ix[t])):
			keep.append_array(part)
		else:
			move.append_array(part)
	for e: Array in [[keep, still], [move, moving]]:
		if (e[0] as PackedInt32Array).is_empty():
			continue
		var b := _only(a, e[0])
		(e[1] as ArrayMesh).add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, b)
		(e[1] as ArrayMesh).surface_set_material((e[1] as ArrayMesh).get_surface_count() - 1, src.surface_get_material(s))


## 쓰는 점만 남긴다.
func _only(a: Array, ix: PackedInt32Array) -> Array:
	var new_of := {}
	var order := PackedInt32Array()
	var out_ix := PackedInt32Array()
	for i in ix:
		if not new_of.has(i):
			new_of[i] = order.size()
			order.append(i)
		out_ix.append(new_of[i])
	var out := []
	out.resize(Mesh.ARRAY_MAX)
	var n: int = (a[Mesh.ARRAY_VERTEX] as PackedVector3Array).size()
	for c in Mesh.ARRAY_MAX:
		if a[c] == null or c == Mesh.ARRAY_INDEX:
			continue
		var wide: int = a[c].size() / n
		var to: Variant = a[c].slice(0, 0)
		for i in order:
			to.append_array(a[c].slice(i * wide, (i + 1) * wide))
		out[c] = to
	out[Mesh.ARRAY_INDEX] = out_ix
	return out
