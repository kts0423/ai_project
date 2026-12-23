## 미리 만든 석궁과 부착물을 단 총을 1인칭 손에 쥐어 보고 찍는다(개발용, 게임에 포함 안 됨). data/models.json은 고치지 않고 여기서만 끼워 넣는다.
## SPECS는 연결할 때 models.json "held"로 옮길 값이다. 실행: godot --path . res://tools/capture_prep_hands.tscn -- --out=그림.png
extends "res://tools/capture_hands.gd"

const PARTS := "res://assets/models/gunparts/"
const KIT := preload("res://tools/art/build_gunparts.gd")
const CROSSBOW := {
	"hands": {"right": {"pose": "trigger", "at": [0, -0.004, 0.02], "thumb": [0, 1, -0.24]}, "left": {"pose": "support", "at": [0, 0.012, -0.26], "thumb": [0.1, 0.1, -1]}, "magazine": {"at": [0, 0.075, -0.05], "thumb": [0, 0.3, -1]}},
	"view": {"pos": [0.15, -0.2, -0.36], "rot_deg": [2, 3, 0]},
	"aim": {"pos": [0, -0.117, -0.3], "rot_deg": [0, 0, 0]},
}
## 부착물을 단 총을 겨눌 때: 보는 축이 화면 가운데에 온다(자리 높이 + 창 가운데 높이 × 배율)
const EYE := {"sight_reddot": 0.0365, "sight_scope": 0.034}


func _ready() -> void:
	ModelLibrary.held_parts("rifle")
	var held: Dictionary = ModelLibrary.cfg["held"]
	held["crossbow"] = CROSSBOW
	var aimed := CROSSBOW.duplicate(true)
	aimed["view"] = aimed["aim"]
	held["crossbow_aim"] = aimed
	for state: Array in [["crossbow", 2], ["crossbow_aim", 2]]:
		ModelLibrary._variants["held/" + state[0]] = [_part(PARTS + "crossbow_body.res"), _part(PARTS + "crossbow_bow_%d.res" % state[1]),
			_part("res://assets/prep/held/bolt_iron.res", Vector3(0, KIT.RAIL + 0.005, KIT.string_z(1.0) - 0.004))]
	var ids: Array = ["crossbow", "crossbow_aim"]
	for g: Array in [["rifle", "sight_scope"], ["smg", "sight_reddot"], ["pistol", "sight_reddot"], ["shotgun", "sight_reddot"], ["rifle", "sight_reddot"]]:
		var parts: Array = ModelLibrary.held_parts(g[0]).duplicate()
		for p: String in KIT.MOUNTS[g[0]]:
			if p == g[1] or not p.begins_with("sight"):
				var m: Array = KIT.MOUNTS[g[0]][p]
				parts.append(_part(PARTS + p + ".res", Vector3(m[0], m[1], m[2]), m[3]))
		if ResourceLoader.exists(PARTS + "mag_%s.res" % g[0]):
			parts.append(_part(PARTS + "mag_%s.res" % g[0]))
		var mount: Array = KIT.MOUNTS[g[0]][g[1]]
		var spec: Dictionary = (held[g[0]] as Dictionary).duplicate(true)
		for pose_id: String in ["", "_aim"]:
			var id := "%s_%s%s" % [g[0], g[1], pose_id]
			if pose_id == "_aim":
				spec = spec.duplicate(true)
				spec["view"] = {"pos": [0, -(float(mount[1]) + float(EYE[g[1]]) * float(mount[3])), -0.3], "rot_deg": [0, 0, 0]}
			held[id] = spec
			ModelLibrary._variants["held/" + id] = parts
			ids.append(id)
	only = PackedStringArray(ids)
	super()


func _part(path: String, at := Vector3.ZERO, k := 1.0) -> Dictionary:
	return {"mesh": load(path), "xform": Transform3D(Basis.from_scale(Vector3.ONE * k), at), "material": null}
