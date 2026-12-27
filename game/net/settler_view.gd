## 손님의 화면에 보이는 기지 사람(방장의 SettlerBody). 하는 일과 손에 든 것은 방장이 알려 준 대로.
class_name SettlerView
extends PersonView

const TOOLS := ["", "stone_axe", "stone_pickaxe", "hammer", "pistol"]
const FAR := 70.0

var puppet: FoePuppet = null
var key := ""  ## 기지 사람의 이름표(Settler.key)
var outpost := false
var sys: SettlerSystem:
	get: return SettlerSystem.find(get_tree()) if is_inside_tree() else null
## 방장이 알려 준 상태. 막 떠난 사람이면 null
var who: Settler:
	get: return sys.by_key(key) if sys != null else null
var _pose := ""
var _phase := 0.0
var _box: MeshInstance3D


func _ready() -> void:
	super()
	_label.visible = false
	_box = SettlerBody.carry_box()
	add_child(_box)
	var touch := SettlerTouch.new(self)
	touch.position.y = 0.9
	add_child(touch)


func is_active() -> bool:
	return who != null


func offers() -> Array:
	return who.offers()


func panel_info(inv: Inventory) -> Dictionary:
	return who.panel_info(get_tree(), inv)


func get_interaction_prompt() -> String:
	return who.prompt(sys) if who != null else ""


func interact(player: Node) -> void:
	if who != null:
		GameCommands.people.request_settler(player, self)


func _physics_process(delta: float) -> void:
	if puppet != null:
		puppet.follow(delta)


func show_act(_kind: int) -> void:
	pass


## look = SettlerBody.ANIMS의 몇 번째 동작인지, lean = 손에 든 것.
func show_as(look: int, lean: int, pace: float, delta: float) -> void:
	if _anim == null:
		return
	var names: Array = SettlerBody.ANIMS.keys()
	var pose: String = names[clampi(look, 0, names.size() - 1)]
	if pose == "lie":  # 몸의 위가 침대 길이, 앞이 하늘(SettlerBody._place_visual)
		var b := Basis(Vector3.UP, rotation.y)
		global_basis = Basis(b.x, b.z, -b.y)
	_show_hand(TOOLS[clampi(lean, 0, TOOLS.size() - 1)])
	_box.visible = pose == "carry"
	if pose != _pose:
		_pose = pose
		_anim.speed_scale = 1.0
		_anim.play(SettlerBody.ANIMS[pose], 0.2)
	elif not _anim.is_playing() and pose != "death":
		_anim.play(SettlerBody.ANIMS[pose], 0.2)
	if pose in ["walk", "carry"]:
		_anim.speed_scale = clampf(pace / float(SettlerDB.cfg()["walk_ref"]), 0.6, 1.6)
	elif pose == "run":
		_anim.speed_scale = clampf(pace / float(SettlerDB.cfg()["run_ref"]), 0.7, 1.4)
	_dt += delta
	_tick += 1
	var cam := get_viewport().get_camera_3d()
	var far := cam.global_position.distance_to(global_position) if cam != null else 0.0
	if far > FAR or _tick % (1 if far < 18.0 else (2 if far < 40.0 else 4)) != 0:
		return
	_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_ON if far < SHADOW_DISTANCE else GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_anim.advance(_dt)
	_dt = 0.0
	if not SettlerBody.HIT_AT.has(pose):
		_phase = 0.0
		return
	var now := _anim.current_animation_position / maxf(_anim.current_animation_length, 0.01)
	if _phase < SettlerBody.HIT_AT[pose] and now >= SettlerBody.HIT_AT[pose]:
		SettlerBody.beat_fx(global_transform, TOOLS[clampi(lean, 0, TOOLS.size() - 1)])
	_phase = now
