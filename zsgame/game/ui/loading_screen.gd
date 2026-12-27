## 월드로 들어가는 화면: 장면을 뒤에서 읽고, 둘레 땅이 다 올라올 때까지 덮어 둔 뒤 천천히 걷힌다.
## 덮여 있는 동안 게임은 멈춰 있어 안 보이는 사이에 다치지 않는다.
class_name LoadingScreen
extends CanvasLayer

const WORLD_SCENE := "res://game/world/open_world.tscn"
const GROUP := "loading_screen"
const SETTLE_FRAMES := 240  # 둘레 땅을 기다리는 한도(프레임)
const FADE_SEC := 0.5
const TIPS := [
	"나무와 돌은 반짝이는 약점을 때리면 더 빨리 캘 수 있습니다.",
	"배낭이 가득 차면 보관함의 '나눠 넣기'로 둘레 보관함에 한 번에 정리하세요.",
	"소리는 좀비를 부릅니다. 조용히 다니려면 {crouch} 키로 웅크리세요.",
	"건축물은 망치로 강화하고 고칠 수 있습니다.",
	"침대에서 자면 밤이 지나가고, 쓰러졌을 때 그 자리에서 다시 일어납니다.",
	"출혈은 붕대로 바로 멎습니다. 천 조각 두 개면 만들 수 있습니다.",
	"산불 감시탑과 등대의 쌍안경으로 둘러보면 볼거리가 지도에 표시됩니다.",
	"버려진 차는 엔진 부품과 타이어, 배터리를 구하면 고쳐서 탈 수 있습니다.",
	"동굴은 깊을수록 광석이 많지만 더 위험합니다. 손전등을 챙기세요.",
	"먼 곳에 천막과 깃발을 세우면 전진 기지가 되어 그곳에서도 일어날 수 있습니다.",
]

var _root := Control.new()
var _bar := ProgressBar.new()
var _step := Label.new()


## 시작 메뉴·일시정지 메뉴에서 월드로. 무엇을 열지는 SaveSystem.pending_* 가 정한다.
static func enter_world(tree: SceneTree) -> LoadingScreen:
	var s := LoadingScreen.new()
	tree.root.add_child.call_deferred(s)
	return s


static func is_up(tree: SceneTree) -> bool:
	return tree.get_first_node_in_group(GROUP) != null


func _init() -> void:
	name = "LoadingScreen"
	layer = 100
	process_mode = Node.PROCESS_MODE_ALWAYS
	add_to_group(GROUP)
	_root.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	_root.mouse_filter = Control.MOUSE_FILTER_STOP
	add_child(_root)
	_root.add_child(MenuBackdrop.new())
	var vb := VBoxContainer.new()
	vb.set_anchors_and_offsets_preset(Control.PRESET_BOTTOM_WIDE)
	vb.grow_vertical = Control.GROW_DIRECTION_BEGIN
	vb.offset_left = 64
	vb.offset_right = -64
	vb.offset_bottom = -44
	vb.add_theme_constant_override("separation", 10)
	_root.add_child(vb)
	var tip := Label.new()
	tip.text = InputSetup.fill_keys(L.t(TIPS[randi() % TIPS.size()]))
	tip.autowrap_mode = TextServer.AUTOWRAP_WORD_SMART
	tip.add_theme_font_size_override("font_size", 19)
	vb.add_child(tip)
	_step.add_theme_color_override("font_color", UiTheme.SOFT)
	vb.add_child(_step)
	_bar.max_value = 1.0
	_bar.show_percentage = false
	_bar.custom_minimum_size.y = 5
	vb.add_child(_bar)


func _ready() -> void:
	_run()


func _input(_event: InputEvent) -> void:
	get_viewport().set_input_as_handled()  # 덮여 있는 동안의 클릭·키가 게임에 가지 않게


func _show_step(text: String, ratio: float) -> void:
	_step.text = text
	_bar.value = ratio


func _run() -> void:
	var tree := get_tree()
	_show_step(L.t("불러오는 중…"), 0.02)
	await _drawn()
	ResourceLoader.load_threaded_request(WORLD_SCENE)
	var progress: Array = [0.0]
	while ResourceLoader.load_threaded_get_status(WORLD_SCENE, progress) == ResourceLoader.THREAD_LOAD_IN_PROGRESS:
		_bar.value = maxf(_bar.value, 0.4 * float(progress[0]))
		await tree.process_frame
	var world := ResourceLoader.load_threaded_get(WORLD_SCENE) as PackedScene
	_show_step(L.t("함께 할 섬을 펼치는 중…") if not SaveSystem.pending_island.is_empty() else L.t("저장한 섬을 펼치는 중…") if not SaveSystem.pending_load_slot.is_empty() else L.t("섬을 만드는 중…"), 0.45)
	await _drawn()  # 월드를 만드는 동안은 화면이 멈추므로 글을 먼저 그려 둔다
	tree.paused = false
	tree.change_scene_to_packed(world)
	for i in 3:  # 장면이 바뀌고, 미뤄 둔 저장 불러오기까지
		await tree.process_frame
	await _settle(tree)
	_show_step("", 1.0)
	tree.paused = false
	var tw := create_tween()
	tw.tween_property(_root, "modulate:a", 0.0, FADE_SEC)
	set_process_input(false)
	remove_from_group(GROUP)
	Net.world_ready()
	_root.mouse_filter = Control.MOUSE_FILTER_IGNORE
	await tw.finished
	queue_free()


## 둘레 땅(시야 거리 안)이 다 올라올 때까지 게임을 멈추고 기다린다. 오래 걸리면 그냥 연다.
func _settle(tree: SceneTree) -> void:
	var cm := tree.get_first_node_in_group("chunk_manager") as ChunkManager
	if cm == null:
		return
	_show_step(L.t("둘레를 살피는 중…"), 0.6)
	var mode := cm.process_mode
	cm.process_mode = Node.PROCESS_MODE_ALWAYS
	tree.paused = true
	var want := cm.wanted_chunks(Players.me().global_position)
	for i in SETTLE_FRAMES:
		var have := 0
		for c in want:
			have += int(cm.chunks.has(c))
		_bar.value = 0.6 + 0.4 * have / maxf(1.0, want.size())
		if have == want.size():
			break
		await tree.physics_frame
	cm.process_mode = mode


func _drawn() -> void:
	await get_tree().process_frame
	if DisplayServer.get_name() != "headless" and RenderingServer.render_loop_enabled:
		await RenderingServer.frame_post_draw
