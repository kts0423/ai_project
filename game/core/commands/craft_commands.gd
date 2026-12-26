## 제작·연구·설계도 분석·작업대 단계 요청.
class_name CraftCommands
extends CommandGroup


func finish_learning(player: Node, recipe: String) -> void:
	player.tech.learn(recipe)
	player.tell(L.t("제작법을 배웠습니다: %s") % CraftingDB.get_display_name(recipe))
	player.hear("craft_done")
	player.on_screen(EventBus.blueprint_learned, recipe)


## 작업대에서 물건 하나를 뜯어보고 제작법을 배운다(물건과 고철이 든다).
func request_analyze(player: Node, recipe: String) -> bool:
	if Net.body.asks(player, &"request_analyze", [recipe]):
		return false
	if not _alive(player):
		return false
	if not player.tech.can_learn(recipe):
		player.tell(L.t("이미 아는 제작법입니다: %s") % CraftingDB.get_display_name(recipe))
		return false
	var fs := _factory()
	if fs == null or fs.bench_level(player.global_position) < 1:
		player.tell(L.t("작업대 근처에서 뜯어볼 수 있습니다"))
		return false
	var c := BlueprintDB.analyze_cost(recipe)
	if not _has_all(player, c):
		player.tell(L.t("재료 부족: %s") % lack_text(player, c))
		return false
	_take_all(player, c)
	finish_learning(player, recipe)
	return true


## times번까지 이어서 만든다(재료나 칸이 떨어지면 거기까지). 하나도 못 만들면 까닭을 알리고 false.
func request_craft(player: Node, recipe_id: String, times := 1) -> bool:
	if Net.body.asks(player, &"request_craft", [recipe_id, times]):
		return false
	if not _alive(player):
		return false
	if not CraftingDB.is_hand_recipe(recipe_id):
		player.tell(L.t("기계에서만 만들 수 있습니다"))
		return false
	if not tech_ok(player, "recipes", recipe_id):
		return false
	if not CraftingDB.has_inputs(player.inventory, recipe_id):
		player.tell(L.t("재료가 부족합니다"))
		return false
	var made := 0
	# 많이 만들 때 하나마다 화면을 새로 쓰지 않게, 바뀜 신호는 끝난 뒤 한 번만
	player.inventory.set_block_signals(true)
	while made < times and CraftingDB.craft(player.inventory, recipe_id):
		made += 1
		player.on_screen(EventBus.item_crafted, recipe_id)
	player.inventory.set_block_signals(false)
	player.inventory.changed.emit()
	if made == 0:
		player.tell(L.t("인벤토리 공간이 부족합니다"))
		return false
	player.tell(L.t("%s 제작 완료") % CraftingDB.get_display_name(recipe_id) + (" ×%d" % made if made > 1 else ""))
	player.hear("craft_done")
	EventBus.noise_emitted.emit(player.global_position, 3.0)
	return true


## 기술로 잠겨 있으면 알림을 띄우고 false.
func tech_ok(player: Node, kind: String, id: String) -> bool:
	var need: String = player.tech.lock_text(kind, id)
	if need.is_empty():
		return true
	player.tell(need)
	return false


## 기술 연구: 선행 기술·작업대 근처·재료를 확인하고 재료를 써서 해금한다.
func request_research(player: Node, tech_id: String) -> bool:
	if Net.body.asks(player, &"request_research", [tech_id]):
		return false
	if not _alive(player):
		return false
	var block: String = player.tech.research_block(tech_id)
	if not block.is_empty():
		player.tell(block)
		return false
	var fs := _factory()
	var bench := fs.bench_level(player.global_position) if fs != null else 0
	if bench < 1:
		player.tell(L.t("작업대 근처에서 연구할 수 있습니다"))
		return false
	if bench < TechDB.bench_of(tech_id):
		player.tell(L.t("%d단계 작업대가 필요합니다. 연구 목록 맨 위에서 작업대를 키우세요") % TechDB.bench_of(tech_id))
		return false
	var c: Dictionary = TechDB.get_tech(tech_id)["cost"]
	if not _has_all(player, c):
		player.tell(L.t("재료 부족: %s") % lack_text(player, c))
		return false
	_take_all(player, c)
	player.tech.unlock(tech_id)
	player.tell(L.t("연구 완료: %s (%s)") % [TechDB.tech_name(tech_id), L.t(TechDB.get_tech(tech_id)["desc"])])
	player.hear("craft_done")
	player.on_screen(EventBus.tech_unlocked, tech_id)
	return true


## 가까운 작업대를 그 자리에서 다음 단계로 키운다(탐험에서 찾은 부품이 든다).
func request_upgrade_bench(player: Node) -> bool:
	if Net.body.asks(player, &"request_upgrade_bench", []):
		return false
	var fs := _factory()
	if not _alive(player) or fs == null:
		return false
	var bench := fs.bench_near(player.global_position)
	if bench == null:
		player.tell(L.t("작업대가 가까이 없습니다"))
		return false
	var nxt := MachineDB.next_stage(bench.type)
	if nxt.is_empty():
		player.tell(L.t("더 키울 수 없습니다"))
		return false
	if not _has_all(player, nxt["cost"]):
		player.tell(L.t("재료 부족: %s") % lack_text(player, nxt["cost"]))
		return false
	_take_all(player, nxt["cost"])
	var made := fs.building().swap_machine(bench, str(nxt["type"]))
	Net.world.sound("build_place", made.global_position)
	player.tell(L.t("작업대를 키웠습니다: %s") % made.display_name())
	EventBus.noise_emitted.emit(player.global_position, BUILD_NOISE)
	EventBus.structure_built.emit(made.type)
	return true
