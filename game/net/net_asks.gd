## 손님이 방장에게 부탁할 수 있는 일의 표와, 요청 속의 물건(건축물·상자·바닥 물건)을 이름표로 바꾸고 되찾는 일.
## 표에 없는 일이나 모양이 다른 값은 방장이 듣지 않는다. 할 수 있는지는 GameCommands가 방장의 월드에서 다시 본다.
class_name NetAsks
extends RefCounted

## 값의 종류: TYPE_* = 그 형의 값, 글 = 이름표로 바꾸는 것
const PIECE := "piece"  # 건축물 -> 번호
const THING := "thing"  # 자원·파밍 상자 -> 청크와 번호, 청크 밖의 상자(사건, 배, 떠다니는 화물) -> ~와 번호
const PICKUP := "pickup"  # 바닥 물건 -> 번호
const BAG := "bag"  # 쓰러진 자리의 가방 -> 자리
const PUMP := "pump"  # 마을 펌프 -> 자리
const AIM := "aim"  # 건축 시선 -> [눈, 방향, 선 자리, 몸 방향]
const NUMBERS := "numbers"  # 정수 목록
const CLAIM := "claim"  # 맞혔다는 말(NetClaim)
const CREATURE := "creature"  # 적·짐승 -> NetFoes의 번호
const WORD := "word"  # 글 또는 없음(null)
const SITE := "site"  # 시설의 장치·보안 문·호출기·망원경 -> 자리
const TRAIN := "train"  # 열차에서 손으로 다루는 곳 -> [종류, 쪽]
const SHOP := "shop"  # 거래하거나 말을 거는 상대 -> 이름(앞의 s: 마을 사람, v: 자판기, h: 기지 사람), 재활용기는 자리
const VEHICLE := "vehicle"  # 차·배 -> 번호(Vehicle.net_id)
const SITE_PARTS := "site_parts"  # SITE로 부를 수 있는 것들의 그룹

const MOST_NUMBERS := 512
const REACH := 2.0  # 손님이 말한 눈·발의 자리가 방장이 아는 것과 이만큼까지는 달라도 된다(m)

## 이름 -> [GameCommands의 묶음, 값의 종류...]
const TABLE := {
	&"request_use_slot": [&"items", TYPE_INT], &"request_wear": [&"items", TYPE_INT], &"request_take_off": [&"items", TYPE_STRING],
	&"request_move_slot": [&"items", TYPE_INT, TYPE_INT], &"request_split_slot": [&"items", TYPE_INT, TYPE_INT, TYPE_INT],
	&"request_change_filter": [&"items", TYPE_BOOL], &"request_equip": [&"items", TYPE_STRING], &"request_sort_bag": [&"items"], &"request_drop": [&"items", TYPE_INT, TYPE_INT],
	&"request_fit": [&"combat", TYPE_STRING, TYPE_STRING], &"request_unfit": [&"combat", TYPE_STRING, TYPE_STRING],
	&"request_melee": [&"combat", CLAIM], &"request_shoot": [&"combat", CLAIM], &"request_reload": [&"combat"], &"request_draw": [&"combat"], &"request_loose": [&"combat", TYPE_FLOAT, CLAIM],
	&"request_hurl": [&"combat", CLAIM], &"request_throw": [&"combat", CLAIM], &"request_arrow_hit": [&"combat", TYPE_INT, CLAIM], &"request_bullet_hit": [&"combat", TYPE_INT, CLAIM], &"request_switch_arrow": [&"combat"], &"request_switch_bolt": [&"combat"],
	&"request_pickup": [&"gather", PICKUP], &"request_butcher": [&"gather", CREATURE], &"request_harvest": [&"gather", THING], &"request_loot": [&"gather", THING],
	&"lose_bait": [&"gather", TYPE_STRING], &"break_line": [&"gather", TYPE_STRING], &"request_drink_river": [&"gather"], &"request_drink_pump": [&"gather", PUMP], &"request_take_bag": [&"gather", BAG],
	&"request_craft": [&"craft", TYPE_STRING, TYPE_INT], &"request_analyze": [&"craft", TYPE_STRING], &"request_research": [&"craft", TYPE_STRING], &"request_upgrade_bench": [&"craft"],
	&"request_place": [&"build", TYPE_STRING, AIM, TYPE_INT], &"request_upgrade": [&"build", PIECE, TYPE_STRING], &"request_rotate": [&"build", PIECE],
	&"request_paint": [&"build", PIECE, WORD, WORD, TYPE_BOOL], &"request_set_mark": [&"build", PIECE, TYPE_INT], &"request_repair": [&"build", PIECE],
	&"request_demolish": [&"build", PIECE], &"request_toggle_door": [&"build", PIECE],
	&"request_open_machine": [&"machines", PIECE], &"request_machine_insert": [&"machines", PIECE, TYPE_STRING, TYPE_INT], &"request_machine_insert_all": [&"machines", PIECE],
	&"request_put_away": [&"machines", PIECE], &"request_tidy": [&"machines", PIECE], &"request_store_group": [&"machines", PIECE, TYPE_STRING],
	&"request_take_around": [&"machines", PIECE, TYPE_STRING, TYPE_INT], &"request_machine_take": [&"machines", PIECE, TYPE_STRING, TYPE_INT],
	&"request_machine_recipe": [&"machines", PIECE, TYPE_STRING], &"request_sorter_pick": [&"machines", PIECE, TYPE_INT, TYPE_STRING, TYPE_BOOL],
	&"request_sorter_limit": [&"machines", PIECE, TYPE_INT, TYPE_STRING, TYPE_INT, TYPE_INT], &"request_control_targets": [&"machines", PIECE, NUMBERS, TYPE_BOOL],
	&"request_control_mark": [&"machines", PIECE, TYPE_BOOL, TYPE_INT], &"request_power_rank": [&"machines", PIECE, NUMBERS, TYPE_INT], &"request_power_row": [&"machines", PIECE, TYPE_INT],
	&"request_machine_toggle": [&"machines", PIECE], &"request_link": [&"machines", PIECE, PIECE], &"request_unlink": [&"machines", TYPE_INT],
	&"request_call_rescue": [&"machines", PIECE], &"request_sleep": [&"rest", PIECE],
	&"request_lookout": [&"sites", SITE], &"request_start_generator": [&"sites", SITE], &"request_use_device": [&"sites", SITE], &"request_open_vault": [&"sites", SITE],
	&"request_call_train": [&"sites", SITE], &"request_unlock_crate": [&"sites", THING], &"request_use_train": [&"sites", TRAIN],
	&"request_talk": [&"people", SHOP], &"request_trade": [&"people", SHOP, TYPE_INT, TYPE_INT], &"request_recycle": [&"people", SHOP, TYPE_STRING, TYPE_INT], &"request_invite": [&"people", SHOP, TYPE_STRING],
	&"request_settler": [&"people", SHOP], &"request_settler_job": [&"people", SHOP, TYPE_STRING], &"request_settler_leave": [&"people", SHOP],
	&"request_order": [&"people", TYPE_STRING, TYPE_STRING], &"request_revive": [&"people", SHOP], &"request_open_pack": [&"people", SHOP], &"request_pack_put": [&"people", SHOP, TYPE_STRING, TYPE_INT],
	&"request_pack_put_all": [&"people", SHOP], &"request_pack_take": [&"people", SHOP, TYPE_STRING, TYPE_INT],
	&"request_get_off": [&"rides"], &"request_lights": [&"rides"], &"request_honk": [&"rides"], &"request_horse": [&"rides", CREATURE], &"request_feed": [&"rides", CREATURE, TYPE_INT], &"request_fix_wreck": [&"rides", THING], &"request_service_vehicle": [&"rides", VEHICLE],
	&"request_drive": [&"rides", VEHICLE], &"request_recover_vehicle": [&"rides", VEHICLE], &"request_open_trunk": [&"rides", VEHICLE], &"request_trunk_put": [&"rides", VEHICLE, TYPE_STRING, TYPE_INT],
	&"request_trunk_put_all": [&"rides", VEHICLE], &"request_trunk_take": [&"rides", VEHICLE, TYPE_STRING, TYPE_INT], &"request_unload": [&"rides", VEHICLE],
	&"request_bay_service": [&"rides", PIECE, VEHICLE], &"request_bay_unload": [&"rides", PIECE, VEHICLE], &"request_pack_boat": [&"rides", VEHICLE]}
## 이 화면의 창을 여는 일 -> EventBus의 신호. 방장이 열어도 되는지 보는 동안 창은 먼저 연다(멀면 저절로 닫힌다).
const OPENS := {&"request_open_machine": &"machine_opened", &"request_open_trunk": &"trunk_opened", &"request_talk": &"survivor_opened", &"request_settler": &"settler_opened", &"request_open_pack": &"pack_opened"}
## 손님의 화면이 방장의 답을 기다리지 않고 먼저 하는 일(NetBody.guess): 방장이 하는 동안 나는 소리와 알림은 그 손님에게 다시 보내지 않는다
const GUESSED := [&"request_melee", &"request_shoot", &"request_reload", &"request_draw", &"request_loose", &"request_hurl", &"request_throw", &"request_arrow_hit", &"request_bullet_hit"]
## 방장이 손님에게 막을 수 있는 일(방의 "손님도 철거")
const TEARS_DOWN := [&"request_demolish", &"request_unlink"]


# ---------------------------------------------------------------- 손님: 이름표로

## 보낼 값들. 이름표가 없는 물건(아직 함께 하지 않는 것)이 있으면 null.
static func pack(what: StringName, args: Array) -> Variant:
	var shape: Array = TABLE[what]
	if args.size() != shape.size() - 1:
		return null
	var out: Array = []
	for i in args.size():
		var v: Variant = _tag(shape[i + 1], args[i])
		if v == null and not (shape[i + 1] is String and shape[i + 1] == WORD):
			return null
		out.append(v)
	return out


static func _tag(kind: Variant, v: Variant) -> Variant:
	if kind is int:
		return v
	match kind:
		PIECE:
			return (v as StructurePiece).piece_id if v is StructurePiece else null
		THING:
			return key_of(v as Node)
		PICKUP:
			return (v as Pickup).pickup_id if v is Pickup else null
		BAG, PUMP:
			return (v as Node3D).global_position if v is DropBag or v is WaterPump else null
		SITE:
			return (v as Node3D).global_position if v is Node3D and (v as Node3D).is_in_group(SITE_PARTS) else null
		TRAIN:
			return [(v as MetroTrainPart).kind, (v as MetroTrainPart).way] if v is MetroTrainPart else null
		SHOP:
			return _shop_name(v)
		VEHICLE:
			return (v as Vehicle).net_id if v is Vehicle and (v as Vehicle).net_id != 0 else null
		CLAIM:
			return (v as NetClaim).words() if v is NetClaim else null
		CREATURE:
			return (v as Creature).net_id if v is Creature and (v as Creature).net_id != 0 else null
		AIM:
			return [v["from"], v["dir"], v["stand"], v["yaw"]] if v is Dictionary and v.has_all(["from", "dir", "stand", "yaw"]) else null
	return v


static func _shop_name(v: Variant) -> Variant:
	if v is Survivor:
		return "s:" + (v as Survivor).key
	if v is VendingMachine:
		return "v:" + (v as VendingMachine).key
	if v is SettlerBody or v is SettlerView:
		return "h:" + str(v.who.key) if v.who != null else null
	return (v as Recycler).global_position if v is Recycler else null


## 청크에 놓인 것의 이름 "청크x,청크z/번호". 청크 밖의 상자(사건 상자, 떠다니는 화물)는 "~번호".
static func key_of(n: Node) -> Variant:
	if not (n is ResourceNode or n is LootContainer):
		return null
	var up := n.get_parent()
	while up != null and not up is TerrainChunk:
		up = up.get_parent()
	if up != null:
		return ChunkManager.thing_key((up as TerrainChunk).coord, n.get("node_id"))
	return "~" + str(n.get("node_id")) if n is LootContainer else null


# ---------------------------------------------------------------- 방장: 되찾기

## 받은 값들을 GameCommands에 넘길 값으로. 모양이 다르거나 그런 물건이 없으면 null.
static func unpack(what: StringName, args: Array, body: Player) -> Variant:
	var shape: Array = TABLE[what]
	if args.size() != shape.size() - 1:
		return null
	var out: Array = []
	for i in args.size():
		var kind: Variant = shape[i + 1]
		if kind is int:
			if typeof(args[i]) != kind:
				return null
			out.append(args[i])
			continue
		if kind == WORD and args[i] == null:
			out.append(null)
			continue
		var v: Variant = _find(kind, args[i], body)
		if v == null:
			return null
		out.append(v)
	return out


static func _find(kind: String, v: Variant, body: Player) -> Variant:
	var tree := body.get_tree()
	match kind:
		WORD:
			return v if v is String else null
		NUMBERS:
			return v if v is Array and (v as Array).size() <= MOST_NUMBERS and (v as Array).all(func(n: Variant) -> bool: return n is int) else null
		PIECE:
			var bs := tree.get_first_node_in_group("building_system") as BuildingSystem
			return bs.get_piece(v) if v is int and bs != null else null
		CLAIM:
			return NetClaim.read(v)
		CREATURE:
			return Net.foes.body_of(v) if v is int else null
		THING:
			if v is String and (v as String).begins_with("~"):
				return _named(tree.get_nodes_in_group("loot_containers"), "node_id", (v as String).substr(1))
			var cm := tree.get_first_node_in_group("chunk_manager") as ChunkManager
			return cm.find_thing(v) if v is String and cm != null else null
		SITE:
			return _at(tree.get_nodes_in_group(SITE_PARTS), v) if v is Vector3 else null
		TRAIN:
			var metro := MetroSystem.find(tree)
			if metro == null or not v is Array or (v as Array).size() != 2:
				return null
			for part in metro.train.get_children():
				if part is MetroTrainPart and part.kind == v[0] and part.way == v[1]:
					return part
		SHOP:
			return _shop(tree, v)
		VEHICLE:
			return Net.rides.car(v) if v is int else null
		PICKUP:
			var root := tree.get_first_node_in_group("dynamic_pickups_root")
			return root.find(v) if v is String and root != null else null
		BAG:
			var bags := DeathBags.find(tree)
			return _at(bags.bags(), v) if v is Vector3 and bags != null else null
		PUMP:
			var cm := tree.get_first_node_in_group("chunk_manager") as ChunkManager
			var chunk := cm.chunk_at(v) if v is Vector3 and (v as Vector3).is_finite() and cm != null else null
			return _at(chunk.get_children().filter(func(n: Node) -> bool: return n is WaterPump), v) if chunk != null else null
		AIM:
			return _aim(v, body)
	return null


static func _shop(tree: SceneTree, v: Variant) -> Variant:
	if v is Vector3:
		return _at(tree.get_nodes_in_group(SITE_PARTS).filter(func(n: Node) -> bool: return n is Recycler), v)
	if not v is String:
		return null
	var id := (v as String).substr(2)
	match (v as String).left(2):
		"s:":
			return _named(tree.get_nodes_in_group(Survivor.GROUP), "key", id)
		"v:":
			return _named(tree.get_nodes_in_group(VendingMachine.GROUP), "key", id)
		"h:":
			var home := SettlerSystem.find(tree)
			var who := home.by_key(id) if home != null else null
			return who.body if who != null else null
	return null


static func _named(list: Array, what: String, id: String) -> Variant:
	for n: Node in list:
		if n.get(what) == id and not n.is_queued_for_deletion():
			return n
	return null


static func _at(list: Array, at: Vector3) -> Node3D:
	for n: Node3D in list:
		if n.global_position.distance_to(at) < 0.1:
			return n
	return null


## 손님이 본 시선 그대로, 무엇에 닿았는지는 방장의 월드에서 다시 본다.
static func _aim(v: Variant, body: Player) -> Variant:
	if not v is Array or (v as Array).size() != 4 or not (v[0] is Vector3 and v[1] is Vector3 and v[2] is Vector3 and v[3] is float):
		return null
	var from: Vector3 = v[0]
	var dir: Vector3 = v[1]
	var stand: Vector3 = v[2]
	if not (from.is_finite() and stand.is_finite() and is_finite(v[3]) and dir.is_normalized()):
		return null
	if from.distance_to(body.get_eye_position()) > REACH or stand.distance_to(body.global_position) > REACH:
		return null
	return BuildMode.look(body, from, dir).merged({"stand": stand, "yaw": v[3]})
