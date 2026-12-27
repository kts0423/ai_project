## 월드에 있는 사람들. "플레이어는 한 명"이라고 치지 않도록, 사람을 찾는 일은 모두 여기를 지난다.
## - me(): 이 화면을 보는 사람. 카메라·HUD·소리처럼 보여 주는 일에만 쓴다.
## - nearest()·distance()·all(): 규칙(좀비가 노릴 사람, 상자를 다시 채워도 되는 거리, 불러올 땅)에 쓴다.
## 혼자 하는 게임에서는 어느 것이나 같은 한 사람이다.
class_name Players
extends RefCounted

const GROUP := "player"  # 월드에 있는 모든 사람
const MINE := "my_player"  # 이 화면의 사람
const SCENE := "res://game/player/player.tscn"
## 이 거리(m) 안에 모인 사람은 한 무리로 본다(떠도는 좀비를 사람 수만큼 겹쳐 만들지 않게).
const PARTY_RANGE := 80.0


static func _tree() -> SceneTree:
	return Engine.get_main_loop() as SceneTree


## 이 화면의 사람. 월드가 없으면(메뉴) null.
static func me() -> Player:
	return _tree().get_first_node_in_group(MINE) as Player


static func all() -> Array[Player]:
	var out: Array[Player] = []
	for n in _tree().get_nodes_in_group(GROUP):
		if n is Player:
			out.append(n)
	return out


## 살아 있고 세상이 알아채는 사람들.
static func living() -> Array[Player]:
	return all().filter(func(p: Player) -> bool: return not p.stats.dead and not p.unnoticed)


## 위험을 함께 겪는 사람 수(여럿이면 습격과 마지막 버티기가 그만큼 너그럽다). 적어도 1.
static func party() -> int:
	return maxi(1, all().filter(func(p: Player) -> bool: return not p.unnoticed).size())


## pos에서 가장 가까운 살아 있는 사람(세상이 알아채는 사람을 앞세운다). 모두 쓰러졌으면 가장 가까운 쓰러진 사람, 아무도 없으면 null.
static func nearest(pos: Vector3) -> Player:
	var best: Player = null
	var best_d := INF
	for n in _tree().get_nodes_in_group(GROUP):
		var p := n as Player
		if p == null:
			continue
		var d := p.global_position.distance_squared_to(pos) + (1e12 if p.stats.dead else 0.0) + (4e12 if p.unnoticed else 0.0)
		if d < best_d:
			best = p
			best_d = d
	return best


## 사람들이 서 있는 자리(이 화면의 사람이 처음).
static func spots() -> PackedVector3Array:
	var out: PackedVector3Array = []
	var mine := _tree().get_first_node_in_group(MINE) as Node3D
	if mine != null:
		out.append(mine.global_position)
	for n in _tree().get_nodes_in_group(GROUP):
		if n != mine:
			out.append((n as Node3D).global_position)
	return out


## pos에서 가장 가까운 사람까지의 거리(쓰러진 사람도 침). 아무도 없으면 INF.
static func distance(pos: Vector3) -> float:
	var best := INF
	for n in _tree().get_nodes_in_group(GROUP):
		best = minf(best, (n as Node3D).global_position.distance_to(pos))
	return best


## 무리마다 한 사람씩(이 화면의 사람이 처음). 혼자면 그 사람 하나. 살아 있는 사람을 앞세운다.
static func leaders() -> Array[Player]:
	var list := all()
	list.sort_custom(func(a: Player, b: Player) -> bool: return _rank(a) < _rank(b))
	var out: Array[Player] = []
	for p in list:
		if not out.any(func(q: Player) -> bool: return q.global_position.distance_to(p.global_position) < PARTY_RANGE):
			out.append(p)
	return out


static func _rank(p: Player) -> int:
	return (2 if p.stats.dead else 0) + (0 if p.is_local else 1)


## 다른 화면의 사람을 월드에 세운다: 규칙은 똑같이 받지만 카메라·손·HUD가 없는 몸. lang = 그 사람이 읽는 언어("" = 이 컴퓨터와 같음).
static func add_body(world: Node, person_name: String, at: Vector3, lang := "") -> Player:
	var p: Player = load(SCENE).instantiate()
	p.is_local = false
	p.use_device_input = false
	p.lang = lang if not lang.is_empty() else TranslationServer.get_locale()
	p.name = person_name
	p.position = at
	world.add_child(p)
	return p


## 문구(get_interaction_prompt)를 지금 읽는 사람. 바라보는 사람의 자리와 든 것에 따라 글이 다르다.
static var _reading: Player


static func viewer() -> Player:
	return _reading if is_instance_valid(_reading) else me()


## 이 사람이 바라볼 때의 문구.
static func prompt_for(p: Player, target: Object) -> String:
	return seen_by(p, target.get_interaction_prompt)


## work를 하는 동안 바라보는 사람(viewer)을 p로 친다.
static func seen_by(p: Player, work: Callable) -> Variant:
	var was := _reading
	_reading = p
	var out: Variant = work.call()
	_reading = was
	return out


## 자리들 가운데 at에서 가장 가까운 곳까지의 거리. 비어 있으면 INF.
static func gap(from: PackedVector3Array, at: Vector3) -> float:
	var best := INF
	for p in from:
		best = minf(best, p.distance_to(at))
	return best


## 위에서 내려다본 거리.
static func flat_gap(from: PackedVector3Array, at: Vector2) -> float:
	var best := INF
	for p in from:
		best = minf(best, Vector2(p.x, p.z).distance_to(at))
	return best


# ---------------------------------------------------------------- 모두에게 알리기

## 세상일을 모두에게 알린다. say(사람) = 그 사람이 볼 글. 사람마다 따로 불러서 언어와 방향("북쪽")이 각자에게 맞는다.
## 이 화면의 사람은 아직 없을 수도 있다(null).
static func tell_all(say: Callable) -> void:
	var mine := me()
	if mine != null or all().is_empty():
		EventBus.notification.emit(say.call(mine))
	for p in all():
		if not p.is_local:
			p.tell_with(say)


## at 둘레 PARTY_RANGE 안의 사람에게만.
static func tell_near(at: Vector3, say: Callable) -> void:
	for p in all():
		if p.global_position.distance_to(at) < PARTY_RANGE:
			p.tell_with(say)


static func hear_all(sound: String, db := 0.0) -> void:
	Sfx.play_ui(sound, db)
	for p in all():
		if not p.is_local:
			p.hear(sound, db)
