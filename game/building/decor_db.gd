## 건축물 꾸미기 정의(data/decor.json): 칠 색과 등급별 겉면. 색은 처음부터 아는 것과 페인트 통으로 배우는 것이 있다.
class_name DecorDB
extends RefCounted

const PATH := "res://data/decor.json"
const PAINT_CAN := "paint_can"
## 칠한 색이 그림 무늬에 비해 지나치게 밝아지지 않게 하는 한도
const MAX_GAIN := 10.0

static var _cfg: Dictionary = {}
static var _colors: Dictionary = {}  # id -> {name, color, start}
static var _finishes: Dictionary = {}  # id -> 정의


static func _ensure() -> void:
	if not _cfg.is_empty():
		return
	_cfg = DataFiles.load_dict(PATH)
	for c: Dictionary in _cfg.get("colors", []):
		_colors[c["id"]] = {"name": str(c["name"]), "color": Color.from_string(str(c["hex"]), Color.WHITE), "start": bool(c.get("start", false))}
	for f: Dictionary in _cfg.get("finishes", []):
		_finishes[f["id"]] = f


static func area_max() -> int:
	_ensure()
	return int(_cfg.get("area_max", 100))


static func color_ids() -> Array:
	_ensure()
	return _colors.keys()


static func start_colors() -> Array:
	return color_ids().filter(func(id: String) -> bool: return _colors[id]["start"])


static func has_color(id: String) -> bool:
	_ensure()
	return _colors.has(id)


static func color(id: String) -> Color:
	_ensure()
	return _colors[id]["color"] if _colors.has(id) else Color.WHITE


static func color_name(id: String) -> String:
	_ensure()
	return L.t(str(_colors[id]["name"])) if _colors.has(id) else L.t("원래 색")


## 이 등급에서 고를 수 있는 겉면들("" = 등급 기본은 뺌).
static func finishes_for(tier: String) -> Array:
	_ensure()
	return _finishes.keys().filter(func(id: String) -> bool: return (_finishes[id]["tiers"] as Array).has(tier))


static func has_finish(id: String, tier: String) -> bool:
	_ensure()
	return _finishes.has(id) and (_finishes[id]["tiers"] as Array).has(tier)


static func finish_name(id: String, tier := "") -> String:
	_ensure()
	return L.t(str(_finishes[id]["name"])) if _finishes.has(id) else L.t("기본 %s") % StructureDB.tier_name(tier)


## 겉면이 쓰는 표면(materials.json). 겉면을 정하지 않았으면 등급 기본.
static func surface_of(finish: String, tier: String) -> String:
	return str(_finishes[finish]["surface"]) if has_finish(finish, tier) else StructureDB.tier_surface(tier)


## 칠할 수 있는 부품인가: 잔가지와 가시를 뺀 건축 부품, 그리고 칠할 수 있다고 적힌 가구.
static func can_paint(piece: StructurePiece) -> bool:
	if piece.is_machine():
		return bool(MachineDB.get_def(piece.type).get("paint", false))
	if piece.is_outer():
		return OuterShapes.is_sign(piece.type) and not OuterShapes.is_frame(piece.type)
	return piece.tier != StructureDB.tier_order[0] and StructureDB.piece_class(piece.type) != "spikes"


## 표면을 칠할 때 쓰는 그림(어둡거나 색이 진한 그림은 옅은 무늬로 바꾼 것).
static func paint_file(surface: String) -> String:
	_ensure()
	var file := SurfaceMaterials.file_of(surface)
	return str(_cfg["painted"].get(file, file))


## 그림의 평균 색(선형)으로 나눠, 칠한 뒤의 평균이 고른 색이 되게 하는 곱할 색.
static func paint_tint(color_id: String, file: String) -> Color:
	_ensure()
	var want := color(color_id).srgb_to_linear()
	var mean := Color.from_string(str(_cfg["means"].get(file, "#ffffff")), Color.WHITE).srgb_to_linear()
	var gain := func(a: float, b: float) -> float: return minf(a / maxf(b, 0.01), MAX_GAIN)
	return Color(gain.call(want.r, mean.r), gain.call(want.g, mean.g), gain.call(want.b, mean.b)).linear_to_srgb()


## 데이터 문제 목록(비어 있으면 정상).
static func validate() -> PackedStringArray:
	_ensure()
	var out: PackedStringArray = []
	for id: String in _finishes:
		var surface := str(_finishes[id]["surface"])
		if not SurfaceMaterials.has_surface(surface):
			out.append("%s: 표면 없음 %s" % [id, surface])
		elif not _cfg["means"].has(paint_file(surface)):
			out.append("%s: 그림 평균 색 없음" % id)
		for t: Variant in _finishes[id]["tiers"]:
			if not StructureDB.tiers.has(t):
				out.append("%s: 없는 등급 %s" % [id, t])
	for t: Variant in StructureDB.tier_order.slice(1):
		if not finishes_for(t).is_empty() and not _cfg["means"].has(paint_file(StructureDB.tier_surface(t))):
			out.append("%s: 그림 평균 색 없음" % t)
	return out
