## 건축 부품을 물리 조각으로 쪼갠다: 충돌 덩어리(PieceShapes.solids)를 등급에 맞는 크기로 자른 볼록 조각들.
## 같은 모양·등급은 한 번만 계산해 메시와 충돌 모양을 나눠 쓴다.
class_name Breakup
extends RefCounted

## 등급마다 조각 한 변의 목표 길이(m, [긴 쪽, 짧은 쪽])·무게(부품 한 칸 벽 기준 kg)·소리·먼지 입자
const TIERS := {
	"twig": {"size": Vector2(1.6, 0.4), "mass": 45.0, "sound": "hit_wood", "fx": "chips_wood"},
	"wood": {"size": Vector2(1.9, 0.55), "mass": 160.0, "sound": "hit_wood", "fx": "chips_wood"},
	"stone": {"size": Vector2(1.0, 1.0), "mass": 620.0, "sound": "hit_stone", "fx": "chips_stone"},
	"metal": {"size": Vector2(1.6, 1.1), "mass": 480.0, "sound": "hit_metal", "fx": "chips_metal"},
	"steel": {"size": Vector2(1.6, 1.4), "mass": 760.0, "sound": "hit_metal", "fx": "chips_metal"},
	"machine": {"size": Vector2(0.8, 0.8), "mass": 220.0, "sound": "hit_metal", "fx": "chips_metal"},
}
const MAX_CHUNKS := 10
const WALL_VOLUME := PieceShapes.G * PieceShapes.H * PieceShapes.T
const SHRINK := 0.03  # 이웃 부품·조각과 겹친 채 시작해 튕기지 않게 충돌 모양을 이만큼 줄인다

static var _cache: Dictionary = {}


static func tier_of(tier: String) -> Dictionary:
	return TIERS.get(tier, TIERS["machine"])


## 부품 전체 무게(kg): 벽 한 칸의 부피에 견준 값.
static func mass_of(solids: Array, tier: String) -> float:
	var v := 0.0
	for s: Dictionary in solids:
		v += volume(s)
	return clampf(float(tier_of(tier)["mass"]) * v / WALL_VOLUME, 8.0, 2500.0)


## 조각 견본들 [{mesh, shape, center(부품 기준), share(전체 부피 가운데 몫)}].
static func chunks(type: String, tier: String, depth := 1.0, sides := 0) -> Array:
	var d := ceilf(depth * 2.0) / 2.0 if StructureDB.piece_class(type) == "foundation" else (0.0 if StructureDB.piece_class(type) == "outer" else 1.0)  # 담은 땅 위의 몫만
	var key := "%s|%s|%.1f|%d" % [type, tier, d, sides]
	if not _cache.has(key):
		_cache[key] = _make(StructureDB.solids(type, d, sides, tier), tier, hash(key))
	return _cache[key]


static func _make(solids: Array, tier: String, seed_: int) -> Array:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_
	var size: Vector2 = tier_of(tier)["size"]
	var list: Array = []
	for s: Dictionary in _merge_small(solids):
		_cut(s, size, rng, list)
	# 큰 조각부터 남긴다(작은 것은 먼지로 대신)
	list.sort_custom(func(a: Dictionary, b: Dictionary) -> bool: return volume(a) > volume(b))
	list.resize(mini(list.size(), MAX_CHUNKS))
	var total := 0.0
	for s: Dictionary in list:
		total += volume(s)
	var out: Array = []
	for s: Dictionary in list:
		var c := center_of(s)
		out.append({"mesh": PieceShapes.mesh_of([_moved(s, -c)]), "shape": shape_of(s, c), "center": c, "share": volume(s) / maxf(total, 0.001)})
	return out


## 계단처럼 덩어리가 많은 부품은 몇 개만 골라 조각으로 쓴다.
static func _merge_small(solids: Array) -> Array:
	if solids.size() <= MAX_CHUNKS:
		return solids
	var out: Array = []
	var step := float(solids.size()) / MAX_CHUNKS
	for i in MAX_CHUNKS:
		out.append(solids[int(i * step)])
	return out


## 목표 크기보다 크면 긴 쪽을 비스듬히 반으로 자르기를 되풀이한다.
static func _cut(s: Dictionary, size: Vector2, rng: RandomNumberGenerator, out: Array) -> void:
	var ax := _axes(s)
	var u: Vector3 = ax[0]
	var v: Vector3 = ax[1]
	var eu := _extent(s, u)
	var ev := _extent(s, v)
	var lu := eu.y - eu.x
	var lv := ev.y - ev.x
	# 나뭇결: 벽은 세로(v)로 긴 널이 되게 가로를 짧은 쪽으로 본다
	var over_u := lu / size.y
	var over_v := lv / size.x
	if maxf(over_u, over_v) <= 1.35 or out.size() > 40:
		out.append(s)
		return
	var along := u if over_u >= over_v else v
	var across := v if over_u >= over_v else u
	var e := eu if over_u >= over_v else ev
	var at := lerpf(e.x, e.y, rng.randf_range(0.4, 0.6))
	var tilt := rng.randf_range(-0.22, 0.22)
	var c := center_of(s)
	var n := (along + across * tilt).normalized()
	var p := c + along * (at - c.dot(along))
	for half: Dictionary in split(s, p, n):
		_cut(half, size, rng, out)


## 덩어리를 평면(점 p, 법선 n)으로 자른다. n은 밀어낸 방향과 수직이어야 한다. 한쪽이 비면 원래 것만.
static func split(s: Dictionary, p: Vector3, n: Vector3) -> Array:
	var count: int = s["n"]
	var verts: PackedVector3Array = s["verts"]
	var out: Array = []
	for side: float in [1.0, -1.0]:
		var top := PackedVector3Array()
		var bottom := PackedVector3Array()
		for i in count:
			var k := (i + 1) % count
			var da := side * n.dot(verts[i] - p)
			var db := side * n.dot(verts[k] - p)
			if da >= 0.0:
				top.append(verts[i])
				bottom.append(verts[count + i])
			if (da >= 0.0) != (db >= 0.0):
				var t := da / (da - db)
				top.append(verts[i].lerp(verts[k], t))
				bottom.append(verts[count + i].lerp(verts[count + k], t))
		if top.size() >= 3:
			out.append({"verts": top + bottom, "n": top.size()})
	return out if out.size() == 2 else [s]


## 판이 펼쳐진 두 방향(짧은 쪽으로 쪼갤 방향, 긴 쪽). 밀어낸 방향과 수직.
static func _axes(s: Dictionary) -> Array:
	var verts: PackedVector3Array = s["verts"]
	var thick := (verts[0] - verts[int(s["n"])]).normalized()
	if absf(thick.y) > 0.5:  # 누운 판·기둥
		return [Vector3.RIGHT, Vector3.BACK]
	var side := Vector3.UP.cross(thick).normalized()
	return [side, Vector3.UP]


static func _extent(s: Dictionary, dir: Vector3) -> Vector2:
	var lo := INF
	var hi := -INF
	for p: Vector3 in s["verts"]:
		lo = minf(lo, p.dot(dir))
		hi = maxf(hi, p.dot(dir))
	return Vector2(lo, hi)


static func center_of(s: Dictionary) -> Vector3:
	var c := Vector3.ZERO
	var verts: PackedVector3Array = s["verts"]
	for p in verts:
		c += p / verts.size()
	return c


static func volume(s: Dictionary) -> float:
	var v := 0.0
	var c := center_of(s)
	var t := PieceShapes.tris(s)
	for i in range(0, t.size(), 3):
		v += absf((t[i] - c).dot((t[i + 1] - c).cross(t[i + 2] - c))) / 6.0
	return v


static func _moved(s: Dictionary, by: Vector3) -> Dictionary:
	var verts := PackedVector3Array()
	for p: Vector3 in s["verts"]:
		verts.append(p + by)
	return {"verts": verts, "n": s["n"]}


## 조금 줄인 볼록 충돌 모양(center 기준).
static func shape_of(s: Dictionary, center: Vector3) -> ConvexPolygonShape3D:
	var mid := center_of(s)
	var half := Vector3.ZERO
	for p: Vector3 in s["verts"]:
		half = half.max((p - mid).abs())
	var k := Vector3.ONE
	for i in 3:
		k[i] = maxf(1.0 - SHRINK / maxf(half[i], 0.001), 0.6)
	var pts := PackedVector3Array()
	for p: Vector3 in s["verts"]:
		pts.append(mid + (p - mid) * k - center)
	var shape := ConvexPolygonShape3D.new()
	shape.points = pts
	return shape
