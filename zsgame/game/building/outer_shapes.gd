## 기지 외곽 부품(높은 담, 대문, 담 위 철조망)과 간판·액자의 모양·모델·놓는 자리 계산. 데이터 없이 계산만 한다.
## 담과 대문은 폭 6m, 원점 = 땅 높이의 가운데, +Z = 바깥. 땅속으로 depth만큼 묻힌다. 모델은 assets/models/outer.
class_name OuterShapes
extends RefCounted

const DIR := "res://assets/models/outer/"
const W := 6.0
const DEEP := 1.5  # 모델이 땅속에 묻힌 깊이
const WIRE_AT := 4.9  # 철조망의 원점 높이(실제로 얹히는 높이는 밑의 담마다 조금 다르다)
const GATE_OPEN := 4.4  # 대문의 뚫린 폭(좁은 쪽)
## 이어 놓을 때 꺾이는 각도의 단위, 되접히지 않는 가장 큰 꺾임(라디안)
const BEND := PI / 12.0
const BEND_MAX := PI * 5.0 / 6.0
## 담 하나 길이와 이만큼(m, 라디안) 안쪽으로 다른 담의 끝이 있으면 그 끝을 향해 세워 둘레를 닫는다
const CLOSE_GAP := 1.3
const CLOSE_ANGLE := 0.35
## 철조망 {밑의 담 종류: [높이 차이, 길이 비율]}. 번호 = 대문이면 2 + 돌이면 1
const WIRE_FIT := [[-0.15, 1.0], [0.05, 1.0], [0.0, 0.79], [-0.15, 0.72]]

const SIGNS := ["sign_post", "sign_large", "sign_wall", "sign_hanging", "frame_small", "frame_large"]
## 벽에 거는 것: 벽에 닿는 면의 [폭, 높이, 가운데 높이]
const HUNG := {"sign_wall": [1.2, 0.6, 0.0], "sign_hanging": [0.09, 0.36, 0.0], "frame_small": [0.74, 0.58, 0.0], "frame_large": [1.78, 1.38, 0.0]}
## 간판 그림(marks.png, 가로 6칸 × 세로 4칸)과 액자 그림(pictures.jpg, 4 × 2칸)의 이름. 순서 = 칸 번호
const MARKS := ["집", "창고", "작업실", "음식", "의료", "물", "전기", "밭", "차고", "선착장", "잠자리", "불",
	"무기고", "위험", "출입 금지", "동물", "왼쪽", "오른쪽", "앞으로", "광산", "거래", "무전", "별", "물고기"]
const PICTURES := ["바다 노을", "눈 덮인 산", "안개 낀 숲", "바닷가 등대", "달밤의 들판", "정물", "강가", "추상화"]
const VIEW_RANGE := {"wire": 75.0, "sign": 60.0}  # 이보다 멀면 그리지 않는다(m)

static var _mats: Dictionary = {}
static var _known: Dictionary = {}  # 요철 설정을 따르게 해 둔 모델 재질


static func is_sign(type: String) -> bool:
	return type in SIGNS


static func is_hung(type: String) -> bool:
	return HUNG.has(type)


static func is_frame(type: String) -> bool:
	return type.begins_with("frame_")


## 이 간판·액자에 걸 수 있는 그림의 이름들.
static func marks_for(type: String) -> Array:
	return PICTURES if is_frame(type) else (MARKS if is_sign(type) else [])


static func _stone(tier: String) -> bool:
	return tier == "stone"


# ---------------------------------------------------------------- 충돌 덩어리

static func solids(type: String, tier: String, depth: float, host := 0) -> Array:
	var stone := _stone(tier)
	match type:
		"outer_wall":
			if stone:
				var o: PackedVector2Array = [Vector2(-0.5, -depth), Vector2(0.5, -depth), Vector2(0.36, 4.95), Vector2(-0.36, 4.95)]
				var side := Transform3D(Basis(Vector3.UP, PI * 0.5), Vector3.ZERO)
				return [PieceShapes.prism(o, -W * 0.5, W * 0.5, side), _post(0.7, 1.24, -depth, 3.7, 0.0)]
			var out: Array = [PieceShapes.box(Vector3(W, depth + 4.75, 0.48), Vector3(0, (4.75 - depth) * 0.5, 0))]
			for x: float in [-1.5, 1.5]:
				out.append(_strut(Vector3(x, 3.35, -0.42), Vector3(x, -0.5, -1.75)))
			return out
		"outer_gate":
			var hinge := hinge_x(tier)
			var w := hinge - 0.02
			var h := 4.3 if not stone else 4.4
			var out: Array = []
			for s: float in [-1.0, 1.0]:
				out.append(PieceShapes.box(Vector3(w, h, 0.16), Vector3(s * (hinge - w * 0.5), 0.09 + h * 0.5, 0)))
			for s: float in [-1.0, 1.0]:
				out.append(_post(0.8, 1.0, -depth, 5.15, s * 2.6) if stone else _post(0.58, 0.58, -depth, 5.3, s * 2.69))
			out.append(PieceShapes.box(Vector3(GATE_OPEN, 0.2, 0.2), Vector3(0, 4.64, 0)) if stone else PieceShapes.box(Vector3(4.8, 0.38, 0.38), Vector3(0, 4.73, 0)))
			if not stone:
				for s: float in [-1.0, 1.0]:
					out.append(_strut(Vector3(s * 2.69, 3.6, -0.3), Vector3(s * 2.69, -0.5, -1.9)))
			return out
		"wire_top":
			var fit: Array = WIRE_FIT[host]
			return [PieceShapes.box(Vector3(W * float(fit[1]), 0.66, 0.7), Vector3(0, float(fit[0]) + 0.33, 0))]
		"sign_post":
			return [PieceShapes.box(Vector3(0.09, 1.3, 0.09), Vector3(0, 0.6, 0)), PieceShapes.box(Vector3(0.9, 0.52, 0.09), Vector3(0, 1.48, 0.03))]
		"sign_large":
			return [_post(0.1, 0.1, -0.05, 1.5, -0.95, -0.03), _post(0.1, 0.1, -0.05, 1.5, 0.95, -0.03), PieceShapes.box(Vector3(2.48, 1.26, 0.12), Vector3(0, 2.1, 0.0))]
		"sign_hanging":
			return [PieceShapes.box(Vector3(0.05, 0.62, 0.78), Vector3(0, -0.19, 0.54))]
	if HUNG.has(type):
		var f: Array = HUNG[type]
		return [PieceShapes.box(Vector3(f[0], f[1], 0.06), Vector3(0, 0, 0.03))]
	return []


static func _post(w: float, d: float, y0: float, y1: float, x: float, z := 0.0) -> Dictionary:
	return PieceShapes.box(Vector3(w, y1 - y0, d), Vector3(x, (y0 + y1) * 0.5, z))


## 안쪽(-Z)으로 비스듬히 버틴 통나무.
static func _strut(top: Vector3, foot: Vector3) -> Dictionary:
	var d := top - foot
	return PieceShapes.box(Vector3(0.24, d.length(), 0.24), (top + foot) * 0.5, Basis(Vector3.RIGHT, atan2(d.z, d.y)))


## 문짝 경첩의 x(양쪽 대칭).
static func hinge_x(tier: String) -> float:
	return 2.18 if _stone(tier) else 2.38


## 덩어리마다의 경첩(PieceShapes.hinges 형식). 앞의 둘이 문짝이고 나머지는 움직이지 않는다. swing 1 = 안(-Z)으로, -1 = 밖으로 열림.
static func hinges(tier: String, swing: int) -> Array:
	var out: Array = []
	for s: float in [-1.0, 1.0]:
		out.append({"pivot": Vector3(s * hinge_x(tier), 0, 0), "axis": Vector3.UP, "turn": -s * swing * deg_to_rad(92.0)})
	for i in (3 if _stone(tier) else 5):
		out.append({"pivot": Vector3.ZERO, "axis": Vector3.UP, "turn": 0.0})
	return out


## 겹침 검사용. 담과 대문은 BuildingSystem이 땅과 다른 담을 빼고 본다.
static func query_solids(type: String) -> Array:
	match type:
		"outer_wall":
			return [PieceShapes.box(Vector3(W - 0.3, 4.9, 0.4), Vector3(0, 2.15, 0))]
		"outer_gate":
			return [PieceShapes.box(Vector3(W - 0.3, 4.9, 0.5), Vector3(0, 2.15, 0))]
		"sign_post":
			return [PieceShapes.box(Vector3(0.8, 0.5, 0.06), Vector3(0, 1.48, 0.03))]
		"sign_large":
			return [PieceShapes.box(Vector3(2.4, 2.2, 0.1), Vector3(0, 1.55, 0))]
		"sign_hanging":
			return [PieceShapes.box(Vector3(0.05, 0.6, 0.7), Vector3(0, -0.19, 0.55))]
	if HUNG.has(type):
		var f: Array = HUNG[type]
		return [PieceShapes.box(Vector3(float(f[0]) - 0.04, float(f[1]) - 0.04, 0.03), Vector3(0, 0, 0.045))]
	return []


## 볼록 덩어리에 선(from에서 dir로)이 처음 닿는 거리. 빗나가면 INF.
static func ray_hit(s: Dictionary, from: Vector3, dir: Vector3) -> float:
	var v: PackedVector3Array = s["verts"]
	var enter := -INF
	var leave := INF
	for f: Array in PieceShapes.faces(s):
		var n := PieceShapes.face_normal(v, f)
		var gap := n.dot(from - v[f[0]])
		var slope := n.dot(dir)
		if absf(slope) < 1e-6:
			if gap > 0.0:
				return INF
		elif slope < 0.0:
			enter = maxf(enter, -gap / slope)
		else:
			leave = minf(leave, -gap / slope)
	return enter if enter <= leave and enter >= 0.0 else INF


# ---------------------------------------------------------------- 이어 놓기

## 담의 두 끝(월드).
static func ends(xf: Transform3D) -> Array[Vector3]:
	return [xf * Vector3(-W * 0.5, 0, 0), xf * Vector3(W * 0.5, 0, 0)]


## 담 끝에 이어 붙이는 자리. joint = 이을 끝, from = 그 담의 변환, toward = 겨눈 곳, others = 둘레를 닫을 수 있는 다른 끝들.
## 바깥(+Z)은 이웃한 담과 같은 쪽을 본다.
static func follow(from: Transform3D, joint: Vector3, toward: Vector3, others: Array) -> Transform3D:
	var side := signf((from.affine_inverse() * joint).x)
	var out := from.basis.x * side
	var d := Vector3(toward.x - joint.x, 0, toward.z - joint.z)
	var bend := 0.0
	if d.length() > 0.4:
		bend = clampf(snappedf(out.signed_angle_to(d, Vector3.UP), BEND), -BEND_MAX, BEND_MAX)
	var dir := out.rotated(Vector3.UP, bend)
	for e: Vector3 in others:
		var to := Vector3(e.x - joint.x, 0, e.z - joint.z)
		if absf(to.length() - W) < CLOSE_GAP and dir.angle_to(to) < CLOSE_ANGLE:
			dir = to.normalized()
			break
	var x := dir * side
	return Transform3D(Basis(x, Vector3.UP, x.cross(Vector3.UP)), joint + dir * W * 0.5)


## 두 선분(위에서 본 평면)이 만나는가. 둘러싸였는지 볼 때 쓴다.
static func crosses(a: Vector3, b: Vector3, xf: Transform3D) -> bool:
	var e := ends(xf)
	# 이어진 자리의 틈으로 새지 않게 담을 조금 길게 본다
	var grow := (e[1] - e[0]) * 0.03
	return Geometry2D.segment_intersects_segment(Vector2(a.x, a.z), Vector2(b.x, b.z), Vector2(e[0].x - grow.x, e[0].z - grow.z), Vector2(e[1].x + grow.x, e[1].z + grow.z)) != null


# ---------------------------------------------------------------- 겉모습

## 보이는 조각들 [{mesh, xform, leaf(문짝 번호, 아니면 -1)}].
static func parts(type: String, tier: String, host := 0) -> Array:
	var kind := "stone" if _stone(tier) else "wood"
	match type:
		"outer_wall":
			return [_part("wall_" + kind)]
		"outer_gate":
			var x := hinge_x(tier)
			return [_part("gate_%s_frame" % kind), _part("gate_%s_left" % kind, Transform3D(Basis(), Vector3(-x, 0, 0)), 0), _part("gate_%s_right" % kind, Transform3D(Basis(), Vector3(x, 0, 0)), 1)]
		"wire_top":
			var fit: Array = WIRE_FIT[host]
			return [_part("wire_top", Transform3D(Basis.from_scale(Vector3(fit[1], 1, 1)), Vector3(0, fit[0], 0)))]
	return [_part(type)]


static func _part(file: String, xf := Transform3D.IDENTITY, leaf := -1) -> Dictionary:
	return {"mesh": load(DIR + file + ".res"), "xform": xf, "leaf": leaf}


## 모델의 면 재질: 부서질수록 어둡게, 간판·액자 면은 고른 그림(mark)과 칠한 색으로. 그대로면 null(모델 것).
static func material(base: Material, dmg: float, mark: int, color: String) -> Material:
	var dark := int(dmg * 4.0)
	var file := base.resource_path.get_file()
	var face := file in ["sign_face.tres", "picture_face.tres"]
	if not face and dark == 0:
		if not _known.has(base):
			_known[base] = true
			SurfaceMaterials.follow_relief(base)
		return null
	var key := "%s|%d|%d|%s" % [file, dark, mark if face else 0, color if face else ""]
	if not _mats.has(key):
		var copy := base.duplicate()
		if face:
			var m: StandardMaterial3D = copy
			var grid := Vector2i(6, 4) if file == "sign_face.tres" else Vector2i(4, 2)
			m.uv1_offset = Vector3(float(mark % grid.x) / grid.x, float(mark / grid.x) / grid.y, 0)
			if file == "sign_face.tres" and not color.is_empty():
				m.albedo_color = DecorDB.color(color)
		copy.set("albedo_color", (copy.get("albedo_color") as Color).darkened(dark * 0.1))  # StandardMaterial3D 또는 SurfaceMat
		SurfaceMaterials.follow_relief(copy)
		_mats[key] = copy
	return _mats[key]


static var _icons: Dictionary = {}


## 고르는 메뉴에 쓰는 그림 한 칸.
static func mark_icon(type: String, mark: int) -> Texture2D:
	var frame := is_frame(type)
	var key := "%s|%d" % [frame, mark]
	if not _icons.has(key):
		var grid := Vector2i(4, 2) if frame else Vector2i(6, 4)
		var at := AtlasTexture.new()
		at.atlas = load("res://assets/textures/signs/" + ("pictures.jpg" if frame else "marks.png"))
		var cell := at.atlas.get_size() / Vector2(grid)
		at.region = Rect2(Vector2(mark % grid.x, mark / grid.x) * cell, cell)
		_icons[key] = at
	return _icons[key]
