## 섬 지도 그림(월드 판 3): 땅·바다·강·도로·마을과 모눈. 게임 안 지도 창과 새 게임 화면의 미리보기가 같이 쓴다.
## 바탕 그림은 작업 스레드에서 한 번만 그리고(섬 전체 격자), 선과 표시는 그 위에 벡터로 그린다.
class_name MapView
extends Control

## 바탕 그림: 섬 격자 한 칸(16m)을 이만큼의 화소로
const PX_PER_CELL := 2
## 모눈 한 칸(m)과 이름(A1 … Z1, AA1 …). 섬 크기와 관계없이 같다.
const GRID_M := 146.3
const MAX_ZOOM := 6.0
const WATER_DEEP := Color(0.11, 0.21, 0.28)
const WATER_SHALLOW := Color(0.25, 0.42, 0.46)
const RIVER := Color(0.24, 0.42, 0.52)
const ROAD := Color(0.13, 0.12, 0.11)
const METRO := Color(0.97, 0.76, 0.22)
const TOXIC := Color("b7c23a")
const ZONE := Color(0.97, 0.97, 0.92, 0.6)
const TOWN := Color(0.95, 0.85, 0.55)

var gen: TerrainGen
var show_towns := true
## 확대(1 = 섬 전체)와 가운데에 둘 곳(월드 XZ). 섬 지도 밖이 보이지 않게 맞춘다.
var zoom := 1.0
var focus := Vector2.ZERO
## 표시들 [{pos(월드 XZ), color, size, yaw(있으면 화살표), glyph(원 대신 글자), label, label_zoom(이만큼 확대해야 이름을 적음)}]
var markers: Array = []
var _tex: ImageTexture
var _task := -1
var _image: Image  # 작업 스레드가 다 그리면 채워짐
var _job_gen: TerrainGen
var _make := Callable()  # 섬을 작업 스레드에서 만들 때 부를 함수(set_source)
var _job_make := Callable()
var _towns: Array = []
var _zones: Array = []  # 기후 지역 이름 [{name, pos}]
var _facilities: Array = []
var _metro: MetroMap


func _init() -> void:
	mouse_filter = Control.MOUSE_FILTER_IGNORE
	clip_contents = true


## 다른 섬으로 바꾼다(그림은 뒤에서 그리고, 끝나면 나타남).
func set_gen(g: TerrainGen) -> void:
	if g == gen:
		return
	gen = g
	_make = Callable()
	_clear()
	if _task < 0 and g != null and g.island != null:
		_start_job()


## 섬 만들기(약 0.5초)까지 작업 스레드에 맡긴다. make = TerrainGen을 돌려주는 함수. 끝나면 gen이 채워진다.
func set_source(make: Callable) -> void:
	gen = null
	_make = make
	_clear()
	if _task < 0:
		_start_job()


func _clear() -> void:
	_tex = null
	_towns = []
	_facilities = []
	_metro = null
	queue_redraw()


func is_drawn() -> bool:
	return _tex != null


func _start_job() -> void:
	_job_gen = gen
	_job_make = _make
	_image = null
	_task = WorkerThreadPool.add_task(_paint_job, true, "island map")


func _paint_job() -> void:
	if _job_gen == null:
		_job_gen = _job_make.call()
	if show_towns:
		_job_gen.atlas.all_towns()  # 처음이면 여기서 계산해 둔다
		_job_gen.atlas.facilities()
		_job_gen.atlas.metro()
	_image = paint(_job_gen)


func _process(_delta: float) -> void:
	if _task >= 0 and WorkerThreadPool.is_task_completed(_task):
		_finish_job()


func _finish_job() -> void:
	WorkerThreadPool.wait_for_task_completion(_task)
	_task = -1
	if _job_make != _make or (_job_make.is_null() and _job_gen != gen):  # 그리는 사이에 다른 섬으로 바뀜
		if not _make.is_null() or (gen != null and gen.island != null):
			_start_job()
		return
	gen = _job_gen
	_tex = ImageTexture.create_from_image(_image)
	if show_towns:
		_towns = gen.atlas.all_towns()
		_facilities = gen.atlas.facilities()
		_metro = gen.atlas.metro()
		_zones = gen.zone_names()
	queue_redraw()


func _exit_tree() -> void:
	if _task >= 0:
		WorkerThreadPool.wait_for_task_completion(_task)
		_task = -1


## 기다렸다가 바로 완성한다(시험·캡처용).
func finish_now() -> void:
	while _task >= 0:
		_finish_job()


# ---------------------------------------------------------------- 좌표

func world_rect() -> Rect2:
	return rect_of(gen)


static func rect_of(g: TerrainGen) -> Rect2:
	var isl := g.island
	var half := isl.cell * 0.5
	return Rect2(isl.origin - Vector2(half, half), Vector2.ONE * isl.n * isl.cell)


## 지금 보이는 월드 범위.
func visible_rect() -> Rect2:
	var all := world_rect()
	var part := all.size / clampf(zoom, 1.0, MAX_ZOOM)
	return Rect2((focus - part * 0.5).clamp(all.position, all.end - part), part)


func to_map(p: Vector2) -> Vector2:
	var r := visible_rect()
	return (p - r.position) / r.size * size


func to_world(m: Vector2) -> Vector2:
	var r := visible_rect()
	return r.position + m / size * r.size


## 지도 위의 점 at(화소) 밑의 땅이 그대로 있게 확대·축소한다.
func zoom_at(at: Vector2, factor: float) -> void:
	var p := to_world(at)
	zoom = clampf(zoom * factor, 1.0, MAX_ZOOM)
	var part := world_rect().size / zoom
	focus = p + (Vector2(0.5, 0.5) - at / size) * part
	focus = visible_rect().get_center()
	queue_redraw()


## 지도를 화소만큼 끌어 옮긴다.
func pan(by: Vector2) -> void:
	focus = visible_rect().get_center() - by / size * visible_rect().size
	focus = visible_rect().get_center()
	queue_redraw()


## 모눈 칸 이름: 서→동 A, B, … Z, AA, …, 북→남 1, 2, …
func cell_name(p: Vector2) -> String:
	return cell_of(gen, p)


static func cell_of(g: TerrainGen, p: Vector2) -> String:
	var box := rect_of(g)
	var c := ((p - box.position) / GRID_M).floor()
	var cols := ceili(box.size.x / GRID_M)
	if c.x < 0 or c.y < 0 or c.x >= cols or c.y >= cols:
		return "-"
	return "%s%d" % [column_name(int(c.x)), int(c.y) + 1]


static func column_name(i: int) -> String:
	return String.chr(65 + i) if i < 26 else String.chr(64 + i / 26) + String.chr(65 + i % 26)


# ---------------------------------------------------------------- 그리기

## 땅·바다 바탕 그림(순수 계산). 북서쪽에서 빛이 드는 음영.
static func paint(g: TerrainGen) -> Image:
	var isl := g.island
	var side := isl.n * PX_PER_CELL
	var data := PackedByteArray()
	data.resize(side * side * 3)
	var step := isl.cell / PX_PER_CELL
	var start := isl.origin - Vector2.ONE * (isl.cell - step) * 0.5
	var k := 0
	for j in side:
		var z := start.y + j * step
		for i in side:
			var x := start.x + i * step
			var h := isl.coarse(x, z)
			var c: Color
			if h < isl.sea:
				c = WATER_SHALLOW.lerp(WATER_DEEP, clampf((isl.sea - h) / 9.0, 0.0, 1.0))
			else:
				c = GroundPaint.base_color(g, x, z)
				var light := (h - isl.coarse(x - 10.0, z - 10.0)) * 0.055
				c = c.lightened(clampf(light, 0.0, 0.35)) if light > 0.0 else c.darkened(clampf(-light, 0.0, 0.5))
			data[k] = int(clampf(c.r, 0.0, 1.0) * 255.0)
			data[k + 1] = int(clampf(c.g, 0.0, 1.0) * 255.0)
			data[k + 2] = int(clampf(c.b, 0.0, 1.0) * 255.0)
			k += 3
	return Image.create_from_data(side, side, false, Image.FORMAT_RGB8, data)


func _draw() -> void:
	draw_rect(Rect2(Vector2.ZERO, size), WATER_DEEP)
	if gen == null and _task < 0 or gen != null and gen.island == null:
		return
	if _tex == null:
		_text(size * 0.5 + Vector2(-60, 0), L.t("지도를 그리는 중…"), Color(0.8, 0.85, 0.88))
		return
	var all := world_rect()
	var part := visible_rect()
	var tex_scale := _tex.get_size() / all.size
	draw_texture_rect_region(_tex, Rect2(Vector2.ZERO, size), Rect2((part.position - all.position) * tex_scale, part.size * tex_scale))
	var scale_px := size.x / part.size.x
	for l in gen.island.rivers.lines:
		_line(l, RIVER, maxf(9.0 * scale_px, 1.6))
	for l in gen.island.roads.lines:
		_line(l, ROAD, maxf(9.0 * scale_px, 1.8))
	if _metro != null:  # 지하철: 어두운 띠 위의 노란 점선
		_line(_metro.line, Color(0, 0, 0, 0.45), 4.0)
		_dashes(_metro.line, METRO)
	for t: Dictionary in gen.toxic_zones():
		_toxic_area(t, scale_px)
	_draw_grid()
	if size.x > 420.0:
		for zn: Dictionary in _zones:
			var label := L.t(zn["name"])
			var wide := get_theme_default_font().get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, 26).x
			_text(to_map(zn["pos"]) - Vector2(wide * 0.5, 0), label, ZONE, 26)
	for t: Dictionary in _towns:
		var c := to_map((t["bbox"] as Rect2).get_center())
		draw_rect(Rect2(c - Vector2(4, 4), Vector2(8, 8)), Color(0, 0, 0, 0.7))
		draw_rect(Rect2(c - Vector2(3, 3), Vector2(6, 6)), TOWN)
		if size.x > 420.0 and scale_px > 0.2:  # 섬 전체를 볼 때는 이름이 겹치므로 표시만
			_text(c + Vector2(8, 5), L.t("마을"), TOWN, 13)
	for s: Dictionary in _metro.stations if _metro != null else []:
		var c := to_map(s["center"])
		draw_circle(c, 5.5, Color(0, 0, 0, 0.8))
		draw_circle(c, 4.2, METRO)
		draw_circle(c, 2.0, Color(0.1, 0.1, 0.1))
	for f: Dictionary in _facilities:
		var c := to_map(f["center"])
		var col := Color.from_string(str(f["def"]["color"]), Color.ORANGE_RED)
		for e: Array in [[7.5, Color(0, 0, 0, 0.75)], [6.0, col]]:  # 마을보다 큰 마름모
			var r: float = e[0]
			draw_colored_polygon(PackedVector2Array([c + Vector2(0, -r), c + Vector2(r, 0), c + Vector2(0, r), c + Vector2(-r, 0)]), e[1])
		if size.x > 420.0:
			_text(c + Vector2(10, 5), L.t(f["name"]), col.lightened(0.25), 13)
	for m: Dictionary in markers:
		_marker(m)


## 오염 지대: 누런 녹색 원과 점선 둘레, 큰 지도에는 이름.
func _toxic_area(t: Dictionary, scale_px: float) -> void:
	var c := to_map(t["center"])
	var r := float(t["air"]) * scale_px
	draw_circle(c, r, Color(TOXIC, 0.28))
	for k in 18:
		draw_arc(c, r, TAU * k / 18.0, TAU * (k + 0.55) / 18.0, 5, Color(TOXIC, 0.9), 1.6, true)
	if size.x > 420.0:
		var label := L.t(t["name"])
		var wide := get_theme_default_font().get_string_size(label, HORIZONTAL_ALIGNMENT_LEFT, -1, 14).x
		_text(c + Vector2(-wide * 0.5, -r - 6.0), label, TOXIC.lightened(0.2), 14)


func _line(l: PathLine, c: Color, width: float) -> void:
	var pts := PackedVector2Array()
	for i in range(0, l.pts.size(), 3):
		pts.append(to_map(l.pts[i]))
	pts.append(to_map(l.pts[l.pts.size() - 1]))
	draw_polyline(pts, c, width, true)


func _dashes(l: PathLine, c: Color) -> void:
	var t := 0.0
	while t < l.length():
		draw_line(to_map(l.point(t)), to_map(l.point(minf(t + 28.0, l.length()))), c, 2.0, true)
		t += 48.0


## 모눈: 칸이 크게 보이면 칸마다 이름을, 작으면 위쪽에 글자·왼쪽에 숫자만 적는다.
func _draw_grid() -> void:
	var all := world_rect()
	var cells := ceili(all.size.x / GRID_M)
	var px := GRID_M / visible_rect().size.x * size.x
	var at := to_map(all.position)
	var c := Color(0, 0, 0, 0.16)
	for i in range(1, cells):
		draw_line(Vector2(at.x + i * px, 0), Vector2(at.x + i * px, size.y), c, 1.0)
		draw_line(Vector2(0, at.y + i * px), Vector2(size.x, at.y + i * px), c, 1.0)
	if size.x < 420.0:
		return
	var ink := Color(1, 1, 1, 0.5)
	if px < 36.0:
		for i in cells:
			_text(Vector2(at.x + i * px + 3.0, 11), column_name(i), ink, 10)
			if i > 0:
				_text(Vector2(2, at.y + i * px + 13.0), str(i + 1), ink, 10)
		return
	for j in cells:
		for i in cells:
			var p := at + Vector2(i, j) * px
			if p.x > -px and p.y > -px and p.x < size.x and p.y < size.y:
				_text(p + Vector2(4, 13), "%s%d" % [column_name(i), j + 1], ink, 11)


func _marker(m: Dictionary) -> void:
	var p := to_map(m["pos"])
	var s := float(m.get("size", 5.0))
	if m.has("yaw"):
		# 화살표: 북쪽(-Z)이 위. 플레이어 회전(Y축, 반시계)을 그대로 쓴다
		var f := Vector2(-sin(m["yaw"]), -cos(m["yaw"]))
		var side := f.orthogonal()
		var tri := PackedVector2Array([p + f * s * 1.6, p - f * s + side * s, p - f * s * 0.4, p - f * s - side * s])
		draw_colored_polygon(tri, m["color"])
		tri.append(tri[0])
		draw_polyline(tri, Color.BLACK, 1.5, true)
	elif m.has("glyph"):
		var px := roundi(s * 2.6)
		draw_circle(p, s + 2.0, Color(0, 0, 0, 0.6))
		var w := get_theme_default_font().get_string_size(m["glyph"], HORIZONTAL_ALIGNMENT_LEFT, -1, px).x
		_text(p + Vector2(-w * 0.5, px * 0.36), m["glyph"], m["color"], px)
	else:
		draw_circle(p, s + 1.0, Color(0, 0, 0, 0.75))
		draw_circle(p, s, m["color"])
	if m.has("label") and zoom >= float(m.get("label_zoom", 0.0)):
		_text(p + Vector2(s + 5, 5), m["label"], m["color"], 13)


func _text(at: Vector2, text: String, c: Color, px := 15) -> void:
	var f := get_theme_default_font()
	draw_string_outline(f, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, 4, Color(0, 0, 0, c.a * 0.8))
	draw_string(f, at, text, HORIZONTAL_ALIGNMENT_LEFT, -1, px, c)
