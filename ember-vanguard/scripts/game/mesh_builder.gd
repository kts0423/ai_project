class_name MeshBuilder
extends RefCounted
## 코드로 3D 메시를 만드는 도구. 구·회전체(lathe)·원기둥/원뿔·상자·도넛을 정점 색과 함께 한 메시로 합친다.
## 정점 색의 알파는 셰이더 플래그로 쓴다: 1.0 = 일반(외곽선 있음), 0.8 = 외곽선 없음, 0.6 미만 = 발광(외곽선 없음).
## 앞면 판정: Godot은 시계 방향(바깥에서 볼 때)을 앞면으로 본다. 모든 생성 함수가 이 규칙을 따른다.

const LINE := 1.0
const NOLINE := 0.8
const EMIT := 0.3
const EMIT_HI := 0.02

var verts := PackedVector3Array()
var norms := PackedVector3Array()
var cols := PackedColorArray()
var idx := PackedInt32Array()


static func c(hex: String, flag := LINE) -> Color:
	var col := Color(hex).srgb_to_linear()
	col.a = flag
	return col


static func cf(col: Color, flag := LINE) -> Color:
	var o := col.srgb_to_linear()
	o.a = flag
	return o


## 격자 삼각형 (행: 위→아래, 열: 둘레 방향). 구와 같은 배치를 가정한다.
func _grid(base: int, rows: int, seg: int) -> void:
	for i in rows:
		for j in seg:
			var a := base + i * (seg + 1) + j
			var b := a + seg + 1
			idx.append_array([a, b, a + 1, a + 1, b, b + 1])


## 타원체. r = 반지름(x,y,z), th0~th1 = 위쪽 극에서의 각도 범위(부분 구), rot = 방향
func sphere(center: Vector3, r: Vector3, col: Color, seg := 14, rings := 9, rot := Basis(), th0 := 0.0, th1 := PI) -> MeshBuilder:
	var base := verts.size()
	var nb := rot.inverse().transposed()
	for i in rings + 1:
		var th := lerpf(th0, th1, float(i) / rings)
		var y := cos(th)
		var sr := sin(th)
		for j in seg + 1:
			var ph := TAU * j / seg
			var n := Vector3(sr * cos(ph), y, sr * sin(ph))
			verts.append(center + rot * Vector3(n.x * r.x, n.y * r.y, n.z * r.z))
			norms.append((rot * Vector3(n.x / r.x, n.y / r.y, n.z / r.z)).normalized())
			cols.append(col)
	_grid(base, rings, seg)
	return self


## 회전체: profile = [(반지름, 높이)] 위에서 아래 순서. Y축을 rot로 돌린 뒤 center에 놓는다.
func lathe(profile: Array, center: Vector3, col: Color, seg := 14, rot := Basis(), scale_z := 1.0) -> MeshBuilder:
	var base := verts.size()
	var n := profile.size()
	for i in n:
		var p: Vector2 = profile[i]
		var pa: Vector2 = profile[maxi(i - 1, 0)]
		var pb: Vector2 = profile[mini(i + 1, n - 1)]
		var t := pb - pa
		var n2 := Vector2(-t.y, t.x).normalized()
		if t.length() < 1e-6:
			n2 = Vector2(0, 1)
		for j in seg + 1:
			var ph := TAU * j / seg
			var cp := cos(ph)
			var sp := sin(ph)
			verts.append(center + rot * Vector3(p.x * cp, p.y, p.x * sp * scale_z))
			norms.append((rot * Vector3(n2.x * cp, n2.y, n2.x * sp / maxf(scale_z, 0.01))).normalized())
			cols.append(col)
	_grid(base, n - 1, seg)
	return self


## a→b 방향 원뿔대 (r0: a쪽, r1: b쪽). 양 끝 뚜껑 포함.
func tube(a: Vector3, b: Vector3, r0: float, r1: float, col: Color, seg := 10, caps := true) -> MeshBuilder:
	var d := b - a
	var h := d.length()
	if h < 1e-5:
		return self
	var rot := _basis_y(d / h)
	var prof: Array = []
	if caps:
		prof.append(Vector2(0.0, h))
	prof.append(Vector2(r1, h))
	prof.append(Vector2(r0, 0.0))
	if caps:
		prof.append(Vector2(0.0, 0.0))
	# 옆면 법선이 매끄럽도록 뚜껑 경계를 두 번 넣는다
	if caps:
		prof = [Vector2(0.0, h), Vector2(r1, h), Vector2(r1, h), Vector2(r0, 0.0), Vector2(r0, 0.0), Vector2(0.0, 0.0)]
	_lathe_hard(prof, a, col, seg, rot)
	return self


## 모서리를 살린 회전체: 인접한 같은 점 쌍은 법선을 각 면 방향으로 따로 계산
func _lathe_hard(profile: Array, center: Vector3, col: Color, seg: int, rot: Basis) -> void:
	var n := profile.size()
	var base := verts.size()
	for i in n:
		var p: Vector2 = profile[i]
		var t: Vector2
		if i + 1 < n and (profile[i + 1] as Vector2).distance_to(p) > 1e-6:
			t = (profile[i + 1] as Vector2) - p
		else:
			t = p - (profile[maxi(i - 1, 0)] as Vector2)
		if i > 0 and i + 1 < n and (profile[i - 1] as Vector2).distance_to(p) > 1e-6 and (profile[i + 1] as Vector2).distance_to(p) > 1e-6:
			t = (profile[i + 1] as Vector2) - (profile[i - 1] as Vector2)
		var n2 := Vector2(-t.y, t.x).normalized()
		for j in seg + 1:
			var ph := TAU * j / seg
			verts.append(center + rot * Vector3(p.x * cos(ph), p.y, p.x * sin(ph)))
			norms.append((rot * Vector3(n2.x * cos(ph), n2.y, n2.x * sin(ph))).normalized())
			cols.append(col)
	_grid(base, n - 1, seg)


## 상자 (center, 반크기 he, 방향 rot)
func box(center: Vector3, he: Vector3, col: Color, rot := Basis()) -> MeshBuilder:
	var faces := [
		[Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(0, 1, 0)],
		[Vector3(-1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1)],
		[Vector3(0, 1, 0), Vector3(1, 0, 0), Vector3(0, 0, 1)],
		[Vector3(0, -1, 0), Vector3(0, 0, 1), Vector3(1, 0, 0)],
		[Vector3(0, 0, 1), Vector3(0, 1, 0), Vector3(1, 0, 0)],
		[Vector3(0, 0, -1), Vector3(1, 0, 0), Vector3(0, 1, 0)],
	]
	for f in faces:
		var n: Vector3 = f[0]
		var u: Vector3 = f[1]
		var v: Vector3 = f[2]
		var base := verts.size()
		var corners := [-u - v, u - v, u + v, -u + v]
		for k in 4:
			var p: Vector3 = n + corners[k]
			verts.append(center + rot * Vector3(p.x * he.x, p.y * he.y, p.z * he.z))
			norms.append(rot * n)
			cols.append(col)
		# u×v = n 이면 반시계 → 시계 방향으로 뒤집어 넣는다
		if u.cross(v).dot(n) > 0:
			idx.append_array([base, base + 2, base + 1, base, base + 3, base + 2])
		else:
			idx.append_array([base, base + 1, base + 2, base, base + 2, base + 3])
	return self


## 도넛 (축 = rot의 Y). arc < TAU 이면 일부만
func torus(center: Vector3, big_r: float, small_r: float, col: Color, seg := 20, rings := 8, rot := Basis(), arc := TAU, arc0 := 0.0) -> MeshBuilder:
	var base := verts.size()
	for i in rings + 1:
		var th := PI / 2.0 - TAU * float(i) / rings
		for j in seg + 1:
			var ph := arc0 + arc * j / seg
			var n := Vector3(cos(th) * cos(ph), sin(th), cos(th) * sin(ph))
			var p := Vector3((big_r + small_r * cos(th)) * cos(ph), small_r * sin(th), (big_r + small_r * cos(th)) * sin(ph))
			verts.append(center + rot * p)
			norms.append(rot * n)
			cols.append(col)
	_grid(base, rings, seg)
	return self


## 납작한 별/꽃잎 같은 다각형 판 (두께 있음): pts는 XY 평면 점들(볼록 다각형), 두께 방향 Z
func slab(pts_in: PackedVector2Array, center: Vector3, thick: float, col: Color, rot := Basis()) -> MeshBuilder:
	var n := pts_in.size()
	# 점 순서가 시계 방향이면 뒤집어서 항상 반시계로 처리 (면 방향·옆면 법선이 맞도록)
	var area := 0.0
	for k in n:
		var q0 := pts_in[k]
		var q1 := pts_in[(k + 1) % n]
		area += q0.x * q1.y - q1.x * q0.y
	var pts := pts_in
	if area < 0.0:
		pts = PackedVector2Array()
		for k in range(n - 1, -1, -1):
			pts.append(pts_in[k])
	var cz := thick * 0.5
	# 앞면(+Z)과 뒷면(-Z)
	for side in [1.0, -1.0]:
		var base := verts.size()
		var nn := rot * Vector3(0, 0, side)
		verts.append(center + rot * Vector3(0, 0, cz * side))
		norms.append(nn)
		cols.append(col)
		for p in pts:
			verts.append(center + rot * Vector3(p.x, p.y, cz * side))
			norms.append(nn)
			cols.append(col)
		for k in n:
			var a := base + 1 + k
			var b := base + 1 + (k + 1) % n
			# +Z에서 볼 때 점들이 반시계로 주어지면 (중심, b, a)가 시계 방향
			if side > 0:
				idx.append_array([base, b, a])
			else:
				idx.append_array([base, a, b])
	# 옆면
	for k in n:
		var p0 := pts[k]
		var p1 := pts[(k + 1) % n]
		var e := p1 - p0
		var on := Vector3(e.y, -e.x, 0).normalized()
		var base2 := verts.size()
		for q in [Vector3(p0.x, p0.y, cz), Vector3(p1.x, p1.y, cz), Vector3(p1.x, p1.y, -cz), Vector3(p0.x, p0.y, -cz)]:
			verts.append(center + rot * q)
			norms.append(rot * on)
			cols.append(col)
		idx.append_array([base2, base2 + 1, base2 + 2, base2, base2 + 2, base2 + 3])
	return self


## 다른 빌더 내용을 변환해 합친다
func merge(other: MeshBuilder, xf := Transform3D.IDENTITY) -> MeshBuilder:
	var base := verts.size()
	var nb := xf.basis.inverse().transposed()
	for i in other.verts.size():
		verts.append(xf * other.verts[i])
		norms.append((nb * other.norms[i]).normalized())
		cols.append(other.cols[i])
	for k in other.idx:
		idx.append(base + k)
	return self


## from 번째 정점부터 높이(y0~y1)에 따라 색을 굽는다: 아래는 dark배로 어둡게, 위는 light만큼 흰색 쪽으로. 뒷모습도 입체로 보이게 한다.
func shade_y(from: int, y0: float, y1: float, dark: float, light: float) -> MeshBuilder:
	for i in range(from, verts.size()):
		var t := clampf((verts[i].y - y0) / (y1 - y0), 0.0, 1.0)
		var c0 := cols[i]
		var f := lerpf(dark, 1.0, smoothstep(0.0, 0.55, t))
		var o := Color(c0.r * f, c0.g * f, c0.b * f, c0.a)
		o = o.lerp(Color(1, 1, 1, c0.a), light * smoothstep(0.55, 1.0, t))
		o.a = c0.a
		cols[i] = o
	return self


func is_empty() -> bool:
	return verts.is_empty()


func commit() -> ArrayMesh:
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_NORMAL] = norms
	arr[Mesh.ARRAY_COLOR] = cols
	arr[Mesh.ARRAY_INDEX] = idx
	var m := ArrayMesh.new()
	if not verts.is_empty():
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
	return m


static func _basis_y(d: Vector3) -> Basis:
	var up := Vector3.UP
	if d.dot(up) > 0.9999:
		return Basis()
	if d.dot(up) < -0.9999:
		return Basis(Vector3(1, 0, 0), PI)
	return Basis(Quaternion(up, d))


## Y축을 d 방향으로 돌리는 회전 (외부 사용)
static func align_y(d: Vector3) -> Basis:
	return _basis_y(d.normalized())
