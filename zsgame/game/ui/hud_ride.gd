## 말·차·배·열차를 모는 동안의 글과 낚시 막대.
class_name HudRide
extends RefCounted

var hud: Hud

const BRAKE_NOTICE_SEC := 3.0  # 열차가 역에 서려면 제동해야 할 때를 이만큼 먼저 알린다
var ride_label: Label
var fish_bar := FishingBar.new()
var flight_dial := FlightDial.new()


func _init(h: Hud) -> void:
	hud = h


## 열차를 모는 동안: 속도·다음 역·연료와 조작 안내.
func refresh_ride(p: Player) -> void:
	fish_bar.refresh(p)
	flight_dial.refresh(p)
	ride_label.visible = p != null and p.seat.is_mounted() and not p.stats.dead
	if not ride_label.visible:
		return
	if p.seat.mount != null:
		ride_label.text = _horse_text(p.seat.mount)
		return
	if p.seat.driving != null:
		ride_label.text = _vehicle_text(p.seat.driving)
		return
	var sys := p.seat.riding
	var info := sys.ride_info()
	var fs := FacilitySystem.find(hud.get_tree())
	var power := L.t("전력망으로 달리는 중") if fs != null and fs.grid_on() else "%s %.1f/%d" % [ItemDB.get_display_name(sys.fuel_item()), sys.fuel, sys.tank()]
	var brake := sys.stopping_distance()
	var near := brake > 1.0 and float(info[2]) < brake + float(info[0]) / 3.6 * BRAKE_NOTICE_SEC
	var note := ("\n" + L.t("곧 역입니다. [%s]로 멈추세요") % InputSetup.first_key("move_back")) if near else ""
	var here := sys.stopped_at()
	if not here.is_empty():
		note = "\n" + L.t("%s에 섰습니다. 조작대를 놓고 승강장으로 내리세요") % MetroMap.station_name(here)
	ride_label.text = L.t("%d km/h · 다음 %s %dm · %s") % [roundi(info[0]), info[1], roundi(info[2]), power] \
		+ note \
		+ "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 조작대 놓기") % [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("interact")]


## 말을 탄 동안: 속도·지구력·체력·배부름과 조작 안내.
func _horse_text(horse: Animal) -> String:
	var r := horse.ride
	var top := L.t("%d km/h · 지구력 %d%% · 말 체력 %d%% · 배부름 %d%%") % [roundi(absf(r.v) * 3.6), roundi(r.stamina / float(r.cfg["stamina"]) * 100.0), roundi(horse.health / horse.max_health * 100.0), roundi(r.fed)]
	if r.tired:
		top += " · " + L.t("지침")
	return top + "\n" + L.t("[%s] 앞으로 · [%s] 전속력 · [%s] 멈춤·뒤로 · [%s] 뛰어넘기 · [%s] 내리기") % [InputSetup.first_key("move_forward"), InputSetup.first_key("sprint"), InputSetup.first_key("move_back"), InputSetup.first_key("jump"), InputSetup.first_key("interact")]


## 차를 모는 동안: 속도·연료·차체·짐과 조작 안내. 못 가는 까닭이 있으면 그것부터.
func _vehicle_text(car: Vehicle) -> String:
	var top := L.t("%d km/h · 연료 %d/%d · 차체 %d%% · 짐 %d/%d") % [roundi(absf(car.drive.v) * 3.6), ceili(car.fuel), int(car.def["tank"]), car.hp_percent(), car.cargo_count(), int(car.def["capacity"])]
	if not car.why_not().is_empty():
		top = car.why_not()
	if hud.player().seat.place != 0:  # 옆자리는 몰지 않는다
		return top + "\n" + L.t("[%s] 내리기") % InputSetup.first_key("interact")
	if car is Boat:
		return _boat_text(car, top)
	if car is Heli:
		return _heli_text(car)
	if car.wedged:
		top += "\n" + L.t("[%s] 끼인 차 끌어내기") % InputSetup.first_key("reload")
	var gate := GameCommands.build.garage_ahead(hud.player())
	var keys := [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("jump"), InputSetup.first_key("toggle_light"), InputSetup.first_key("interact")]
	if gate != null:  # 이때 좌클릭은 경적이 아니라 문이다
		top += "\n" + (L.t("[좌클릭] 대문 %s") if gate.is_outer_gate() else L.t("[좌클릭] 차고 문 %s")) % (L.t("닫기") if gate.is_open else L.t("열기"))
		return top + "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 손 브레이크 · [%s] 전조등 · [%s] 내리기") % keys
	return top + "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 손 브레이크 · [%s] 전조등 · [좌클릭] 경적 · [%s] 내리기") % keys


## 헬기를 모는 동안: 속도·높이·연료·차체·짐. 시동이 걸리는 동안은 날개 회전, 못 나는 까닭이 있으면 그것부터.
func _heli_text(heli: Heli) -> String:
	var a := heli.air()
	var top := L.t("%d km/h · 높이 %dm · 연료 %d/%d · 차체 %d%% · 짐 %d/%d") % [roundi(Vector2(heli.pace().x, heli.pace().z).length() * 3.6), roundi(a.height), ceili(heli.fuel), int(heli.def["tank"]), heli.hp_percent(), heli.cargo_count(), int(heli.def["capacity"])]
	if not heli.why_not().is_empty():
		top = heli.why_not()
	elif a.rotor < HeliDrive.TAKE_OFF:
		top = L.t("날개가 도는 중 %d%% · 연료 %d/%d · 차체 %d%%") % [roundi(a.rotor / HeliDrive.TAKE_OFF * 100.0), ceili(heli.fuel), int(heli.def["tank"]), heli.hp_percent()]
	if heli.wedged:
		top += "\n" + L.t("[%s] 헬기를 평평한 땅으로 끌어내기") % InputSetup.first_key("reload")
	return top + "\n" + L.t("[%s] 상승 · [%s] 하강 · [%s][%s] 방향 · [마우스] 기울이기\n[%s] 제자리에 멈추기 · [우클릭] 둘러보기 · [%s] 전조등 · [%s] 내리기") \
		% [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("move_left"), InputSetup.first_key("move_right"), InputSetup.first_key("jump"), InputSetup.first_key("toggle_light"), InputSetup.first_key("interact")]


## 배를 모는 동안. 열린 배라 좌클릭은 손에 든 것에 쓴다.
func _boat_text(boat: Boat, top: String) -> String:
	if boat.is_row() and boat.why_not().is_empty():
		top = L.t("%.1f km/h · 선체 %d%% · 짐 %d/%d") % [absf(boat.drive.v) * 3.6, boat.hp_percent(), boat.cargo_count(), int(boat.def["capacity"])]
	elif boat.why_not().is_empty():
		top = L.t("%d km/h · 연료 %d/%d · 선체 %d%% · 짐 %d/%d") % [roundi(absf(boat.drive.v) * 3.6), ceili(boat.fuel), int(boat.def["tank"]), boat.hp_percent(), boat.cargo_count(), int(boat.def["capacity"])]
	if boat.wedged:
		top += "\n" + L.t("[%s] 걸린 배를 물로 밀기") % InputSetup.first_key("reload")
	var keys := [InputSetup.first_key("move_forward"), InputSetup.first_key("move_back"), InputSetup.first_key("jump")]
	if boat.is_row():
		return top + "\n" + L.t("[%s] 노 젓기 · [%s] 뒤로 · [%s] 멈추기 · [%s] 내리기") % (keys + [InputSetup.first_key("interact")])
	return top + "\n" + L.t("[%s] 가속 · [%s] 제동·후진 · [%s] 멈추기 · [%s] 전조등 · [%s] 내리기") % (keys + [InputSetup.first_key("toggle_light"), InputSetup.first_key("interact")])
