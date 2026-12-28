## 물건이 무엇을 하는지 한두 줄로 적는다: 먹거나 쓰면 생기는 일, 무기의 세기, 입는 것이 막는 정도. 수치는 items.json에서 그대로 읽는다.
class_name ItemFacts
extends RefCounted

const TOOL_NAMES := {"wood": "나무 캐기", "ore": "돌·광석 캐기", "scrap": "고철 뜯기"}
const BUILD_TOOLS := {"plan": "손에 들고 건축물을 놓음", "hammer": "건축물을 강화·수리·철거", "brush": "건축물의 겉면과 색을 바꿈"}


## gun = 부착물을 단 총의 수치(GunKit.stats). 비어 있으면 원래 수치.
static func describe(id: String, gun := {}) -> String:
	var it := ItemDB.get_item(id)
	if it.is_empty():
		return ""
	var out: PackedStringArray = []
	if not it["use"].is_empty():
		out.append_array(_use(it["use"]))
	if not it["weapon"].is_empty():
		out.append(L.t("피해 %d · 닿는 거리 %sm") % [int(it["weapon"]["damage"]), _num(it["weapon"]["range"])])
	if not it["gun"].is_empty():
		var g: Dictionary = it["gun"] if gun.is_empty() else gun
		if g.has("bolts"):
			out.append(L.t("조용한 무기 · 볼트의 피해를 따름 · 쏠 때마다 다시 당김"))
		else:
			var dmg := str(int(g["damage"])) + ("×%d" % int(g["pellets"]) if int(g["pellets"]) > 1 else "")
			out.append(L.t("피해 %s · 탄창 %d · 사거리 %dm · %s 사용") % [dmg, int(g["magazine"]), int(g["range"]), ItemDB.get_display_name(g["ammo"])])
			out.append(L.t("탄속 초속 %dm, 멀수록 늦게 닿고 아래로 떨어짐") % int(g["speed"]))
		if g.has("falloff"):
			out.append(L.t("%dm부터 약해져 %dm에서 피해 %d%%") % [int(g["falloff"][0]), int(g["falloff"][1]), roundi(float(g["falloff"][2]) * 100.0)])
	if not it["hurl"].is_empty():
		out.append(L.t("겨누고 던지면 피해 %d, 다시 주울 수 있음") % int(it["hurl"]["damage"]))
	if not it["part"].is_empty():
		out.append(_part(id, it["part"]))
	if not it["bow"].is_empty():
		out.append(L.t("조용한 무기 · 화살의 피해를 따름"))
	if not it["arrow"].is_empty():
		out.append(L.t("피해 %d · 다시 주울 수 있음") % int(it["arrow"]["damage"]))
	if bool(it["throw"].get("signal", false)):
		out.append(L.t("하늘이 트인 곳에 던지면 보급 비행기를 부름"))
	elif not it["throw"].is_empty():
		out.append(L.t("%s초 뒤 터짐 · 좀비 피해 %d · 반경 %sm") % [_num(it["throw"]["fuse"]), int(it["throw"]["zombie_damage"]), _num(it["throw"]["radius"])])
	if not it["tool"].is_empty():
		for k: String in TOOL_NAMES:
			if float(it["tool"].get(k, 1.0)) > 1.0:
				out.append("%s ×%s" % [L.t(TOOL_NAMES[k]), _num(it["tool"][k])])
	if not str(it["build_tool"]).is_empty():
		out.append(L.t(BUILD_TOOLS[it["build_tool"]]))
	var text := " · ".join(out)
	var wear := WornGear.describe(id)
	return wear if text.is_empty() else text + ("\n" + wear if not wear.is_empty() else "")


## 부착물: 바꾸는 값과 달 수 있는 총.
static func _part(id: String, p: Dictionary) -> String:
	var does: PackedStringArray = []
	if p.has("noise"):
		does.append(L.t("총소리가 들리는 거리 −%d%%") % roundi((1.0 - float(p["noise"])) * 100.0))
	if p.has("reach"):
		does.append(L.t("제 위력이 나는 거리 −%d%%") % roundi((1.0 - float(p["reach"])) * 100.0))
	if p.has("aim") and (p["aim"] as Dictionary).has("zoom"):
		does.append(L.t("%s배로 확대") % _num(p["aim"]["zoom"]))
	if p.has("steady"):
		does.append(L.t("겨눴을 때 퍼짐 −%d%%") % roundi((1.0 - float(p["steady"])) * 100.0))
	if str(p["slot"]) == "mag":
		does.append(L.t("한 번에 더 많이 넣음 · 재장전 +%d%%") % roundi((float(p.get("reload", 1.0)) - 1.0) * 100.0))
	var guns: PackedStringArray = []
	for gun in ItemDB.get_all_ids():
		if GunKit.fits(gun, id):
			guns.append(ItemDB.get_display_name(gun))
	return " · ".join(does) + "\n" + L.t("달 수 있는 총: %s") % ", ".join(guns)


static func _use(u: Dictionary) -> PackedStringArray:
	var out: PackedStringArray = []
	for pair: Array in [["hunger", "음식"], ["thirst", "물"], ["health", "체력"], ["stamina", "스태미나"]]:
		if u.has(pair[0]):
			out.append("%s %+d" % [L.t(pair[1]), int(u[pair[0]])])
	if u.has("fatigue"):
		out.append(L.t("피로 %+d") % int(u["fatigue"]))
	if u.has("body_temp"):
		out.append(L.t("몸이 따뜻해짐"))
	if u.has("stop_bleeding"):
		out.append(L.t("출혈을 멎게 함"))
	if u.has("splint"):
		out.append(L.t("부러진 뼈를 고정"))
	if u.has("cure_infection"):
		out.append(L.t("감염 −%d%%") % int(u["cure_infection"]))
	if u.has("cure_toxin"):
		out.append(L.t("중독 −%d%%") % int(u["cure_toxin"]))
	if u.has("filter"):
		out.append(L.t("쓰고 있는 방독면의 필터를 새것으로 감 (다 되면 저절로 감)"))
	if u.has("vaccine"):
		out.append(L.t("한동안 감염되지 않음"))
	if u.has("numb"):
		out.append(L.t("한동안 골절의 불편을 덜 느낌"))
	if u.has("repair"):
		out.append(L.t("든 것이나 입은 것의 내구도 +%d%%") % roundi(float(u["repair"]) * 100.0))
	if u.has("meal"):
		out.append(meal_text(str(u["meal"]["kind"]), float(u["meal"]["sec"])))
	if u.has("upset"):
		out.append(L.t("배탈 위험 %d%%") % roundi(float(u["upset"]["chance"]) * 100.0))
	return out


## 요리의 힘 한 줄: "10분 동안 든든함: 허기·갈증이 절반만 줄어듦"
static func meal_text(kind: String, sec: float) -> String:
	var m: Dictionary = DataFiles.load_dict(SurvivalStats.CONFIG_PATH)["meal"][kind]
	var what := ""
	if m.has("drain"):
		what = L.t("허기와 갈증이 %d%% 덜 줄어듦") % roundi((1.0 - float(m["drain"])) * 100.0)
	elif m.has("ambient"):
		what = L.t("추위를 %d°C 덜 느낌") % int(m["ambient"])
	else:
		what = L.t("스태미나 회복 +%d%%") % roundi((float(m["stamina"]) - 1.0) * 100.0)
	return L.t("%d분 동안 %s: %s") % [roundi(sec / 60.0), L.t(str(m["name"])), what]


static func _num(v: Variant) -> String:
	return String.num(float(v), 1).trim_suffix(".0")
