## 방장이 정하는 방의 규칙. 방장의 설정에 남아 다음에 열 때도 이어지고, 손님은 들어올 때와 바뀔 때마다 받는다.
class_name RoomRules
extends RefCounted

const SHAPE := {
	"guests_tear_down": TYPE_BOOL,  # 손님도 지은 것을 허물 수 있다
	"together_foes": TYPE_INT,  # 사람 수에 맞춘 적의 수: 0 = 혼자일 때와 같게, 1 = 맞게, 2 = 더 많이(PartyScale)
	"friendly_fire": TYPE_BOOL,  # 서로의 공격에 다친다
	"own_tech": TYPE_BOOL,  # 연구와 설계도를 저마다 따로 익힌다(방을 열 때만 정한다)
}
const FOES := ["혼자일 때와 같게", "사람 수에 맞게", "더 많이"]


## 방장의 설정에 적어 둔 규칙.
static func from_settings() -> Dictionary:
	var out := {}
	for k: String in SHAPE:
		out[k] = Settings.get_value(k)
	return out


## 받은 규칙. 모양이 다르면 {}.
static func read(v: Variant) -> Dictionary:
	if not NetWords.fits(v, SHAPE):
		return {}
	var out := {}
	for k: String in SHAPE:
		out[k] = v[k]
	return out


## 손님에게 보일 규칙의 요약(줄마다 하나).
static func lines(rules: Dictionary) -> PackedStringArray:
	if rules.is_empty():
		return []
	return [
		L.t("연구와 설계도: %s") % (L.t("각자") if rules["own_tech"] else L.t("함께")),
		L.t("적의 수: %s") % L.t(FOES[clampi(rules["together_foes"], 0, 2)]),
		L.t("서로의 공격: %s") % (L.t("다침") if rules["friendly_fire"] else L.t("다치지 않음")),
		L.t("손님의 철거: %s") % (L.t("됨") if rules["guests_tear_down"] else L.t("막힘")),
	]
