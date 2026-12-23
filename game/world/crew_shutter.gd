## 닫힌 대기실의 셔터(화물선, 대형 시추대): 잠긴 상자의 경보로 지원 병력이 불리면 열린다(CrateHold).
class_name CrewShutter
extends FacilityShutter


func setup(spec: Dictionary) -> void:
	super(spec)
	hint = "안에서 잠긴 셔터: 밖에서는 열 수 없습니다"


func _unlocked() -> bool:
	return CrateHold.waves_called(facility) > 0
