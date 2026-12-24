## 잠긴 상자(시설 사건 "물자 반출"): 열기 시작하면 경보가 울리고, 정해진 시간이 지나야 뒤질 수 있다. 시간은 SiteEvents가 센다.
class_name LockedCrate
extends LootContainer

## 열릴 때까지 남은 시간(초). -1 = 아직 시작하지 않음, 0 = 열림
var unlock_left := -1.0
## 잠금을 맡은 곳(화물선, 대형 시추대). 없으면 시설 사건(SiteEvents)의 상자
var keeper: CrateHold


func is_locked() -> bool:
	return not searched and unlock_left != 0.0


func get_interaction_prompt() -> String:
	if not is_locked():
		return super()
	if unlock_left > 0.0:
		return L.t("잠금 푸는 중: %d초") % ceili(unlock_left)
	return L.t("[E] %s 잠금 풀기 (경보가 울립니다)") % display_name()


func interact(player: Node) -> void:
	if is_locked():
		GameCommands.sites.request_unlock_crate(player, self)
	else:
		super(player)
