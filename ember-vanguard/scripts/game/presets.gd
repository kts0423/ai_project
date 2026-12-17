class_name Presets
extends RefCounted
## 화면 검증용 진행 상태 (스크린샷 촬영 시에만 사용, 저장하지 않음).
## rich: 광전사(대표)·수호기사·원소술사, rich2: 검객(대표)·도적·주술사. 둘 다 3지역(서리 봉우리)까지 열림,
## 원정대 Lv.45, 시작 맵 = 얼음 골짜기(열린 일반맵 중 권장 전투력을 넘는 가장 높은 맵).

static func make(name: String) -> GameState:
	var s := GameSession.new_state()
	if name == "rich" or name == "rich2":
		s.gold = 2.5e6
		s.gems = 1240
		s.stones = 380
		s.skill_stones = 3
		s.raid_level = 12
		s.bosses_cleared = 2
		s.map = 7
		s.last_field = 7
		s.acc_level = 45
		s.mob_up = 15   # 몹 수 강화 15단계 = 일반맵 20마리
		s.heroes.clear()
		s.party.clear()
		# [클래스, 등급, 레벨] — 앞의 3명이 파티 (첫 번째 = 대표)
		var spec := [[1, 4, 30], [0, 3, 34], [5, 3, 31], [3, 2, 28], [7, 2, 27], [2, 1, 20], [6, 1, 18], [4, 0, 12], [2, 1, 9], [2, 1, 7]]
		if name == "rich2":
			spec = [[2, 4, 30], [4, 3, 31], [6, 3, 28], [0, 3, 34], [7, 2, 27], [1, 1, 20], [5, 1, 18], [3, 0, 12]]
		for x in spec:
			var h := {"uid": s.next_uid, "cls": x[0], "rar": x[1], "lv": x[2]}
			s.next_uid += 1
			s.heroes.append(h)
			if s.party.size() < GC.MAX_PARTY:
				s.party.append(h.uid)
		s.engrave = [1, 2, 3, 0, 2, 2, 1, 0]
		for x in [[0, 3, 12], [1, 2, 8], [2, 4, 5], [0, 1, 0], [1, 0, 2]]:
			var e := {"uid": s.next_uid, "slot": x[0], "rar": x[1], "enh": x[2]}
			s.next_uid += 1
			s.equips.append(e)
		s.equipped = [s.equips[0].uid, s.equips[1].uid, s.equips[2].uid]
		s.normalize()
	return s
