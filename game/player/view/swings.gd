## 휘두르기 동작표와 재생. 물건마다 쉬는 자세가 달라도 같은 표를 쓴다: 자세는 쥔 손의 자리와 자루·날이 향하는 쪽으로 적고,
## 0(들고 있음) → 젖힘 → 닿음까지는 한 길, 그 뒤는 맞았는지에 따라 갈라진다(빗나감 = 끝까지 휘두름, 맞음 = 멈칫하고 튕겨 나옴).
## 표의 값은 손목·팔꿈치·어깨가 사람 관절의 한도 안에 들게 맞춘 것이다(tests/test_view_model.gd가 모든 물건을 프레임마다 확인).
class_name Swings
extends RefCounted

const LONGEST := 0.95  # 한 번 휘두르는 가장 긴 시간(초)
const FULL := 0.97  # 공격 간격에서 동작이 차지하는 비율
const COMBO := 0.9  # 이만큼 안에 다시 휘두르면 다음 모양으로 잇는다(초)
## 누른 뒤 닿기까지: 공격 간격의 비율과 한도(초)
const STRIKE_SHARE := 0.32
const STRIKE_MIN := 0.12
const STRIKE_MAX := 0.28
const HOLD := 0.055  # 맞았을 때 멈칫하는 시간(초)
const REBOUND := 0.22  # 맞고 튕겨 나오는 정도(창은 안 튕긴다)
const PALM := Vector3(-0.037, -0.004, -0.075)  # 손안에서 자루가 도는 가운데(손 기준)

## 자세 = [손 자리(카메라 기준 m), 자루 끝이 향하는 쪽, 날이 향하는 쪽, 오른 어깨가 움직인 만큼, 왼 어깨(좌우를 뒤집은 값),
## 손안에서 자루가 도는 각(도), 왼손이 자루를 따라 미끄러진 길이(없으면 0)].
## strike·miss는 앞에 [시각, 지나가는 기세(0 = 거기서 멈춤, 1 = 그대로 지나감)]이 붙는다. strike의 시각은 0 = 누름, 1 = 닿음. miss는 0 = 닿음, 1 = 다시 든 자세.
## 이름 뒤의 _two = 두 손으로 쥔 것.
const TRACKS := {
	# 도끼: 오른 어깨 위로 젖혔다가 왼쪽 아래로 비스듬히 찍는다
	"chop": [{
		"strike": [[0.55, 0.15, Vector3(0.205, -0.02, -0.32), Vector3(0.28, 0.8, 0.53), Vector3(-0.32, 0.6, -0.74), Vector3(0, 0.16, 0.02), Vector3.ZERO, -8]],
		"hit_at": [Vector3(0.099, -0.167, -0.504), Vector3(-0.39, 0.66, -0.64), Vector3(-0.14, -0.73, -0.66), Vector3(0, 0.22, 0.02), Vector3.ZERO, 8],
		"miss": [[0.16, 0.8, Vector3(0, -0.276, -0.485), Vector3(-0.81, 0.28, -0.51), Vector3(0.06, -0.83, -0.56), Vector3(-0.01, 0.22, -0.01), Vector3.ZERO, 8],
			[0.34, 0.1, Vector3(-0.059, -0.366, -0.391), Vector3(-0.96, -0.08, -0.25), Vector3(0.22, -0.78, -0.58), Vector3(-0.03, 0.22, 0.03), Vector3.ZERO, 7],
			[0.68, 0.9, Vector3(0.059, -0.312, -0.424), Vector3(-0.33, 0.87, -0.37), Vector3(-0.35, -0.48, -0.81), Vector3(-0.02, 0.03, 0.06), Vector3.ZERO, 0]],
	}, {
		"strike": [[0.55, 0.15, Vector3(0.15, 0.005, -0.33), Vector3(0.08, 0.8, 0.6), Vector3(-0.1, 0.6, -0.79), Vector3(0, 0.17, 0.02), Vector3.ZERO, -8]],
		"hit_at": [Vector3(0.085, -0.169, -0.514), Vector3(-0.19, 0.68, -0.71), Vector3(-0.27, -0.73, -0.63), Vector3(0, 0.22, 0.01), Vector3.ZERO, 8],
		"miss": [[0.16, 0.8, Vector3(0.024, -0.307, -0.492), Vector3(-0.02, 0.3, -0.95), Vector3(-0.61, -0.76, -0.22), Vector3(0.09, 0.2, -0.04), Vector3.ZERO, 8],
			[0.34, 0.1, Vector3(0.013, -0.4, -0.425), Vector3(-0.24, 0.29, -0.93), Vector3(-0.5, -0.85, -0.14), Vector3(0.08, 0.2, -0.01), Vector3.ZERO, 7],
			[0.68, 0.9, Vector3(0.079, -0.322, -0.423), Vector3(-0.15, 0.91, -0.38), Vector3(-0.29, -0.41, -0.86), Vector3(-0.02, 0.05, 0.03), Vector3.ZERO, 0]],
	}],
	# 곡괭이: 머리 위로 들어 곧게 내리찍는다
	"pick": [{
		"strike": [[0.57, 0.1, Vector3(0.12, 0.03, -0.33), Vector3(0.03, 0.73, 0.68), Vector3(0.02, 0.68, -0.73), Vector3(0, 0.18, 0.01), Vector3.ZERO, -8]],
		"hit_at": [Vector3(0.074, -0.158, -0.523), Vector3(-0.07, 0.65, -0.76), Vector3(-0.3, -0.74, -0.61), Vector3(0.01, 0.22, -0.01), Vector3.ZERO, 8],
		"miss": [[0.16, 0.8, Vector3(0.033, -0.308, -0.502), Vector3(0.1, 0.19, -0.98), Vector3(-0.61, -0.77, -0.21), Vector3(0.08, 0.2, -0.04), Vector3.ZERO, 8],
			[0.34, 0.1, Vector3(0.021, -0.398, -0.429), Vector3(-0.06, 0.15, -0.99), Vector3(-0.58, -0.81, -0.09), Vector3(0.1, 0.2, -0.01), Vector3.ZERO, 7],
			[0.68, 0.9, Vector3(0.069, -0.322, -0.423), Vector3(-0.08, 0.9, -0.42), Vector3(-0.25, -0.43, -0.87), Vector3(-0.02, 0.04, 0.03), Vector3.ZERO, 0]],
	}],
	# 몽둥이: 오른쪽에서 왼쪽으로 후려치고, 이어서 치면 되돌려 친다
	"bash": [{
		"strike": [[0.55, 0.15, Vector3(0.25, -0.06, -0.319), Vector3(0.6, 0.71, 0.38), Vector3(-0.3, 0.63, -0.71), Vector3(0.03, 0.14, 0.02), Vector3.ZERO, -8]],
		"hit_at": [Vector3(0.096, -0.155, -0.513), Vector3(-0.26, 0.69, -0.67), Vector3(-0.55, -0.68, -0.49), Vector3(0.04, 0.22, -0.01), Vector3.ZERO, 8],
		"miss": [[0.16, 0.8, Vector3(-0.021, -0.216, -0.473), Vector3(-0.89, 0.35, -0.3), Vector3(-0.17, -0.85, -0.5), Vector3(0.02, 0.22, -0.04), Vector3.ZERO, 8],
			[0.36, 0.1, Vector3(-0.09, -0.316, -0.372), Vector3(-0.96, 0.23, 0.14), Vector3(-0.26, -0.9, -0.35), Vector3(-0.03, 0.21, -0.06), Vector3.ZERO, 7],
			[0.7, 0.9, Vector3(0.049, -0.312, -0.424), Vector3(-0.39, 0.84, -0.38), Vector3(-0.33, -0.52, -0.79), Vector3(-0.02, 0.06, 0.05), Vector3.ZERO, 0]],
	}, {
		"strike": [[0.55, 0.15, Vector3(-0.04, -0.12, -0.381), Vector3(-0.65, 0.7, 0.3), Vector3(0.15, 0.5, -0.85), Vector3(-0.03, 0.12, -0.06), Vector3.ZERO, 6]],
		"hit_at": [Vector3(0.08, -0.165, -0.515), Vector3(-0.02, 0.74, -0.67), Vector3(0.29, -0.64, -0.71), Vector3(-0.01, 0.22, 0.02), Vector3.ZERO, 6],
		"miss": [[0.16, 0.8, Vector3(0.187, -0.233, -0.456), Vector3(0.54, 0.42, -0.73), Vector3(-0.15, -0.81, -0.57), Vector3(0.05, 0.2, 0.08), Vector3.ZERO, 2],
			[0.36, 0.1, Vector3(0.25, -0.323, -0.367), Vector3(0.67, 0.45, -0.6), Vector3(-0.01, -0.8, -0.6), Vector3(0.01, 0.11, 0.18), Vector3.ZERO, 0],
			[0.7, 0.9, Vector3(0.149, -0.301, -0.422), Vector3(0.21, 0.87, -0.45), Vector3(-0.07, -0.44, -0.89), Vector3(0.02, 0.04, 0.07), Vector3.ZERO, 0]],
	}],
	# 칼: 찌르기와 옆으로 긋기를 번갈아
	"stab": [{
		"strike": [[0.5, 0.1, Vector3(0.154, -0.172, -0.312), Vector3(0.2, 0.63, -0.75), Vector3(-0.6, -0.53, -0.6), Vector3(0.08, 0.07, 0.19), Vector3.ZERO, 6]],
		"hit_at": [Vector3(0.041, -0.119, -0.6), Vector3(0.18, 0.37, -0.91), Vector3(-0.76, -0.54, -0.37), Vector3(0.03, 0.19, -0.11), Vector3.ZERO, 8],
		"miss": [[0.14, 0, Vector3(0.032, -0.123, -0.62), Vector3(0.2, 0.38, -0.9), Vector3(-0.77, -0.5, -0.38), Vector3(0.02, 0.16, -0.13), Vector3.ZERO, 8],
			[0.6, 0.8, Vector3(0.118, -0.182, -0.405), Vector3(0.05, 0.74, -0.67), Vector3(-0.5, -0.57, -0.65), Vector3(0.04, 0.1, 0.11), Vector3.ZERO, 3]],
	}, {
		"strike": [[0.5, 0.15, Vector3(0.234, -0.055, -0.36), Vector3(0.46, 0.89, -0.03), Vector3(-0.58, 0.28, -0.77), Vector3(0.03, 0.13, 0.01), Vector3.ZERO, -4]],
		"hit_at": [Vector3(0.056, -0.129, -0.54), Vector3(-0.06, 0.59, -0.8), Vector3(-0.76, -0.55, -0.34), Vector3(0.05, 0.21, -0.05), Vector3.ZERO, 8],
		"miss": [[0.18, 0.6, Vector3(-0.092, -0.216, -0.453), Vector3(-0.84, 0.38, -0.39), Vector3(-0.2, -0.88, -0.43), Vector3(0.01, 0.22, -0.04), Vector3.ZERO, 8],
			[0.36, 0.1, Vector3(-0.122, -0.306, -0.375), Vector3(-0.97, 0.13, -0.2), Vector3(-0.03, -0.9, -0.43), Vector3(0.01, 0.22, -0.01), Vector3.ZERO, 6],
			[0.72, 0.9, Vector3(0.038, -0.261, -0.424), Vector3(-0.31, 0.81, -0.49), Vector3(-0.36, -0.58, -0.73), Vector3(0.01, 0.05, 0.06), Vector3.ZERO, 0]],
	}],
	# 창: 뒤로 당겼다가 곧게 내지른다. 자루가 왼손 안에서 미끄러진다
	"thrust": [{
		"strike": [[0.5, 0.05, Vector3(0.135, -0.227, -0.259), Vector3(-0.15, 0.46, -0.87), Vector3(0.75, -0.52, -0.4), Vector3(0.04, 0.12, 0.1), Vector3(0.04, 0.01, -0.01), 0, -0.085]],
		"hit_at": [Vector3(0.066, -0.184, -0.588), Vector3(-0.15, 0.39, -0.91), Vector3(0.63, -0.67, -0.39), Vector3(-0.01, 0.06, -0.1), Vector3(0.03, 0.01, -0.02), 0, 0.2],
		"miss": [[0.14, 0, Vector3(0.061, -0.177, -0.619), Vector3(-0.16, 0.38, -0.91), Vector3(0.63, -0.67, -0.39), Vector3(-0.01, 0.08, -0.13), Vector3(0.03, 0.01, -0.02), 0, 0.225],
			[0.6, 0.6, Vector3(0.115, -0.24, -0.359), Vector3(-0.1, 0.53, -0.84), Vector3(0.69, -0.57, -0.44), Vector3(0.03, 0.07, 0.03), Vector3(0.03, 0.01, 0), 0, 0]],
	}],
	# 망치처럼 가볍게 두드리는 도구
	"tap": [{
		"strike": [[0.5, 0.15, Vector3(0.115, -0.075, -0.4), Vector3(0.1, 0.95, 0.28), Vector3(-0.1, 0.29, -0.95), Vector3(0, 0.12, 0.02), Vector3.ZERO, -7]],
		"hit_at": [Vector3(0.084, -0.148, -0.513), Vector3(-0.18, 0.72, -0.67), Vector3(-0.32, -0.69, -0.65), Vector3(0.01, 0.22, 0), Vector3.ZERO, 7],
		"miss": [[0.2, 0.4, Vector3(0.073, -0.208, -0.502), Vector3(-0.18, 0.62, -0.76), Vector3(-0.34, -0.77, -0.55), Vector3(0.03, 0.22, 0.01), Vector3.ZERO, 7],
			[0.6, 0.8, Vector3(0.084, -0.211, -0.452), Vector3(-0.11, 0.87, -0.47), Vector3(-0.31, -0.48, -0.82), Vector3(0.02, 0.07, 0.05), Vector3.ZERO, 1]],
	}],
	# 낚싯대: 어깨 너머로 젖혔다가 앞으로 휙 넘긴다
	"cast": [{
		"strike": [[0.6, 0.05, Vector3(0.15, 0.001, -0.318), Vector3(0.1, 0.95, 0.28), Vector3(0.18, 0.26, -0.95), Vector3(0, 0.14, 0), Vector3.ZERO, -7]],
		"hit_at": [Vector3(0.085, -0.1, -0.531), Vector3(-0.03, 0.54, -0.84), Vector3(-0.1, -0.84, -0.53), Vector3(0, 0.18, -0.03), Vector3.ZERO, 6],
		"miss": [[0.2, 0.3, Vector3(0.079, -0.171, -0.553), Vector3(-0.06, 0.25, -0.97), Vector3(-0.14, -0.96, -0.24), Vector3(0.01, 0.18, -0.01), Vector3.ZERO, 8],
			[0.6, 0.8, Vector3(0.088, -0.18, -0.521), Vector3(-0.1, 0.52, -0.85), Vector3(-0.04, -0.86, -0.51), Vector3(0.01, 0.08, 0.01), Vector3.ZERO, 4]],
	}],
	# 던지기: 물건은 이미 손을 떠났다(젖히는 앞부분 없음)
	"throw": [{
		"strike": [[0.4, 0.6, Vector3(0.17, 0.045, -0.341), Vector3(0.04, 0.89, 0.46), Vector3(-0.01, 0.46, -0.89), Vector3(0, 0.17, 0.05), Vector3.ZERO, -8]],
		"hit_at": [Vector3(0.059, -0.042, -0.577), Vector3(0.25, 0.92, -0.31), Vector3(-0.16, -0.28, -0.95), Vector3(-0.03, 0.2, -0.09), Vector3.ZERO, 8],
		"miss": [[0.3, 0.6, Vector3(-0.009, -0.258, -0.539), Vector3(0.22, 0.31, -0.93), Vector3(-0.66, -0.65, -0.38), Vector3(0.1, 0.17, -0.1), Vector3.ZERO, 8],
			[1, 0, Vector3(0.07, -0.565, -0.319), Vector3(-0.13, 0.68, -0.73), Vector3(-0.26, -0.73, -0.64), Vector3(-0.01, 0.13, -0.05), Vector3.ZERO, 0]],
	}],
	# 창 던지기: 어깨 위에서 앞으로
	"hurl": [{
		"strike": [[0.4, 0.4, Vector3(0.215, 0.035, -0.269), Vector3(-0.22, -0.02, -0.98), Vector3(-0.43, -0.89, 0.11), Vector3(0, 0, 0.03), Vector3.ZERO, 0]],
		"hit_at": [Vector3(0.072, -0.015, -0.604), Vector3(-0.13, -0.52, -0.85), Vector3(-0.38, -0.76, 0.52), Vector3(-0.06, 0.04, -0.15), Vector3.ZERO, 0],
		"miss": [[0.3, 0.6, Vector3(-0.01, -0.249, -0.529), Vector3(-0.13, -0.77, -0.62), Vector3(0.04, -0.63, 0.78), Vector3(-0.03, 0.01, -0.13), Vector3.ZERO, 0],
			[1, 0, Vector3(0.058, -0.552, -0.336), Vector3(0.12, -0.75, -0.65), Vector3(0.52, -0.51, 0.68), Vector3(0.04, -0.12, -0.06), Vector3.ZERO, 0]],
	}],
	# 두 손으로 쥔 도끼·곡괭이·방망이
	"chop_two": [{
		"strike": [[0.55, 0.15, Vector3(0.149, 0.01, -0.359), Vector3(0.34, 0.8, 0.5), Vector3(-0.2, 0.57, -0.8), Vector3(0, 0.18, 0.03), Vector3(-0.01, 0.15, -0.03), -8]],
		"hit_at": [Vector3(0.057, -0.136, -0.539), Vector3(-0.26, 0.8, -0.53), Vector3(0.05, -0.54, -0.84), Vector3(-0.05, 0.21, -0.01), Vector3(-0.02, 0.15, 0.05), 8],
		"miss": [[0.16, 0.8, Vector3(-0.021, -0.268, -0.499), Vector3(-0.66, 0.52, -0.54), Vector3(0.28, -0.5, -0.82), Vector3(-0.06, 0.21, 0.01), Vector3(-0.07, 0.12, 0.08), 8],
			[0.34, 0.1, Vector3(-0.064, -0.36, -0.418), Vector3(-0.77, 0.38, -0.51), Vector3(0.27, -0.53, -0.8), Vector3(-0.07, 0.2, 0.06), Vector3(-0.1, 0.08, 0.15), 6],
			[0.68, 0.9, Vector3(0.038, -0.292, -0.447), Vector3(-0.24, 0.92, -0.32), Vector3(0.07, -0.32, -0.95), Vector3(-0.02, 0.05, 0.07), Vector3(0.01, 0.01, 0.04), 0]],
	}, {
		"strike": [[0.55, 0.15, Vector3(0.099, 0.031, -0.367), Vector3(0.14, 0.84, 0.52), Vector3(-0.11, 0.54, -0.84), Vector3(0, 0.19, 0.03), Vector3(-0.02, 0.15, -0.06), -8]],
		"hit_at": [Vector3(0.046, -0.137, -0.547), Vector3(-0.19, 0.82, -0.54), Vector3(0.02, -0.55, -0.83), Vector3(-0.05, 0.21, -0.02), Vector3(0.02, 0.15, 0.04), 8],
		"miss": [[0.16, 0.8, Vector3(0.018, -0.282, -0.52), Vector3(-0.2, 0.64, -0.74), Vector3(0.02, -0.76, -0.66), Vector3(-0.03, 0.22, -0.01), Vector3(0.03, 0.11, 0.1), 8],
			[0.34, 0.1, Vector3(0.002, -0.391, -0.435), Vector3(-0.45, 0.46, -0.77), Vector3(0.16, -0.8, -0.57), Vector3(-0.07, 0.2, 0.06), Vector3(-0.01, 0.13, 0.18), 6],
			[0.68, 0.9, Vector3(0.055, -0.302, -0.446), Vector3(-0.13, 0.92, -0.37), Vector3(0.04, -0.37, -0.93), Vector3(-0.01, 0.05, 0.08), Vector3(0.03, 0.02, 0.06), 0]],
	}],
	"pick_two": [{
		"strike": [[0.57, 0.1, Vector3(0.075, 0.041, -0.367), Vector3(0.06, 0.8, 0.59), Vector3(-0.04, 0.6, -0.8), Vector3(0, 0.2, 0.01), Vector3(-0.01, 0.17, -0.05), -8]],
		"hit_at": [Vector3(0.048, -0.133, -0.55), Vector3(-0.14, 0.76, -0.64), Vector3(0.14, -0.62, -0.77), Vector3(-0.06, 0.21, -0.02), Vector3(0.04, 0.15, 0.05), 8],
		"miss": [[0.16, 0.8, Vector3(0.033, -0.294, -0.545), Vector3(-0.03, 0.54, -0.84), Vector3(0.14, -0.83, -0.53), Vector3(0.04, 0.21, -0.06), Vector3(0.09, 0.19, 0.05), 8],
			[0.34, 0.1, Vector3(0.021, -0.402, -0.439), Vector3(-0.12, 0.43, -0.9), Vector3(0.34, -0.83, -0.44), Vector3(0.01, 0.22, 0.02), Vector3(0.02, 0.22, 0.04), 6],
			[0.68, 0.9, Vector3(0.06, -0.303, -0.444), Vector3(-0.08, 0.93, -0.37), Vector3(0.01, -0.37, -0.93), Vector3(-0.02, 0.05, 0.02), Vector3(0.04, 0.02, 0.04), 0]],
	}],
	"bash_two": [{
		"strike": [[0.55, 0.15, Vector3(0.18, -0.03, -0.35), Vector3(0.55, 0.72, 0.43), Vector3(-0.17, 0.6, -0.78), Vector3(0.01, 0.15, 0.01), Vector3(0, 0.13, -0.02), -8]],
		"hit_at": [Vector3(0.057, -0.14, -0.541), Vector3(-0.31, 0.71, -0.63), Vector3(-0.01, -0.67, -0.74), Vector3(-0.04, 0.21, -0.02), Vector3(-0.06, 0.16, 0.08), 8],
		"miss": [[0.16, 0.8, Vector3(-0.061, -0.206, -0.506), Vector3(-0.81, 0.34, -0.48), Vector3(0.29, -0.48, -0.83), Vector3(-0.06, 0.21, -0.01), Vector3(-0.06, 0.07, 0.12), 8],
			[0.36, 0.1, Vector3(-0.11, -0.296, -0.41), Vector3(-0.89, 0.31, -0.35), Vector3(0.17, -0.48, -0.86), Vector3(-0.01, 0.21, 0.02), Vector3(-0.08, 0.1, 0.18), 6],
			[0.7, 0.9, Vector3(0.028, -0.291, -0.446), Vector3(-0.34, 0.85, -0.41), Vector3(0.19, -0.36, -0.91), Vector3(-0.01, 0.04, 0.07), Vector3(0, 0.01, 0.04), 0]],
	}, {
		"strike": [[0.55, 0.15, Vector3(-0.062, -0.068, -0.378), Vector3(-0.55, 0.79, 0.29), Vector3(0.02, 0.35, -0.94), Vector3(-0.02, 0.16, -0.06), Vector3(-0.02, 0.11, -0.02), 4]],
		"hit_at": [Vector3(0.052, -0.136, -0.537), Vector3(-0.12, 0.84, -0.53), Vector3(0.46, -0.43, -0.78), Vector3(-0.04, 0.22, -0.01), Vector3(0.01, 0.18, -0.03), 4],
		"miss": [[0.16, 0.8, Vector3(0.149, -0.228, -0.493), Vector3(0.25, 0.77, -0.58), Vector3(0.52, -0.61, -0.59), Vector3(-0.07, 0.2, 0.06), Vector3(-0.01, 0.21, -0.07), 2],
			[0.36, 0.1, Vector3(0.204, -0.307, -0.407), Vector3(0.58, 0.69, -0.44), Vector3(0.36, -0.7, -0.61), Vector3(-0.08, 0.11, 0.14), Vector3(-0.03, 0.22, -0.04), 0],
			[0.7, 0.9, Vector3(0.121, -0.281, -0.445), Vector3(0.13, 0.9, -0.41), Vector3(0.33, -0.43, -0.84), Vector3(0.01, 0.03, 0.08), Vector3(0.01, 0.06, 0.02), 0]],
	}],
}
## 휘두르지 않는 도구의 손놀림: 든 자세에서 [옮김, 기울기(도)]만큼. 적는 법은 위와 같다.
const NUDGES := {
	# 물뿌리개: 앞으로 기울여 붓는다
	"pour": {
		"strike": [[0.6, 0.6, Vector3(0.0, 0.05, -0.02), Vector3(-6, 0, 0)]],
		"hit_at": [Vector3(-0.02, 0.07, -0.05), Vector3(-26, 4, 0)],
		"miss": [[0.45, 0.2, Vector3(-0.04, 0.07, -0.05), Vector3(-30, 14, 0)]],
	},
	# 붓: 위에서 아래로 칠한다
	"stroke": {
		"strike": [[0.6, 0.2, Vector3(0.0, 0.06, -0.03), Vector3(10, -6, 0)]],
		"hit_at": [Vector3(-0.01, 0.03, -0.08), Vector3(-4, 0, 0)],
		"miss": [[0.35, 0.5, Vector3(-0.02, -0.06, -0.08), Vector3(-26, 8, 0)]],
	},
	# 설계도: 손에 든 채 고개를 끄덕이듯 짚는다
	"nudge": {
		"strike": [[0.5, 0.4, Vector3(0.0, 0.012, 0.01), Vector3(3, 0, 0)]],
		"hit_at": [Vector3(0.0, -0.012, -0.03), Vector3(-7, 0, 0)],
		"miss": [[0.4, 0.4, Vector3(0.0, -0.008, -0.012), Vector3(-3, 0, 0)]],
	},
}
## 맨손의 겨눈 자세 [오른손, 왼손]: [손목 자리, 아래팔에 견준 비틀림·젖힘·꺾임(도)]
const GUARD := [[Vector3(0.088, -0.165, -0.36), Vector3(-30, 12, 6)], [Vector3(0.084, -0.153, -0.39), Vector3(-26, 10, 6)]]
## 주먹: [손목 자리, 비틀림·젖힘·꺾임(도), 어깨가 움직인 만큼]. 오른손 기준이고 왼손은 좌우를 뒤집는다. 뻗으며 엄지가 안쪽으로 돈다.
const PUNCH := {
	"lead": {
		"strike": [[0.58, 0.0, Vector3(0.128, -0.168, -0.278), Vector3(-6, 15, 4), Vector3(0.03, 0.01, 0.05)]],
		"hit_at": [Vector3(0.036, -0.072, -0.605), Vector3(-74, 4, 3), Vector3(-0.075, 0.055, -0.135)],
		"miss": [[0.12, 0.0, Vector3(0.034, -0.069, -0.62), Vector3(-76, 4, 3), Vector3(-0.075, 0.055, -0.145)],
			[0.42, 1.0, Vector3(0.076, -0.118, -0.46), Vector3(-50, 9, 5), Vector3(-0.03, 0.02, -0.06)],
			[0.74, 0.6, Vector3(0.098, -0.178, -0.345), Vector3(-32, 13, 6), Vector3(0.0, 0.0, 0.01)]],
	},
	"other": {
		"strike": [[0.6, 0.6, Vector3(0.086, -0.144, -0.4), Vector3(-24, 11, 6), Vector3(-0.01, 0.005, -0.03)]],
		"hit_at": [Vector3(0.09, -0.156, -0.345), Vector3(-18, 14, 6), Vector3(0.015, 0.0, 0.05)],
		"miss": [[0.3, 0.3, Vector3(0.09, -0.158, -0.34), Vector3(-18, 14, 6), Vector3(0.015, 0.0, 0.05)]],
	},
}
enum { T, AT, TURN, FLOW, RIGHT, LEFT, OWN }  # 열쇠: [시각(초), 자리, 회전 벡터, 기세, 오른 어깨, 왼 어깨, (손안에서 도는 각, 미끄러짐, 0)]

var kind := "chop"
var strike := 0.2  ## 누른 뒤 닿기까지(초)
var length := 0.6  ## 다시 들 때까지(초)
var time := -1.0  ## 지난 시간(초). 음수 = 안 휘두름
var landed := -1  ## 닿은 순간의 결과: -1 = 아직, 0 = 빗나감, 1 = 맞음
var turn := 0  ## 이어 치는 모양의 번호
var _since := 99.0  # 앞 동작이 시작되고 지난 시간
var _rest := Transform3D.IDENTITY
var _path: Array = []  # 닿을 때까지의 열쇠
var _after: Array = []  # 닿은 뒤
var _other: Array = []  # 주먹을 지를 때 다른 손의 [닿을 때까지, 닿은 뒤]


## 이 공격 간격에서 누른 뒤 닿기까지 걸리는 시간.
static func strike_time(cooldown: float) -> float:
	return clampf(cooldown * STRIKE_SHARE, STRIKE_MIN, STRIKE_MAX)


func active() -> bool:
	return time >= 0.0


## 지금 얼마나 휘둘렀는가: 0 = 시작, 1 = 닿음, 2 = 끝.
func progress() -> float:
	if time < 0.0:
		return 0.0
	return time / strike if time < strike else 1.0 + (time - strike) / maxf(length - strike, 0.01)


## rest = 물건의 든 자세, hands = 쥔 손의 수.
func start(p_kind: String, cooldown: float, rest: Transform3D, hands := 1) -> void:
	kind = p_kind
	turn = (turn + 1) if _since < maxf(COMBO, cooldown + 0.35) else 0
	strike = strike_time(cooldown)
	length = minf(cooldown * FULL, LONGEST)
	time = 0.0
	_since = 0.0
	landed = -1
	_rest = rest
	if kind == "punch":
		_other = _lay(PUNCH["other"], _fist_key, _fist_key(0.0, 0.0, GUARD[(turn + 1) % 2]))
		_set_path(_lay(PUNCH["lead"], _fist_key, _fist_key(0.0, 0.0, GUARD[turn % 2])))
		return
	var home := [0.0, rest.origin, Vector3.ZERO, 0.0, Vector3.ZERO, Vector3.ZERO, Vector3.ZERO]
	if NUDGES.has(kind):
		_set_path(_lay(NUDGES[kind], _nudge_key, home))
		return
	var shapes: Array = TRACKS[kind + "_two" if hands > 1 and TRACKS.has(kind + "_two") else kind]
	_set_path(_lay(shapes[turn % shapes.size()], _haft_key, home))


func stop() -> void:
	time = -1.0
	_since = 99.0


func step(delta: float) -> void:
	_since += delta
	if time < 0.0:
		return
	time += delta
	if time >= length:
		time = -1.0


## 닿은 순간: 맞았으면 그 자리에서 멈칫하고 튕겨 나온다.
func land(hit: bool) -> void:
	landed = 1 if hit else 0
	if not hit or _path.is_empty():
		return
	var at: Array = _path[-1].duplicate()
	var back: Array = _path[-2]
	at[FLOW] = 0.0
	var stopped := at.duplicate()
	stopped[T] = strike + HOLD
	stopped[AT] += Vector3(0, -0.006, 0.012 if kind == "punch" else -0.01)
	var bounced := [stopped[T] + (length - stopped[T]) * 0.3, 0, 0, 0.5, 0, 0, 0]
	for i: int in [AT, TURN, RIGHT, LEFT, OWN]:
		bounced[i] = (at[i] as Vector3).lerp(back[i], 0.3)
	bounced[TURN] = (at[TURN] as Vector3).lerp(back[TURN], 0.0 if kind == "thrust" else REBOUND)
	var home: Array = _path[0].duplicate()
	home[T] = length
	_after = [at, stopped, bounced, home]
	_unwind(_after)


## 지금 물건의 자세(카메라 기준).
func pose() -> Transform3D:
	return Transform3D(_basis(_now(TURN)), _now(AT))


## 어깨가 움직인 만큼 [오른쪽, 왼쪽](왼쪽은 좌우를 뒤집은 값).
func lean() -> Array[Vector3]:
	if time < 0.0:
		return [Vector3.ZERO, Vector3.ZERO]
	if kind != "punch":
		return [_now(RIGHT), _now(LEFT)]
	var lead := _now(RIGHT)
	var other := _sample(_other[0 if time < strike else 1], time, RIGHT)
	if turn % 2 == 1:
		return [other, lead]
	return [lead, other]


## 맨손의 [손목 자리, 아래팔에 견준 비틀림·젖힘·꺾임(도)]. 두 손을 번갈아 지른다.
func fist(left: bool) -> Array[Vector3]:
	if left == (turn % 2 == 1):
		return [_now(AT), _now(TURN)]
	var keys: Array = _other[0 if time < strike else 1]
	return [_sample(keys, time, AT), _sample(keys, time, TURN)]


## 휘두르는 동안의 쥔 손: 자루가 오른손 안에서 조금 돌고, 왼손은 자루를 따라 미끄러지며, 젖힐 때 헐거워졌다가 닿을 때 꽉 쥔다.
func regrip(grip: HandPose, left: bool) -> HandPose:
	var own := _now(OWN)
	var place := grip.place
	if left:
		place.origin.z += own.y
	elif own.x != 0.0:
		place = place * ViewModel.about(PALM, Vector3(deg_to_rad(own.x), 0, 0), Vector3.ZERO)
	return grip.at(place).gripped(power())


## 손아귀의 힘: −1 = 헐거움, 1 = 꽉 쥠.
func power() -> float:
	var p := progress()
	if p < 0.55:
		return -0.7 * smoothstep(0.0, 0.55, p)
	return lerpf(-0.7, 1.0, smoothstep(0.55, 1.0, p)) if p < 1.0 else 1.0 - smoothstep(1.0, 1.4, p)


func _set_path(keys: Array) -> void:
	_path = keys[0]
	_after = keys[1]


## 표 하나를 [닿을 때까지, 닿은 뒤]의 열쇠로 늘어놓는다. make = 표의 한 줄을 열쇠로 바꾸는 함수, home = 든 자세.
func _lay(shape: Dictionary, make: Callable, home: Array) -> Array:
	var path: Array = [home]
	for k: Array in shape["strike"]:
		path.append(make.call(float(k[0]) * strike, k[1], k.slice(2)))
	path.append(make.call(strike, 1.6, shape["hit_at"]))  # 닿을 때가 가장 빠르게
	_unwind(path)
	var after: Array = [path[-1].duplicate()]
	after[0][FLOW] = 1.0
	for k: Array in shape["miss"]:
		after.append(make.call(strike + float(k[0]) * (length - strike), k[1], k.slice(2)))
	if float(shape["miss"][-1][0]) < 1.0:
		var end := home.duplicate()
		end[T] = length
		after.append(end)
	_unwind(after)
	return [path, after]


func _haft_key(t: float, flow: float, k: Array) -> Array:
	return [t, k[0], _vec(_facing(k[1], k[2])), flow, k[3], k[4], Vector3(k[5], k[6] if k.size() > 6 else 0.0, 0.0)]


func _nudge_key(t: float, flow: float, k: Array) -> Array:
	return [t, _rest.origin + k[0], _vec(Basis.from_euler((k[1] as Vector3) * (PI / 180.0)) * _rest.basis), flow, Vector3.ZERO, Vector3.ZERO, Vector3.ZERO]


## 주먹의 열쇠. 회전 자리에는 손목 각도(도)를 그대로 넣는다.
func _fist_key(t: float, flow: float, k: Array) -> Array:
	return [t, k[0], k[1], flow, k[2] if k.size() > 2 else Vector3.ZERO, Vector3.ZERO, Vector3.ZERO]


## 자루 끝이 haft, 날이 blade 쪽을 보는 자세(모델: -Z = 자루 끝, -Y = 날).
static func _facing(haft: Vector3, blade: Vector3) -> Basis:
	var z := -haft.normalized()
	var y := -(blade - z * blade.dot(z)).normalized()
	return Basis(y.cross(z), y, z)


## 쉬는 자세에서 본 회전 벡터(축 × 각도).
func _vec(b: Basis) -> Vector3:
	var q := (_rest.basis.inverse() * b).get_rotation_quaternion()
	if q.w < 0.0:
		q = -q
	return q.get_axis() * q.get_angle() if q.get_angle() > 0.0001 else Vector3.ZERO


func _basis(v: Vector3) -> Basis:
	var angle := v.length()
	return _rest.basis * Basis(v / angle, angle) if angle > 0.0001 else _rest.basis


## 이웃한 자세끼리 짧은 쪽으로 돌게 회전 벡터를 고른다.
func _unwind(keys: Array) -> void:
	if kind == "punch":
		return
	for i in range(1, keys.size()):
		var a: Vector3 = keys[i - 1][TURN]
		var b: Vector3 = keys[i][TURN]
		if b.length() < 0.0001:
			continue
		var other := b - b.normalized() * TAU
		if other.distance_squared_to(a) < b.distance_squared_to(a):
			keys[i][TURN] = other


func _now(what: int) -> Vector3:
	return _sample(_path if time < strike else _after, time, what)


## 열쇠 사이를 3차 곡선으로 잇는다. 기세가 0인 열쇠에서는 멈추고, 1이면 이웃 열쇠를 잇는 빠르기로 지나간다.
static func _sample(keys: Array, t: float, what: int) -> Vector3:
	var n := keys.size()
	var i := 1
	while i < n - 1 and t > float(keys[i][T]):
		i += 1
	var a: Array = keys[i - 1]
	var b: Array = keys[i]
	var h := maxf(float(b[T]) - float(a[T]), 0.0001)
	var u := clampf((t - float(a[T])) / h, 0.0, 1.0)
	var p: Vector3 = a[what]
	var q: Vector3 = b[what]
	var va := _speed(keys, i - 1, what) * h
	var vb := _speed(keys, i, what) * h
	var u2 := u * u
	var u3 := u2 * u
	return p * (2.0 * u3 - 3.0 * u2 + 1.0) + va * (u3 - 2.0 * u2 + u) + q * (3.0 * u2 - 2.0 * u3) + vb * (u3 - u2)


static func _speed(keys: Array, i: int, what: int) -> Vector3:
	var flow: float = keys[i][FLOW]
	if flow <= 0.0 or keys.size() < 2:
		return Vector3.ZERO
	var a: Array = keys[maxi(i - 1, 0)]
	var b: Array = keys[mini(i + 1, keys.size() - 1)]
	return ((b[what] as Vector3) - (a[what] as Vector3)) / maxf(float(b[T]) - float(a[T]), 0.0001) * flow
