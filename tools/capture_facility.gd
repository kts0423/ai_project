## 큰 시설 화면 확인용 캡처(개발용, 게임에 포함 안 됨).
## 실행: godot --path . --resolution 1280x720 res://tools/capture_facility.tscn -- --out=/경로 [--only=이름,…] [--seed=N] [--hour=10] [--lang=en] [--quality=high] [--garrison] [--kind=power_plant|research_lab|metro|outpost|city|industrial] [--on(발전기·발전소·배양이 도는 모습)] [--breaker(연구시설 비상 전원만 켠 모습)] [--light(손전등)] [--horde(카메라로 몰려오는 좀비 무리)]
extends Node

## 이름: [눈 x, 눈 z, 눈 높이, 볼 x, 볼 z, 볼 높이] (시설 기준)
const VIEWS := {
	"road": [-16.0, 66.0, 3.0, 2.0, 30.0, 3.0],
	"gate": [1.5, 56.0, 1.7, 0.0, 20.0, 2.6],
	"air": [-50.0, 78.0, 34.0, 4.0, -4.0, 0.0],
	"air_back": [60.0, -62.0, 30.0, -4.0, 4.0, 0.0],
	"square": [-13.0, 9.0, 1.7, 6.0, -22.0, 3.6],
	"barracks": [-24.0, 13.0, 1.7, -38.0, 10.0, 1.8],
	"barracks_in": [-37.5, 30.0, 1.7, -37.5, 14.0, 1.1],
	"armory": [-33.0, -10.0, 1.7, -36.5, -22.0, 1.8],
	"armory_in": [-36.4, -22.6, 1.7, -36.0, -30.0, 1.0],
	"command": [6.5, -10.0, 1.7, -1.0, -21.0, 3.4],
	"command_in": [0.5, -19.6, 1.7, -4.0, -27.0, 1.4],
	"command_up": [5.4, -20.0, 5.15, -3.0, -26.0, 4.3],
	"tower": [39.0, 27.0, 1.7, 45.0, 34.5, 4.4],
	"tower_top": [45.0, 34.9, 7.05, 0.0, -10.0, 2.0],
	"motor": [20.0, 14.0, 1.7, 36.0, 5.0, 1.8],
	"tents": [14.0, 18.0, 1.7, 27.0, 28.0, 1.2],
	"generator": [14.5, -24.5, 1.7, 17.2, -31.0, 1.0],
	"helipad": [18.0, -12.0, 2.4, 32.0, -23.0, 0.0],
	"breach": [-42.0, -9.0, 1.7, -51.0, -13.5, 0.8],
}
const PLANT_VIEWS := {
	"road": [-22.0, 73.0, 3.0, -6.0, 20.0, 8.0],
	"gate": [1.5, 62.0, 1.7, -4.0, 20.0, 7.0],
	"air": [-62.0, 86.0, 46.0, 0.0, -6.0, 4.0],
	"air_back": [64.0, -78.0, 40.0, -6.0, 0.0, 4.0],
	"yard": [2.0, 24.0, 1.7, -14.0, -14.0, 7.0],
	"hall": [6.0, 6.0, 1.7, -6.0, -8.0, 4.0],
	"hall_in": [7.5, -9.0, 1.7, -14.0, -16.0, 2.2],
	"boiler": [-12.0, 4.0, 1.7, -27.0, -12.0, 8.0],
	"boiler_in": [-24.0, -9.0, 1.7, -22.0, -19.0, 2.8],
	"valve": [-22.0, -16.2, 5.1, -22.3, -20.0, 4.4],
	"coal": [-30.0, 17.0, 1.7, -41.0, -2.0, 4.0],
	"hopper": [-39.5, 9.6, 1.7, -40.6, 5.0, 1.2],
	"control": [20.0, 28.0, 1.7, 15.0, 14.0, 1.8],
	"control_in": [16.6, 16.2, 1.7, 15.4, 9.0, 1.1],
	"substation": [26.0, 14.0, 1.7, 37.0, 1.0, 3.0],
	"towers": [24.0, -2.0, 1.7, 30.0, -30.0, 11.0],
	"tanks": [-38.0, -14.0, 1.7, -48.0, -25.0, 2.4],
	"workshop": [24.0, 27.0, 1.7, 36.0, 33.0, 1.6],
	"workshop_in": [32.8, 35.6, 1.7, 40.0, 32.0, 1.0],
	"far": [150.0, 330.0, 14.0, 0.0, 0.0, 16.0],
}

## 지하는 높이가 음수(지하 1층 바닥 -5.2, 2층 -10.8)
const LAB_VIEWS := {
	"road": [-20.0, 66.0, 3.0, 0.0, 10.0, 4.0],
	"gate": [1.5, 52.0, 1.7, 0.0, 10.0, 3.6],
	"air": [-52.0, 74.0, 36.0, 0.0, -6.0, 0.0],
	"air_back": [58.0, -62.0, 32.0, -4.0, 0.0, 0.0],
	"front": [-8.0, 16.0, 1.7, 3.0, -4.0, 3.6],
	"lobby": [-1.0, -2.0, 1.7, 1.0, -14.0, 1.4],
	"desk": [6.0, -5.0, 1.7, 11.0, -9.5, 1.2],
	"stairs": [2.6, -12.6, 1.7, -6.0, -13.8, -1.6],
	"upstairs": [0.5, -5.0, 6.1, -8.0, -12.0, 5.0],
	"greenhouse": [-24.0, 11.0, 1.7, -32.0, 6.0, 1.4],
	"kennel": [24.0, -8.0, 1.7, 31.0, -14.0, 1.4],
	"dish": [-24.0, -14.0, 1.7, -36.0, -26.0, 5.0],
	"b1_stair": [-10.6, -13.2, -3.5, -2.0, -13.6, -2.4],
	"check": [-12.8, -11.4, -3.5, -18.0, -15.5, -4.2],
	"card": [-14.6, -12.4, -3.5, -15.2, -10.0, -3.9],
	"hall": [-18.6, -8.6, -3.5, 10.0, -8.2, -4.0],
	"chem": [-13.4, -5.8, -3.5, -16.0, 2.0, -4.3],
	"bio": [-2.0, -5.9, -3.5, -2.6, 3.0, -4.2],
	"records": [8.5, -5.9, -3.5, 9.0, 3.0, -4.2],
	"rest": [15.6, -5.9, -3.5, 16.6, 3.0, -4.4],
	"server": [5.5, -10.6, -3.5, 5.0, -19.0, -4.2],
	"power": [14.0, -10.8, -3.5, 15.4, -19.6, -4.0],
	"down": [21.4, -9.2, -3.5, 21.5, 2.0, -9.0],
	"tunnel": [18.6, 5.4, -9.1, 6.0, 4.6, -9.6],
	"culture": [5.0, 6.0, -9.0, -7.0, -6.0, -9.2],
	"culture_back": [-11.0, -11.0, -9.0, 0.0, 3.0, -9.4],
	"console": [-1.6, 3.6, -9.1, -1.4, 0.0, -9.9],
	"cell": [-11.0, -7.6, -9.1, -16.0, -10.0, -9.8],
	"freezer": [-5.0, -12.8, -9.1, -10.0, -17.0, -9.9],
	"vault": [-19.4, -2.0, 1.8, -14.6, 0.6, 0.9],
	"control": [13.0, -4.0, -9.1, 8.0, -11.0, -9.9],
	"pump": [7.0, 2.2, -9.1, 13.0, -2.0, -9.9],
}

## 작은 볼거리(종류 -> 보기)
static var PLACE_VIEWS := {
	"cave_small": {"front": [7.0, 15.0, 2.6, 0.0, -2.0, 1.2]},
	"cave_mine": {"front": [-6.0, 16.0, 2.4, 0.0, -2.0, 1.2], "mouth": [0.0, 6.5, 1.7, 0.0, -6.0, -2.4]},
	"cave_deep": {"front": [4.0, 20.0, 3.4, 0.0, -2.0, 1.6], "out": [0.0, -7.0, -2.0, 0.0, 6.0, 1.6]},
	"gas_station": {"front": [-12.0, 22.0, 2.4, -1.0, 0.0, 2.0], "store": [-2.0, 1.0, 1.7, -3.0, -6.0, 1.4], "in": [-1.0, -3.6, 1.7, -6.0, -7.4, 1.0]},
	"farmstead": {"front": [-2.0, 24.0, 3.4, -3.0, 0.0, 2.0], "barn": [-9.0, 2.0, 1.7, -9.0, -8.0, 2.4], "field": [0.6, 6.0, 1.9, 9.0, 0.0, 0.4]},
	"fire_tower": {"front": [9.0, 13.0, 2.0, 0.0, 0.0, 7.0], "top": [0.0, 1.9, 14.2, 0.0, -3.0, 13.6], "far": [90.0, 120.0, 6.0, 0.0, 0.0, 9.0]},
	"lighthouse": {"front": [10.0, 15.0, 2.0, -1.0, 0.0, 7.0], "in": [-2.6, 3.4, 1.7, -2.6, -1.0, 3.0], "hut": [5.0, 4.0, 1.7, 4.6, -3.0, 1.4], "top": [-2.6, 4.0, 17.6, -2.6, 0.0, 17.4]},
	"quarry": {"front": [-2.0, 25.0, 5.0, 0.0, 0.0, 1.0], "ore": [4.0, 4.0, 1.7, 9.0, -6.0, 1.0], "works": [6.0, 4.0, 1.7, -7.0, -4.0, 4.0]},
	"crash_site": {"front": [12.0, 17.0, 4.4, -2.0, 0.0, 0.6], "in": [2.6, 0.6, 1.75, -7.0, 0.6, 1.2], "tail": [2.0, 6.0, 1.7, 9.4, -2.0, 1.6]},
	"camp": {"front": [1.0, 10.0, 2.6, 0.0, 0.0, 0.4], "bag": [2.2, 3.2, 1.7, -2.0, -2.0, 0.4]},
	"shipwreck": {"front": [-8.0, 17.0, 3.4, 0.0, 0.0, 2.0], "back": [14.0, -9.0, 2.4, 0.0, 0.0, 2.0], "deck": [6.0, 6.2, 1.7, -1.0, 0.0, 1.4]},
	"relay": {"front": [6.0, 17.0, 3.0, 0.0, -2.0, 3.0], "hut": [-3.0, 4.6, 1.7, -3.6, -3.0, 1.4], "in": [-3.6, -0.6, 1.7, -4.0, -5.0, 1.0]},
	"harbor": {"front": [-7.0, 20.0, 6.5, 1.0, -4.0, 1.0], "pier": [3.2, 3.0, 3.2, 3.2, 16.0, 1.6], "boat": [3.6, -2.4, 3.1, 7.6, -7.4, 2.0], "in": [-7.6, -9.4, 3.0, -4.0, -14.0, 2.2]},
	"smuggler": {"front": [2.0, 20.0, 5.0, 0.0, -2.0, 1.0], "cargo": [5.6, 3.0, 1.7, 5.0, -3.0, 0.8], "in": [-2.6, -0.8, 1.7, -5.4, -4.6, 1.0]},
	"castaway": {"front": [5.0, 11.0, 3.6, 0.0, -1.0, 0.4], "sea": [70.0, 60.0, 9.0, 0.0, 0.0, 3.0]},
	"sea_platform": {"near": [-44.0, 40.0, 29.0, 0.0, 0.0, 19.0], "air": [-62.0, 58.0, 34.0, 0.0, 0.0, 20.0], "back": [58.0, -56.0, 30.0, 0.0, 0.0, 20.0], "far": [40.0, 240.0, 20.0, 0.0, 0.0, 24.0], "landing": [-17.0, 25.0, 15.6, -2.0, 11.0, 17.0], "lower": [-18.5, 11.0, 20.1, 6.0, -4.0, 19.2], "shop": [8.0, 8.0, 20.1, 16.0, 3.6, 19.2], "stairs": [6.0, -14.4, 20.1, -4.0, -14.2, 21.6], "deck": [18.6, 12.6, 24.9, -6.0, -2.0, 24.6], "deck_back": [-19.6, -8.0, 24.9, 10.0, 2.0, 25.2], "barracks": [13.0, 1.6, 24.9, 15.2, -6.0, 24.6], "pad": [12.4, -0.6, 28.9, 15.6, -9.0, 27.6], "room": [18.6, -10.6, 24.9, 12.0, -7.0, 24.2]},
	"cargo_ship": {"near": [-27.0, -46.0, 9.0, 1.0, -8.0, 5.0], "side": [58.0, 30.0, 14.0, 0.0, 0.0, 4.0], "stern": [-22.0, -62.0, 9.0, 0.0, -20.0, 5.0], "bow": [-24.0, 66.0, 7.0, 0.0, 10.0, 5.0], "top": [30.0, -16.0, 34.0, 0.0, 0.0, 2.0], "far": [240.0, 60.0, 5.0, 0.0, 0.0, 6.0], "swim": [2.0, -50.0, 0.4, 0.0, -36.0, 3.0], "ramp": [-3.6, -39.6, 2.1, 4.0, -36.4, 4.0], "deck": [5.6, 21.0, 6.1, -2.0, -14.0, 5.4], "aft": [-6.0, -19.4, 6.1, 1.0, -24.0, 6.6], "hold": [0.0, -2.6, 2.6, 0.4, 14.0, 1.6], "crate": [2.2, 10.2, 2.6, -0.4, 14.4, 1.4], "mess": [2.6, -22.8, 6.1, -2.4, -26.4, 5.2], "crew": [0.0, -35.0, 6.1, 0.0, -30.0, 5.2], "captain": [2.4, -24.4, 9.3, -1.0, -28.8, 8.4], "bridge": [1.8, -27.6, 12.3, -0.6, -20.0, 11.2], "view": [0.0, -23.4, 12.3, 0.0, 30.0, 5.0]},
	"sea_rig": {"front": [-34.0, 34.0, 17.0, 0.0, 0.0, 20.0], "landing": [-14.0, 22.0, 15.4, -4.0, 9.0, 15.5], "deck": [12.6, 7.0, 20.7, -6.0, -4.0, 20.4], "cabin": [-5.0, 2.4, 20.7, -8.6, -6.0, 20.0], "in": [-6.2, -3.6, 20.7, -9.6, -9.0, 19.8]},
}

## 지하철역(역 기준 좌표). 열차는 이 역에 서 있다
const OUTPOST_VIEWS := {
	"recycler": [-9.0, 12.0, 1.7, -11.6, 19.0, 1.2],
	"road": [-18.0, 54.0, 3.0, 0.0, 20.0, 2.6],
	"gate": [1.5, 42.0, 1.7, 0.0, 10.0, 2.4],
	"air": [-44.0, 62.0, 30.0, 0.0, -4.0, 0.0],
	"market": [-3.0, -2.5, 1.7, 0.0, -13.0, 1.6],
	"stall": [1.4, -9.2, 1.7, -0.4, -14.5, 1.3],
	"vending": [-12.5, 6.0, 1.7, -22.0, 1.0, 1.4],
	"machine": [-19.6, 2.6, 1.6, -23.0, 1.2, 1.2],
	"shop": [-19.6, 2.0, 1.6, -23.0, 2.0, 1.2],
}
const INDUSTRY_VIEWS := {
	"air": [-120.0, 110.0, 62.0, 0.0, -4.0, 0.0],
	"air_back": [110.0, -110.0, 55.0, 0.0, 0.0, 4.0],
	"far": [-60.0, 330.0, 40.0, 0.0, -20.0, 14.0],
	"gate": [1.5, 78.0, 1.7, -2.0, 20.0, 7.0],
	"foundry": [-14.0, 16.0, 1.7, 2.0, -12.0, 6.0],
	"foundry_in": [11.0, -6.0, 1.9, -8.0, -14.0, 1.2],
	"charge": [-6.0, -9.0, 1.7, -12.0, -18.0, 1.2],
	"panel": [8.6, -9.0, 1.7, 12.4, -8.0, 1.0],
	"furnace": [-21.0, -20.0, 1.7, -1.0, -34.0, 10.0],
	"warehouse": [-44.0, 34.0, 1.7, -62.0, 46.0, 2.5],
	"warehouse_in": [-54.6, 46.0, 1.7, -62.0, 32.0, 1.6],
	"yard": [28.0, 22.0, 1.7, 50.0, 40.0, 5.0],
	"rail": [68.0, 26.0, 1.7, 77.0, -6.0, 1.6],
	"tanks": [32.0, -24.0, 1.7, 52.0, -40.0, 3.0],
	"silos": [-28.0, -36.0, 1.7, -46.0, -50.0, 9.0],
	"recycler": [22.6, 10.4, 1.7, 30.4, 8.0, 1.2],
	"recycle": [28.2, 7.6, 1.7, 30.4, 7.6, 1.0],
	"office": [-12.0, 50.0, 1.7, -24.0, 43.0, 3.6],
	"office_in": [-20.0, 50.6, 1.7, -24.0, 44.0, 1.2],
}
const MINE_VIEWS := {
	"air": [70.0, 84.0, 46.0, -14.0, -10.0, 0.0],
	"air_back": [-100.0, -80.0, 34.0, -20.0, -14.0, 4.0],
	"far": [60.0, 300.0, 52.0, -20.0, -16.0, 14.0],
	"gate": [1.5, 76.0, 1.7, -8.0, 10.0, 7.0],
	"rim": [20.0, 21.0, 1.7, -30.0, -16.0, 8.0],
	"pit": [-36.0, 0.0, -5.3, -50.0, -16.0, 0.6],
	"wheel": [-47.0, -4.0, -5.2, -58.0, -16.0, -2.4],
	"under": [2.0, -27.0, -5.2, -24.0, -14.0, -1.0],
	"deck": [-34.0, -23.4, 1.9, -20.0, -13.0, 3.6],
	"engine": [-24.0, -16.0, 1.9, -11.0, -17.0, 1.0],
	"cab": [-28.6, -18.6, 6.7, -34.6, -21.0, 5.6],
	"roof": [-10.0, -19.0, 6.6, -36.0, -15.0, 6.0],
	"walk": [-35.5, -13.4, 1.7, -56.0, -14.6, -3.0],
	"hopper": [-24.0, 36.0, 1.7, -29.0, 24.0, 3.6],
	"bunker": [-26.4, 30.6, 1.7, -28.0, 28.0, 0.9],
	"truck": [-4.0, 33.0, 1.7, -14.0, 26.0, 2.2],
	"crusher": [38.0, 0.0, 1.7, 62.0, -34.0, 6.0],
	"office": [24.0, 57.0, 1.7, 34.0, 44.0, 2.6],
}
const CHEM_VIEWS := {
	"air": [70.0, 90.0, 46.0, -6.0, -6.0, 0.0],
	"air_back": [-90.0, -96.0, 40.0, 0.0, -10.0, 4.0],
	"far": [40.0, 330.0, 50.0, 0.0, -18.0, 14.0],
	"gate": [2.0, 78.0, 1.7, -6.0, 20.0, 6.0],
	"decon": [-7.8, 51.0, 1.7, -11.2, 48.8, 0.9],
	"yard": [2.0, 34.0, 1.7, -20.0, -4.0, 6.0],
	"hall": [-41.0, 0.2, 1.7, -24.0, -10.0, 2.6],
	"hall_up": [-40.6, -13.4, 6.1, -18.0, -8.0, 3.0],
	"breaker": [-24.0, -15.0, 6.1, -16.0, -16.0, 5.4],
	"vault": [-19.4, -2.0, 1.8, -14.6, 0.6, 0.9],
	"scrubber": [14.0, 13.0, 1.7, 20.0, -6.0, 7.0],
	"hopper": [22.0, 7.4, 1.7, 17.0, 0.0, 1.4],
	"leak": [28.0, -24.0, 1.7, 41.0, -37.0, 4.0],
	"valve": [36.0, -26.0, 1.7, 32.0, -37.0, 1.0],
	"distill": [16.0, -26.0, 1.7, 2.0, -40.0, 9.0],
	"sludge": [48.0, -2.0, 2.2, 57.0, -10.0, 0.4],
}
const CITY_VIEWS := {
	"road": [-22.0, 116.0, 3.0, 2.0, 60.0, 12.0],
	"gate": [1.5, 92.0, 1.7, -2.0, 30.0, 9.0],
	"air": [-150.0, 150.0, 90.0, 0.0, 0.0, 0.0],
	"air_back": [140.0, -140.0, 80.0, 0.0, 0.0, 6.0],
	"far": [260.0, 420.0, 20.0, 0.0, 0.0, 20.0],
	"cross": [3.0, 52.0, 1.7, -14.0, 20.0, 6.0],
	"avenue": [1.0, 6.0, 1.7, 0.0, -60.0, 9.0],
	"bank": [-3.0, 34.0, 1.7, 9.0, 23.0, 3.4],
	"bank_in": [9.6, 21.0, 1.7, 22.0, 26.0, 1.2],
	"vault": [-19.4, -2.0, 1.8, -14.6, 0.6, 0.9],
	"vault_in": [22.8, 27.4, 1.7, 26.6, 24.4, 0.9],
	"mall": [-24.0, 50.0, 1.7, -30.0, 34.0, 4.0],
	"mall_in": [-23.0, 33.8, 1.7, -31.0, 20.0, 1.9],
	"mall_up": [-38.6, 31.0, 5.0, -24.0, 21.0, 2.6],
	"police": [2.0, 60.0, 1.7, -9.0, 70.0, 3.0],
	"police_in": [-9.4, 67.0, 1.7, -17.0, 73.0, 1.1],
	"police_up": [-12.0, 71.0, 5.0, -19.0, 74.0, 4.2],
	"hospital": [-55.0, -2.0, 1.7, -67.0, 10.0, 7.0],
	"hospital_in": [-68.0, 4.0, 1.7, -76.0, 14.0, 1.2],
	"ward": [-78.6, 1.4, 1.7, -82.4, 5.0, 0.9],
	"home": [-85.0, 60.5, 1.7, -78.0, 54.5, 0.9],
	"bedroom": [-80.0, 60.4, 1.7, -78.0, 63.0, 0.6],
	"stairs": [-88.0, 54.0, 1.7, -88.0, 64.0, 2.0],
	"office": [10.6, -6.0, 1.7, 22.0, -1.0, 1.2],
	"office_up": [12.0, -14.0, 5.0, 18.0, 4.0, 4.0],
	"market": [4.0, 74.0, 1.7, 10.0, 66.0, 2.6],
	"market_in": [9.6, 68.0, 1.7, 21.0, 63.0, 1.2],
	"garage": [57.0, 24.0, 1.7, 70.0, 10.0, 3.4],
	"garage_in": [70.0, 20.0, 1.7, 84.0, 4.0, 1.6],
	"breaker": [86.0, 19.0, 1.7, 89.6, 22.4, 1.2],
	"site": [16.0, -40.0, 1.7, 30.0, -62.0, 8.0],
	"park": [-10.0, -44.0, 1.7, -36.0, -60.0, 1.0],
	"plaza": [52.0, 0.0, 1.7, 36.0, -10.0, 3.0],
	"roof": [-94.0, 53.6, 18.2, 0.0, 10.0, 10.0],
}
const METRO_VIEWS := {
	"road": [-14.0, 12.0, 2.2, -1.0, 0.0, 1.4],
	"entrance": [-10.5, 1.2, 1.7, 2.0, -0.2, -1.6],
	"stairs": [5.8, 0.9, -4.4, -3.0, 0.0, -1.2],
	"ticket": [8.2, -3.6, -4.3, 20.0, 2.6, -5.0],
	"office": [13.4, -5.8, -4.4, 9.0, -9.6, -5.2],
	"down": [18.4, 6.5, -4.4, 8.0, 6.5, -10.6],
	"platform": [-12.6, 9.6, -10.3, 6.0, 13.6, -11.2],
	"platform_back": [20.5, 9.2, -10.3, 0.0, 14.6, -11.4],
	"call": [6.2, 11.2, -10.4, 3.0, 8.4, -11.0],
	"train_side": [1.6, 11.6, -10.3, 5.4, 16.0, -10.8],
	"train_in": [6.6, 15.4, -10.3, 1.0, 16.3, -10.9],
	"track": [-24.0, 16.4, -11.3, -2.0, 15.6, -11.6],
	"tunnel": [31.0, 17.0, -11.3, 60.0, 17.0, -12.0],
	"drive": [],  # 열차를 몰아 굽은 터널을 달리는 1인칭 모습(화면 글자 포함)
	"room": [],  # 첫 옆방
	"map": [],  # 지도의 노선과 역
}

var out := "user://"
var only: PackedStringArray = []
var world: Node3D
var player: Player
var cm: ChunkManager
var cam := Camera3D.new()
var f: Dictionary
var torch := false


var horde := false
const HORDE := ["walker", "runner", "walker", "brute", "soldier", "walker", "screamer", "bloater", "worker", "armored", "walker", "spitter"]


func _ready() -> void:
	var hour := 10.0
	var garrison := false
	var kind := "military"
	var running := false
	var breaker := false
	for a in OS.get_cmdline_user_args():
		if a.begins_with("--out="):
			out = a.substr(6)
		elif a.begins_with("--only="):
			only = a.substr(7).split(",")
		elif a.begins_with("--hour="):
			hour = float(a.substr(7))
		elif a.begins_with("--seed="):
			SaveSystem.pending_new_game = true
			SaveSystem.pending_seed = int(a.substr(7))
		elif a.begins_with("--lang="):
			Settings.set_value("language", a.substr(7))
		elif a.begins_with("--quality="):
			Settings.apply_quality(a.substr(10))
		elif a == "--garrison":
			garrison = true
		elif a.begins_with("--kind="):
			kind = a.substr(7)
		elif a == "--on":
			running = true
		elif a == "--breaker":
			breaker = true
		elif a == "--light":
			torch = true
		elif a == "--horde":
			horde = true
	DirAccess.make_dir_recursive_absolute(out)
	DevMode.forced = false
	WorldTime.time_scale = 0.0
	WorldTime.set_hour(hour)
	WorldTime.force_weather("clear")
	world = load("res://game/world/open_world.tscn").instantiate()
	world.get_node("ZombieSpawner").enabled = garrison
	world.get_node("ZombieSpawner").max_alive = 0
	add_child(world)
	player = world.get_node("Player")
	player.use_device_input = false
	get_tree().physics_frame.connect(func() -> void: player.stats.health = 100.0)
	cm = world.get_node("ChunkManager")
	(world.get_node("HUD") as CanvasLayer).visible = false
	cam.fov = 70.0
	cam.far = 3600.0
	add_child(cam)
	for e: Dictionary in cm.gen.atlas.places() + cm.gen.atlas.facilities():
		if e["kind"] == kind:
			f = e
	if kind == "cargo_ship":
		f = _call_ship(running)
		running = false
	if kind == "metro":
		var sys: MetroSystem = world.get_node("Metro")
		sys.ensure_ready()
		f = sys.map.stations[0]
		sys.t = f["t"]
		sys._put()
		if running:
			for e: Dictionary in cm.gen.atlas.facilities():
				var fs := FacilitySystem.find(get_tree())
				if bool(fs.power_cfg(e).get("grid", false)):
					fs.state_of(e["id"])["power"] = FacilitySystem.POWER_ON
					fs.state_of(e["id"])["until"] = 999.0
		running = false
		breaker = false
	if running or breaker:
		for s: Dictionary in FacilitySystem.find(get_tree()).power_cfg(f).get("steps", []):
			if running or s["id"] != "samples":
				FacilitySystem.find(get_tree()).do_step(f["id"], s["id"])
	if running:
		var st := FacilitySystem.find(get_tree()).state_of(f["id"])
		st["power"] = FacilitySystem.POWER_ON
		st["until"] = 999.0
		st["ran"] = true
		st["yield"] = 3
		EventBus.facility_power_changed.emit(f["id"], FacilitySystem.POWER_ON)
	if kind == "places":  # 볼거리 전부(또는 --only에 적은 종류/보기)를 한 번에
		for k: String in PLACE_VIEWS:
			for e: Dictionary in cm.gen.atlas.places():
				if e["kind"] == k:
					f = e
			if f.has("cave"):
				_cave_views(k)
			for n: String in PLACE_VIEWS[k]:
				if only.is_empty() or only.has(k) or only.has(k + "/" + n):
					await _view(n, PLACE_VIEWS[k][n])
		Sfx.quit_game(0)
		return
	var views: Dictionary = {"power_plant": PLANT_VIEWS, "research_lab": LAB_VIEWS, "metro": METRO_VIEWS, "outpost": OUTPOST_VIEWS, "city": CITY_VIEWS, "industrial": INDUSTRY_VIEWS, "strip_mine": MINE_VIEWS, "chem_plant": CHEM_VIEWS}.get(kind, PLACE_VIEWS.get(kind, VIEWS))
	for n: String in views:
		if only.is_empty() or only.has(n):
			await _view(n, views[n])
	Sfx.quit_game(0)


## 화물선을 첫 멈춤 자리에 세운다. crew = 닫힌 대기실의 셔터를 연 모습.
func _call_ship(crew: bool) -> Dictionary:
	var sea: SeaSystem = world.get_node("SeaSystem")
	sea._seek(cm.gen, player.global_position)
	sea._wait_route()
	sea.launch(sea._found[0])
	sea.voyage["t"] = sea.route.leg_sec(sea.route.stops[0]) + 1.0
	sea._raise(sea.ship_pose(cm.gen))
	sea.set_physics_process(false)
	if crew:
		CrateHold.called[sea.site_id()] = 1
		EventBus.facility_power_changed.emit(sea.site_id(), "")
	return sea.extra_sites()[0]


## 동굴은 섬마다 모양이 달라 보는 자리를 그때 정한다: 방마다 들어온 굴 쪽에서 안을 본다.
func _cave_views(k: String) -> void:
	var rooms: Array = f["cave"]["rooms"]
	for i in rooms.size():
		var r: Dictionary = rooms[i]
		var at: Vector3 = r["at"]
		var a: float = r["links"][0]
		var from := at + Vector3(sin(a), 0, cos(a)) * float(r["r"]) * 0.85
		var to := at - Vector3(sin(a), 0, cos(a)) * float(r["r"]) * 0.6
		PLACE_VIEWS[k]["room%d" % i] = [from.x, from.z, at.y + 1.7, to.x, to.z, at.y + 1.0]


## 정해진 자리가 아닌 지하철 모습.
func _metro_scene(n: String) -> void:
	var sys: MetroSystem = world.get_node("Metro")
	var p := cam.global_position
	match n:
		"drive":
			sys.t += 46.0
			sys._put()
			sys.fuel = 21.5
			p = sys.train.global_position
			(world.get_node("HUD") as CanvasLayer).visible = true
		"room":
			var r: Dictionary = sys.map.rooms[0]
			cam.global_position = (r["xform"] as Transform3D) * Vector3(1.6, 1.7, 3.6)
			cam.look_at((r["xform"] as Transform3D) * Vector3(-0.8, 0.8, -1.6))
			p = (r["xform"] as Transform3D) * Vector3(0, 0.1, 3.6)
		"map":
			var view := MapView.new()
			view.size = Vector2(540, 540)
			view.position = Vector2(210, 0)
			var layer := CanvasLayer.new()
			add_child(layer)
			layer.add_child(view)
			view.set_gen(cm.gen)
			view.finish_now()
	player.global_position = p
	cm.load_around_now(p, 1)
	get_viewport().disable_3d = true
	for i in 60:
		await get_tree().physics_frame
	if n == "drive":
		sys.board(player, 1.0)
		sys.v = 11.0
		player.move_input = Vector2(0, 1)
		player.camera.current = true
		for i in 40:
			await get_tree().physics_frame
	else:
		cam.current = true
	get_viewport().disable_3d = false
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/metro_%s.png" % [out, n])
	sys.leave()
	print("shot ", n)


func _view(n: String, v: Array) -> void:
	if v.is_empty():
		await _metro_scene(n)
		return
	var at := FacilityGen.to_world(f, Vector2(v[0], v[1]))
	var to := FacilityGen.to_world(f, Vector2(v[3], v[4]))
	player.global_position = Vector3(at.x, maxf(cm.gen.height(at.x, at.y), f["pad_h"]) + 0.1, at.y)
	if v[2] < 0.0:  # 지하: 카메라 자리에 선다
		player.global_position = Vector3(at.x, f["pad_h"] + v[2] - 1.6, at.y)
	player.visible = torch
	player.view_model.visible = false
	cam.global_position = Vector3(at.x, f["pad_h"] + v[2], at.y)
	cam.look_at(Vector3(to.x, f["pad_h"] + v[5], to.y))
	cam.current = true
	world.get_node("EnvironmentController").apply_now()
	cm.load_around_now(player.global_position, 1)
	if torch:
		player.inventory.add_item(Flashlight.ITEM, 1)
		player.rotation.y = cam.global_rotation.y
		player.head.rotation.x = cam.global_rotation.x
		player.flashlight.switch(true)
	get_viewport().disable_3d = true  # 청크를 기다리는 동안은 그리지 않는다(소프트웨어 렌더링에서 빠르게)
	for i in 260:
		await get_tree().physics_frame
		if i > 20 and cm._pending.is_empty() and cm._collision_queue.is_empty() and cm._grass_queue.is_empty():
			break
	if (world.get_node("ZombieSpawner") as ZombieSpawner).enabled:
		for i in 400:
			await get_tree().physics_frame
	if horde:
		var sp: ZombieSpawner = world.get_node("ZombieSpawner")
		var fwd := -cam.global_basis.z.slide(Vector3.UP).normalized()
		for i in HORDE.size():
			var p := cam.global_position + fwd * (6.5 + float(i / 4) * 2.6) + cam.global_basis.x * ((i % 4 - 1.5) * 1.9 + float(i / 4) * 0.5)
			p.y = f["pad_h"] + 0.1
			sp.spawn(HORDE[i], p, 40 + i).face(cam.global_position)
		for i in 45:
			await get_tree().physics_frame
	if n == "recycle":  # 재활용기 창이 열린 모습
		(world.get_node("HUD") as CanvasLayer).visible = true
		for id: String in ["knife", "radio_parts", "pistol", "hard_hat"]:
			player.inventory.add_item(id, 2)
		for r: Node in get_tree().get_nodes_in_group("no_build"):
			if r is Recycler and r.global_position.distance_to(player.global_position) < 4.0:
				GameCommands.people.request_talk(player, r)
	if n == "shop":  # 거래 창이 열린 모습
		(world.get_node("HUD") as CanvasLayer).visible = true
		player.inventory.add_item("scrap_metal", 130)
		var near := get_tree().get_nodes_in_group(VendingMachine.GROUP)
		near.sort_custom(func(a: Node3D, b: Node3D) -> bool: return a.global_position.distance_to(player.global_position) < b.global_position.distance_to(player.global_position))
		GameCommands.people.request_talk(player, near[0])
	get_viewport().disable_3d = false
	for i in 6:
		await get_tree().process_frame
	await RenderingServer.frame_post_draw
	get_viewport().get_texture().get_image().save_png("%s/%s_%s.png" % [out, {"military": "fac", "power_plant": "pp", "metro_station": "metro"}.get(f["kind"], f["kind"] if PlaceGen.is_place(f) else "lab"), n])
	print("shot %.1fs %s 그리기 %d번 삼각형 %.2f백만" % [Time.get_ticks_msec() / 1000.0, n, RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_DRAW_CALLS_IN_FRAME), RenderingServer.get_rendering_info(RenderingServer.RENDERING_INFO_TOTAL_PRIMITIVES_IN_FRAME) / 1e6])
