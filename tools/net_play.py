#!/usr/bin/env python3
"""함께 하기를 게임 두 개(crowd·long은 네 개)로 점검한다: 방 열기·찾기·비밀번호·판 다름, 들어와 움직이고 채팅하고, 나갔다 다시 들어오고, 꺼진 게임을 알아채는지.

쓰는 법: python3 tools/net_play.py [--godot 경로] [--lag 왕복ms --loss 유실%] [이름 ...]
이름을 적으면 그 장면만 한다. 화면은 띄우지 않는다.
"""
import argparse, json, math, os, random, shutil, signal, socket, subprocess, sys, tempfile, threading, time, heapq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
failed = []


class Game:
    """점검용 게임 하나(net_play.gd). 사용자 폴더가 따로라 서로 다른 컴퓨터처럼 열쇠와 저장이 다르다."""

    def __init__(self, name, home):
        self.name, self.home, self.n = name, home, 0
        self.dir = os.path.join(home, "ask")
        shutil.rmtree(self.dir, ignore_errors=True)
        os.makedirs(self.dir)
        self.log = open(os.path.join(home, "log.txt"), "a")
        self.p = subprocess.Popen([ARGS.godot, *(["--audio-driver", "Dummy", "--resolution", "1280x720"] if ARGS.shots or ARGS.displays else ["--headless"]),
                                   "--path", ROOT, "res://tools/net_play.tscn", "--", "--dir=" + self.dir, "--lang=" + ARGS.lang, *(["--no-draw"] if ARGS.displays else [])],
                                  stdout=self.log, stderr=subprocess.STDOUT, env=dict(os.environ, XDG_DATA_HOME=home, **({"DISPLAY": ARGS.displays[name]} if ARGS.displays else {})))
        self._answer(0, 60)

    def _answer(self, n, limit):
        path, end = os.path.join(self.dir, "answer.json"), time.time() + limit
        while time.time() < end:
            if os.path.exists(path):
                a = json.load(open(path))
                if a["id"] == n:
                    os.remove(path)
                    return a["result"]
            if self.p.poll() is not None:
                raise RuntimeError(f"{self.name}: 게임이 꺼짐 ({self.p.returncode})")
            time.sleep(0.01)
        raise RuntimeError(f"{self.name}: 대답 없음")

    def send(self, do, *args):
        self.n += 1
        tmp = os.path.join(self.dir, "ask.tmp")
        json.dump({"id": self.n, "do": do, "args": list(args)}, open(tmp, "w"))
        os.rename(tmp, os.path.join(self.dir, "ask.json"))
        return self.n

    def __call__(self, do, *args, limit=170):
        return self._answer(self.send(do, *args), limit)

    def kill(self):
        self.p.kill()
        self.p.wait()

    def quit(self):
        if self.p.poll() is None:
            self.send("quit")
            try:
                self.p.wait(15)
            except subprocess.TimeoutExpired:
                self.kill()


class Lag(threading.Thread):
    """게임 사이의 UDP를 늦추고 잃는 중계(지연은 왕복 rtt ms, 한쪽마다 절반 ± 20%)."""

    def __init__(self, port, to, rtt, loss):
        super().__init__(daemon=True)
        self.to, self.half, self.loss, self.cut = ("127.0.0.1", to), rtt / 2000.0, loss / 100.0, False
        self.front = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.front.bind(("127.0.0.1", port))
        self.back, self.queue, self.sent, self.bytes = {}, [], 0, 0
        self.lock, self.start_at = threading.Condition(), time.time()
        threading.Thread(target=self._deliver, daemon=True).start()

    def run(self):
        while True:
            data, who = self.front.recvfrom(4096)
            if who not in self.back:
                s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                s.bind(("127.0.0.1", 0))
                self.back[who] = s
                threading.Thread(target=self._replies, args=(s, who), daemon=True).start()
            self._later(self.back[who], data, self.to)

    def _replies(self, s, who):
        while True:
            data, _ = s.recvfrom(4096)
            self._later(self.front, data, who)

    def _later(self, s, data, to):
        self.sent += 1
        self.bytes += len(data)
        if self.cut or random.random() < self.loss:
            return
        with self.lock:
            heapq.heappush(self.queue, (time.time() + self.half * random.uniform(0.8, 1.2), self.sent, s, data, to))
            self.lock.notify()

    def _deliver(self):
        while True:
            with self.lock:
                while not self.queue or self.queue[0][0] > time.time():
                    self.lock.wait(max(0.001, self.queue[0][0] - time.time()) if self.queue else None)
                _, _, s, data, to = heapq.heappop(self.queue)
            s.sendto(data, to)


def check(what, ok, more=""):
    print(("  맞음 " if ok else "  틀림 ") + what + (f"  [{more}]" if more != "" else ""), flush=True)
    if not ok:
        failed.append(what)


def near(a, b, d):
    return a is not None and b is not None and math.dist(a, b) <= d


def person(state, seat):
    return next((p for p in state["people"] if p["seat"] == seat), None)


# ---------------------------------------------------------------- 장면들

def door(host, guest):
    """찾기, 비밀번호, 판 다름, 자리 없음."""
    port = host("state")["room"]["port"]
    found = guest("find", 2.5)
    check("같은 공유기에서 방을 찾음", any(r["name"] == "시험 섬" and r["port"] == port and r["lock"] for r in found), found)
    check("비밀번호를 적지 않음", guest("join", ARGS.at, "")["why"] == "locked")
    check("비밀번호가 틀림", guest("join", ARGS.at, "아니야")["why"] == "password")
    check("주소가 아님", guest("join", "없는 곳", "")["why"] == "address")
    r = guest("join", "127.0.0.1:28799", "")
    check("아무도 없는 주소", r["why"] == "unreachable", r)
    guest("version", "0.1.0")
    check("판이 다름", guest("join", ARGS.at, "열려라")["why"] == "version")
    guest("version", VERSION)


def visit(host, guest):
    """들어와서 서로 보고, 걷고, 말하고, 표시한다."""
    host("place", "foundation")
    host("hour", 15.0, "rain")
    r = guest("join", ARGS.at, "열려라")
    check("들어감", r["in"], r)
    time.sleep(1.5)
    h, g = host("state"), guest("state")
    check("두 사람이 서로 있음", len(h["people"]) == 2 and len(g["people"]) == 2, [p["name"] for p in g["people"]])
    check("방장 곁에 섬", near(g["me"]["at"], h["me"]["at"], 4.0), (g["me"]["at"], h["me"]["at"]))
    check("날씨와 시각이 같음", g["clock"][2] == h["clock"][2] and abs(g["clock"][1] - h["clock"][1]) < 0.05, (g["clock"], h["clock"]))
    check("지은 것이 보임", g["me"]["pieces"] == h["me"]["pieces"] > 0, g["me"]["pieces"])
    check("방장 화면의 손님 자리", near(person(h, 1)["shown"], g["me"]["at"], 0.3))
    check("손님 화면의 방장 자리", near(person(g, 0)["shown"], h["me"]["at"], 0.3))
    host("give", 1, "stone_axe", 1)
    host("give", 1, "bandage", 3)
    time.sleep(0.5)
    g = guest("state")
    check("받은 물건이 가방에 보임", g["me"]["bag"].get("stone_axe") == 1, g["me"]["bag"])
    walk(host, guest, 1)
    walk(guest, host, 0)
    guest("ask", "items", "request_equip", ["stone_axe"])
    time.sleep(0.8)
    h, g = host("state"), guest("state")
    check("든 물건이 서로 같음", g["me"]["held"] == "stone_axe" and person(h, 1)["held"] == "stone_axe", (g["me"]["held"], person(h, 1)["held"]))
    guest("say", "안녕\u202e하세요")
    host("say", "어서 와")
    at = [h["me"]["at"][0] + 20, h["me"]["at"][1], h["me"]["at"][2]]
    guest("mark", at)
    time.sleep(0.6)
    h, g = host("state"), guest("state")
    check("채팅이 양쪽에 같음", h["said"] == g["said"] == [["손님", "안녕하세요"], ["방장", "어서 와"]] or sorted(h["said"]) == sorted(g["said"]) and len(h["said"]) == 2, (h["said"], g["said"]))
    check("위치 표시가 양쪽에", len(h["marks"]) == 1 and near(h["marks"][0][1], at, 0.1) and len(g["marks"]) == 1, (h["marks"], g["marks"]))


def walk(who_sees, who_walks, seat):
    """who_walks가 뛰는 것을 who_sees가 본다."""
    before = who_walks("state")["me"]["at"]
    # 잃어버린 묶음이 이어지면 한 프레임에 10여 cm를 따라잡는다(지연 100ms·유실 3%에서 9~19m/s로 잼)
    who_walks.send("walk", 1.2, 3.0, True)
    seen = who_sees("watch", seat, 3.8)
    end = who_walks._answer(who_walks.n, 20)
    far = math.dist(before, end)
    check(f"{who_walks.name}이(가) 뛰는 것이 보임", far > 8 and near(seen["at"], end, 0.35), {"간 거리": round(far, 1), **seen})
    check("끊기지 않고 부드럽게", seen["fastest"] < (14 if ARGS.loss == 0 else 22) and abs(seen["far"] - far) < 1.5, seen["fastest"])


def rules(host, guest):
    """먹기는 방장이 정하고, 순간이동은 되돌리고, 쓰러지면 다시 일어난다."""
    g = guest("state")
    check("이미 들어와 있음", g["role"] == 2)
    host("hurt", 1, 40.0)
    time.sleep(0.8)
    g = guest("state")
    check("다친 것이 손님에게 보임", 50 < g["me"]["health"] < 70, g["me"]["health"])
    was = g["me"]["bag"].get("bandage", 0)
    guest("use", "bandage")
    time.sleep(0.9)
    g, h = guest("state"), host("state")
    check("붕대를 써서 하나 줄고 나음", g["me"]["bag"].get("bandage", 0) == was - 1 == person(h, 1)["bag"].get("bandage", 0) and g["me"]["health"] > 60, (g["me"]["health"], g["me"]["bag"]))
    at = g["me"]["at"]
    guest("cheat", [30, 0, 30])
    time.sleep(2.0)
    g, h = guest("state"), host("state")
    check("순간이동은 되돌아옴", near(g["me"]["at"], at, 2.0) and near(person(h, 1)["body"], at, 2.0), (at, g["me"]["at"], person(h, 1)["refused"]))
    host("move_body", 1, [3, 1, 0])
    time.sleep(1.5)
    g, h = guest("state"), host("state")
    check("방장의 규칙이 옮긴 자리를 손님이 따름", near(g["me"]["at"], person(h, 1)["body"], 0.5) and math.dist(g["me"]["at"], at) > 2, (at, g["me"]["at"]))
    guest("ask", "rides", "request_drive", [None])  # 없는 것을 부탁해도 아무 일도 없다
    time.sleep(0.5)
    check("없는 차에는 탈 수 없음", guest("seat")[0] == "")
    host("hurt", 1, 500.0)
    time.sleep(1.0)
    check("쓰러짐", guest("state")["me"]["dead"])
    guest("wake")
    time.sleep(1.5)
    g, h = guest("state"), host("state")
    check("다시 일어남", not g["me"]["dead"] and near(g["me"]["at"], person(h, 1)["body"], 0.6), g["me"]["at"])
    check("그 뒤에도 걸을 수 있음", math.dist(g["me"]["at"], guest("walk", 2.5, 1.5, False)) > 1.0)
    host("give", 0, "cloth", 7)
    host("drop_on_death")
    host("hurt", 0, 500.0)
    bags = until(lambda: guest("bags"), bool)
    check("방장이 쓰러진 자리의 가방이 양쪽에", len(bags) == 1 and bags == host("bags"), (bags, host("bags")))
    host("wake")
    if bags:
        time.sleep(1.0)
        beside(host, guest, bags[0]["at"], 1.0)
        guest("look_at", bags[0]["at"])
        guest("act", "gather", "request_take_bag", [{"bag": 0}])
        until(lambda: guest("bags"), lambda l: not l)
        now = until(lambda: bag(guest), lambda b: b.get("cloth", 0) >= 7)
        check("손님이 그 가방을 챙김", now.get("cloth", 0) >= 7 and guest("bags") == host("bags") == [], (now, guest("bags")))


def same(host, guest, what, limit=6.0):
    """양쪽 월드의 지문이 같아질 때까지 잠깐 기다려 본다. 통째로 다시 받아서 같아진 것은 틀린 것으로 친다."""
    end = time.time() + limit
    while True:
        h, g = host("prints"), guest("prints")
        bad = [k for k in h["prints"] if h["prints"][k] != g["prints"][k]]
        if not bad or time.time() > end:
            break
        time.sleep(0.3)
    more = {k: v for k, v in h["sizes"].items() if v}
    for k in bad:
        a, b = set(host("lines", k)), set(guest("lines", k))
        more[k] = {"방장만": sorted(a - b)[:4], "손님만": sorted(b - a)[:4]}
    check("양쪽 월드가 같음: " + what, not bad and g["healed"] == 0, (more, "다시 받음 %d" % g["healed"]))


def until(ask, ok, limit=5.0):
    """ok가 참이 될 때까지 다시 묻는다. 마지막 대답을 돌려준다."""
    end = time.time() + limit
    while True:
        a = ask()
        if ok(a) or time.time() > end:
            return a
        time.sleep(0.1)


def beside(host, guest, at, d=1.6):
    """손님을 이 자리 곁에 세운다."""
    host("put", 1, [at[0] + d, at[1] + 0.3, at[2]])
    until(lambda: guest("state")["me"]["at"], lambda a: near(a, [at[0] + d, at[1], at[2]], 1.5))


def bag(guest):
    return guest("state")["me"]["bag"]


def dig(host, guest):
    """손님이 캐고, 줍고, 버리고, 상자를 뒤지고, 만들고, 연구한다."""
    base = host("state")["me"]["at"]
    tree = guest("near", "resource_nodes", "tree")
    beside(host, guest, tree["at"])
    guest("ask", "items", "request_equip", ["stone_axe"])
    until(lambda: guest("state")["me"]["held"], lambda h: h == "stone_axe")
    wood = bag(guest).get("wood", 0)
    left = tree["left"]
    for i in range(3):
        t = guest("thing", tree["key"])
        guest("look_at", t["weak"] or [tree["at"][0], tree["at"][1] + 1.2, tree["at"][2]])
        guest("act", "gather", "request_harvest", [{"thing": tree["key"]}])
        time.sleep(1.1)
    got = bag(guest).get("wood", 0) - wood
    h, g = host("thing", tree["key"]), guest("thing", tree["key"])
    check("나무를 세 번 베어 얻음", got >= 9 and h["left"] == g["left"] == left - got, (got, h, g))
    check("약점 표시가 같은 자리에", h["weak"] and g["weak"] and near(h["weak"], g["weak"], 0.05), (h["weak"], g["weak"]))
    for i in range(25):  # 한꺼번에 쏟아낸 요청은 도끼의 간격이 막는다
        guest("act", "gather", "request_harvest", [{"thing": tree["key"]}])
    time.sleep(0.5)
    check("도끼보다 빨리 캘 수 없음", bag(guest).get("wood", 0) - wood - got <= 24, bag(guest).get("wood", 0) - wood - got)
    for i in range(30):
        if not (guest("thing", tree["key"]) or {}).get("can"):
            break
        guest("act", "gather", "request_harvest", [{"thing": tree["key"]}])
        time.sleep(0.9)
    check("다 벤 나무는 양쪽에서 사라짐", not host("thing", tree["key"])["can"] and not guest("thing", tree["key"])["can"])
    n = bag(guest).get("wood", 0)
    guest("act", "items", "request_drop", [next(i for i in range(40) if slot(guest, i) == "wood"), 3])
    on_ground = until(lambda: guest("pickups"), lambda l: any(p["item"] == "wood" for p in l))
    check("버린 나무가 양쪽 바닥에", len(on_ground) == len(host("pickups")) >= 1 and bag(guest)["wood"] == n - 3, (on_ground, host("pickups")))
    time.sleep(1.5)
    mine = next(p for p in guest("pickups") if p["item"] == "wood")
    host("put", 0, [mine["at"][0] + 1, mine["at"][1] + 0.3, mine["at"][2]])
    host("look_at", mine["at"])
    host("act", "gather", "request_pickup", [{"pickup": mine["id"]}])
    time.sleep(0.6)
    check("방장이 주우면 손님 바닥에서도 사라짐", not any(p["id"] == mine["id"] for p in guest("pickups")) and bag(host).get("wood", 0) >= 3, guest("pickups"))
    host("put", 0, base)
    box = guest("near", "loot_containers", "")
    if box:
        beside(host, guest, box["at"], 1.0)
        time.sleep(0.5)
        before = bag(guest)
        guest("look_at", box["at"])
        guest("act", "gather", "request_loot", [{"thing": box["key"]}])
        until(lambda: guest("thing", box["key"]) or {}, lambda b: not b.get("can", True), 3)
        h, g = host("thing", box["key"]), guest("thing", box["key"])
        check("상자는 먼저 연 사람의 것", h == g and not h["can"], (h, g, {k: v for k, v in bag(guest).items() if before.get(k) != v}))
    for item, k in {"wood": 60, "stone": 40, "scrap_metal": 60, "cloth": 10}.items():
        host("give", 1, item, k)
    time.sleep(0.5)
    guest("act", "craft", "request_craft", ["building_plan", 1])
    guest("act", "craft", "request_craft", ["stone_pickaxe", 1])
    b = until(lambda: bag(guest), lambda b: "stone_pickaxe" in b and "building_plan" in b)
    check("손님이 만듦", "stone_pickaxe" in b and "building_plan" in b and b["wood"] == bag_of(host, 1)["wood"], b)
    rock = guest("near", "resource_nodes", "rock")
    if rock:
        beside(host, guest, rock["at"], 2.0)
        guest("look_at", [rock["at"][0], rock["at"][1] + 0.4, rock["at"][2]])
        stone = bag(guest).get("stone", 0)
        guest("act", "items", "request_equip", ["stone_pickaxe"])
        time.sleep(0.8)
        guest("act", "gather", "request_harvest", [{"thing": rock["key"]}])
        time.sleep(0.8)
        check("바위를 캠", bag(guest).get("stone", 0) > stone and guest("thing", rock["key"])["left"] == host("thing", rock["key"])["left"] < 30, bag(guest).get("stone", 0) - stone)
    host("put", 1, [base[0] + 1.5, base[1] + 0.3, base[2]])
    time.sleep(0.5)
    same(host, guest, "캐고 줍기")


def foe(g, i):
    return g("foes").get(str(i))


def new_foe(host, guest, kind, kind_type, at):
    """적 하나를 세우고 양쪽에 보일 때까지 기다린다. 번호를 돌려준다."""
    before = set(host("foes")) | set(guest("foes"))
    host("foe", kind, kind_type, at)
    new = until(lambda: [i for i in guest("foes") if i not in before], bool)
    return new[0] if new else None


def kill(host, guest, i, tries, head=False, up=0.0):
    """손님이 쓰러질 때까지 때린다. [때린 수, 맞힌 수]. 유실이 있으면 쓰러뜨린 말이 늦어 한 번 더 쏠 수 있다."""
    hits = shots = 0
    while shots < tries and not (foe(host, i) or {"dead": True})["dead"]:
        r = guest("attack", int(i), head, up)
        if r.get("none"):
            break
        shots += 1
        hits += r.get("hits", 0) > 0
        time.sleep(0.05 + ARGS.lag / 1000)
    return shots, hits


def fight(host, guest):
    """손님이 적을 보고, 총·근접·활·폭탄으로 쓰러뜨리고, 물리고, 쓰러져 가방을 남긴다."""
    base = host("state")["me"]["at"]
    host("clear_foes")
    host("awake", False)
    host("hour", 12.0, "clear")
    host("put", 1, [base[0] + 1.5, base[1] + 0.3, base[2]])
    for item, k in {"pistol": 1, "pistol_ammo": 60, "bow": 1, "stone_arrow": 12, "pipe_bomb": 3, "stone_axe": 1, "bandage": 6}.items():
        host("give", 1, item, k)
    time.sleep(1.0)
    z = new_foe(host, guest, "zombie", "walker", [0, 0, -7])
    h, g = foe(host, z), foe(guest, z)
    check("세운 좀비가 같은 자리에 보임", z and g["type"] == "walker" and near(h["at"], g["at"], 0.1), (h, g))
    guest("act", "items", "request_equip", ["pistol"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "pistol")
    guest("attack", int(z), False)  # 빈 탄창이면 갈아 끼운다
    until(lambda: guest("arms"), lambda a: not a["reloading"])
    full = guest("arms")["mag"].get("pistol", 0)
    shots, hits = kill(host, guest, z, 12)
    end = until(lambda: foe(guest, z), lambda f: f is None or f["dead"])
    check("총으로 쓰러뜨리고 양쪽에서 쓰러짐", foe(host, z)["dead"] and end["dead"] and shots - hits <= (ARGS.loss > 0), (shots, hits, end))
    time.sleep(0.8)
    a, b = guest("arms"), host("arms_of", 1)
    check("쓴 탄이 양쪽에 같음", a["mag"] == b["mag"] and a["bag"] == b["bag"] and full - a["mag"]["pistol"] == shots, (full, a["mag"], b["mag"], a["bag"]))
    z = new_foe(host, guest, "zombie", "walker", [2, 0, -9])
    guest("attack", int(z), True)
    time.sleep(0.5)
    check("머리를 맞히면 크게 다침", foe(host, z)["hp"] < 0.5 and foe(host, z)["dead"] == foe(guest, z)["dead"], (foe(host, z), foe(guest, z)))
    host("clear_foes")
    # 연달아 쏘고 갈아 끼우는 동안 셈이 어긋나지 않는다
    z = new_foe(host, guest, "zombie", "tyrant", [0, 0, -12])
    for i in range(25):
        guest("attack", int(z), False)
    time.sleep(1.5)
    a, b = guest("arms"), host("arms_of", 1)
    check("연달아 쏘고 갈아 끼워도 셈이 같음", a["mag"] == b["mag"] and a["bag"] == b["bag"], (a, b))
    check("다친 정도가 양쪽에 같음", abs(foe(host, z)["hp"] - foe(guest, z)["hp"]) < 0.02 and foe(host, z)["hp"] < 1.0, (foe(host, z), foe(guest, z)))
    host("clear_foes")
    until(lambda: guest("foes"), lambda f: not f)
    check("사라진 적은 손님 화면에서도 사라짐", guest("foes") == {})
    # 재장전이 끝날 무렵 다른 것으로 바꿨다 돌아오면 방장에게서는 끊길 수 있다. 그래도 곧 같아진다
    odd = []
    for left in (0.25, 0.18, 0.13, 0.1, 0.07, 0.04, 0.02, 0.0):
        guest("run", """me.try_attack()
await tree.create_timer(0.4).timeout
GameCommands.combat.request_reload(me)
while me.arms.is_reloading() and me.arms.reload_left > a[0]:
	await tree.physics_frame
GameCommands.items.request_equip(me, "stone_axe")
await tree.create_timer(0.03).timeout
GameCommands.items.request_equip(me, "pistol")""", [left])
        time.sleep(2.2)
        a, b = guest("arms"), host("arms_of", 1)
        if a["mag"] != b["mag"] or a["bag"] != b["bag"] or guest("state")["me"]["held"] != "pistol":
            odd.append((left, a, b))
    check("재장전 끝에 바꿔 들어도 셈이 곧 같아짐", not odd, odd)
    # 활
    guest("act", "items", "request_equip", ["bow"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "bow")
    z = new_foe(host, guest, "zombie", "walker", [0, 0, -7])
    arrows = bag(guest)["stone_arrow"]
    guest("attack", int(z), False, 0.01)
    f = until(lambda: foe(host, z), lambda f: f["hp"] < 1.0, 3)
    time.sleep(0.5)
    check("화살이 맞아 다치고 하나 줄어듦", f["hp"] < 1.0 and bag(guest)["stone_arrow"] == arrows - 1 == bag_of(host, 1)["stone_arrow"], (f, foe(guest, z), arrows, bag(guest).get("stone_arrow")))
    check("박힌 화살이 양쪽에 같음", foe(host, z)["stuck"] == foe(guest, z)["stuck"], (foe(host, z)["stuck"], foe(guest, z)["stuck"]))
    n = len(host("pickups"))
    guest("look_at", [base[0] + 1.5, base[1] - 0.5, base[2] + 6])
    guest("shoot_ahead")
    p = until(lambda: guest("pickups"), lambda l: len(l) > n, 4)
    time.sleep(0.4)
    check("빗나간 화살은 박히거나 부러지고 양쪽이 같음", len(guest("pickups")) == len(host("pickups")), (n, len(p)))
    host("clear_foes")
    # 폭탄
    guest("act", "items", "request_equip", ["pipe_bomb"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "pipe_bomb")
    z = new_foe(host, guest, "zombie", "walker", [0, 0, -9])
    was = host("state")["me"]["health"]
    guest("attack", int(z), False, -0.2)
    f = until(lambda: foe(host, z) or {"hp": 0}, lambda f: f["hp"] < 1.0, 6)
    time.sleep(0.6)
    check("던진 폭탄이 터져 좀비가 다침", f["hp"] < 1.0 and bag(guest).get("pipe_bomb") == 2 == bag_of(host, 1).get("pipe_bomb") and guest("blasts")[0] == 1, (f, bag(guest).get("pipe_bomb"), guest("blasts")))
    check("함께 하는 사람은 다치지 않음", host("state")["me"]["health"] >= was - 1, (was, host("state")["me"]["health"]))
    host("clear_foes")
    # 근접: 다가오는 좀비를 때린다. 물리면 다치고, 쓰러지면 가방이 남는다
    guest("act", "items", "request_equip", ["stone_axe"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "stone_axe")
    host("put", 0, [base[0], base[1] + 0.3, base[2] + 25])
    host("awake", True)
    z = new_foe(host, guest, "zombie", "walker", [1.5, 0, -31])
    close = until(lambda: (guest("state")["me"]["at"], foe(guest, z)["at"]), lambda p: near(*p, 2.0), 20)
    check("좀비가 손님을 노리고 다가옴", near(*close, 2.0), close)
    gap = max(math.dist(foe(host, z)["at"], foe(guest, z)["at"]) for i in range(5))
    check("다가오는 좀비의 자리가 양쪽에서 비슷함", gap < 1.5, round(gap, 2))
    until(lambda: guest("state")["me"]["health"], lambda x: x < 99, 10)
    check("물려서 다침", guest("state")["me"]["health"] < 99, guest("state")["me"]["health"])
    shots, hits = kill(host, guest, z, 20)
    check("도끼로 쓰러뜨림", foe(host, z)["dead"] and hits >= 2, (shots, hits))
    host("drop_on_death")
    z = new_foe(host, guest, "zombie", "walker", [1.5, 0, -29])
    host("hurt", 1, guest("state")["me"]["health"] - 3)
    dead = until(lambda: guest("state")["me"]["dead"], bool, 20)
    bags = until(lambda: guest("bags"), bool)
    check("좀비에게 쓰러지고 가방이 양쪽에 남음", dead and len(bags) == 1 and bags == host("bags"), (dead, bags))
    host("clear_foes")
    guest("wake")
    time.sleep(1.0)
    others(host, guest, base)
    host("put", 0, base)
    time.sleep(1.0)
    same(host, guest, "싸우기")


def others(host, guest, base):
    """짐승과 과학자: 쓰러뜨리고 해체하고, 총에 맞는다."""
    host("put", 0, base)
    host("put", 1, [base[0] + 1.5, base[1] + 0.3, base[2]])
    for item, k in {"pistol": 1, "pistol_ammo": 60, "stone_axe": 1}.items():
        host("give", 1, item, k)
    time.sleep(1.0)
    guest("act", "items", "request_equip", ["pistol"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "pistol")
    host("awake", False)
    z = new_foe(host, guest, "animal", "wolf", [1.5, 0, -7])
    kill(host, guest, z, 20)
    f = until(lambda: foe(guest, z), lambda f: f["dead"])
    check("늑대를 쏘아 양쪽에서 쓰러짐", f["dead"] and foe(host, z)["dead"], (f, foe(host, z)))
    at = foe(host, z)["at"]
    host("put", 1, [at[0] + 1.3, at[1] + 0.3, at[2]])
    guest("act", "items", "request_equip", ["stone_axe"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "stone_axe")
    time.sleep(1.5)
    for i in range(12):
        guest("act", "gather", "request_butcher", [{"foe": z}])
        time.sleep(1.2)
        if not foe(guest, z):
            break
    b = bag(guest)
    check("손님이 해체해서 고기를 얻고 시체가 양쪽에서 사라짐", b.get("raw_meat", 0) > 0 and not foe(guest, z) and not foe(host, z), (b, foe(guest, z)))
    host("clear_foes")
    host("awake", True)
    host("put", 1, [base[0] + 1.5, base[1] + 0.3, base[2]])
    host("put", 0, [base[0], base[1] + 0.3, base[2] + 40])
    time.sleep(1.0)
    guest("act", "items", "request_equip", ["pistol"])
    was = guest("state")["me"]["health"]
    s = new_foe(host, guest, "scientist", ARGS.scientist, [1.5, 0, -58])
    hurt = until(lambda: guest("state")["me"]["health"], lambda x: x < was - 1, 15)
    check("과학자가 손님을 쏘아 맞힘", hurt < was - 1 and guest("shots_seen") > 0, (was, hurt, guest("shots_seen"), foe(host, s)))
    host("heal", 1)
    shots, hits = kill(host, guest, s, 40)
    check("손님이 과학자를 쓰러뜨림", (foe(host, s) or {"dead": True})["dead"], (shots, hits, foe(host, s)))
    host("clear_foes")
    host("put", 0, base)
    time.sleep(1.0)


def raid(host, guest):
    """두 봇이 습격 하나를 함께 막는다."""
    base = host("state")["me"]["at"]
    for seat in (0, 1):
        for item, k in {"rifle": 1, "rifle_ammo": 200, "bandage": 20}.items():
            host("give", seat, item, k)
    host("put", 1, [base[0] + 3, base[1] + 0.3, base[2]])
    time.sleep(1.0)
    for g in (host, guest):
        g("act", "items", "request_equip", ["rifle"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "rifle")
    t0, sent = time.time(), host("raid_state")["sent"]
    plan = host("raid", ARGS.day)
    time.sleep(0.5)
    a, b = host("raid_state"), guest("raid_state")
    check("습격이 양쪽에서 시작됨", a["active"] and b["active"] and b["of"] == a["of"], (plan, a, b))
    guest.send("defend", 330.0)
    h = host("defend", 330.0, limit=345)
    g = guest._answer(guest.n, 345)
    a = host("raid_state")
    check("두 사람이 습격을 막아 냄", h["result"] == "survived" and not a["active"] and not g["active"], (h, g, a))
    check("손님도 맞혀서 막음", g["hits"] > 5 and g["seen"] > 3, g)
    print("  손님이 맞혔다는 말: 받아들임 %d, 받지 않음 %s" % (a["believed"], a["doubted"]))
    print("  적 소식 %.1f KB/s, 나온 좀비 %d" % ((a["sent"] - sent) / 1024 / (time.time() - t0), a["made"]))
    time.sleep(1.5)
    x, y = guest("arms"), host("arms_of", 1)
    check("끝난 뒤 탄과 가방이 양쪽에 같음", x["mag"] == y["mag"] and x["bag"] == y["bag"], (x, y))
    same(host, guest, "습격 뒤")


def slot(g, i):
    return g("slot", i)


def bag_of(host, seat):
    return person(host("state"), seat)["bag"]


def build(host, guest):
    """손님이 짓고, 문을 열고, 보관함에 넣고, 강화하고, 칠하고, 철거한다. 방장은 철거를 막을 수 있다."""
    for item, k in {"wood": 200, "stone": 100, "hammer": 1, "building_plan": 1}.items():
        host("give", 1, item, k)
    host("know", ["build_basics"])
    time.sleep(0.6)
    was = {p["id"] for p in guest("pieces")}
    here = guest("state")["me"]["at"]

    def put_down(kind, spots):
        """바라보며 놓을 수 있는 곳을 찾아 놓는다. 새로 생긴 것을 돌려준다."""
        have = {p["id"] for p in guest("pieces")}
        for at in spots:
            guest("act", "build", "request_place", [kind, {"aim": at}, 0])
            new = until(lambda: [p for p in guest("pieces") if p["id"] not in have], bool, 0.6 + ARGS.lag / 500)
            if new:
                return new[0]
        return None

    around = [[here[0] + math.cos(a / 16 * math.tau) * 4, here[1] - 0.2, here[2] + math.sin(a / 16 * math.tau) * 4] for a in range(16)]
    base = put_down("foundation", around)
    check("손님이 토대를 놓음", base and any(p["id"] == base["id"] for p in host("pieces")), base or guest("state")["heard"])
    if not base:
        return
    c = base["at"]
    top = c[1] + 0.35
    host("put", 1, [c[0], c[1] + 0.6, c[2]])
    time.sleep(0.8)
    sides = [[c[0] + dx * 1.45, top, c[2] + dz * 1.45] for dx, dz in ((0, -1), (1, 0), (0, 1), (-1, 0))]
    walls = [put_down("wall", [sides[0]]), put_down("wall", [sides[1]])]
    frame = put_down("doorway", [sides[2]])
    door = put_down("door", [sides[2], [sides[2][0], sides[2][1] + 1, sides[2][2]]])
    check("벽 둘과 문틀과 문", all(walls) and frame and door, [w and w["type"] for w in [*walls, frame, door]])
    if door:
        guest("look_at", [door["at"][0], door["at"][1] + 1, door["at"][2]])
        guest("act", "build", "request_toggle_door", [{"piece": door["id"]}])
        o = until(lambda: piece(guest, door["id"]), lambda p: p["open"])
        check("손님이 연 문이 양쪽에 열림", o["open"] and piece(host, door["id"])["open"], o)
    host("put", 0, [c[0] + 0.8, c[1] + 0.6, c[2] + 0.8])
    box = put_down("storage", [[c[0] - 0.6, top, c[2] - 0.5], [c[0] + 0.6, top, c[2] - 0.5]])
    check("보관함을 놓음", bool(box), box or guest("state")["heard"])
    if box:
        guest("act", "machines", "request_machine_insert", [{"piece": box["id"]}, "wood", 30])
        m = until(lambda: guest("machine", box["id"]), lambda m: m.get("out", {}).get("wood") == 30 or m.get("in", {}).get("wood") == 30)
        check("넣은 나무가 양쪽 보관함에", m == host("machine", box["id"]) and "30" in json.dumps(m), m)
        host("act", "machines", "request_machine_take", [{"piece": box["id"]}, "wood", 10])
        m = until(lambda: guest("machine", box["id"]), lambda m: "20" in json.dumps(m))
        check("방장이 꺼낸 것이 손님 보관함에", m == host("machine", box["id"]) and "20" in json.dumps(m), m)
        # 둘이 같은 순간에 꺼내도 늘어나지 않는다
        total = bag(guest).get("wood", 0) + bag(host).get("wood", 0) + 20
        guest.send("act", "machines", "request_machine_take", [{"piece": box["id"]}, "wood", 20])
        host("act", "machines", "request_machine_take", [{"piece": box["id"]}, "wood", 20])
        guest._answer(guest.n, 10)
        time.sleep(1.0)
        now = bag(guest).get("wood", 0) + bag(host).get("wood", 0) + sum(sum(host("machine", box["id"])[k].values()) for k in ("in", "out", "keeps") if isinstance(host("machine", box["id"])[k], dict))
        check("동시에 꺼내도 물건 수가 그대로", now == total, (total, now))
    if walls[0]:
        guest("act", "build", "request_upgrade", [{"piece": walls[0]["id"]}, "wood"])
        w = until(lambda: piece(guest, walls[0]["id"]), lambda p: p["tier"] == "wood")
        check("강화가 양쪽에", w["tier"] == "wood" == piece(host, walls[0]["id"])["tier"], w)
        guest("act", "build", "request_paint", [{"piece": walls[0]["id"]}, "white", None, False])
        time.sleep(0.6)
        check("칠한 색이 양쪽에", piece(guest, walls[0]["id"])["color"] == piece(host, walls[0]["id"])["color"], piece(guest, walls[0]["id"])["color"])
    same(host, guest, "짓기")
    if walls[1]:
        host("setting", "guests_tear_down", False)
        guest("state")
        guest("act", "build", "request_demolish", [{"piece": walls[1]["id"]}])
        time.sleep(0.8)
        check("방장이 막으면 손님은 철거할 수 없음", piece(guest, walls[1]["id"]) and any("철거" in t for t in guest("state")["heard"]))
        host("setting", "guests_tear_down", True)
        guest("act", "build", "request_demolish", [{"piece": walls[1]["id"]}])
        gone = until(lambda: piece(guest, walls[1]["id"]), lambda p: p is None)
        check("풀면 철거할 수 있고 양쪽에서 사라짐", gone is None and piece(host, walls[1]["id"]) is None)
    # 받치던 토대가 부서지면 위의 것도 양쪽에서 함께 무너진다
    host("break_piece", base["id"])
    until(lambda: guest("pieces"), lambda l: not any(p["id"] == base["id"] for p in l))
    time.sleep(1.5)
    check("토대가 부서지면 위의 것도 양쪽에서 무너짐", {p["id"] for p in guest("pieces")} == {p["id"] for p in host("pieces")} == was, (len(guest("pieces")), len(was)))
    same(host, guest, "무너진 뒤")


def works(host, guest):
    """손님이 화로와 컨베이어로 만든 것이 양쪽에 같고, 방장이 정신없이 바꾸는 동안 들어와도 같고, 어긋나면 알아채 고친다."""
    host("know_all")
    for item, k in {"wood": 200, "stone": 200, "metal_plate": 60, "scrap_metal": 60, "gear": 20, "charcoal": 20, "hammer": 1, "building_plan": 1}.items():
        host("give", 1, item, k)
    time.sleep(0.8)
    me = guest("state")["me"]["at"]
    ids = {}
    for kind, dx in (("storage", -1.8), ("furnace", 0.0), ("storage", 1.8)):
        have = {p["id"] for p in guest("pieces")}
        guest("act", "build", "request_place", [kind, {"aim": [me[0] + dx, me[1], me[2] - 2.6]}, 0])
        new = until(lambda: [p for p in guest("pieces") if p["id"] not in have], bool, 2)
        ids[len(ids)] = new[0]["id"] if new else None
    check("보관함, 화로, 보관함", all(ids.values()), (ids, guest("state")["heard"]))
    a, f, b = ids.values()
    guest("act", "machines", "request_link", [{"piece": f}, {"piece": b}])
    guest("act", "machines", "request_link", [{"piece": a}, {"piece": f}])
    links = until(lambda: guest("links"), lambda l: len(l) == 2)
    check("컨베이어가 양쪽에", len(links) == 2 and links == host("links"), (links, guest("state")["heard"]))
    guest("act", "machines", "request_machine_insert", [{"piece": f}, "wood", 10])
    guest("act", "machines", "request_machine_insert", [{"piece": a}, "scrap_metal", 20])
    got = until(lambda: guest("machine", b), lambda m: sum(m["in"].values()) >= 2, 40)
    h = host("machine", b)
    check("고철이 컨베이어를 타고 판이 되어 양쪽 보관함에", sum(got["in"].values()) >= 2 and abs(sum(h["in"].values()) - sum(got["in"].values())) <= 1, (got["in"], h["in"], guest("machine", f), guest("machine", a)))
    guest("act", "machines", "request_machine_toggle", [{"piece": f}])
    time.sleep(1.0)
    check("끈 것이 양쪽에", guest("machine", f)["on"] == host("machine", f)["on"] == False)
    guest("act", "machines", "request_unlink", [links[0]])
    time.sleep(0.8)
    check("걷은 컨베이어가 양쪽에서", guest("links") == host("links") == links[1:], (guest("links"), host("links")))
    same(host, guest, "기계", 8)
    t0 = time.time()
    n = host("busy", 6.0, me)
    same(host, guest, "%d번 바꾼 뒤" % n, 8)
    guest("menu")
    host.send("busy", 25.0, me)
    r = guest("join", ARGS.at, "열려라")
    n = host._answer(host.n, 60)
    check("바뀌는 도중에 들어감", r["in"], r)
    same(host, guest, "들어오는 동안 %d번 바꾼 뒤" % n, 10)
    for i, kind in enumerate(("pieces", "things", "pickups")):
        if i == 2:
            time.sleep(21)  # 통째로 다시 받는 것은 연달아 두 번까지, 그 뒤로는 20초에 한 번
        guest("spoil", kind)
        host("compare", kind)
        healed = until(lambda: guest("prints"), lambda p: p["healed"] > i and p["prints"][kind] == host("prints")["prints"][kind], 6)
        check("어긋난 %s을(를) 알아채고 고침" % kind, healed["healed"] == i + 1 and healed["prints"][kind] == host("prints")["prints"][kind], healed["healed"])


def cost(host, guest):
    """큰 기지에서 지문과 살피기에 드는 시간."""
    me = host("state")["me"]["at"]
    host("big_base", 1500, 300, me)
    t0 = time.time()
    until(lambda: guest("prints"), lambda p: p["prints"]["machines"] == host("prints")["prints"]["machines"] and p["prints"]["pieces"] == host("prints")["prints"]["pieces"], 60)
    check("한꺼번에 생긴 1800개가 손님에게", True, "%.1f초" % (time.time() - t0))
    same(host, guest, "큰 기지", 10)
    print("  값", host("cost"))


def home(host, guest):
    """봇 둘이 실제 입력으로 나무 줍기부터 보관함까지 짓는다(--displays가 있어야 함. 10분 넘게 걸린다)."""
    if guest("state")["role"] != 2:
        check("들어감", guest("join", ARGS.at, "열려라")["in"])
    n = {"host": host.send("bot", "bed", ARGS.minutes * 60.0), "guest": guest.send("bot", "bed", ARGS.minutes * 60.0)}
    h, g = host._answer(n["host"], ARGS.minutes * 60 + 240), guest._answer(n["guest"], 300)
    check("보관함까지 지음", h["goal"] == g["goal"] == "bed", (h, g))
    kinds = sorted(p["type"] for p in host("pieces"))
    check("집이 섬", {"foundation", "wall", "doorway", "door", "storage", "workbench"} <= set(kinds), kinds)
    same(host, guest, "봇 둘이 지은 뒤")


def piece(g, i):
    return next((p for p in g("pieces") if p["id"] == i), None)


def again(host, guest):
    """나갔다 다시 들어오면 자리와 가방이 그대로."""
    before = guest("state")["me"]
    guest("menu")
    time.sleep(0.6)
    h = host("state")
    check("나간 것을 방장이 앎", len(h["people"]) == 1 and h["bodies"] == 1 and any("손님" in t for t in h["heard"]), h["heard"])
    check("손님은 메뉴로", guest("state")["scene"] == "main_menu.tscn")
    host("save", "net_play")
    r = guest("join", ARGS.at, "열려라")
    time.sleep(1.0)
    g = guest("state")
    check("다시 들어감", r["in"], r)
    check("같은 자리, 같은 가방", near(g["me"]["at"], before["at"], 1.0) and g["me"]["bag"] == before["bag"], (before["at"], g["me"]["at"], g["me"]["bag"]))


def cuttable():
    """끊을 수 있는 선(중계) 하나. 여러 장면이 함께 쓴다."""
    if not hasattr(ARGS, "line"):
        ARGS.line = Lag(ARGS.port + 700, ARGS.port, ARGS.lag, ARGS.loss)
        ARGS.line.start()
    ARGS.line.cut = False
    return ARGS.line


def back(host, guest):
    """선이 잠깐 끊긴 손님이 저절로 돌아온다: 방장이 자리를 맡아 두고, 가방과 자리가 이어진다. 기다리지 않기로 하면 그 자리를 내준다."""
    line = cuttable()
    guest("menu")
    time.sleep(0.6)
    r = guest("join", f"127.0.0.1:{ARGS.port + 700}", "열려라")
    check("중계를 거쳐 들어감", r["in"], r)
    host("give", 1, "stone_axe", 1)
    time.sleep(1.0)
    before = guest("state")["me"]
    host("state")
    line.cut = True
    t0 = time.time()
    h = until(lambda: host("state"), lambda s: len(s["people"]) == 1, 25)
    check("방장이 끊긴 것을 알고 자리를 맡아 둠", len(h["people"]) == 1 and h["kept"] == ["손님"], (h["kept"], h["heard"], round(time.time() - t0, 1)))
    g = until(lambda: guest("state"), lambda s: s["scene"] == "main_menu.tscn", 25)
    check("손님은 메뉴에서 다시 이어 보는 중", g["scene"] == "main_menu.tscn" and g["returning"], (g["scene"], g["returning"], g["status"]))
    time.sleep(6)
    line.cut = False
    g = until(lambda: guest("state"), lambda s: s["scene"] == "open_world.tscn" and s["in_world"], 45)
    time.sleep(1.0)
    g, h = guest("state"), host("state")
    check("저절로 돌아와 같은 자리, 같은 가방", g["in_world"] and not g["returning"] and near(g["me"]["at"], before["at"], 1.0) and g["me"]["bag"] == before["bag"], (round(time.time() - t0, 1), before["at"], g.get("me", {}).get("at"), g.get("me", {}).get("bag")))
    check("방장의 자리 장부가 비고 돌아왔다고 알림", h["kept"] == [] and any("돌아왔습니다" in t for t in h["heard"]), (h["kept"], h["heard"]))
    line.cut = True
    until(lambda: host("state"), lambda s: len(s["people"]) == 1, 25)
    until(lambda: guest("state"), lambda s: s["scene"] == "main_menu.tscn", 25)
    check("그만두면 더 잇지 않음", guest("click", "그만두기") and not guest("state")["returning"])
    host("let_go")
    check("방장이 자리를 비움", host("state")["kept"] == [])
    line.cut = False
    check("비운 뒤에도 다시 들어오면 가방이 그대로", guest("join", ARGS.at, "열려라")["in"] and guest("state")["me"]["bag"] == before["bag"])


KIT = {"rifle": 1, "rifle_ammo": 120, "bandage": 20, "stone_axe": 1, "stone_pickaxe": 1, "hammer": 1, "building_plan": 1, "wood": 200, "stone": 100, "cloth": 20}


def gather(host, guest, room_max=4):
    """방을 네 사람 방으로 다시 열고, 손님 둘을 더 부른다. 손님들을 돌려준다. 셋째 손님은 끊을 수 있는 선(line)으로 들어온다."""
    host("leave")
    time.sleep(1.5)
    check("네 사람 방을 엶", host("open", dict(ROOM, max=room_max)) == "")
    line = cuttable()
    more = []
    for i, look in ((2, "lis"), (3, "sam")):
        h = os.path.join(os.path.dirname(guest.home), "guest%d" % i)
        os.makedirs(h, exist_ok=True)
        homes.append(h)
        more.append(Game("손님%d" % i, h))
        more[-1]("name", "손님%d" % i, look)
    guests = [guest, *more]
    ats = [ARGS.at, ARGS.at, f"127.0.0.1:{ARGS.port + 700}"]
    # 셋이 한꺼번에 들어온다
    for g, at in zip(guests, ats):
        g.send("join", at, "열려라")
    got = [g._answer(g.n, 170) for g in guests]
    check("셋이 한꺼번에 들어감", all(r["in"] for r in got), got)
    return guests, line


def everyone_same(host, guests, what, limit=12.0):
    """방장과 모든 손님의 월드 지문이 같아질 때까지 기다린다. 통째로 다시 받은 수도 돌려준다."""
    end = time.time() + limit
    while True:
        h = host("prints")
        gs = [g("prints") for g in guests]
        bad = [(g.name, k) for g, x in zip(guests, gs) for k in h["prints"] if h["prints"][k] != x["prints"][k]]
        if not bad or time.time() > end:
            break
        time.sleep(0.4)
    more = {k: v for k, v in h["sizes"].items() if v}
    for name, k in bad[:3]:
        g = next(g for g in guests if g.name == name)
        a, b = set(host("lines", k)), set(g("lines", k))
        more[f"{name} {k}"] = {"방장만": sorted(a - b)[:4], "손님만": sorted(b - a)[:4]}
    healed = [x["healed"] for x in gs]
    check("모두의 월드가 같음: " + what, not bad, (more, "다시 받음 %s" % healed))
    return healed


def crowd(host, guest):
    """네 사람이 한 방에: 한꺼번에 들어오고, 서로 보고, 함께 짓고, 서로의 공격을 켜고 끄고, 자리가 차면 막고, 끊긴 사람만 돌아온다."""
    guests, line = gather(host, guest)
    g1, g2, g3 = guests
    everyone = [host, *guests]
    time.sleep(1.5)
    states = [g("state") for g in everyone]
    check("넷이 서로 있음", all(len(s["people"]) == 4 for s in states) and states[0]["bodies"] == 4, [[p["name"] for p in s["people"]] for s in states][:2])
    seat = {g.name: s["seat"] for g, s in zip(everyone, states)}
    check("자리가 모두 다름", sorted(seat.values()) == [0, 1, 2, 3], seat)
    base = states[0]["me"]["at"]
    for i, g in enumerate(guests):
        host("put", seat[g.name], [base[0] + 3 * math.cos(i * 2.1), base[1] + 0.4, base[2] + 3 * math.sin(i * 2.1)])
        for item, k in KIT.items():
            host("give", seat[g.name], item, k)
    time.sleep(1.5)
    states = [g("state") for g in everyone]
    off = [(a.name, b.name) for a, s in zip(everyone, states) for b, t in zip(everyone, states) if a is not b and not near(person(s, seat[b.name])["shown"], t["me"]["at"], 0.4)]
    check("모두가 모두를 같은 자리에 봄", not off, off)
    # 손님이 뛰는 것을 다른 손님이 본다(방장을 거쳐 간다)
    walk(g2, g1, seat["손님"])
    walk(g3, g2, seat["손님2"])
    g1("say", "나는 하나")
    g3("say", "나는 셋")
    time.sleep(0.8)
    said = [sorted(map(tuple, g("state")["said"]))[-2:] for g in everyone]
    check("채팅이 넷에게 같음", all(x == said[0] for x in said) and len(said[0]) == 2, said[0])
    # 셋이 같은 때에 짓고 캔다
    host("know", ["build_basics"])
    for i, g in enumerate(guests):
        g.send("wander", 25.0, 11 + i, base)
    did = [g._answer(g.n, 60) for g in guests]
    everyone_same(host, guests, "셋이 함께 짓고 캔 뒤 %s" % did)
    # 서로의 공격
    host("clear_foes")
    a, b = seat["손님"], seat["손님2"]
    for g, s, dx in ((g1, a, 0), (g2, b, 6)):
        host("put", s, [base[0] + 30 + dx, base[1] + 2, base[2]])
    host("land", [base[0] + 30, base[1], base[2]])
    time.sleep(2.5)
    g1("act", "items", "request_equip", ["rifle"])
    until(lambda: g1("state")["me"]["held"], lambda x: x == "rifle")

    def fire():
        at = g2("state")["me"]["at"]
        host("heal", b)
        g1("look_at", [at[0], at[1] + 1.1, at[2]])
        for i in range(6):  # 빈 탄창이면 갈아 끼운다
            r = g1("run", "var r := me.try_attack()\nreturn [r.get('fired', false), r.get('hits', 0)]")
            if r[0]:
                break
            time.sleep(1.0)
        time.sleep(0.8)
        return r, g2("state")["me"]["health"]

    host("rule", "friendly_fire", False)
    r, hp = fire()
    check("꺼 두면 손님의 총이 다른 손님을 지나감", r == [True, 0] and hp > 95, (r, hp))
    host("rule", "friendly_fire", True)
    time.sleep(0.8)
    check("바꾼 규칙을 모두 앎", all(any("서로의 공격" in t for t in g("state")["heard"]) for g in everyone))
    r, hp = fire()
    check("켜면 다치고 방장이 정한 만큼 보임", r == [True, 1] and hp < 90 and near([hp], [person(host("state"), b)["health"]], 1.5), (r, hp, person(host("state"), b)["health"]))
    host("rule", "friendly_fire", False)
    # 정원
    h = os.path.join(os.path.dirname(guest.home), "late")
    os.makedirs(h, exist_ok=True)
    late = Game("늦은 이", h)
    late("name", "늦은 이", "sam")
    r = late("join", ARGS.at, "열려라")
    check("자리가 없으면 까닭을 알림", r["why"] == "full", r)
    before = g3("state")["me"]
    line.cut = True
    until(lambda: host("state"), lambda s: len(s["people"]) == 3, 25)
    r = late("join", ARGS.at, "열려라")
    check("끊긴 사람의 자리는 남에게 주지 않음", r["why"] == "full" and host("state")["kept"] == ["손님3"], r)
    check("나머지 둘은 그대로 함께", all(len(g("state")["people"]) == 3 and g("state")["in_world"] for g in (g1, g2)))
    line.cut = False
    s = until(lambda: g3("state"), lambda s: s["scene"] == "open_world.tscn" and s["in_world"], 60)
    time.sleep(1.5)
    s = g3("state")
    check("끊긴 셋째만 제자리로 돌아옴", s["in_world"] and s["seat"] == seat["손님3"] and s["me"]["bag"] == before["bag"] and near(s["me"]["at"], before["at"], 1.5), (before["at"], s.get("me", {}).get("at")))
    everyone_same(host, guests, "돌아온 뒤")
    # 함께 막는 습격: 사람 수만큼 커진다
    host("heal", b)
    for i, g in enumerate(guests):
        host("heal", seat[g.name])
        host("put", seat[g.name], [base[0] + 3 * math.cos(i * 2.1), base[1] + 0.6, base[2] + 3 * math.sin(i * 2.1)])
    for item, k in KIT.items():
        host("give", 0, item, k)
    time.sleep(1.5)
    plan = host("raid", ARGS.day)
    for g in guests:
        g.send("defend", 200.0)
    h = host("defend", 200.0, limit=230)
    got = [g._answer(g.n, 230) for g in guests]
    a = host("raid_state")
    check("넷이 습격을 막아 냄(무리 %s)" % plan, h["result"] == "survived" and not a["active"], (h, got, a["made"]))
    everyone_same(host, guests, "습격 뒤", 20)
    for g in [late, g2, g3]:
        g.quit()
    host("leave")
    time.sleep(1.5)
    host("open", ROOM)
    guest("join", ARGS.at, "열려라")


def long(host, guest):
    """네 사람이 실제 게임처럼 오래 논다(--minutes). 1분마다 월드 지문을 견주고, 끊고, 나갔다 오고, 저장한다."""
    guests, line = gather(host, guest)
    everyone = [host, *guests]
    base = host("state")["me"]["at"]
    host("know", ["build_basics"])
    host("live")
    host("rule", "friendly_fire", False)
    for g in everyone:
        g("fps", 60)
    t0, turn, healed_before, first = time.time(), 0, [0, 0, 0], None
    rng = random.Random(3)
    while time.time() - t0 < ARGS.minutes * 60:
        turn += 1
        seats = {g.name: g("state")["seat"] for g in everyone}
        for g in everyone:  # 떨어진 것을 채워 준다
            b = g("state")["me"]["bag"]
            for item, k in KIT.items():
                if b.get(item, 0) < (k + 1) // 2:
                    host("give", seats[g.name], item, k - b.get(item, 0))
        spots = [g("state")["me"]["at"] for g in everyone]
        for g, at in zip(everyone, spots):
            if math.dist(at, base) > 60:  # 봇은 길을 돌아갈 줄 몰라 물가나 벼랑에 걸린다
                host("put", seats[g.name], [base[0] + rng.uniform(-3, 3), base[1] + 0.6, base[2] + rng.uniform(-3, 3)])
        for i, g in enumerate(everyone):
            g.send("wander", 45.0, turn * 10 + i, base)
        cut = turn % 6 == 3
        if cut:
            time.sleep(5)
            line.cut = True
            time.sleep(rng.uniform(16, 24))
            line.cut = False
        did = [g._answer(g.n, 120) for g in everyone]
        if cut:
            s = until(lambda: guests[2]("state"), lambda s: s["scene"] == "open_world.tscn" and s["in_world"], 90)
            check(f"{turn}번째: 끊긴 손님이 돌아옴", s["in_world"], (s["scene"], s["status"]))
        if turn % 6 == 5:  # 스스로 나갔다 온다
            g = guests[turn // 6 % 2]
            bag_was = g("state")["me"]["bag"]
            g("menu")
            time.sleep(2)
            r = g("join", ARGS.at, "열려라")
            check(f"{turn}번째: {g.name} 나갔다 옴", r["in"], r)
        if turn % 10 == 0:
            host("save", "net_long")
        if turn % 10 == 7:  # 밤의 습격. 다음 차례들에서 돌아다니며 막는다
            print("  습격 %s" % host("raid", ARGS.day * (1 + turn // 20)), flush=True)
            host("live")
        healed = everyone_same(host, guests, f"{turn}번째", 20)
        healed_before = healed
        loads = [g("load") for g in everyone]
        first = first or loads
        bags = [(g.name, g("state")["me"]["bag"], person(host("state"), seats[g.name])["bag"]) for g in guests]
        odd = [b for b in bags if b[1] != b[2]]
        if odd:
            time.sleep(2)
            odd = [b for b in [(g.name, g("state")["me"]["bag"], person(host("state"), seats[g.name])["bag"]) for g in guests] if b[1] != b[2]]
        check(f"{turn}번째: 손님의 가방이 방장이 아는 것과 같음", not odd, odd)
        c = host("state")["clock"]
        print("  %4.1f분 %d일 %.1f시 | MB %s | 객체 %s | 프레임 %s | 적 %d | %s" % ((time.time() - t0) / 60, c[0], c[1], [x["mb"] for x in loads], [x["objects"] for x in loads], [x["frame"] for x in loads],
              len(host("foes")), " ".join("%.0fm" % math.dist(at, base) for at in spots)), flush=True)
        print("        한 일", {k: sum(d.get(k, 0) for d in did if d) for d in did if d for k in d}, "일어난 습격", loads[0]["raids"], flush=True)
    print("  처음", first)
    print("  끝  ", loads)
    for g in guests[1:]:
        g.quit()


def lost(host, guest):
    """차나 배를 탄 채 끊긴 손님: 탈것은 그 자리에 서고, 돌아오면 서 있을 수 있는 곳에 선다."""
    line = cuttable()
    guest("menu")
    time.sleep(0.6)
    check("중계를 거쳐 들어감", guest("join", f"127.0.0.1:{ARGS.port + 700}", "열려라")["in"])
    host("clear_foes")
    host("hour", 12.0, "clear")
    host("awake", False)

    def drop():
        line.cut = True
        until(lambda: host("state"), lambda s: len(s["people"]) == 1, 25)
        until(lambda: guest("state"), lambda s: s["scene"] == "main_menu.tscn", 25)

    def come():
        line.cut = False
        heard = []

        def look():
            s = guest("state")
            heard.extend(s["heard"])
            return s

        until(look, lambda s: s["scene"] == "open_world.tscn" and s["in_world"], 60)
        time.sleep(2.0)
        return dict(look(), heard=heard), host("state")

    at, yaw = host("road")
    go(host, guest, at)
    f = [math.sin(yaw), math.cos(yaw)]
    car = host("car", "car_pickup", [at[0] + f[0] * 5, at[1], at[2] + f[1] * 5], yaw)
    host("put", 1, [at[0] + f[0] * 5 + f[1] * 1.7, at[1] + 0.3, at[2] + f[1] * 5 - f[0] * 1.7])
    until(lambda: guest("cars").get(str(car)), bool)
    time.sleep(1.5)
    guest("act", "rides", "request_drive", [{"car": car}])
    check("손님이 차를 몲", until(lambda: guest("seat"), lambda s: s[0] == "car")[0] == "car")
    guest.send("steer", 0.0, 1.0, 40.0)
    time.sleep(3.0)
    line.cut = True
    guest._answer(guest.n, 60)
    drop()
    a = host("cars")[str(car)]
    time.sleep(1.0)
    b = host("cars")[str(car)]
    check("몰던 사람이 끊기면 차가 서고 자리가 빔", near(a["at"], b["at"], 0.3) and b["crew"][0] == "", (a["at"], b["at"], b["crew"]))
    g, h = come()
    check("차 곁에 서서 이어 함", g["in_world"] and near(g["me"]["at"], b["at"], 8.0) and near(g["me"]["at"], person(h, 1)["body"], 0.6) and not g["me"]["dead"] and g["me"]["health"] > 90, (g["me"]["at"], b["at"], g["me"]["health"]))
    w = guest("walk", 1.0, 1.5, False)
    check("걸을 수 있음", math.dist(w, g["me"]["at"]) > 1.0, (g["me"]["at"], w))
    # 배: 끊긴 사이에 방장이 배를 몰고 뭍으로 가 버린다
    at, yaw = host("water")
    host("land", at)
    boat_id = host("car", "boat_motor", at, yaw)
    host("run", "var v := VehicleSystem.find(tree).by_id(int(a[0]))\nbody.global_position = v.global_position + Vector3.UP\nv.board(body)", [boat_id])
    until(lambda: guest("seat"), lambda s: s[0] == "car", 25)
    guest("land", at)
    time.sleep(1.0)
    check("배에 탐", guest("seat")[0] == "car", guest("seat"))
    drop()
    g, h = come()
    boat_at = host("cars")[str(boat_id)]["at"]
    check("배가 그대로면 배 곁에서 이어 함", g["in_world"] and near(g["me"]["at"], boat_at, 10.0), (g["me"]["at"], boat_at))
    host("run", "var v := VehicleSystem.find(tree).by_id(int(a[0]))\nif body.seat.driving == null:\n\tbody.global_position = v.global_position + Vector3.UP\n\tv.board(body)", [boat_id])
    time.sleep(1.5)
    drop()
    host("run", "VehicleSystem.find(tree).by_id(int(a[0])).queue_free()", [boat_id])
    land = host("road")[0]
    host("land", land)
    host("put", 0, [land[0], land[1] + 0.3, land[2]])
    g, h = come()
    check("배가 없어졌으면 방장 곁의 뭍에서 이어 함", g["in_world"] and near(g["me"]["at"], h["me"]["at"], 4.0) and any("방장 곁" in t for t in g["heard"]), (g["me"]["at"], h["me"]["at"], g["heard"]))


def cut(host, guest):
    """꺼진 게임을 알아챈다: 손님이 꺼짐 → 같은 사람이 바로 다시, 방장이 방을 닫음, 방장이 꺼짐."""
    host("save", "net_play")
    before = guest("state")["me"]
    guest.kill()
    guest2 = Game("손님", guest.home)
    guest2("name", "손님", "matt")
    r = guest2("join", ARGS.at, "열려라")
    time.sleep(1.0)
    g, h = guest2("state"), host("state")
    check("꺼졌다 바로 돌아와도 한 사람", r["in"] and len(h["people"]) == 2 and h["bodies"] == 2 and g["me"]["bag"] == before["bag"], (r, len(h["people"])))
    host("kick", 1)
    time.sleep(1.5)
    g = guest2("state")
    check("내보내기: 까닭과 함께 메뉴로", g["ended"] == "kicked" and g["scene"] == "main_menu.tscn", (g["ended"], g["scene"]))
    check("내보낸 사람도 다시 들어올 수 있음", guest2("join", ARGS.at, "열려라")["in"])
    host("leave")
    time.sleep(1.5)
    g, h = guest2("state"), host("state")
    check("방 닫기: 손님은 메뉴로, 방장은 혼자 계속", g["ended"] == "closed" and g["scene"] == "main_menu.tscn" and h["role"] == 0 and h["bodies"] == 1 and h["scene"] == "open_world.tscn", (g["ended"], g["scene"], h["role"], h["bodies"], h["scene"]))
    at = host("walk", 0.0, 1.0, False)
    check("혼자 걷기", at is not None)
    check("다시 열기", host("open", ROOM) == "")
    check("다시 연 방에 들어감", guest2("join", ARGS.at, "열려라")["in"])
    t0 = time.time()
    host.kill()
    while guest2("state")["scene"] != "main_menu.tscn" and time.time() - t0 < 30:
        time.sleep(0.5)
    g = guest2("state")
    check("방장이 꺼지면 손님은 메뉴로", g["scene"] == "main_menu.tscn" and time.time() - t0 < 25, (g["ended"], round(time.time() - t0, 1)))
    host2 = Game("방장", host.home)
    host2("name", "방장", "sam")
    host2("start", "net_play", -1, ROOM)
    r = guest2("join", ARGS.at, "열려라")
    time.sleep(1.0)
    g = guest2("state")
    check("저장을 다시 열어도 손님의 가방이 그대로", r["in"] and g["me"]["bag"] == before["bag"], (r, g["me"]["bag"] if "me" in g else None))
    return host2, guest2


def go(host, guest, at, d=2.0):
    """둘을 성한 몸으로 이 자리에 세운다(손님은 d만큼 옆)."""
    for seat, g in enumerate((host, guest)):
        if g("state")["me"]["dead"]:
            g("wake")
            until(lambda: g("state")["me"]["dead"], lambda dead: not dead)
        host("heal", seat)
    host("land", at)
    host("put", 0, [at[0], at[1] + 0.3, at[2]])
    host("put", 1, [at[0] + d, at[1] + 0.3, at[2]])
    until(lambda: guest("state")["me"]["at"], lambda a: near(a, at, d + 1.5), 20)
    guest("land", at)
    time.sleep(1.0)


def level(host, guest, what, limit=8.0):
    """시설·사건·보급품처럼 스스로 흘러가는 것의 상태가 양쪽에 같아질 때까지 본다."""
    def read(g):
        out = {}
        for kind, parts in g("flows").items():
            for i, d in parts.items():
                d = json.loads(d)
                for k, v in (d.items() if isinstance(d, dict) else [("", d)]):
                    if v:  # 손님은 비어 있는 칸도 채워 둔다
                        out[f"{kind}/{i}/{k}"] = v
        return out

    def bad():
        a, b = read(host), read(guest)
        # 손님만 땅을 올린 먼 곳의 상인은 손님 화면이 처음 모습으로 채워 둔다
        return {k: (a.get(k), b.get(k)) for k in {*a, *b} if a.get(k) != b.get(k) and (k in a or not k.startswith("survivors/"))}

    left = until(bad, lambda x: not x, limit)
    check("시설과 사건이 양쪽에 같음: " + what, not left, str(left)[:900])


def crew(g, i):
    return g("cars")[str(i)]["crew"]


def rides(host, guest):
    """손님이 차를 몰고, 방장이 옆에 타고, 짐칸을 쓰고, 자리를 바꾸고, 말과 배를 탄다."""
    host("clear_foes")
    host("hour", 12.0, "clear")
    host("awake", False)
    at, yaw = host("road")
    go(host, guest, at)
    f = [math.sin(yaw), math.cos(yaw)]
    car = host("car", "car_pickup", [at[0] + f[0] * 5, at[1], at[2] + f[1] * 5], yaw)
    c = until(lambda: guest("cars").get(str(car)), bool)
    time.sleep(1.0)
    check("차가 양쪽에 있음", c and near(guest("cars")[str(car)]["at"], host("cars")[str(car)]["at"], 0.1), (c, host("cars")[str(car)]))
    side = [at[0] + f[0] * 5 + f[1] * 1.7, at[1], at[2] + f[1] * 5 - f[0] * 1.7]
    host("put", 1, [side[0], side[1] + 0.3, side[2]])
    time.sleep(1.0)
    guest("act", "rides", "request_drive", [{"car": car}])
    s = until(lambda: guest("seat"), lambda s: s[0] == "car")
    check("손님이 모는 자리에 앉음", s[:2] == ["car", 0] and crew(guest, car)[0] == "나" and crew(host, car)[0] == "몸", (s, crew(host, car), guest("state")["heard"]))
    host("put", 0, [side[0], side[1] + 0.3, side[2]])
    time.sleep(0.5)
    host("act", "rides", "request_drive", [{"car": car}])
    s = until(lambda: host("seat"), lambda s: s[0] == "car", 3)
    time.sleep(0.6)
    check("방장은 옆자리에 앉음", s[:2] == ["car", 1] and crew(guest, car)[:2] == ["나", "방장"], (s, crew(guest, car)))
    was = host("cars")[str(car)]
    guest.send("steer", 0.0, 1.0, 5.0)
    w = host("watch_ride", car, 5.0)
    guest._answer(guest.n, 20)
    g1 = guest("cars")[str(car)]["at"]
    check("손님이 모는 차가 방장에게 달려 보임", w["far"] > 25 and w["fastest"] < (45 if ARGS.loss == 0 else 70) and w["back"] < 0.3, w)
    guest("steer", 0.0, -0.6, 2.0)
    time.sleep(2.5)
    h, g = host("cars")[str(car)], guest("cars")[str(car)]
    check("멈춘 자리가 양쪽에 같음", near(h["at"], g["at"], 0.4), (h["at"], g["at"], g1))
    check("탄 사람이 차와 함께 감", near(host("seat")[2], h["at"], 3.0) and near(person(host("state"), 1)["shown"], h["at"], 3.0) and near(person(guest("state"), 0)["shown"], g["at"], 3.0), (host("seat"), person(guest("state"), 0)["shown"]))
    check("연료가 줄고 양쪽이 비슷함", h["fuel"] < was["fuel"] and abs(h["fuel"] - g["fuel"]) < 1.1, (was["fuel"], h["fuel"], g["fuel"]))
    guest("ask", "rides", "request_lights", [])
    until(lambda: host("cars")[str(car)]["lights"], bool)
    time.sleep(0.8)
    check("전조등이 양쪽에", host("cars")[str(car)]["lights"] and guest("cars")[str(car)]["lights"])
    guest("ask", "rides", "request_get_off", [])
    s = until(lambda: guest("seat"), lambda s: s[0] == "")
    time.sleep(0.8)
    check("손님이 내리고 방장은 앉아 있음", s[0] == "" and host("seat")[0] == "car" and crew(host, car)[0] == "", (s, crew(host, car)))
    check("내린 자리가 양쪽에 같음", near(guest("state")["me"]["at"], person(host("state"), 1)["body"], 0.6), (guest("state")["me"]["at"], person(host("state"), 1)["body"]))
    host("ask", "rides", "request_get_off", [])
    time.sleep(0.6)
    # 자리를 바꿔: 방장이 몰고 손님이 옆에
    host("act", "rides", "request_drive", [{"car": car}])
    time.sleep(0.6)
    guest("act", "rides", "request_drive", [{"car": car}])
    s = until(lambda: guest("seat"), lambda s: s[0] == "car", 3)
    check("이번에는 손님이 옆자리", s[:2] == ["car", 1] and host("seat")[:2] == ["car", 0], (s, host("seat"), guest("state")["heard"]))
    host.send("steer", 0.0, 1.0, 5.0)
    w = guest("watch_ride", car, 5.0)
    host._answer(host.n, 20)
    check("방장이 모는 차가 손님에게 부드럽게", w["far"] > 25 and w["fastest"] < (45 if ARGS.loss == 0 else 70) and w["back"] < 0.3, w)
    host("steer", 0.0, -0.6, 2.0)
    time.sleep(2.5)
    check("손님이 차와 함께 감", near(guest("seat")[2], host("cars")[str(car)]["at"], 3.0) and near(person(host("state"), 1)["shown"], host("cars")[str(car)]["at"], 3.0), (guest("seat"), host("cars")[str(car)]["at"]))
    for g in (guest, host):
        g("ask", "rides", "request_get_off", [])
    time.sleep(1.0)
    # 짐칸
    host("give", 1, "wood", 30)
    here = host("cars")[str(car)]
    y = here["yaw"]
    host("put", 1, [here["at"][0] - math.sin(y) * 3.4, here["at"][1] + 0.4, here["at"][2] - math.cos(y) * 3.4])
    time.sleep(1.0)
    guest("act", "rides", "request_trunk_put", [{"car": car}, "wood", 20])
    t = until(lambda: guest("cars")[str(car)]["hold"], lambda t: t.get("wood") == 20)
    check("짐칸에 넣은 것이 양쪽에", t.get("wood") == 20 == host("cars")[str(car)]["hold"].get("wood"), (t, guest("state")["heard"]))
    guest("act", "rides", "request_trunk_take", [{"car": car}, "wood", 5])
    t = until(lambda: guest("cars")[str(car)]["hold"], lambda t: t.get("wood") == 15)
    check("꺼낸 것도", t.get("wood") == 15 == host("cars")[str(car)]["hold"].get("wood"), t)
    # 손님이 몰고 나가다 끊기면 차는 그 자리에 선다: again 장면이 본다. 여기서는 말과 배
    h = host("state")["me"]["at"]
    horse(host, guest, at)
    boat(host, guest)
    go(host, guest, at)
    same(host, guest, "탄 뒤", 10)


def horse(host, guest, at):
    go(host, guest, at)
    z = new_foe(host, guest, "animal", "horse", [6, 0, 0])
    if not z:
        return check("말이 보임", False)
    a = foe(host, z)["at"]
    host("give", 1, "saddle", 1)
    host("put", 1, [a[0] + 1.6, a[1] + 0.3, a[2]])
    time.sleep(1.2)
    guest("act", "rides", "request_horse", [{"foe": z}])
    until(lambda: bag(guest), lambda b: "saddle" not in b)
    guest("act", "rides", "request_horse", [{"foe": z}])
    s = until(lambda: guest("seat"), lambda s: s[0] == "horse", 4)
    check("손님이 안장을 얹고 말에 탐", s[0] == "horse", (s, guest("state")["heard"]))
    before = foe(host, z)["at"]
    guest.send("steer", 0.0, 1.0, 4.0)
    w = host("watch_ride", -2, 4.0)
    guest._answer(guest.n, 20)
    time.sleep(2.5)
    a, b = foe(host, z)["at"], foe(guest, z)["at"]
    check("말을 탄 손님이 방장에게 달려 보임", math.dist(before, a) > 8 and near(a, b, 0.8) and w["fastest"] < 30, (before, a, b, w))
    guest("ask", "rides", "request_get_off", [])
    s = until(lambda: guest("seat"), lambda s: s[0] == "")
    check("말에서 내림", s[0] == "", s)
    time.sleep(0.6)
    host("clear_foes")


def boat(host, guest):
    where = host("water")
    if not where:
        return check("너른 물", False)
    at, yaw = where
    host("land", at)
    b = host("car", "boat_motor", at, yaw)
    host("put", 0, [at[0], at[1] + 1.2, at[2]])
    host("run", "VehicleSystem.find(tree).by_id(int(a[0])).board(body)\nVehicleSystem.find(tree).by_id(int(a[0])).board(me)", [b])
    s = until(lambda: guest("seat"), lambda s: s[0] == "car", 25)
    guest("land", at)
    time.sleep(1.0)
    check("모터보트에 손님이 몰고 방장이 탐", s[:2] == ["car", 0] and host("seat")[:2] == ["car", 1], (s, host("seat")))
    guest.send("steer", 0.0, 1.0, 5.0)
    w = host("watch_ride", b, 5.0)
    guest._answer(guest.n, 20)
    time.sleep(3.0)
    h, g = host("cars")[str(b)]["at"], guest("cars")[str(b)]["at"]
    check("보트가 양쪽에서 같은 물길을 감", w["far"] > 15 and math.dist([h[0], h[2]], [g[0], g[2]]) < 1.5 and w["back"] < 0.5, (w, h, g))
    host("run", "me.seat.get_off()\nbody.seat.get_off()\nVehicleSystem.find(tree).by_id(int(a[0])).queue_free()", [b])
    check("치운 보트가 손님에게서도 사라짐", until(lambda: guest("cars").get(str(b)), lambda c: c is None) is None and until(lambda: guest("seat")[0], lambda s: s == "") == "")


def heli(host, guest):
    """손님이 헬기를 몰아 방장을 태우고 떠서 날고, 바꿔서 방장이 몰고, 하늘에서 내린 뒤 빈 헬기가 내려앉는다."""
    host("clear_foes")
    host("hour", 12.0, "clear")
    host("awake", False)
    at, yaw = host("road")
    go(host, guest, at)
    h = host("car", "heli_light", at, yaw)
    until(lambda: guest("cars").get(str(h)), bool)
    for who in (1, 0):
        host("put", who, [at[0] + math.cos(yaw) * 1.8, at[1] + 0.3, at[2] - math.sin(yaw) * 1.8])
        time.sleep(1.0)
        (guest if who else host)("act", "rides", "request_drive", [{"car": h}])
        until(lambda: (guest if who else host)("seat"), lambda s: s[0] == "car")
    check("손님이 몰고 방장이 뒤에 탐", guest("seat")[:2] == ["car", 0] and host("seat")[:2] == ["car", 1], (guest("seat"), host("seat")))
    fly = "var v := VehicleSystem.find(tree).by_id(int(a[0])) as Heli\nreturn [v.air().height, v.air().rotor, v.fuel, v.hp_percent(), v.air().grounded, v.freeze, v.linear_velocity.length()]"
    guest("steer", 0.0, 1.0, 9.0)
    time.sleep(0.5)
    a, b = guest("run", fly, [h]), host("run", fly, [h])
    check("손님이 띄운 헬기가 방장에게도 떠 있고 날개가 돎", a[0] > 12 and abs(a[0] - b[0]) < 2.0 and b[1] > 0.95, (a, b))
    guest("run", "me.rotate_look(0.0, 0.3)")
    w = host("watch_ride", h, 5.0)
    check("기울이면 앞으로, 방장에게 부드럽게", w["far"] > 20 and w["fastest"] < (60 if ARGS.loss == 0 else 90) and w["back"] < 0.5, w)
    p, q = guest("cars")[str(h)], host("cars")[str(h)]
    check("연료가 줄고 차체는 멀쩡함", q["fuel"] < 40 and host("run", fly, [h])[3] == 100, (p, q))
    guest("run", "me.jump_requested = true\nfor i in 240:\n\tme.jump_requested = true\n\tawait me.get_tree().physics_frame")
    x, y = guest("run", fly, [h]), host("run", fly, [h])
    check("제자리에 멈춤", x[6] < 2.5 and x[0] > 8, (x, y))
    guest("steer", 0.0, -1.0, 9.0)
    time.sleep(0.5)
    x, y = guest("run", fly, [h]), host("run", fly, [h])
    check("손님이 내려앉힘", x[4] >= 2 and x[3] == 100 and y[0] < 1.0, (x, y))
    host("ask", "rides", "request_get_off", [])
    guest("ask", "rides", "request_get_off", [])
    time.sleep(3.0)
    p, q = guest("cars")[str(h)]["at"], host("cars")[str(h)]["at"]
    check("세운 자리가 양쪽에 같음", near(p, q, 0.4) and host("run", fly, [h])[5], (p, q))
    # 방장이 몰고 손님이 뒤에. 하늘에서 방장이 내리면 빈 헬기가 손님을 태운 채 내려앉는다
    c = host("cars")[str(h)]["at"]
    for who in (0, 1):
        host("run", "var v := VehicleSystem.find(tree).by_id(int(a[0]))\n(body if a[1] else me).global_position = v.global_transform * Vector3(1.8, 0.2, 0.5)\nif a[1]:\n\tpass", [h, who])
        if who:
            host("put", 1, [c[0] + 1.6, c[1] + 0.4, c[2]])
        time.sleep(1.2)
        (guest if who else host)("act", "rides", "request_drive", [{"car": h}])
        until(lambda: (guest if who else host)("seat"), lambda s: s[0] == "car")
    check("이번에는 방장이 몲", host("seat")[:2] == ["car", 0] and guest("seat")[:2] == ["car", 1], (host("seat"), guest("seat")))
    host("steer", 0.0, 1.0, 9.0)
    a, b = guest("run", fly, [h]), host("run", fly, [h])
    check("손님에게도 떠 있음", b[0] > 12 and abs(a[0] - b[0]) < 2.5 and a[1] > 0.9, (a, b))
    host("run", "me.stats.health = 100.0\nme.seat.get_off()")
    time.sleep(14)
    host("heal", 0)
    x = host("run", fly, [h])
    check("빈 헬기가 손님을 태운 채 스스로 내려앉음", x[4] >= 2 or x[5], (x, guest("seat"), guest("run", fly, [h])))
    guest("ask", "rides", "request_get_off", [])
    time.sleep(1.0)
    check("손님이 내림", guest("seat")[0] == "", guest("seat"))
    host("run", "me.global_position = body.global_position + Vector3(1.0, 0.5, 0)\nVehicleSystem.find(tree).by_id(int(a[0])).queue_free()", [h])
    time.sleep(1.0)
    same(host, guest, "헬기 뒤", 10)


def facility(host, kind):
    return host("run", "for f: Dictionary in Net.chunks().gen.atlas.facilities():\n\tif f['kind'] == a[0]:\n\t\tvar g := FacilitySystem.find(tree).generator_position(f)\n\t\treturn [f['id'], [g.x, g.y, g.z], [f['center'].x, f['pad_h'], f['center'].y]]", [kind])


def power(g, i):
    return g("run", "return FacilitySystem.find(tree).power(a[0])", [i])


def sites(host, guest):
    """손님이 군사시설 발전기를 돌려 무기고를 열고, 카드로 보안 창고를 열고, 사건 상자의 잠금을 풀고, 신호 연막으로 보급품을 부른다."""
    host("hour", 11.0, "clear")
    host("awake", False)
    f, gen, _ = facility(host, "military")
    go(host, guest, gen, 1.0)
    g = until(lambda: guest("sites", "FacilityGenerator"), bool, 15)
    check("발전기가 손님에게 보임", bool(g), g)
    level(host, guest, "군사시설에 도착")
    if g:
        at = g[0]["at"]
        host("put", 1, [at[0], at[1] + 0.2, at[2] + 2.0])
        time.sleep(1.0)
        ask = [{"site": at}]
        guest("act", "sites", "request_start_generator", ask)
        time.sleep(0.6)
        check("수리 도구가 없으면 안 됨", power(host, f) == "off" and guest("state")["heard"] != [], power(host, f))
        host("give", 1, "repair_kit", 1)
        time.sleep(0.4)
        guest("act", "sites", "request_start_generator", ask)
        on = until(lambda: power(guest, f), lambda p: p == "starting")
        check("손님이 건 시동이 양쪽에", on == power(host, f) != "off", (on, power(host, f), guest("state")["heard"]))
        host("run", "FacilitySystem.find(tree).state_of(a[0])['left'] = 3.0", [f])
        on = until(lambda: power(guest, f), lambda p: p == "on", 10)
        check("무기고가 양쪽에서 열림", on == power(host, f) == "on", (on, guest("state")["heard"]))
        level(host, guest, "발전기")
        host("clear_foes")
        host("heal", 1)
    door = guest("sites", "SecureDoor", 300.0)
    if door:
        d = door[0]
        host("give", 1, "keycard_guard", 1)
        host("give", 1, "keycard_admin", 1)
        host("give", 1, "keycard_control", 1)
        host("run", "var d := NetAsks._find(NetAsks.SITE, Vector3(a[0], a[1], a[2]), me) as SecureDoor\nfor who: Player in [me, body]:\n\twho.global_position = d.to_global(Vector3(0.3 if who == me else -0.3, 0.3, 1.8 if who == body else 3.0))", d["at"])
        time.sleep(1.5)
        guest("act", "sites", "request_open_vault", [{"site": d["at"]}])
        opened = until(lambda: guest("sites", "SecureDoor", 300.0)[0], lambda x: not x["can"])
        time.sleep(0.5)
        check("카드로 연 창고 문이 양쪽에", not opened["can"] and not host("sites", "SecureDoor", 300.0)[0]["can"], (d["prompt"], opened, guest("state")["heard"]))
        level(host, guest, "보안 창고")
    # 사건: 물자 반출
    kinds = host("run", "return SiteEvents.cfg()['kinds'].keys().filter(func(k: String) -> bool: return SiteEvents.cfg()['kinds'][k].has('unlock_sec'))")
    host("run", "var ev := SiteEvents.find(tree)\nif not ev.now.is_empty():\n\tev.end()\nreturn ev.begin(Net.chunks().gen, me.global_position, a[0], a[1])", [kinds[0], f])
    ev = until(lambda: guest("run", "return [SiteEvents.find(tree).now.get('at'), str(SiteEvents.find(tree)._box)]"), lambda e: e[0])
    host("land", ev[0])
    host("put", 1, [ev[0][0] + 1.7, ev[0][1] + 0.3, ev[0][2]])
    host("put", 0, [ev[0][0] + 3.0, ev[0][1] + 0.3, ev[0][2]])
    box = until(lambda: guest("run", "var b: Variant = SiteEvents.find(tree)._box\nreturn ['~' + b.node_id, b.is_locked(), b.unlock_left] if is_instance_valid(b) else null"), bool, 15)
    check("잠긴 상자가 손님에게 보임", box and box[1], (ev, box))
    if box:
        time.sleep(1.0)
        host("run", "me.stats.health = 100.0\nbody.stats.health = 100.0")
        guest("act", "sites", "request_unlock_crate", [{"thing": box[0]}])
        left = "var b: Variant = SiteEvents.find(tree)._box\nreturn b.unlock_left if is_instance_valid(b) else null"
        until(lambda: guest("run", left), lambda x: x and x > 0)
        time.sleep(2.0)
        a, b = host("run", left), guest("run", left)
        check("잠금이 풀리는 시간이 양쪽에서 같이 흐름", a > 0 and abs(a - b) < 1.0, (a, b))
        host("run", "SiteEvents.find(tree).now['left'] = 1.0")
        until(lambda: guest("run", left), lambda x: x == 0)
        before = bag(guest)
        guest("act", "gather", "request_loot", [{"thing": box[0]}])
        got = until(lambda: bag(guest), lambda b: b != before)
        check("손님이 사건 상자를 챙김", got != before, {k: v for k, v in got.items() if before.get(k) != v})
        level(host, guest, "사건")
    host("clear_foes")
    # 신호 연막으로 보급품
    at, _ = host("road")
    go(host, guest, at)
    host("give", 1, "signal_smoke", 1)
    time.sleep(0.5)
    n = len(host("run", "return AirDrops.find(tree).drops.map(func(d: Dictionary) -> int: return d['n'])"))
    guest("act", "items", "request_equip", ["signal_smoke"])
    until(lambda: guest("state")["me"]["held"], lambda h: h == "signal_smoke")
    guest("run", "me.head.rotation.x = 0.3\nreturn me.try_attack()")
    drops = until(lambda: guest("run", "return AirDrops.find(tree).drops.map(func(d: Dictionary) -> Array: return [d['n'], d['at'], AirDrops.is_landed(d)])"), lambda l: len(l) > n, 25)
    check("손님의 신호 연막이 비행기를 부름", len(drops) > n and "signal_smoke" not in bag(guest), (n, drops, guest("state")["heard"]))
    if len(drops) > n:
        d = drops[-1]
        host("run", "for d: Dictionary in AirDrops.find(tree).drops:\n\td['t'] = maxf(d['t'], AirDrops.land_at_sec() - 3.0)")
        landed = until(lambda: guest("run", "return AirDrops.find(tree).drops.map(func(d: Dictionary) -> bool: return AirDrops.is_landed(d))"), lambda l: l and l[-1], 15)
        check("보급품이 손님에게도 땅에 닿음", landed[-1], landed)
        host("put", 1, [d[1][0] + 1.6, d[1][1] + 0.4, d[1][2]])
        time.sleep(1.5)
        before = bag(guest)
        guest("act", "gather", "request_loot", [{"thing": "~drop_%d" % d[0]}])
        got = until(lambda: bag(guest), lambda b: b != before)
        check("손님이 보급품을 챙김", got != before, {k: v for k, v in got.items() if before.get(k) != v})
        level(host, guest, "보급품")
    host("clear_foes")
    host("put", 0, [at[0], at[1] + 0.3, at[2]])


def people(host, guest):
    """손님이 자판기와 재활용기를 쓰고, 마을 사람과 바꾸고, 기지로 불러 일을 맡기고, 돌려보낸다."""
    host("awake", False)
    host("hour", 11.0, "clear")
    _, _, mid = facility(host, "outpost")
    go(host, guest, mid)
    shops = until(lambda: guest("run", "return tree.get_nodes_in_group(VendingMachine.GROUP).map(func(v: VendingMachine) -> Array:\n\tvar p := v.to_global(Vector3(0, 0.3, 1.5))\n\treturn [v.key, [p.x, p.y, p.z], v.offers()[0], v.stock_left(0)])"), bool, 15)
    check("자판기가 손님에게 보임", bool(shops), len(shops))
    if shops:
        key, at, offer, stock = shops[0]
        host("put", 1, at)
        for item, k in offer["give"].items():
            host("give", 1, item, int(k) * 2)
        time.sleep(1.0)
        before = bag(guest)
        guest("act", "people", "request_trade", [{"shop": "v:" + key}, 0, 1])
        got = until(lambda: bag(guest), lambda b: b != before)
        check("손님이 자판기에서 삼", all(got.get(i, 0) == before.get(i, 0) + n for i, n in offer["get"].items()), (offer, guest("state")["heard"]))
        left = "for v: VendingMachine in tree.get_nodes_in_group(VendingMachine.GROUP):\n\tif v.key == a[0]:\n\t\treturn v.stock_left(0)"
        a = until(lambda: guest("run", left, [key]), lambda x: x != stock, 3)
        check("남은 수량이 양쪽에 같음", a == host("run", left, [key]), (stock, a))
    rec = guest("sites", "Recycler", 200.0)
    if rec:
        r = rec[0]["at"]
        host("give", 1, "gear", 4)
        host("run", "var r := NetAsks._shop(tree, Vector3(a[0], a[1], a[2])) as Node3D\nbody.global_position = r.to_global(Vector3(0, 0.3, 1.6))", r)
        time.sleep(1.2)
        n, gears = bag(guest).get("scrap_metal", 0), bag(guest)["gear"]
        guest("act", "people", "request_recycle", [{"shop": r}, "gear", 2])
        b = until(lambda: bag(guest), lambda b: b.get("gear", 0) == gears - 2)
        check("손님이 재활용기를 씀", b.get("gear", 0) == gears - 2 and b.get("scrap_metal", 0) > n, (b.get("gear"), n, b.get("scrap_metal"), guest("state")["heard"]))
    # 마을 사람
    town = host("run", "for t: Dictionary in Net.chunks().gen.atlas.all_towns():\n\tvar c: Vector2 = (t['bbox'] as Rect2).get_center()\n\treturn [c.x, Net.chunks().gen.height(c.x, c.y), c.y]")
    folk = []
    towns = host("run", "return Net.chunks().gen.atlas.all_towns().slice(0, 8).map(func(t: Dictionary) -> Array:\n\tvar c: Vector2 = (t['bbox'] as Rect2).get_center()\n\treturn [c.x, Net.chunks().gen.height(c.x, c.y), c.y])")
    see = "return tree.get_nodes_in_group(Survivor.GROUP).filter(func(s: Survivor) -> bool: return not s.outpost and s.visible).map(func(s: Survivor) -> Array:\n\tvar p := s.global_position\n\treturn [s.key, [p.x, p.y, p.z], s.offers()[0]])"
    for town in towns:
        go(host, guest, town)
        folk = until(lambda: guest("run", see), bool, 6)
        if folk:
            break
    check("마을 사람이 손님에게 보임", bool(folk), folk and folk[0][0])
    if not folk:
        return
    key, at, offer = folk[0]
    host("put", 1, [at[0] + 1.3, at[1] + 0.3, at[2]])
    for item, k in offer["give"].items():
        host("give", 1, item, int(k))
    time.sleep(1.0)
    before = bag(guest)
    guest("act", "people", "request_trade", [{"shop": "s:" + key}, 0, 1])
    got = until(lambda: bag(guest), lambda b: b != before)
    check("손님이 마을 사람과 바꿈", got != before, (offer, guest("state")["heard"]))
    level(host, guest, "거래")
    why = host("run", """var home := SettlerSystem.find(tree)
var bs := home.buildings()
var at := Vector3(a[0], a[1], a[2])
var mine: StructurePiece = bs.place("bed", Transform3D(Basis(), at + Vector3(8, 6, 0)), 1.0, "", 0, true)
me.waking.home_bed = mine.piece_id
bs.place("bed", Transform3D(Basis(), at + Vector3(5, 0.1, 0)), 1.0, "", 0, true)
var box: StructurePiece = bs.place("storage", Transform3D(Basis(), at + Vector3(5, 0.1, 3)), 1.0, "", 0, true)
home.sim().insert(home.sim().get_machine(box.piece_id), "canned_food", 10)
var who := NetAsks._shop(tree, "s:" + a[3]) as Survivor
who.state["trades"] = 9
return home.invite_block(who)""", [*at, key])
    check("손님이 침대를 정하지 않았어도 빈 침대가 남음", why == "", why)
    time.sleep(1.0)
    guest("act", "people", "request_invite", [{"shop": "s:" + key}])
    folk_now = "return SettlerSystem.find(tree).people.map(func(s: Settler) -> Array: return [s.key, s.job, s.arrive_left > 0.0, s.body != null])"
    s = until(lambda: guest("run", folk_now), bool)
    check("손님이 부른 사람이 양쪽 기지에", s and s[0][0] == key and host("run", folk_now)[0][:2] == s[0][:2], (s, guest("state")["heard"]))
    if not s:
        return
    host("run", "SettlerSystem.find(tree).people[0].arrive_left = 0.5")
    spot = until(lambda: guest("settler", key), bool, 15)
    check("도착한 사람이 손님에게 같은 자리에 보임", spot and near(spot, host("settler", key), 1.5), (spot, host("settler", key)))
    if not spot:
        return
    host("put", 1, [spot[0] + 1.0, spot[1] + 0.3, spot[2]])
    time.sleep(1.0)
    guest("act", "people", "request_settler_job", [{"shop": "h:" + key}, "guard"])
    s = until(lambda: guest("run", folk_now), lambda l: l[0][1] == "guard")
    check("손님이 맡긴 일이 양쪽에", s[0][1] == "guard" == host("run", folk_now)[0][1], (s, guest("state")["heard"]))
    level(host, guest, "기지 사람")
    spot = guest("settler", key) or spot
    host("put", 1, [spot[0] + 1.0, spot[1] + 0.3, spot[2]])
    time.sleep(1.0)
    guest("act", "people", "request_settler_leave", [{"shop": "h:" + key}])
    s = until(lambda: guest("run", folk_now), lambda l: not l)
    check("돌려보낸 사람이 양쪽에서 떠남", s == [] == host("run", folk_now), (s, guest("state")["heard"]))
    level(host, guest, "돌려보낸 뒤")
    same(host, guest, "사람들", 10)


def mates(host, guest):
    """손님이 전투 동료를 데리고 다닌다: 불러서 짐을 주고, 함께 걷고, 싸우고, 쓰러지면 일으키고, 돌려보낸다."""
    base = host("state")["me"]["at"]
    host("clear_foes")
    host("awake", False)
    host("hour", 12.0, "clear")
    key = "t_net"
    host("put", 1, [base[0] + 1.5, base[1] + 0.3, base[2]])
    why = host("run", """var home := SettlerSystem.find(tree)
var bs := home.buildings()
var at := Vector3(a[0], a[1], a[2])
var bed: StructurePiece = bs.place("bed", Transform3D(Basis(), at + Vector3(4, 0.1, 3)), 1.0, "", 0, true)
var box: StructurePiece = bs.place("storage", Transform3D(Basis(), at + Vector3(6, 0.1, 0)), 1.0, "", 0, true)
home.sim().insert(home.sim().get_machine(box.piece_id), "canned_food", 10)
var s := Settler.new()
s.key = a[3]
s.character = "lis"
s.role = "mechanic"
s.job = "chores"
s.health = 120.0
s.fed = 500.0
home._give_bed(s, bed)
s.pos = at + Vector3(3, 0.1, 0)
home.people.append(s)
EventBus.settlers_changed.emit()
return home.free_beds().size()""", [*base, key])
    now = "var s := SettlerSystem.find(tree).by_key(a[0])\nreturn null if s == null else {'job': s.job, 'mine': SettlerCrew.is_mine(s, me), 'escort': s.is_escorting(), 'order': s.order, 'quiet': s.quiet, 'fallen': s.is_fallen(), 'bag': s.bag.inputs if s.bag != null else {}, 'seat': s.lead_seat}"
    crew_now = lambda g: g("run", now, [key]) or {}
    spot = until(lambda: guest("settler", key), bool, 15)
    check("기지 사람이 손님에게 보임", bool(spot), why)
    if not spot:
        return
    host("put", 1, [spot[0] + 1.2, spot[1] + 0.3, spot[2]])
    time.sleep(1.0)
    shop = {"shop": "h:" + key}
    guest("act", "people", "request_settler_job", [shop, "escort"])
    s = until(lambda: crew_now(guest), lambda s: s.get("job") == "escort")
    check("손님이 전투 동료를 맡김", s.get("job") == "escort", (s, guest("state")["heard"]))
    guest("act", "people", "request_order", [key, "follow"])
    s = until(lambda: crew_now(guest), lambda s: s.get("mine"))
    check("동료가 손님을 따름", s.get("mine") and not crew_now(host)["mine"] and crew_now(host)["escort"], (s, crew_now(host), guest("state")["heard"]))
    host("act", "people", "request_order", [key, "stay"])
    time.sleep(0.6)
    check("방장은 손님의 동료에게 명령하지 못함", crew_now(host)["order"] == "follow", crew_now(host))
    had = bag(guest).get("bandage", 0)  # 처음부터 가진 붕대
    for item, k in {"rifle": 1, "rifle_ammo": 90, "bandage": 4}.items():
        host("give", 1, item, k)
    until(lambda: bag(guest), lambda b: b.get("rifle_ammo", 0) >= 90)
    for item in ("rifle", "rifle_ammo", "bandage"):
        guest("act", "people", "request_pack_put", [shop, item, 1 if item == "rifle" else (2 if item == "bandage" else 60)])
    s = until(lambda: crew_now(guest), lambda s: s["bag"].get("bandage", 0) == 2)
    until(lambda: bag(guest), lambda b: b.get("bandage") == had + 2 and b.get("rifle_ammo") == 30)
    b = crew_now(host)["bag"]
    check("짐에 넣은 것이 양쪽에 같음", s["bag"].get("rifle") == b.get("rifle") == 1 and s["bag"].get("bandage") == b.get("bandage") == 2 and bag(guest).get("bandage") == had + 2, (s["bag"], b, bag(guest)))
    guest("act", "people", "request_pack_take", [shop, "bandage", 1])
    s = until(lambda: crew_now(guest), lambda s: s["bag"].get("bandage", 0) == 1)
    check("짐에서 꺼냄", s["bag"].get("bandage") == 1 and until(lambda: bag(guest), lambda b: b.get("bandage") == had + 3).get("bandage") == had + 3, (s["bag"], bag(guest)))
    guest("act", "people", "request_order", ["", "quiet"])
    s = until(lambda: crew_now(guest), lambda s: s["quiet"])
    check("휘파람으로 조용히", s["quiet"] and crew_now(host)["quiet"], s)
    # 함께 걷기
    host("put", 1, [base[0] - 14, base[1] + 1.0, base[2]])
    gap = lambda: (lambda p, q: math.dist([p[0], p[2]], [q[0], q[2]]))(guest("settler", key), guest("state")["me"]["at"])
    d = until(gap, lambda d: d < 7.0, 15)
    check("걸어서 따라옴", d < 7.0 and near(guest("settler", key), host("settler", key), 2.5), (d, guest("settler", key), host("settler", key)))
    # 싸우기
    guest("act", "people", "request_order", ["", "free"])
    until(lambda: crew_now(host), lambda s: not s["quiet"])
    z = new_foe(host, guest, "zombie", "walker", [0, 0, -8])  # 모르고 선 좀비는 가까울 때만 쏜다
    shots = "for v: SettlerView in tree.get_nodes_in_group(SettlerView.GROUP):\n\tif v.key == a[0]:\n\t\treturn [v.swings, v._in_hand]"
    dead = until(lambda: foe(guest, z), lambda f: f is None or f["dead"], 15)
    v = guest("run", shots, [key])
    check("동료가 좀비를 쏘아 쓰러뜨리고 손님에게 총과 총알이 보임", (dead is None or dead["dead"]) and v and v[0] > 0 and v[1] == "rifle", (dead, v, crew_now(host)))
    host("clear_foes")
    # 쓰러짐과 일으키기
    host("run", "SettlerSystem.find(tree).by_key(a[0]).body.take_damage(9999.0, null)", [key])
    s = until(lambda: crew_now(guest), lambda s: s["fallen"])
    check("쓰러진 것이 손님에게 보임", s["fallen"], s)
    spot = host("settler", key)
    host("put", 1, [spot[0] + 1.0, spot[1] + 0.3, spot[2]])
    time.sleep(1.0)
    guest("act", "people", "request_revive", [shop])
    s = until(lambda: crew_now(guest), lambda s: not s["fallen"])
    check("손님이 붕대로 일으킴", not s["fallen"] and not crew_now(host)["fallen"] and bag(guest).get("bandage") == had + 2, (s, bag(guest), guest("state")["heard"]))
    level(host, guest, "동료")
    guest("act", "people", "request_order", ["", "home"])
    s = until(lambda: crew_now(guest), lambda s: not s["escort"])
    check("기지로 돌려보냄", not s["escort"] and not crew_now(host)["escort"], s)
    same(host, guest, "동료", 10)


def far(host, guest):
    """손님이 열차를 몰고 방장이 함께 타고, 둘이 달리는 화물선에서 걷고 싸운다."""
    host("awake", False)
    host("clear_foes")
    at = host("run", "var m := MetroSystem.find(tree)\nm.ensure_ready()\nvar s: Dictionary = m.map.stations[0]\nm.fuel = 20.0\nm.t = s['t']\nm._put()\nvar p := m.train.global_position\nreturn [p.x, p.y, p.z]")
    host("land", at)
    time.sleep(1.5)
    host("run", "var m := MetroSystem.find(tree)\nme.global_position = m.train.to_global(Vector3(0.3, MetroTrain.FLOOR_Y + 0.1, 0.5))\nbody.global_position = m.train.seat(1.0) + Vector3.UP * 0.1")
    until(lambda: guest("state")["me"]["at"], lambda p: near(p, at, 12.0), 20)
    guest("land", at)
    time.sleep(1.5)
    guest("act", "sites", "request_use_train", [{"train": "controls", "way": 1.0}])
    s = until(lambda: guest("seat"), lambda s: s[0] == "train")
    check("손님이 열차 조작대를 잡음", s[0] == "train", (s, guest("state")["heard"]))
    spot = "var m := MetroSystem.find(tree)\nvar p := m.train.to_local(me.global_position)\nreturn [m.t, m.v, m.fuel, [p.x, p.y, p.z], m.train.is_inside(me.global_position)]"
    a = host("run", spot)
    guest.send("steer", 0.0, 1.0, 6.0)
    w = host("watch_ride", -2, 6.0)
    guest._answer(guest.n, 20)
    b, g = host("run", spot), guest("run", spot)
    check("열차가 달리고 손님이 방장 화면에서 함께 감", abs(b[0] - a[0]) > 15 and w["far"] > 15 and w["back"] < 0.3, (a, b, w))
    check("방장은 열차 안에 그대로", b[4] and near(a[3], b[3], 0.6), (a[3], b[3]))
    guest("steer", 0.0, -1.0, 3.0)
    guest("ask", "sites" if False else "rides", "request_get_off", [])
    until(lambda: host("run", spot)[1], lambda v: v == 0.0, 12)
    time.sleep(1.5)
    b, g = host("run", spot), guest("run", spot)
    check("선 열차의 자리가 양쪽에 같고 둘 다 안에", abs(b[0] - g[0]) < 0.3 and b[4] and g[4] and guest("seat")[0] == "", (b, g))
    ship(host, guest)


def ship(host, guest):
    host("hour", 12.0, "clear")
    # 첫 멈춤에 닿기 전의 달리는 배 갑판에 둘을 세운다
    ok = host("run", """var sea := SeaSystem.find(tree)
if not sea.voyage.is_empty():
	sea.end()
sea._seek(Net.chunks().gen, Vector3.ZERO)
sea._wait_route()
if sea._found[0] == null:
	return null
sea.launch(sea._found[0])
sea.voyage["t"] = sea.route.leg_sec(sea.route.stops[0]) - a[0]
sea._raise(sea.ship_pose(Net.chunks().gen))
me.global_position = sea.ship.to_global(Vector3(0, ShipShapes.DECK + 0.05, 23.0))
body.global_position = sea.ship.to_global(Vector3(1.5, ShipShapes.DECK + 0.05, 21.0))
Net.chunks().load_around_now(me.global_position, 1)
return [me.global_position.x, me.global_position.y, me.global_position.z]""", [60.0])
    if not ok:
        return check("뱃길", False)
    local = """var s := SeaSystem.find(tree).ship
if s == null:
	return null
var p := s.to_local(me.global_position)
var o := s.global_position
var q: Array = Net.others().map(func(n: NetPerson) -> Array:
	var v := s.to_local(n.shown.at)
	return [v.x, v.y, v.z])
return [[p.x, p.y, p.z], [o.x, o.y, o.z], q, s.has_aboard(me)]"""
    g = until(lambda: guest("run", local), lambda x: x and x[3], 25)
    time.sleep(3.0)
    h0, g0 = host("run", local), guest("run", local)
    time.sleep(4.0)
    h, g = host("run", local), guest("run", local)
    check("배가 달리고 있음", h and math.dist(h[1], h0[1]) > 5, (h0 and h0[1], h and h[1]))
    check("손님이 갑판에 그대로 서 있음", g and g[3] and near(g[0], g0[0], 0.3) and near(g[0], [1.5, g[0][1], 21.0], 1.0), (g0, g))
    check("서로 갑판의 같은 자리에 보임", h and g and h[2] and near(h[2][0], g[0], 0.4) and near(g[2][0], h[0], 0.4), (h, g))
    if not (h and g):
        return
    yaw = guest("run", "var d := SeaSystem.find(tree).ship.global_basis * Vector3(0, 0, -1)\nreturn atan2(-d.x, -d.z)")
    guest("walk", yaw, 1.0, False)
    time.sleep(0.8)
    h, g = host("run", local), guest("run", local)
    check("달리는 배 위를 걸어도 어긋나지 않음", math.dist(g[0], g0[0]) > 1.0 and near(h[2][0], g[0], 0.4), (g0[0], g[0], h[2]))
    # 배 위의 적을 손님이 쏜다
    host("give", 1, "pistol", 1)
    host("give", 1, "pistol_ammo", 60)
    time.sleep(0.5)
    guest("act", "items", "request_equip", ["pistol"])
    until(lambda: guest("state")["me"]["held"], lambda x: x == "pistol")
    foes = until(lambda: {i: f for i, f in guest("foes").items() if not f["dead"] and "scientist" not in f["type"]}, bool, 1)
    seen = until(lambda: guest("foes"), bool, 5)
    print("  배 위의 적", {i: (f["type"], f["at"]) for i, f in list(seen.items())[:6]})
    if seen:
        z = min(seen, key=lambda i: math.dist(seen[i]["at"], guest("state")["me"]["at"]))
        host("run", "var c := Net.foes.body_of(int(a[0]))\nc.global_position = SeaSystem.find(tree).ship.to_global(Vector3(1.5, ShipShapes.DECK + 0.05, 12.0))\nc.stun_left = 1e6", [int(z)])
        time.sleep(1.0)
        guest("attack", int(z), False)
        until(lambda: guest("arms"), lambda a: not a["reloading"])
        shots, hits = kill(host, guest, z, 25)
        check("달리는 배 위에서 쏜 것이 맞음", hits >= max(1, shots - 2) and (foe(host, z) or {"hp": 0})["hp"] < 1.0, (shots, hits, foe(host, z), host("raid_state")["doubted"]))
    level(host, guest, "화물선", 10)
    host("run", "SeaSystem.find(tree).end()")
    host("clear_foes")
    at, _ = host("road")
    go(host, guest, at)
    check("떠난 배가 손님에게서도 사라짐", until(lambda: guest("run", "return SeaSystem.find(tree).ship == null"), bool))


def rest(host, guest):
    """한 사람만 누우면 기다리고, 둘 다 누우면 함께 아침을 맞는다."""
    host("clear_foes")
    host("awake", False)
    at, _ = host("road")
    go(host, guest, at)
    host("hour", 22.5, "clear")
    ids = host("run", """var bs := SettlerSystem.find(tree).buildings()
me.stats.fatigue = 70.0
body.stats.fatigue = 80.0
return [0, 1].map(func(i: int) -> int:
	var x: float = a[0] + 3.0 * i
	return bs.place("bed", Transform3D(Basis(), Vector3(x, Net.chunks().gen.height(x, a[2] + 5.0) + 0.05, a[2] + 5.0)), 1.0, "", 0, true).piece_id)""", at)
    beds = until(lambda: [p for p in guest("pieces") if p["id"] in ids], lambda l: len(l) == 2)
    for seat in (0, 1):
        p = beds[seat]["at"]
        host("put", seat, [p[0] + 1.2, p[1] + 0.4, p[2]])
    time.sleep(1.5)
    day = host("state")["clock"][0]
    guest("state"), host("state")
    guest("act", "rest", "request_sleep", [{"piece": ids[1]}])
    heard = until(lambda: guest("state")["heard"], lambda l: any("누웠" in t for t in l))
    time.sleep(1.0)
    h = host("state")
    check("한 사람만 누우면 기다림", any("누웠" in t for t in heard) and any("누웠" in t for t in h["heard"]) and h["clock"][0] == day and h["clock"][1] < 23.5, (heard, h["heard"], h["clock"]))
    seen = host("run", "var p: NetPerson = Net.people[1]\nreturn [p.shown.lying, p.view.current_action()]")
    check("누운 모습이 방장에게 보임", seen[0], seen)
    guest("walk", 0.0, 1.0, False)
    check("움직이면 일어남", until(lambda: host("run", "return GameCommands.rest.bed_of(body) == null"), bool), guest("state")["heard"])
    p = beds[1]["at"]
    host("put", 1, [p[0] + 1.2, p[1] + 0.4, p[2]])
    time.sleep(1.2)
    host("act", "rest", "request_sleep", [{"piece": ids[0]}])
    until(lambda: guest("run", "var p: NetPerson = Net.people[0]\nreturn p.shown.lying"), bool)
    check("누운 방장이 손님에게 보임", guest("run", "var p: NetPerson = Net.people[0]\nreturn p.shown.lying"))
    guest("act", "rest", "request_sleep", [{"piece": ids[1]}])
    g = until(lambda: guest("state"), lambda s: s["clock"][0] > day, 20)
    time.sleep(1.0)
    h, g2 = host("state"), guest("state")
    check("둘 다 누우면 함께 아침", h["clock"][0] == day + 1 == g2["clock"][0] and 5 < h["clock"][1] < 12 and abs(h["clock"][1] - g2["clock"][1]) < 0.05, (h["clock"], g2["clock"], h["heard"], g["heard"] + g2["heard"], host("run", "return GameCommands.rest._in_bed.keys().map(func(p: Player) -> String: return p.name + GameCommands.rest.sleep_blocker(p))")))
    tired = [host("run", "return [me.stats.fatigue, body.stats.fatigue]"), guest("run", "return me.stats.fatigue")]
    check("피로가 풀림", max(tired[0]) < 5 and abs(tired[1] - tired[0][1]) < 1, tired)
    check("일어난 뒤 걸을 수 있음", math.dist(g2["me"]["at"], guest("walk", 1.0, 1.5, False)) > 1.0)
    level(host, guest, "아침")
    same(host, guest, "아침", 10)


def ending(host, guest):
    """무전기를 세우고, 저장을 닫았다 둘이 이어서 열고, 손님이 구조를 부르고, 함께 버텨 엔딩을 보고, 그 뒤에도 계속한다(약 8분)."""
    host("clear_foes")
    host("awake", False)
    host("hour", 9.0, "clear")
    at, _ = host("road")
    go(host, guest, at)
    host("know_all")
    for item, k in {"radio_parts": 3, "metal_plate": 60, "circuit": 20, "copper_wire": 40, "gear": 20, "wood": 200, "stone": 50, "scrap_metal": 100, "building_plan": 1, "hammer": 1, "rifle": 1, "rifle_ammo": 300, "bandage": 30}.items():
        host("give", 1, item, k)
    for item, k in {"rifle": 1, "rifle_ammo": 300, "bandage": 30}.items():
        host("give", 0, item, k)
    hud = "return (tree.get_first_node_in_group(Endgame.GROUP) as Endgame).%s"
    stage = until(lambda: guest("run", hud % "stage()"), lambda s: s == "build")
    check("손님이 모은 부품이 방의 목표에", stage == "build" == host("run", hud % "stage()"), (stage, host("run", hud % "stage()")))
    me = guest("state")["me"]["at"]
    ids = {}
    for kind in ("radio", "generator"):
        have = {p["id"] for p in guest("pieces")}
        for a in range(12):
            r = 2.8 if kind == "radio" else 3.4
            spot = [me[0] + math.cos(a / 12 * math.tau) * r, me[1], me[2] + math.sin(a / 12 * math.tau) * r]
            guest("act", "build", "request_place", [kind, {"aim": spot}, 0])
            new = until(lambda: [p for p in guest("pieces") if p["id"] not in have], bool, 1.0)
            if new:
                ids[kind] = new[0]["id"]
                break
    check("손님이 무전기와 발전기를 놓음", len(ids) == 2, (ids, guest("state")["heard"]))
    if len(ids) < 2:
        return
    guest("act", "machines", "request_machine_insert", [{"piece": ids["generator"]}, "wood", 60])
    stage = until(lambda: guest("run", hud % "stage()"), lambda s: s == "call", 10)
    check("전기가 들어와 부를 수 있음이 양쪽에", stage == "call" == host("run", hud % "stage()"), (stage, guest("machine", ids["radio"])))
    # 저장 하나를 닫았다가 둘이 이어서
    before = guest("state")["me"]
    host("save", "net_play")
    guest("menu")
    host("menu")
    check("저장을 다시 열고 방을 엶", host("start", "net_play", -1, ROOM))
    r = guest("join", ARGS.at, "열려라")
    time.sleep(1.5)
    g = guest("state")
    check("손님이 이어서 들어옴(자리와 가방 그대로)", r["in"] and near(g["me"]["at"], before["at"], 1.5) and g["me"]["bag"] == before["bag"], (r, before["at"], g["me"]["at"]))
    stage = until(lambda: guest("run", hud % "stage()"), lambda s: s == "call", 10)
    check("목표도 이어짐", stage == "call" == host("run", hud % "stage()"), stage)
    host("awake", True)
    host("run", "(tree.get_first_node_in_group('raid_director') as Node).process_mode = Node.PROCESS_MODE_INHERIT")
    for g in (host, guest):
        g("act", "items", "request_equip", ["rifle"])
    guest("act", "machines", "request_call_rescue", [{"piece": ids["radio"]}])
    until(lambda: guest("run", hud % "called"), bool)
    time.sleep(1.0)
    a, b = host("run", hud % "left"), guest("run", hud % "left")
    check("손님이 부른 구조가 양쪽에서 흐름", guest("run", hud % "called") and abs(a - b) < 1.5 and a > 300, (a, b, guest("state")["heard"]))
    deaths, t0 = [0, 0], time.time()
    while time.time() - t0 < 520 and not host("run", hud % "rescued"):
        guest.send("defend", 60.0)
        h = host("defend", 60.0, limit=120)
        g = guest._answer(guest.n, 120)
        deaths = [deaths[0] + h["deaths"], deaths[1] + g["deaths"]]
        left = host("run", hud % "left"), guest("run", hud % "left")
        print("  %d초: 남은 시간 %.0f/%.0f, 쓰러짐 %s, 맞힘 %d/%d" % (time.time() - t0, *left, deaths, h["hits"], g["hits"]), flush=True)
        if h["sec"] < 5:
            time.sleep(10)
    over = "var e := tree.root.find_children('*', 'EndingScreen', true, false)\nreturn (e[0] as EndingScreen).get_text() if not e.is_empty() and (e[0] as EndingScreen).is_open else ''"
    b = until(lambda: guest("run", over), bool, 15)
    a = host("run", over)
    check("엔딩 화면이 양쪽에 같게", bool(a) and a.split("플레이 시간")[0] == b.split("플레이 시간")[0] and guest("run", hud % "rescued"), (a, b))
    check("엔딩이 상대의 게임을 멈추지 않음", not host("state")["paused"], host("state")["paused"])
    time.sleep(4.0)
    for g in (guest, host):
        g("click", "계속" if ARGS.lang == "ko" else "Continue")
    time.sleep(1.0)
    check("화면을 닫음", not guest("run", over) and not host("run", over))
    for g in (guest, host):
        p = g("state")["me"]["at"]
        check(f"{g.name}: 엔딩 뒤에도 걸어 다님", math.dist(p, g("walk", 2.0, 1.5, False)) > 1.0)
    have = len(guest("pieces"))
    host("give", 1, "wood", 60)
    p = guest("state")["me"]["at"]
    for a in range(12):
        guest("act", "build", "request_place", ["foundation", {"aim": [p[0] + math.cos(a / 12 * math.tau) * 4, p[1] - 0.2, p[2] + math.sin(a / 12 * math.tau) * 4]}, 0])
        if until(lambda: len(guest("pieces")), lambda n: n > have, 1.0) > have:
            break
    check("엔딩 뒤에도 손님이 지음", len(guest("pieces")) == len(host("pieces")) > have, (have, len(guest("pieces")), guest("state")["heard"]))
    host("clear_foes")
    level(host, guest, "엔딩 뒤", 12)
    same(host, guest, "엔딩 뒤", 12)


def screens(host, guest):
    """메뉴와 게임 화면을 실제 단추로 지나며 찍는다(--shots 폴더)."""
    def shot(g, name):
        time.sleep(0.5)
        g("wait", 1.0)
        g("shot", os.path.join(ARGS.shots, name + ".png"))
    host("wait", 6.0)
    host("key", 4194305)
    host("click", "함께 하기" if ARGS.lang == "ko" else "Play together")
    shot(host, "1_room_host")
    host("click", "뒤로" if ARGS.lang == "ko" else "Back")
    guest("scene", "res://game/ui/main_menu.tscn")
    shot(guest, "2_menu")
    guest("click", "함께 하기" if ARGS.lang == "ko" else "Play together")
    time.sleep(6.0)
    shot(guest, "3_join")
    for _ in range(20):
        if guest("click", ROOM["name"]):
            break
        time.sleep(1)
    shot(guest, "4_locked")
    guest("type", "열려라")
    for _ in range(80):
        time.sleep(1)
        if guest("state")["role"] == 2 and "me" in guest("state") and person(guest("state"), 1) and person(guest("state"), 1)["here"]:
            break
    host("key", 4194305)
    time.sleep(3)
    host("give", 1, "rifle", 1)
    host("give", 0, "stone_axe", 1)
    host("ask", "items", "request_equip", ["stone_axe"])
    time.sleep(0.5)
    guest("ask", "items", "request_equip", ["rifle"])
    h, g = host("state")["me"]["at"], guest("state")["me"]["at"]
    guest("look_at", [h[0], h[1] + 1.2, h[2]])
    host("look_at", [g[0], g[1] + 1.2, g[2]])
    host("say", "이쪽이야, 저 건물부터 보자")
    guest("key", 4194309)
    guest("type", "알았어")
    guest("key", 4194309)
    shot(guest, "5_guest")
    guest("key", 4194305)
    host("mark", [h[0] + 25, h[1], h[2] - 30])
    guest("look_at", [h[0] + 25, h[1] + 1, h[2] - 30])
    shot(guest, "6_mark")
    guest("key", 77)
    shot(guest, "7_map")
    guest("key", 77)
    guest("key", 4194305)
    shot(guest, "8_guest_menu")
    guest("key", 4194305)
    shot(host, "9_host")
    host("key", 4194305)
    host("click", "함께 하기" if ARGS.lang == "ko" else "Play together")
    shot(host, "10_room_two")
    host("kick", 1)
    time.sleep(3)
    shot(guest, "11_ended")


SCENES = {"door": door, "visit": visit, "rules": rules, "dig": dig, "build": build, "works": works, "fight": fight, "raid": raid, "home": home, "rides": rides, "heli": heli, "sites": sites, "people": people, "mates": mates, "far": far, "rest": rest, "ending": ending, "cost": cost, "again": again, "back": back, "lost": lost, "crowd": crowd, "long": long, "cut": cut, "screens": screens}
ROOM = {"name": "시험 섬", "max": 3, "password": "열려라", "port": 28760}
VERSION = next(l.split('"')[1] for l in open(os.path.join(ROOT, "project.godot")) if l.startswith("config/version"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--godot", default=os.environ.get("GODOT", "godot"))
    ap.add_argument("--lag", type=float, default=0)
    ap.add_argument("--loss", type=float, default=0)
    ap.add_argument("--port", type=int, default=28760)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--shots", default="", help="화면을 찍을 폴더(DISPLAY가 있어야 함)")
    ap.add_argument("--lang", default="ko")
    ap.add_argument("--displays", default="", help="방장과 손님의 창을 띄울 곳 둘(:81,:82). home 장면에 쓴다")
    ap.add_argument("--day", type=int, default=5, help="raid 장면에서 막을 습격의 날(5일마다 한 번)")
    ap.add_argument("--scientist", default="guard")
    ap.add_argument("--minutes", type=float, default=15)
    ap.add_argument("only", nargs="*")
    ARGS = ap.parse_args()
    ROOM["port"] = ARGS.port
    ARGS.displays = dict(zip(["방장", "손님"], ARGS.displays.split(","))) if ARGS.displays else {}
    ARGS.at = f"127.0.0.1:{ARGS.port}"
    if ARGS.lag or ARGS.loss:
        relay = Lag(ARGS.port + 500, ARGS.port, ARGS.lag, ARGS.loss)
        relay.start()
        ARGS.at = f"127.0.0.1:{ARGS.port + 500}"
    top = tempfile.mkdtemp(prefix="net_play_")
    homes = [os.path.join(top, "host"), os.path.join(top, "guest")]
    for h in homes:
        os.makedirs(h)
    games = [Game("방장", homes[0]), Game("손님", homes[1])]
    try:
        games[0]("name", "방장", "sam")
        games[1]("name", "손님", "matt")
        check("섬과 방 열기", games[0]("start", "", ARGS.seed, ROOM))
        for name, scene in SCENES.items():
            if name in ARGS.only or not ARGS.only and name not in ("screens", "home", "raid", "cost", "ending", "crowd", "long"):
                print(name + ": " + scene.__doc__, flush=True)
                games = list(scene(*games) or games)
    finally:
        for g in games:
            g.quit()
    if ARGS.lag or ARGS.loss:
        print(f"  오간 양: {relay.bytes / 1024 / (time.time() - relay.start_at):.1f} KB/s ({relay.sent}개)")
    for h in homes:
        errors = [l.rstrip() for l in open(os.path.join(h, "log.txt"), errors="replace") if "ERROR" in l or "WARNING" in l]
        for l in dict.fromkeys(errors):
            print(f"  기록({os.path.basename(h)}): {l[:220]}")
            if "SCRIPT ERROR" in l:
                failed.append(f"{os.path.basename(h)}의 스크립트 오류")
    print("모두 맞음" if not failed else f"틀림 {len(failed)}: {failed}", "| 기록", top)
    sys.exit(1 if failed else 0)
