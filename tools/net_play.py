#!/usr/bin/env python3
"""함께 하기를 게임 두 개로 점검한다: 방 열기·찾기·비밀번호·판 다름, 들어와 움직이고 채팅하고, 나갔다 다시 들어오고, 꺼진 게임을 알아채는지.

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
    guest("ask", "rides", "request_drive", [None])
    time.sleep(0.5)
    check("탈것은 아직 막혀 있음", any("다음 판" in t for t in guest("state")["heard"]))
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
    """손님이 쓰러질 때까지 때린다. [때린 수, 맞힌 수]"""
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
    check("총으로 쓰러뜨리고 양쪽에서 쓰러짐", foe(host, z)["dead"] and end["dead"] and hits == shots, (shots, hits, end))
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


SCENES = {"door": door, "visit": visit, "rules": rules, "dig": dig, "build": build, "works": works, "fight": fight, "raid": raid, "cost": cost, "home": home, "again": again, "cut": cut, "screens": screens}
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
            if name in ARGS.only or not ARGS.only and name not in ("screens", "home", "raid", "cost"):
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
    print("모두 맞음" if not failed else f"틀림 {len(failed)}: {failed}", "| 기록", top)
    sys.exit(1 if failed else 0)
