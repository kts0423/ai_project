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
        self.p = subprocess.Popen([ARGS.godot, *(["--audio-driver", "Dummy", "--resolution", "1280x720"] if ARGS.shots else ["--headless"]),
                                   "--path", ROOT, "res://tools/net_play.tscn", "--", "--dir=" + self.dir, "--lang=" + ARGS.lang],
                                  stdout=self.log, stderr=subprocess.STDOUT, env=dict(os.environ, XDG_DATA_HOME=home))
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
    who_walks.send("walk", 1.2, 3.0, True)
    seen = who_sees("watch", seat, 3.8)
    end = who_walks._answer(who_walks.n, 20)
    far = math.dist(before, end)
    check(f"{who_walks.name}이(가) 뛰는 것이 보임", far > 8 and near(seen["at"], end, 0.35), {"간 거리": round(far, 1), **seen})
    check("끊기지 않고 부드럽게", seen["fastest"] < 14 and abs(seen["far"] - far) < 1.5, seen["fastest"])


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
    before = h["me"]["pieces"]
    guest("give", 1, "wood", 0)
    guest("ask", "build", "request_place", ["foundation", {}, 0])
    guest("ask", "combat", "request_melee", [])
    time.sleep(0.5)
    check("짓기와 때리기는 아직 막혀 있음", host("state")["me"]["pieces"] == before and any("다음 판" in t for t in guest("state")["heard"]))
    host("hurt", 1, 500.0)
    time.sleep(1.0)
    check("쓰러짐", guest("state")["me"]["dead"])
    guest("wake")
    time.sleep(1.5)
    g, h = guest("state"), host("state")
    check("다시 일어남", not g["me"]["dead"] and near(g["me"]["at"], person(h, 1)["body"], 0.6), g["me"]["at"])
    check("그 뒤에도 걸을 수 있음", math.dist(g["me"]["at"], guest("walk", 2.5, 1.5, False)) > 1.0)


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


SCENES = {"door": door, "visit": visit, "rules": rules, "again": again, "cut": cut, "screens": screens}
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
    ap.add_argument("only", nargs="*")
    ARGS = ap.parse_args()
    ROOM["port"] = ARGS.port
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
            if name in ARGS.only or not ARGS.only and name != "screens":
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
