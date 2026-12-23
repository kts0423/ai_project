#!/usr/bin/env python3
"""번역할 한국어 문구 목록을 뽑는다(코드의 문자열 + data/*.json의 보이는 글).
개발자용 문구(경고·검사 함수·자체 점검)는 뺀다. tests/test_i18n.gd가 같은 규칙으로 빠진 번역을 찾는다.
사용: python3 tools/i18n/extract.py            → locale/en.po와 비교해 번역이 없는(빈) 문구와 더 이상 안 쓰는 문구를 보고
      python3 tools/i18n/extract.py --update   → en.po를 지금 코드 기준으로 다시 씀(있던 번역은 유지, 새 문구는 빈 칸, 안 쓰는 문구는 뺌)
"""
import glob, json, os, re, sys

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
HANGUL = re.compile(r"[\uac00-\ud7a3]")
STRLIT = re.compile(r'"((?:[^"\\]|\\.)*)"')
DEV = re.compile(r"push_warning|push_error|printerr|\bprint\(|load_errors\.append|assert\(")
SKIP_FUNCS = {"validate", "_validate", "load_from_file", "load_from_dict", "josa"}
SKIP_FUNC_PREFIX = ("_selfcheck",)


def unescape(s):
    return s.encode("utf-8").decode("unicode_escape").encode("latin-1").decode("utf-8")


def code_msgids():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "game", "**", "*.gd"), recursive=True)):
        if os.sep + "perf" + os.sep in f:
            continue  # 성능 측정 도구는 놀이 화면에 나오지 않는다
        fn = None
        for i, line in enumerate(open(f, encoding="utf-8")):
            m = re.match(r"\s*(static\s+)?func\s+(\w+)", line)
            if m:
                fn = m.group(2)
            s = line.strip()
            if s.startswith("#") or DEV.search(line) or fn in SKIP_FUNCS or (fn or "").startswith(SKIP_FUNC_PREFIX):
                continue
            for lm in STRLIT.finditer(line):
                before = line[: lm.start()]
                if "#" in before and before.count('"') % 2 == 0 and before.rfind("#") > before.rfind('"'):
                    continue
                t = lm.group(1)
                if HANGUL.search(t):
                    out.setdefault(unescape(t), "%s:%d" % (os.path.relpath(f, ROOT), i + 1))
    return out


def data_msgids():
    out = {}
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "*.json"))):
        def walk(x):
            if isinstance(x, dict):
                for k, v in x.items():
                    if not k.startswith("_"):
                        walk(v)
            elif isinstance(x, list):
                for v in x:
                    walk(v)
            elif isinstance(x, str) and HANGUL.search(x):
                out.setdefault(x, os.path.relpath(f, ROOT))
        walk(json.load(open(f, encoding="utf-8")))
    return out


def all_msgids():
    d = code_msgids()
    for k, v in data_msgids().items():
        d.setdefault(k, v)
    return d


def read_po(path):
    entries = {}
    cur_id = cur_str = None
    mode = None
    def unq(s):
        return json.loads(s)
    for line in open(path, encoding="utf-8"):
        line = line.rstrip("\n")
        if line.startswith("msgid "):
            if cur_id is not None:
                entries[cur_id] = cur_str
            cur_id, cur_str, mode = unq(line[6:]), "", "id"
        elif line.startswith("msgstr "):
            cur_str, mode = unq(line[7:]), "str"
        elif line.startswith('"') and mode:
            if mode == "id":
                cur_id += unq(line)
            else:
                cur_str += unq(line)
    if cur_id is not None:
        entries[cur_id] = cur_str
    entries.pop("", None)
    return entries


def po_quote(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t") + '"'


def write_po(path, ids, translations):
    out = ['# ZSGame English translation. msgid = Korean source text in code/data.',
           '# Regenerate the list with: python3 tools/i18n/extract.py --update',
           'msgid ""', 'msgstr ""',
           '"Project-Id-Version: ZSGame\\n"',
           '"Language: en\\n"',
           '"MIME-Version: 1.0\\n"',
           '"Content-Type: text/plain; charset=UTF-8\\n"',
           '"Content-Transfer-Encoding: 8bit\\n"', '']
    for k, ref in ids.items():
        out.append("#: " + ref)
        out.append("msgid " + po_quote(k))
        out.append("msgstr " + po_quote(translations.get(k, "")))
        out.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(out))


if __name__ == "__main__":
    ids = all_msgids()
    po = os.path.join(ROOT, "locale", "en.po")
    if "--update" in sys.argv:
        write_po(po, ids, read_po(po) if os.path.exists(po) else {})
        print("wrote", os.path.relpath(po, ROOT), len(ids), "entries")
    elif os.path.exists(po):
        have = read_po(po)
        missing = [k for k in ids if not have.get(k)]
        unused = [k for k in have if k not in ids]
        print("msgids %d, translated %d, missing %d, unused %d" % (len(ids), len(ids) - len(missing), len(missing), len(unused)))
        for k in missing:
            print("MISSING", ids[k], json.dumps(k, ensure_ascii=False))
        for k in unused:
            print("UNUSED", json.dumps(k, ensure_ascii=False))
    else:
        for k, v in ids.items():
            print(json.dumps(k, ensure_ascii=False))
        print(len(ids), "msgids")
