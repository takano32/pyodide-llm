"""The ledger: TASKS.md holds the tasks still moving, docs/tasks/ the ones done.

TASKS.md is read by people and agents alike, and at 4.5 MB nobody could read it
any more (2026-10-15, the owner: split it, keep a table of contents). So a task
that is done leaves TASKS.md for a file of its own, docs/tasks/T<number>.md (a
subtask stays in its parent's file: T329.2 and T329.2.1 go to T329.md as
#### / ##### headings, without splitting files), and two tables of contents are
made from the headings, never written by hand:

  - the head of TASKS.md: every task still in it, in the order of the file,
    with its state;
  - docs/tasks/README.md: every task in docs/tasks/, by number, with subtasks
    (Txx.yy) and grandchildren (Txx.yy.zz) indented under their parent.

    python tests/ledger.py split      move the tasks that are done (once more
                                      whenever tasks are done) and remake both
    python tests/ledger.py index      remake both tables of contents
    python tests/ledger.py --check    fail if either table is not what index
                                      would write (the light suite runs this)

A task's heading is a line "### T<number> …" (or #### / ##### for subtasks and
grandchildren inside a parent file) with "状態: …" in it for active tasks. It is
done when its state begins with 完了, or for the few older ones that said it
otherwise, when its number is in OLDER_DONE. Nothing is rewritten: a block of
lines moves as it is, and split checks that every line of TASKS.md before is in
exactly one place after.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEDGER = ROOT / "TASKS.md"
TASKS = ROOT / "docs" / "tasks"
INDEX = TASKS / "README.md"

HEADING = re.compile(r"^#{3,5} (T\d+(?:\.\d+)*)\b")
TOP_HEADING = re.compile(r"^### (T\d+(?:\.\d+)*)\b")
STATE = re.compile(r"状態[:：] (.*)")
DATE = re.compile(r"20\d\d-\d\d-\d\d")

# Done tasks whose state was written before "完了" was the one word for it
# (read one by one on 2026-10-15). T397, T136 and T137 are only partly done
# and stay.
OLDER_DONE = {
    "T95", "T134", "T173", "T174", "T176", "T179", "T180", "T181", "T182",
    "T188", "T192", "T210", "T217", "T272",
}

TOC_BEGIN = "<!-- 目次: tests/ledger.py index が見出しから作る。手で書かない -->"
TOC_END = "<!-- 目次ここまで -->"


def blocks(lines):
    """The file cut at every heading of level 2 or 3: (heading or None, lines)."""
    out, start = [], 0
    for i, line in enumerate(lines):
        if i and (line.startswith(("## ", "### "))):
            out.append(lines[start:i])
            start = i
    out.append(lines[start:])
    return out


def state_of(heading):
    m = STATE.search(heading)
    return m.group(1) if m else ""


def done(heading):
    m = TOP_HEADING.match(heading)
    if not m:
        return False
    s = state_of(heading).lstrip("*")
    return s.startswith(("完了", "反映済み", "済")) or m.group(1) in OLDER_DONE


def parent(number):
    # (T646: "T329.2" and "T329.2.1" are subtasks of "T329")
    return number.split(".")[0]


def title(heading):
    rest = HEADING.sub("", heading).strip()
    rest = re.split(r"\s*[—–-]+\s*状態[:：]", rest)[0]
    return rest.strip()


def short(state):
    s = state.replace("**", "")
    s = re.split(r"[（(、。:]", s)[0]
    return s[:24].strip()


def without_toc(lines):
    if TOC_BEGIN not in lines:
        return lines
    a = lines.index(TOC_BEGIN)
    b = lines.index(TOC_END)
    # the blank line the toc is set off with
    end = b + 1
    if end < len(lines) and lines[end] == "":
        end += 1
    return lines[:a] + lines[end:]


def todo_toc(lines):
    ids = {m.group(1) for line in lines if (m := HEADING.match(line))}
    rows = []
    for line in lines:
        m = HEADING.match(line)
        if m:
            tid = m.group(1)
            depth = 0
            parts = tid.split(".")
            for k in range(1, len(parts)):
                if ".".join(parts[:k]) in ids:
                    depth += 1
            indent = "  " * depth
            st = short(state_of(line))
            suffix = f" — {st}" if st else ""
            box = "[x]" if done(line) else "[ ]"
            rows.append(f"{indent}- {box} {tid} {title(line)}{suffix}")
    return [TOC_BEGIN, "## 目次（動いているタスク）", "",
            "済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。", "",
            *rows, TOC_END, ""]


def with_toc(lines):
    lines = without_toc(lines)
    # after the opening paragraphs, before the first "## " section
    at = next(i for i, line in enumerate(lines) if line.startswith("## "))
    return lines[:at] + todo_toc(lines) + lines[at:]


def index_text():
    rows = []
    def key(p):
        return tuple(int(part) for part in p.stem[1:].split("."))
    for p in sorted(TASKS.glob("T[0-9]*.md"), key=key):
        heads = [l for l in p.read_text(encoding="utf-8").split("\n") if HEADING.match(l)]
        if not heads:
            rows.append(f"- [x] [{p.stem}]({p.name})")
            continue
        seen = set()
        root_tid = HEADING.match(heads[0]).group(1)
        root_dots = root_tid.count(".")
        for idx, h in enumerate(heads):
            tid = HEADING.match(h).group(1)
            if tid in seen:
                continue
            seen.add(tid)
            dates = DATE.findall(state_of(h))
            when = dates[0] if dates else ""
            t = title(h)
            if idx == 0:
                rows.append(f"- [x] [{p.stem}]({p.name}) {t}" + (f" — {when}" if when else ""))
            else:
                depth = max(1, tid.count(".") - root_dots)
                indent = "  " * depth
                rows.append(f"{indent}- [x] [{tid}]({p.name}) {t}" + (f" — {when}" if when else ""))
    return "\n".join([
        "# 済んだタスク",
        "",
        "TASKS.md から移した、済んだタスクの本文（1 つに 1 ファイル、子タスク `Txx.yy`・孫タスク `Txx.yy.zz` は親のファイル内に見出しで整理）。"
        "この目次は `python tests/ledger.py index` が見出しから作る（手で書かない）。"
        "記録やコメントが「TASKS.md の T○○」（2026-10-24〜11-05 の形は T.○○）と指していたら、済んだものはここの `T○○.md` を読む。",
        "",
        "やらないと決めたことは [wont-do.md](wont-do.md)。",
        "",
        *rows,
        "",
    ])


def split():
    before = LEDGER.read_text(encoding="utf-8").split("\n")
    lines = without_toc(before)
    kept, moved = [], {}
    for block in blocks(lines):
        head = block[0]
        if head.startswith("## "):
            if head.startswith("## 完了したタスク"):
                # the old one-line list of done tasks, as it is
                moved.setdefault("done-list", []).extend(block)
                continue
        if done(head):
            m = TOP_HEADING.match(head)
            assert m is not None
            moved.setdefault(parent(m.group(1)), []).extend(block)
        else:
            kept.extend(block)
    TASKS.mkdir(parents=True, exist_ok=True)
    for name, body in moved.items():
        path = TASKS / f"{name}.md"
        old = path.read_text(encoding="utf-8").rstrip("\n").split("\n") + [""] if path.exists() else []
        path.write_text("\n".join(old + body).rstrip("\n") + "\n", encoding="utf-8")
    LEDGER.write_text("\n".join(with_toc(kept)), encoding="utf-8")
    INDEX.write_text(index_text(), encoding="utf-8")
    # every line of TASKS.md before (without its toc) is in exactly one place now
    after = without_toc(LEDGER.read_text(encoding="utf-8").split("\n"))
    spread = list(after)
    for name in moved:
        spread += (TASKS / f"{name}.md").read_text(encoding="utf-8").split("\n")
    from collections import Counter
    want, have = Counter(l for l in lines if l.strip()), Counter(l for l in spread if l.strip())
    missing = want - have
    if missing:
        sys.exit(f"ledger: {sum(missing.values())} lines went missing, e.g. {next(iter(missing))[:80]!r}")
    print(f"ledger: moved {len(moved)} files' worth of done tasks; TASKS.md is "
          f"{len(LEDGER.read_text(encoding='utf-8').encode())} bytes (was {len(chr(10).join(before).encode())})")


def index():
    LEDGER.write_text("\n".join(with_toc(LEDGER.read_text(encoding="utf-8").split("\n"))), encoding="utf-8")
    INDEX.write_text(index_text(), encoding="utf-8")


def check():
    lines = LEDGER.read_text(encoding="utf-8").split("\n")
    wrong = []
    if lines != with_toc(lines):
        wrong.append("TASKS.md's table of contents")
    if INDEX.exists() and INDEX.read_text(encoding="utf-8") != index_text():
        wrong.append("docs/tasks/README.md")
    still = [m.group(1) for l in lines if (m := TOP_HEADING.match(l)) and done(l)]
    if still:
        wrong.append(f"done tasks still in TASKS.md ({', '.join(still[:5])})")
    if wrong:
        sys.exit("ledger: not as `python tests/ledger.py split` would leave it: " + "; ".join(wrong))
    print("ledger: ok")


def split_subtasks(task_id):
    """T706: split a large docs/tasks/T<n>.md into flat docs/tasks/T<n>.<sub>.md files."""
    src = TASKS / f"{task_id}.md"
    if not src.exists():
        sys.exit(f"ledger: {src} not found")
    kept, subs = [], {}
    for block in blocks(src.read_text(encoding="utf-8").split("\n")):
        m = HEADING.match(block[0])
        if m and "." in m.group(1) and parent(m.group(1)) == task_id:
            subs.setdefault(m.group(1), []).extend(block)
        else:
            kept.extend(block)
    if not subs:
        print(f"ledger: {task_id}.md has no separate subtask headings to split")
        return
    src.write_text("\n".join(kept).rstrip("\n") + "\n", encoding="utf-8")
    for sub_id, body in subs.items():
        (TASKS / f"{sub_id}.md").write_text("\n".join(body).rstrip("\n") + "\n", encoding="utf-8")
    INDEX.write_text(index_text(), encoding="utf-8")
    print(f"ledger: split {len(subs)} subtask file(s) from {task_id}.md")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--check"
    if arg == "split-subtasks":
        if len(sys.argv) < 3:
            sys.exit("usage: python tests/ledger.py split-subtasks T<number>")
        split_subtasks(sys.argv[2])
    else:
        {"split": split, "index": index, "--check": check}[arg]()
