"""The ledger: TASKS.md holds the tasks still moving, docs/tasks/ the ones done.

TASKS.md is read by people and agents alike, and at 4.5 MB nobody could read it
any more (2026-10-15, the owner: split it, keep a table of contents). So a task
that is done leaves TASKS.md for a file of its own, docs/tasks/T<number>.md (a
subtask stays in its parent's file: T329.2 and T329.2.1 go to T329.md as
#### / ##### headings, without splitting files), and tables of contents are
made from the headings, never written by hand:

  - the head of TASKS.md: every task still in it, in the order of the file,
    with its state;
  - docs/tasks/README.md: compact banded index linking docs/tasks/index-T*.md
    (500-task bands), where every task in docs/tasks/ is indexed by number with
    subtasks (Txx.yy) and grandchildren (Txx.yy.zz) indented under their parent;
  - CHANGELOG.md + docs/changelog/CHANGELOG-T*.md: compact recent changelog
    linking 500-task banded changelog archives (via scripts/gen_changelog.py).

    python tests/ledger.py split      move the tasks that are done (once more
                                      whenever tasks are done) and remake indexes
    python tests/ledger.py index      remake all tables of contents & banded archives
    python tests/ledger.py --check    fail if any table or banded archive is not
                                      what index would write (the light suite runs this)

A task's heading is a line "### T<number> …" (or #### / ##### for subtasks and
grandchildren inside a parent file) with "状態: …" in it for active tasks. It is
done when its state begins with 完了, or for the few older ones that said it
otherwise, when its number is in OLDER_DONE. Nothing is rewritten: a block of
lines moves as it is, and split checks that every line of TASKS.md before is in
exactly one place after.
"""

from __future__ import annotations

import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import gen_changelog

LEDGER = ROOT / "TASKS.md"
TASKS = ROOT / "docs" / "tasks"
INDEX = TASKS / "README.md"

BAND_SIZE = 500
BAND_INDEX_RE = re.compile(r"^index-T\d+-T\d+\.md$")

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


def band_bounds(task_num: int, band_size: int = BAND_SIZE) -> tuple[int, int]:
    """Return inclusive 1-based (lo, hi) band bounds for a top-level task number."""
    lo = ((max(1, task_num) - 1) // band_size) * band_size + 1
    return lo, lo + band_size - 1


def band_filename(lo: int, hi: int) -> str:
    """Return canonical banded task index filename for inclusive range [lo, hi]."""
    return f"index-T{lo:04d}-T{hi:04d}.md"


def blocks(lines: list[str]) -> list[list[str]]:
    """The file cut at every heading of level 2 or 3."""
    out: list[list[str]] = []
    start = 0
    for i, line in enumerate(lines):
        if i and line.startswith(("## ", "### ")):
            out.append(lines[start:i])
            start = i
    out.append(lines[start:])
    return out


def state_of(heading: str) -> str:
    m = STATE.search(heading)
    return m.group(1) if m else ""


def done(heading: str) -> bool:
    m = TOP_HEADING.match(heading)
    if not m:
        return False
    s = state_of(heading).lstrip("*")
    return s.startswith(("完了", "反映済み", "済")) or m.group(1) in OLDER_DONE


def parent(number: str) -> str:
    # (T646: "T329.2" and "T329.2.1" are subtasks of "T329")
    return number.split(".")[0]


def title(heading: str) -> str:
    rest = HEADING.sub("", heading).strip()
    rest = re.split(r"\s*[—–-]+\s*状態[:：]", rest)[0]
    return rest.strip()


def short(state: str) -> str:
    s = state.replace("**", "")
    s = re.split(r"[（(、。:]", s)[0]
    return s[:24].strip()


def without_toc(lines: list[str]) -> list[str]:
    if TOC_BEGIN not in lines:
        return lines
    a = lines.index(TOC_BEGIN)
    b = lines.index(TOC_END)
    # the blank line the toc is set off with
    end = b + 1
    if end < len(lines) and lines[end] == "":
        end += 1
    return lines[:a] + lines[end:]


def todo_toc(lines: list[str]) -> list[str]:
    ids = {m.group(1) for line in lines if (m := HEADING.match(line))}
    rows: list[str] = []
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
    return [
        TOC_BEGIN,
        "## 目次（動いているタスク）",
        "",
        "済んだタスクは [docs/tasks/](docs/tasks/README.md) に 1 つずつのファイルで。",
        "",
        *rows,
        TOC_END,
        "",
    ]


def with_toc(lines: list[str]) -> list[str]:
    lines = without_toc(lines)
    # after the opening paragraphs, before the first "## " section
    at = next(i for i, line in enumerate(lines) if line.startswith("## "))
    return lines[:at] + todo_toc(lines) + lines[at:]


def _task_sort_key(p: Path) -> tuple[int, ...]:
    return tuple(int(part) for part in p.stem[1:].split("."))


def _rows_for_task_file(p: Path) -> list[str]:
    heads = [line for line in p.read_text(encoding="utf-8").split("\n") if HEADING.match(line)]
    if not heads:
        return [f"- [x] [{p.stem}]({p.name})"]
    rows: list[str] = []
    seen: set[str] = set()
    first_match = HEADING.match(heads[0])
    assert first_match is not None
    root_tid = first_match.group(1)
    root_dots = root_tid.count(".")
    for idx, h in enumerate(heads):
        hm = HEADING.match(h)
        assert hm is not None
        tid = hm.group(1)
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
    return rows


def banded_indexes(tasks_dir: Path = TASKS, band_size: int = BAND_SIZE) -> tuple[str, dict[str, str]]:
    """Build compact docs/tasks/README.md and banded docs/tasks/index-T*.md files."""
    by_band_rows: dict[tuple[int, int], list[str]] = defaultdict(list)
    by_band_files: dict[tuple[int, int], list[str]] = defaultdict(list)

    for p in sorted(tasks_dir.glob("T[0-9]*.md"), key=_task_sort_key):
        top_num = int(p.stem[1:].split(".")[0])
        bounds = band_bounds(top_num, band_size=band_size)
        by_band_files[bounds].append(p.stem)
        by_band_rows[bounds].extend(_rows_for_task_file(p))

    ordered_bands = sorted(by_band_rows.keys())
    band_files: dict[str, str] = {}
    total_files = sum(len(v) for v in by_band_files.values())
    total_rows = sum(len(v) for v in by_band_rows.values())

    for idx, (lo, hi) in enumerate(ordered_bands):
        fname = band_filename(lo, hi)
        files_in_band = by_band_files[(lo, hi)]
        rows_in_band = by_band_rows[(lo, hi)]
        nav_parts = ["[済んだタスク目次](README.md)"]
        if idx > 0:
            prev_lo, prev_hi = ordered_bands[idx - 1]
            nav_parts.append(f"前: [T{prev_lo:04d}–T{prev_hi:04d}]({band_filename(prev_lo, prev_hi)})")
        if idx + 1 < len(ordered_bands):
            next_lo, next_hi = ordered_bands[idx + 1]
            nav_parts.append(f"次: [T{next_lo:04d}–T{next_hi:04d}]({band_filename(next_lo, next_hi)})")

        band_files[fname] = "\n".join([
            f"# 済んだタスク（T{lo:04d}–T{hi:04d}）",
            "",
            " | ".join(nav_parts),
            "",
            f"この帯別インデックスは `python tests/ledger.py index` が見出しから作る（手で書かない）。"
            f"収録: **{len(files_in_band)}** ファイル / **{len(rows_in_band)}** 項目（{files_in_band[0]}〜{files_in_band[-1]}）。",
            "",
            *rows_in_band,
            "",
        ])

    table_rows = [
        "| 帯域 | タスクファイル数 | 見出し項目数 | 収録範囲 |",
        "|---|---:|---:|---|",
    ]
    for lo, hi in ordered_bands:
        fname = band_filename(lo, hi)
        files_in_band = by_band_files[(lo, hi)]
        rows_in_band = by_band_rows[(lo, hi)]
        span = files_in_band[0] if files_in_band[0] == files_in_band[-1] else f"{files_in_band[0]}–{files_in_band[-1]}"
        table_rows.append(
            f"| [T{lo:04d}–T{hi:04d}]({fname}) | {len(files_in_band)} | {len(rows_in_band)} | {span} |"
        )

    readme_text = "\n".join([
        "# 済んだタスク",
        "",
        "TASKS.md から移した、済んだタスクの本文（1 つに 1 ファイル、子タスク `Txx.yy`・孫タスク `Txx.yy.zz` は親のファイル内に見出しで整理）。"
        "この目次と帯別インデックス（`index-T*.md`）は `python tests/ledger.py index` が見出しから作る（手で書かない）。"
        "記録やコメントが「TASKS.md の T○○」（2026-10-24〜11-05 の形は T.○○）と指していたら、済んだものはここの `T○○.md` を読む。",
        "",
        "やらないと決めたことは [wont-do.md](wont-do.md)。変更履歴の要約は [CHANGELOG.md](../../CHANGELOG.md)。",
        "",
        f"アーカイブ済みタスク: **{total_files}** ファイル（子・孫タスク含む **{total_rows}** 項目）を "
        f"**{len(ordered_bands)}** 本の帯別インデックスに分割管理。",
        "",
        *table_rows,
        "",
    ])
    return readme_text, band_files


def index_text() -> str:
    """Return the compact docs/tasks/README.md top-level banded index text."""
    readme_text, _ = banded_indexes()
    return readme_text


def write_indexes() -> None:
    """Write docs/tasks/README.md, docs/tasks/index-T*.md, and banded CHANGELOG files."""
    TASKS.mkdir(parents=True, exist_ok=True)
    readme_text, band_files = banded_indexes()
    INDEX.write_text(readme_text, encoding="utf-8")
    for fname, content in band_files.items():
        (TASKS / fname).write_text(content, encoding="utf-8")
    for existing in sorted(TASKS.iterdir()):
        if existing.is_file() and BAND_INDEX_RE.match(existing.name) and existing.name not in band_files:
            existing.unlink()
    gen_changelog.sync_changelog(tasks_dir=TASKS, repo_root=ROOT)


def split() -> None:
    before = LEDGER.read_text(encoding="utf-8").split("\n")
    lines = without_toc(before)
    kept: list[str] = []
    moved: dict[str, list[str]] = {}
    for block in blocks(lines):
        head = block[0]
        if head.startswith("## ") and head.startswith("## 完了したタスク"):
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
    write_indexes()
    # every line of TASKS.md before (without its toc) is in exactly one place now
    after = without_toc(LEDGER.read_text(encoding="utf-8").split("\n"))
    spread = list(after)
    for name in moved:
        spread += (TASKS / f"{name}.md").read_text(encoding="utf-8").split("\n")
    want, have = Counter(l for l in lines if l.strip()), Counter(l for l in spread if l.strip())
    missing = want - have
    if missing:
        sys.exit(f"ledger: {sum(missing.values())} lines went missing, e.g. {next(iter(missing))[:80]!r}")
    print(
        f"ledger: moved {len(moved)} files' worth of done tasks; TASKS.md is "
        f"{len(LEDGER.read_text(encoding='utf-8').encode())} bytes (was {len(chr(10).join(before).encode())})"
    )


def index() -> None:
    old_ledger = LEDGER.read_text(encoding="utf-8")
    new_ledger = "\n".join(with_toc(old_ledger.split("\n")))
    if new_ledger != old_ledger:
        LEDGER.write_text(new_ledger, encoding="utf-8")
    write_indexes()


def check() -> None:
    lines = LEDGER.read_text(encoding="utf-8").split("\n")
    wrong: list[str] = []
    if lines != with_toc(lines):
        wrong.append("TASKS.md's table of contents")
    readme_text, band_files = banded_indexes()
    if not INDEX.exists() or INDEX.read_text(encoding="utf-8") != readme_text:
        wrong.append("docs/tasks/README.md")
    for fname, expected in band_files.items():
        target = TASKS / fname
        if not target.exists() or target.read_text(encoding="utf-8") != expected:
            wrong.append(f"docs/tasks/{fname}")
    wrong.extend(
        f"stale docs/tasks/{existing.name}"
        for existing in sorted(TASKS.iterdir())
        if existing.is_file() and BAND_INDEX_RE.match(existing.name) and existing.name not in band_files
    )
    _, changelog_problems, _ = gen_changelog.check_changelog(tasks_dir=TASKS, repo_root=ROOT)
    wrong.extend(changelog_problems)
    still = [m.group(1) for l in lines if (m := TOP_HEADING.match(l)) and done(l)]
    if still:
        wrong.append(f"done tasks still in TASKS.md ({', '.join(still[:5])})")
    if wrong:
        sys.exit("ledger: not as `python tests/ledger.py split` would leave it: " + "; ".join(wrong))
    print("ledger: ok")


def split_subtasks(task_id: str) -> None:
    """T706: split a large docs/tasks/T<n>.md into flat docs/tasks/T<n>.<sub>.md files."""
    src = TASKS / f"{task_id}.md"
    if not src.exists():
        sys.exit(f"ledger: {src} not found")
    kept: list[str] = []
    subs: dict[str, list[str]] = {}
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
    write_indexes()
    print(f"ledger: split {len(subs)} subtask file(s) from {task_id}.md")


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--check"
    if arg == "split-subtasks":
        if len(sys.argv) < 3:
            sys.exit("usage: python tests/ledger.py split-subtasks T<number>")
        split_subtasks(sys.argv[2])
    else:
        {"split": split, "index": index, "--check": check}[arg]()
