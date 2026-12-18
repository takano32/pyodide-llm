"""The rule of tests/eval/format_check.py for the IDs the page sends against the real ones (T250's review)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import format_check

IM_START, USER, NEWLINE, ENDOFTEXT = 151644, 872, 198, 151643


def test_the_same_ids_are_the_same():
    assert format_check.same_ids([IM_START, USER, NEWLINE], [IM_START, USER, NEWLINE])


def test_one_more_token_in_front_is_the_bos_the_page_always_starts_with():
    # the T131 policy: a Qwen3's real tokenizer puts nothing in front, the page puts <|endoftext|>
    assert format_check.same_ids([ENDOFTEXT, IM_START, USER, NEWLINE], [IM_START, USER, NEWLINE])


def test_the_first_token_of_the_real_ids_written_twice_is_not_the_same():
    # a BOS set to the format's own first token with the format still beginning with it (the page then sends
    # <|im_start|> twice), and Llama 3's <|begin_of_text|> written by the template and by the page
    assert not format_check.same_ids([IM_START, IM_START, USER, NEWLINE], [IM_START, USER, NEWLINE])
    assert not format_check.same_ids([128000, 128000, 9906], [128000, 9906])


def test_another_format_is_not_the_same():
    assert not format_check.same_ids([ENDOFTEXT, IM_START, USER], [IM_START, USER, NEWLINE])
    assert not format_check.same_ids([IM_START, USER], [IM_START, USER, NEWLINE])
    assert not format_check.same_ids([], [IM_START])


def test_nothing_may_stand_in_front_but_where_it_was_measured():
    # T312: exactly the real ids by default. <|endoftext|> in front of <|im_start|> is what a Qwen3.5 was sent before
    # its entries began at the format's own first token (T236: it costs the model much on plain text and moves its own
    # answers), and what the 8B Qwen3s lost by (T250's review); same_ids lets that by (the extra token is not the real
    # first one), ids_match only for the entries of LENIENT (measured) and UNMEASURED (said, T399)
    real, old_design = [IM_START, USER, NEWLINE], [ENDOFTEXT, IM_START, USER, NEWLINE]
    for model_id in ("hf-qwen3.5-0.8b", "hf-qwen3.5-9b-thinking", "hf-granite-4.2-3b", "hf-minicpm5-1b-thinking", "hf-ternary-bonsai-2-27b",
                     "hf-hermes-3-llama-3.2-3b", "hf-neohorse-1-4b", "hf-agents-a1-4b", "hf-smollm3-3b", "hf-qwen3-8b",
                     "hf-shisa-v2.1-qwen3-8b", "hf-ternary-bonsai-8b", "hf-a-new-entry",
                     # T399: begin as the real template does since the owner's choice
                     "hf-qwen3-4b", "hf-qwen3-1.7b-thinking", "hf-qwen3-4b-instruct-2507", "hf-qwen2.5-1.5b-instruct",
                     "hf-qwen2.5-7b-instruct", "hf-cat-thinking-8b"):
        assert format_check.ids_match(model_id, real, real)
        assert not format_check.ids_match(model_id, old_design, real)
        assert format_check.lenient(model_id) is None
    # where it was measured to cost little, the page's BOS in front is let by (T131), and the doubled one is not
    for model_id in ("hf-qwen3-0.6b", "hf-qwen3-4b-thinking-2507", "hf-qwen2.5-coder-7b-instruct", "hf-eurollm-1.7b-instruct"):
        assert format_check.ids_match(model_id, old_design, real)
        assert format_check.lenient(model_id)
    # a key that is an id is that entry only (the review: "hf-qwen3-4b" let the 2507s by too, as a prefix); one that
    # ends with "-" is a family
    assert format_check.lenient("hf-qwen3-4b-thinking-2507") and format_check.lenient("hf-qwen3-4b-thinking-2507-new") is None
    assert format_check.lenient("hf-qwen3-0.6b-new") is None and format_check.lenient("hf-zephyr-7b-beta-2") is None
    assert format_check.lenient("hf-qwen2.5-coder-14b-instruct") and format_check.lenient("hf-qwen2.5-14b-instruct") is None
    # no entry is in both
    assert not set(format_check.LENIENT) & set(format_check.UNMEASURED)
    assert not format_check.ids_match("hf-qwen3-0.6b", [IM_START, IM_START, USER, NEWLINE], real)
    # --hf (T269): the converter's BOS in front is what ?hf= sends for these families too
    assert format_check.ids_match("hf-granite-4.2-3b-thinking", [1] + real, real, alone=True)
    assert not format_check.ids_match("hf-granite-4.2-3b-thinking", [1] + real, real)
    assert not format_check.ids_match("hf-granite-4.2-3b-thinking", [1, 2] + real, real, alone=True)


def test_every_key_names_an_entry_or_a_family_of_the_list():
    # (T312's review) an id gone from the list, or misspelt, fails here: src/models.ts read by Node, as main() does
    ids = [entry["id"] for entry in format_check.entries()]
    for key in {**format_check.LENIENT, **format_check.UNMEASURED}:
        assert any(i.startswith(key) for i in ids) if key.endswith("-") else key in ids, key


def test_has_curated_format_selects_list_formats_and_curated_tables(monkeypatch):
    assert format_check.has_curated_format({"id": "hf-example", "template": "{prompt}"})
    assert format_check.has_curated_format({"id": "hf-example", "pfml": True})
    assert format_check.has_curated_format({"id": "hf-example", "options": {"bos": 1}})
    assert format_check.has_curated_format({"id": "hf-japanese-gpt-neox-3.6b-instruction-ppo", "options": {}})
    assert not format_check.has_curated_format({"id": "hf-bulk-unformatted-q4", "options": {}})
    monkeypatch.setitem(format_check.UNCONVERTIBLE, "hf-unconvertible-example", "mismatch")
    assert format_check.has_curated_format({"id": "hf-unconvertible-example", "options": {}})
    monkeypatch.delitem(format_check.UNCONVERTIBLE, "hf-unconvertible-example")
    # T3090: hf-phi-4 is convertible after T3057 ("llama", "phi3") and no longer in UNCONVERTIBLE
    assert "hf-phi-4" not in format_check.UNCONVERTIBLE
    assert set(format_check.UNCONVERTIBLE) == {"hf-deepseek-coder-v2-lite-base-q4"}
    entries_by_id = {entry["id"]: entry for entry in format_check.entries()}
    assert format_check.has_curated_format(entries_by_id["hf-phi-4"])
    for key in format_check.UNCONVERTIBLE:
        assert key in entries_by_id, key


def test_select_shard_partitions_deterministically_without_splitting_repos():
    curated = [e for e in format_check.entries() if format_check.has_curated_format(e)]
    shards = [format_check.select_shard(curated, k, 4) for k in range(1, 5)]
    # Deterministic on repeated calls
    assert shards == [format_check.select_shard(curated, k, 4) for k in range(1, 5)]
    # Exact disjoint complete partition
    all_ids = [e["id"] for e in curated]
    sharded_ids = [e["id"] for sh in shards for e in sh]
    assert len(sharded_ids) == len(all_ids) == len(set(sharded_ids))
    assert set(sharded_ids) == set(all_ids)
    # Zero duplicate HF repo splits across shards
    repo_sets = [{format_check._shard_repo_key(e) for e in sh} for sh in shards]
    assert sum(len(s) for s in repo_sets) == len(set().union(*repo_sets))
    # Balanced entry and repo counts (spread <= 2)
    counts = [len(sh) for sh in shards]
    repo_counts = [len(s) for s in repo_sets]
    assert max(counts) - min(counts) <= 2, counts
    assert max(repo_counts) - min(repo_counts) <= 2, repo_counts
