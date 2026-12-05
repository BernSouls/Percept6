"""M58 / PART 4b -- the read worker's memory, measured.

A worker was SIGKILLed at 443 s: `oom-kill ... task=python anon-rss:1460692kB`.  Three causes,
each measured before it was changed:

  1. `objective._CHANCE_MEMO` holds `(a, b, ...)` -- the GRAPHS -- and `release_graphs()` used to
     clear only the two joint_mcs memos.  Three pairs in one process peaked 715 -> 844 -> 1009 MB.
  2. Freed memory was not returned to the kernel: `malloc_trim(0)` took RSS from 510/627/730/790
     back to 377/482/566/629.
  3. One job scored all 8 candidates in one process; one pair per fresh process is FLAT at
     714/718/775 MB.  A job is now a chunk of `M58_CHUNK` candidates and the parent merges.
"""
import inspect
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "work", "tools"))


def test_release_graphs_clears_the_chance_memo_too():
    import m58_scorer as S
    src = inspect.getsource(S.release_graphs)
    assert "_CHANCE_MEMO" in src, "the third graph-holding memo is not released"
    assert "malloc_trim" in src, "freed memory is not returned to the kernel"


def test_the_chance_memo_really_holds_graphs():
    from matching import objective as O
    src = inspect.getsource(O.pair_chance_levels)
    assert "_CHANCE_MEMO[key] = (a, b, node_chance, edge_chance)" in src


def test_release_graphs_leaves_no_live_entry():
    """A real measurement: after a release, every graph-holding memo is empty."""
    from matching import joint_mcs as JM
    from matching import objective as O
    from matching import placement_frontend as FE
    import m58_scorer as S
    S.release_graphs()
    for name, d in (("_PAIR_SIM", JM._PAIR_SIM), ("_ALIGN_MEMO", JM._ALIGN_MEMO),
                    ("_CHANCE_MEMO", O._CHANCE_MEMO),
                    ("_CELLS", getattr(FE, "_CELLS", {}))):
        assert len(d) == 0, "%s still holds %d entries" % (name, len(d))


def test_a_job_is_scored_in_chunks_and_merged():
    import m58_read as R
    assert R.CHUNK >= 1
    run_src = inspect.getsource(R.run)
    assert "full_shortlist" in run_src
    assert "chunks_merged" in run_src
    assert "chunk" in inspect.getsource(R.one)


def test_a_chunk_reports_no_rank():
    import m58_read as R
    src = inspect.getsource(R.one)
    i = src.index("A CHUNK")
    assert '"rank": None' in src[i:i + 700]


def test_the_eta_constant_is_measured_not_invented():
    import m58_read as R
    src = inspect.getsource(R.estimate)
    #: the value may appear only in the comment that retires it, never as the live constant
    code = "\n".join(l.split("#", 1)[0] for l in src.splitlines())
    assert "30.0" not in code, "the invented placeholder is back"
    assert "sec_by_arm" in src and "91.5" in src and "190.0" in src


def test_the_merge_state_is_initialised_before_the_loop():
    """The rebuild of this file shipped without it once: `NameError: _pending` killed the run."""
    import inspect
    import m58_read as R
    src = inspect.getsource(R.run)
    assert "_pending: dict = {}" in src
    assert "row_times: list = []" in src
    #: and both must be initialised BEFORE the first use inside the loop
    assert src.index("_pending: dict = {}") < src.index("_pending.setdefault")
