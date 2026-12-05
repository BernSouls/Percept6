"""M58 / PART 7 -- the public corrections must stay in the tree and stay true.

Every claim below was wrong somewhere in this repository's own record, was measured, and was
corrected.  This test exists so the correction cannot be quietly dropped while the wrong version
survives elsewhere: each assertion pairs a WRONG statement with the number that replaced it.
"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOC = os.path.join(ROOT, "Topology", "M58_STATUS.md")


def _doc():
    return open(DOC, encoding="utf-8").read()


def test_the_status_doc_exists_and_declares_it_supersedes_m57():
    t = _doc()
    assert "SUPERSEDES `M57_STATUS.md`" in t
    assert "0.6250" in t and "0.28125" in t
    assert "[+0.15625, +0.53125]" in t


def test_the_texture_boundary_gabor_correction_is_stated_with_its_numbers():
    '''The wrong claim: "turning it OFF is inert."  It reassigns 33 nodes.'''
    t = _doc()
    assert "is inert" in t
    assert "33" in t and "161" in t


def test_the_two_memo_correction_is_stated():
    '''The wrong claim: "clearing the two graph memos fixes the worker death."'''
    t = _doc()
    assert "two graph memos" in t
    assert "_CHANCE_MEMO" in t


def test_the_place_term_correction_states_both_measurements():
    '''0.7619 on three queries vs 0.629 on 32: the narrower number must not be quoted alone.'''
    t = _doc()
    assert "0.7619" in t and "0.629" in t
    assert "0.3810" in t and "0.826" in t


def test_the_lattice_correction_names_the_removal():
    t = _doc()
    assert "CONTENT_NODE_CELLS" in t
    assert "lattice" in t.lower()


def test_the_parity_movement_is_recorded_with_its_reason():
    t = _doc()
    assert "0.23921" in t and "0.30189" in t


def test_the_parked_list_states_reasons_not_promises():
    t = _doc()
    i = t.index("## PARKED")
    block = t[i:]
    assert "five pins" in block
    assert "arithmetic mean" in block, "the parked pins must carry their measured reason"
