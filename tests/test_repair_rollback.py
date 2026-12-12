"""A repair accepted in pass 1 must not survive a pass-2 escalation.

The row used to be relabelled "escalated" while the pass-1 write stayed in the
catalogue, so it was changed but left out of every repair metric.

The encoder-backed stages are replaced with stubs, so this drives the real
run_repair_cycle loop without CLIP.
"""

from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import pandas as pd

from tiger import repair

ORIGINAL = {"title": "red shirt", "attributes": '{"color": "red"}',
            "canonical_text": "red shirt", "image_path": "old.jpg"}
PATCHED = {"title": "blue shirt", "attributes": '{"color": "blue"}',
           "canonical_text": "blue shirt"}


def _run(direction: str, second_pass: str, unflag_after_write: bool = False):
    """Pass 1 accepts a `direction` repair; pass 2 routes the row to `second_pass`."""
    working = pd.DataFrame([{"row_id": "r1", "product_id": "p1", "category": "shirt", **ORIGINAL}])
    routes = iter(["REPAIR", second_pass, second_pass])

    def signals(df, *a, **k):
        n = len(df)
        return df.copy(), {"image_emb": np.ones((n, 1)), "caption_emb": np.ones((n, 1)),
                           "image_ok": [True] * n}

    def thresholds(sig, *a, **k):
        changed = sig.at[0, "title"] != ORIGINAL["title"] or sig.at[0, "image_path"] != "old.jpg"
        return sig.assign(flagged=not (unflag_after_write and changed))

    def route(*a, **k):
        return NS(action=next(routes), reason="stub", error_type="E3")

    plan = NS(plannable=True, direction=direction, patch={"color": "blue"},
              candidate_image_path="new.jpg", candidate_product_id="p2",
              runner_up_image_path="", value_source="probe", pixel_value=None, pixel_conf=None,
              pixel_region=None, pixel_declined=True, probe_value="blue", estimators_agree=None)
    patched = NS(applied=True, title=PATCHED["title"], attrs={"color": "blue"},
                 canonical_text=PATCHED["canonical_text"])
    verdict = NS(accepted=True, reason="accepted", to_dict=lambda: {"accepted": True})
    encoder = NS(encode_texts=lambda t: np.ones((len(t), 1)),
                 encode_images=lambda p: (np.ones((len(p), 1)), [True] * len(p)),
                 save_cache=lambda: None)

    stubs = [
        (repair.sieve_mod, "compute_signals", signals),
        (repair.sieve_mod, "apply_thresholds", thresholds),
        (repair.encoders_mod, "probe_encoder_from_cfg", lambda *a: None),
        (repair.analyzer_mod, "analyze",
         lambda *a: [NS(row_id="r1", to_dict=lambda: {"sim_full": 0.1})]),
        (repair.arbiter_mod, "route", route),
        (repair.solver_mod, "CandidatePool", lambda *a: None),
        (repair.solver_mod, "plan_repair", lambda *a, **k: plan),
        (repair.solver_mod, "apply_attr_patch", lambda *a: patched),
        (repair.text_views, "full_caption", lambda *a: "caption"),
        (repair.verify_mod, "verify_repair", lambda *a, **k: verdict),
    ]
    patches = [mock.patch.object(mod, name, fn) for mod, name, fn in stubs]
    for p in patches:
        p.start()
    try:
        out, report = repair.run_repair_cycle(
            working, encoder, None, NS(sim={}, sim_global={"tau": 0.2}), {},
            NS(eps_for=lambda c: 0.0), None,
            {"data": {"sample_dir": "."}, "solver": {"v2t_auto_fields": ["color"]}}, Path("."))
    finally:
        for p in patches:
            p.stop()
    return out.iloc[0], report["outcomes"]["r1"]


def _assert_rolled_back(row, outcome, status):
    assert outcome["final_status"] == status
    assert {k: row[k] for k in ORIGINAL} == ORIGINAL
    accepted = [e for e in outcome["log"] if "verdict" in e]
    assert accepted and all(e["rolled_back"] for e in accepted)


def test_image_repair_is_undone_when_pass_two_escalates():
    row, outcome = _run("T2V", "human_review")
    _assert_rolled_back(row, outcome, "escalated")
    assert outcome["log"][-1]["action"] == "human_review"


def test_text_repair_is_undone_when_pass_two_escalates():
    _assert_rolled_back(*_run("V2T", "human_review"), "escalated")


def test_pass_two_dismissal_also_leaves_the_row_unchanged():
    _assert_rolled_back(*_run("T2V", "dismiss"), "dismissed")


def test_confirmed_repair_is_kept():
    row, outcome = _run("T2V", "human_review", unflag_after_write=True)
    assert outcome["final_status"] == "repaired"
    assert row["image_path"] == "new.jpg"
    assert not any("rolled_back" in e for e in outcome["log"])
