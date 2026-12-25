"""The routing experiments and the full-sample default of the repair ablation."""

import copy
import json

import pandas as pd
import pytest

from tiger import arbiter as A
from tiger.eval import repair_ablation as RA
from tiger.eval import routing_experiments as RX

CFG = {"arbiter": {"gamma": 0.60, "dismiss_enabled": False}, "data": {"processed_dir": "."}}


def _ev(row_id, **kw):
    return {"row_id": row_id, "category": "chair", "probes": {},
            "allowed_directions": ["V2T", "T2V", "HUMAN"], **kw}


def _model():
    n = len(A.FEATURES)
    return A.ArbiterModel(A.FEATURES, A.CLASSES, [0.0] * n, [1.0] * n,
                          [[0.0] * n for _ in A.CLASSES], [0.0] * len(A.CLASSES))


@pytest.mark.parametrize("label,direction", [("mutate_text", "V2T"), ("swap_image", "T2V"),
                                             ("mixed", "BOTH"), ("clean", "HUMAN")])
def test_perfect_router_follows_the_injected_fault(label, direction):
    assert A.route(_ev("r"), RX.OracleArbiter({"r": label}), CFG).direction == direction


def test_perfect_router_sends_a_mixed_record_to_text_on_its_second_visit():
    oracle = RX.OracleArbiter({"r": "mixed", "s": "swap_image"})
    assert [A.route(_ev("r"), oracle, CFG).direction for _ in range(2)] == ["BOTH", "V2T"]
    assert [A.route(_ev("s"), oracle, CFG).direction for _ in range(2)] == ["T2V", "T2V"]


def test_missing_images_never_reach_the_perfect_router():
    oracle = RX.OracleArbiter({"r": "missing_image"})
    assert A.route(_ev("r", image_missing=True), oracle, CFG).action == "acquire_image"


def _frame():
    def row(rid, label, color, image):
        return {"row_id": rid, "product_id": rid, "category": "chair", "noise_label": label,
                "attributes": json.dumps({"color": color} if color else {}), "image_path": image}
    return pd.DataFrame([
        row("text", "mutate_text", "red", "text.jpg"),       # truth: blue
        row("swap", "swap_image", "red", "donor.jpg"),       # truth: red, own image own.jpg
        row("clean", "clean", "green", "clean.jpg"),
        row("nocolor", "clean", "", "nocolor.jpg"),
        row("red2", "clean", "red", "red2.jpg"),
        row("human", "clean", "red", "human.jpg"),
    ])


def test_scoring_counts_each_kind_of_write():
    before = _frame()
    after = before.set_index("row_id")
    for rid, color in (("text", "blue"), ("clean", "pink"), ("nocolor", "pink")):
        after.at[rid, "attributes"] = json.dumps({"color": color})
    after.at["swap", "image_path"] = "red2.jpg"
    v2t = lambda agree: [{"direction": "V2T", "estimators_agree": agree}]
    outcomes = {"text": v2t(True), "clean": v2t(False), "nocolor": v2t(False),
                "swap": [{"direction": "T2V"}]}
    report = {"outcomes": {k: {"final_status": "repaired", "log": v} for k, v in outcomes.items()}}
    report["outcomes"]["human"] = {"final_status": "escalated", "log": []}

    s = RX.summarise(RX.score_rows(report, after.reset_index(), before,
                                   {"text": {"color": "blue"}}, {"swap": "own.jpg"}))
    assert (s["flagged"], s["repaired"], s["to_human"]) == (5, 4, 1)
    assert s["clean_changed"] == 2 and s["side_correct"] == 2
    # "nocolor" was written but has no recorded colour, so it is not scored
    assert (s["color_written"], s["color_scored"], s["color_correct"]) == (3, 2, 1)
    assert (s["color_agree_correct"], s["color_agree_scored"]) == (1, 1)
    assert (s["color_probe_only_correct"], s["color_probe_only_scored"]) == (0, 1)
    assert (s["image_written"], s["image_correct"]) == (1, 1)


def _capture(monkeypatch, module):
    calls = []

    def fake(frame, enc, schema, thr, loo, vcal, model, cfg, root, **kw):
        calls.append((frame, model, cfg["arbiter"]["gamma"]))
        return frame.copy(), {"outcomes": {}, "summary": {"by_status": {}}}

    monkeypatch.setattr(module.repair_mod, "run_repair_cycle", fake)
    return calls


def test_each_configuration_gets_its_own_router_and_gamma(monkeypatch):
    calls = _capture(monkeypatch, RX)
    cfg, model = copy.deepcopy(CFG), _model()
    args = (None, None, None, {}, None, cfg, None)
    RX.run_split(_frame(), pd.DataFrame(), "calibration", model, *args)
    assert [(m, g) for _, m, g in calls] == [(model, g) for g in RX.GAMMAS]

    calls.clear()
    RX.run_split(_frame(), pd.DataFrame(), "report", model, *args, random_seeds=RX.RANDOM_SEEDS)
    extra = calls[len(RX.GAMMAS):]
    assert [type(m) for _, m, _ in extra] == [RX.OracleArbiter] + [RA.DummyArbiter] * 3
    assert {g for _, _, g in extra} == {0.0}, "the random router must run with the gate off"
    assert cfg["arbiter"]["gamma"] == 0.60, "the caller's config must not change"


@pytest.mark.parametrize("sample_size,expected", [(None, 50), (5, 15)])
def test_ablation_uses_every_row_unless_a_sample_is_asked_for(monkeypatch, tmp_path, sample_size, expected):
    frame = pd.DataFrame([{"row_id": f"r{i}", "product_id": f"r{i}", "category": "chair",
                           "noise_label": "swap_image" if i < 10 else "clean",
                           "attributes": "{}", "image_path": f"{i}.jpg"} for i in range(50)])
    calls = _capture(monkeypatch, RA)
    monkeypatch.setattr(RA, "_persist_full_run", lambda *a: None)
    RA.run_repair_ablations(frame, None, None, None, {}, None, _model(), CFG, tmp_path,
                            sample_size=sample_size)
    assert {len(f) for f, _, _ in calls} == {expected}


def test_a_colour_injected_into_an_empty_field_is_not_scored():
    """The declared colour is then the fault itself, so the true one is unknown."""
    before = pd.DataFrame([
        {"row_id": rid, "product_id": rid, "category": "chair", "noise_label": label,
         "attributes": json.dumps({"color": "pink"}), "image_path": f"{rid}.jpg"}
        for rid, label in (("flip", "mutate_text"), ("mixed", "mixed"))])
    after = before.assign(attributes=json.dumps({"color": "white"}))
    log = [{"direction": "V2T", "estimators_agree": True}]
    report = {"outcomes": {r: {"final_status": "repaired", "log": log} for r in ("flip", "mixed")}}
    # what truth_from_audit returns when the old colour was blank
    s = RX.summarise(RX.score_rows(report, after, before, {"flip": {"color": ""}}, {"mixed": "o.jpg"}))
    assert (s["color_written"], s["color_scored"]) == (2, 0)
