"""Colour accuracy is scored only over rows whose colour a repair wrote.

A row with a colour fault that was repaired by an image swap alone keeps the
injected colour. It used to enter the colour denominator as a wrong colour
repair, although no colour repair was made (ABO seed 7: 41/79 instead of 41/72).
"""

import json
from types import SimpleNamespace

import pandas as pd

from tiger.eval import repair_ablation as RA


def test_written_fields_lists_only_changed_fields():
    before = json.dumps({"color": "blue", "material": "wood"})
    assert RA.written_fields(before, json.dumps({"color": "red", "material": "wood"})) == {"color"}
    assert RA.written_fields(before, before) == set()
    assert RA.written_fields(None, json.dumps({"color": "red"})) == {"color"}


def _noisy() -> pd.DataFrame:
    rows = [
        # (row_id, declared colour, image, noise_label)
        ("patch_ok", "blue", "a.jpg", "noisy"),     # truth red, patched to red
        ("patch_bad", "blue", "b.jpg", "noisy"),    # truth green, patched to yellow
        ("image_only", "blue", "c.jpg", "noisy"),   # truth red, only the image was swapped
        ("clean1", "black", "d.jpg", "clean"),
    ]
    return pd.DataFrame([{"row_id": r, "product_id": r, "category": "chair",
                          "attributes": json.dumps({"color": c}), "image_path": i,
                          "noise_label": lab} for r, c, i, lab in rows])


def _fake_cycle(working, *args, **kwargs):
    out = working.copy().set_index("row_id")
    out.at["patch_ok", "attributes"] = json.dumps({"color": "red"})
    out.at["patch_bad", "attributes"] = json.dumps({"color": "yellow"})
    out.at["image_only", "image_path"] = "z.jpg"
    v2t = [{"direction": "V2T", "value_source": "probe", "estimators_agree": True,
            "verdict": {"accepted": True}}]
    t2v = [{"direction": "T2V", "verdict": {"accepted": True}}]
    report = {
        "summary": {"by_status": {"repaired": 3, "escalated": 0}},
        "outcomes": {"patch_ok": {"final_status": "repaired", "log": v2t},
                     "patch_bad": {"final_status": "repaired", "log": v2t},
                     "image_only": {"final_status": "repaired", "log": t2v}},
    }
    return out.reset_index(), report


def test_image_only_repair_is_not_a_colour_repair(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    pd.DataFrame([
        {"row_id": "patch_ok", "field": "color", "old_value": "red", "new_value": "blue"},
        {"row_id": "patch_bad", "field": "color", "old_value": "green", "new_value": "blue"},
        {"row_id": "image_only", "field": "image_path+color", "old_value": "orig.jpg|red",
         "new_value": "c.jpg|blue"},
    ]).to_csv(processed / "noise_audit_seed7.csv", index=False)

    monkeypatch.setattr(RA.repair_mod, "run_repair_cycle", _fake_cycle)
    monkeypatch.setattr(RA, "_persist_full_run", lambda *a, **k: None)
    monkeypatch.setattr(RA, "DummyArbiter", lambda *a, **k: None)
    model = SimpleNamespace(feature_names=[], classes=[], mean=None, scale=None,
                            coef=None, intercept=None)
    cfg = {"data": {"processed_dir": "processed", "outputs_dir": "outputs"},
           "noise": {"seed": 7}}

    res = RA.run_repair_ablations(_noisy(), None, None, None, {}, None, model, cfg,
                                  tmp_path, sample_size=None)
    full = res["full"]
    assert full["v2t_total"] == 2            # was 3: the image-only row counted as wrong
    assert full["color_accuracy"] == 0.5
    assert full["attr_by_field"]["color"] == {"correct": 1, "n": 2, "accuracy": 0.5}
    assert {c["row_id"] for c in res["_v2t_cases"] if c["config"] == "full"} == {"patch_ok", "patch_bad"}
    assert full["t2v_total"] == 1            # the image repair is still scored as one


def _fake_cycle_both(working, *args, **kwargs):
    """One row gets a wrong colour patch AND an image that matches that wrong colour."""
    out = working.copy().set_index("row_id")
    out.at["swapped", "attributes"] = json.dumps({"color": "yellow"})
    out.at["swapped", "image_path"] = "y.jpg"
    log = [{"direction": "V2T", "value_source": "probe", "estimators_agree": True,
            "verdict": {"accepted": True}},
           {"direction": "T2V", "verdict": {"accepted": True}}]
    report = {"summary": {"by_status": {"repaired": 1, "escalated": 0}},
              "outcomes": {"swapped": {"final_status": "repaired", "log": log}}}
    return out.reset_index(), report


def test_image_is_scored_against_the_true_colour_not_the_written_one(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    processed.mkdir()
    # the image was swapped; the declared colour (blue) is the true one
    pd.DataFrame([{"row_id": "swapped", "field": "image_path", "old_value": "orig.jpg",
                   "new_value": "s.jpg"}]).to_csv(processed / "noise_audit_seed7.csv", index=False)
    noisy = pd.DataFrame([{"row_id": r, "product_id": r, "category": "chair",
                           "attributes": json.dumps({"color": c}), "image_path": i,
                           "noise_label": lab}
                          for r, c, i, lab in [("swapped", "blue", "s.jpg", "noisy"),
                                               ("yellow_chair", "yellow", "y.jpg", "clean")]])
    monkeypatch.setattr(RA.repair_mod, "run_repair_cycle", _fake_cycle_both)
    monkeypatch.setattr(RA, "_persist_full_run", lambda *a, **k: None)
    monkeypatch.setattr(RA, "DummyArbiter", lambda *a, **k: None)
    model = SimpleNamespace(feature_names=[], classes=[], mean=None, scale=None,
                            coef=None, intercept=None)
    cfg = {"data": {"processed_dir": "processed", "outputs_dir": "outputs"}, "noise": {"seed": 7}}
    full = RA.run_repair_ablations(noisy, None, None, None, {}, None, model, cfg,
                                   tmp_path, sample_size=None)["full"]
    assert full["t2v_total"] == 1
    assert full["t2v_accuracy"] == 0.0   # a yellow chair does not match the true blue
