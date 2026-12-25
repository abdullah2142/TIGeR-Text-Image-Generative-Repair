"""Three routing experiments: perfect router, fair random router, gamma sweep.

They answer two questions the repair ablation cannot:

  1. Is TIGeR limited by *routing* (choosing the side at fault) or by the
     *values* it writes? `OracleArbiter` is told the injected fault, so whatever
     is still wrong in its run comes from the values.
  2. Does the learned router help, and does the gamma gate buy any safety? The
     ablation's random router ran behind gamma = 0.60, which stops about 95% of
     random draws, so it measured the gate rather than the router. Here the
     random and the learned router are compared with the gate off for both.

The gamma sweep runs twice. The table on the CALIBRATION split is for choosing
gamma; the table on the REPORT split is for reporting it. Choosing from the
report table would tune the system on its own test data.

Every run uses all rows of its split. Scoring lives here, not in
`repair_ablation`, because it also counts clean records that were changed and
leaves out colour writes whose true colour is unknown.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd

from tiger import arbiter as arbiter_mod
from tiger import repair as repair_mod
from tiger import text_views
from tiger.eval.repair_ablation import DummyArbiter, image_provenance, truth_from_audit

GAMMAS = (0.0, 0.4, 0.5, 0.6, 0.7, 0.8)
RANDOM_SEEDS = (42, 43, 44)
TEXT_FAULTS = {"mutate_text", "mixed"}
IMAGE_FAULTS = {"swap_image", "mixed"}


class OracleArbiter(arbiter_mod.ArbiterModel):
    """Routes each record by its injected fault, with full confidence.

    A mixed fault needs two repairs: the image first, then the text. A record is
    only routed again after its first repair was accepted, so the second time a
    mixed record arrives its image is already done and it is routed as E1.
    """

    def __init__(self, labels: dict[str, str]):
        super().__init__(arbiter_mod.FEATURES, arbiter_mod.CLASSES, [], [], [], [])
        self._labels = labels
        self._seen: set[str] = set()

    def proba_for(self, ev: dict) -> dict[str, float]:
        row_id = str(ev["row_id"])
        true_class = arbiter_mod.LABEL_TO_CLASS[self._labels[row_id]]
        if true_class == "E3" and row_id in self._seen:
            true_class = "E1"
        self._seen.add(row_id)
        return {c: float(c == true_class) for c in arbiter_mod.CLASSES}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion; stays sensible for small n."""
    if not n:
        return float("nan"), float("nan")
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def score_rows(report: dict, final_df: pd.DataFrame, noisy_df: pd.DataFrame,
               truth_attrs: dict, truth_image: dict) -> list[dict]:
    """One record per flagged row: what was written, and whether it was right.

    `color_ok` / `image_ok` are None when nothing was written, and `color_ok` is
    also None when the product's true colour is not recorded in the catalogue.
    """
    before = noisy_df.assign(row_id=noisy_df["row_id"].astype(str)).set_index("row_id")
    after = final_df.assign(row_id=final_df["row_id"].astype(str)).set_index("row_id")
    depicts = image_provenance(noisy_df, truth_attrs, truth_image)

    rows = []
    for rid, oc in report["outcomes"].items():
        label = str(before.at[rid, "noise_label"])
        row = {"row_id": rid, "label": label, "status": oc["final_status"],
               "color_written": False, "color_ok": None, "color_source": "",
               "image_written": False, "image_ok": None, "side_ok": None}
        if oc["final_status"] == "repaired":
            old_attrs = text_views.parse_attrs(before.at[rid, "attributes"])
            declared = str(old_attrs.get("color") or "")
            known = str(truth_attrs.get(rid, {}).get("color") or "")
            # When the injector set the colour, the declared one is the fault, not
            # the truth. If the field was empty before, the true colour is unknown.
            injected = "color" in truth_attrs.get(rid, {}) or label == "mixed"
            true_color = known if injected else declared
            text = [e for e in oc["log"] if e.get("direction") == "V2T"]
            image = [e for e in oc["log"] if e.get("direction") == "T2V"]
            if text:
                new_attrs = text_views.parse_attrs(after.at[rid, "attributes"])
                row["color_written"] = True
                row["color_source"] = "both agree" if text[-1].get("estimators_agree") else "probe only"
                if true_color:
                    row["color_ok"] = str(new_attrs.get("color", "")) == true_color
            if image:
                row["image_written"] = True
                installed = depicts.get(str(after.at[rid, "image_path"]))
                # same rule as repair_ablation: with no known colour, use the declared one
                row["image_ok"] = installed == (str(before.at[rid, "category"]), known or declared)
            row["side_ok"] = ((not text or label in TEXT_FAULTS)
                              and (not image or label in IMAGE_FAULTS))
        rows.append(row)
    return rows


def summarise(rows: list[dict]) -> dict:
    repaired = [r for r in rows if r["status"] == "repaired"]
    color = [r for r in repaired if r["color_ok"] is not None]
    image = [r for r in repaired if r["image_written"]]
    out = {
        "flagged": len(rows),
        "repaired": len(repaired),
        "to_human": sum(r["status"] in ("escalated", "unrepaired") for r in rows),
        "missing_image": sum(r["status"] == "acquire_image" for r in rows),
        "side_correct": sum(bool(r["side_ok"]) for r in repaired),
        "clean_changed": sum(r["label"] == "clean" for r in repaired),
        "color_written": sum(r["color_written"] for r in repaired),
        "color_scored": len(color),
        "color_correct": sum(bool(r["color_ok"]) for r in color),
        "image_written": len(image),
        "image_correct": sum(bool(r["image_ok"]) for r in image),
    }
    for source, key in (("both agree", "agree"), ("probe only", "probe_only")):
        part = [r for r in color if r["color_source"] == source]
        out[f"color_{key}_scored"] = len(part)
        out[f"color_{key}_correct"] = sum(bool(r["color_ok"]) for r in part)
    for name, k, n in (("side", out["side_correct"], out["repaired"]),
                       ("color", out["color_correct"], out["color_scored"]),
                       ("image", out["image_correct"], out["image_written"])):
        out[f"{name}_accuracy"] = k / n if n else float("nan")
        out[f"{name}_low"], out[f"{name}_high"] = wilson(k, n)
    return out


def run_split(noisy_df: pd.DataFrame, audit: pd.DataFrame, split: str, model, enc, schema, thr,
              loo_stats: dict, vcal, cfg: dict, root: Path, independent=None, fusion=None,
              gammas=GAMMAS, random_seeds=()) -> dict[str, dict]:
    """Gamma sweep on one split; with `random_seeds`, also the two router tests."""
    noisy_df = noisy_df.reset_index(drop=True)
    truth_attrs, truth_image = truth_from_audit(audit)
    configs = [(f"learned router, gamma={g:g}", model, g) for g in gammas]
    if random_seeds:
        labels = dict(zip(noisy_df["row_id"].astype(str), noisy_df["noise_label"].astype(str)))
        configs.append(("perfect router", OracleArbiter(labels), 0.0))
        configs += [(f"random router, gamma=0, seed={s}",
                     DummyArbiter(model.feature_names, model.classes, model.mean, model.scale,
                                  model.coef, model.intercept, seed=s), 0.0)
                    for s in random_seeds]

    results = {}
    for i, (name, router, gamma) in enumerate(configs, 1):
        print(f"[{split}] {i}/{len(configs)}: {name}", flush=True)
        run_cfg = copy.deepcopy(cfg)
        run_cfg.setdefault("arbiter", {})["gamma"] = gamma
        final_df, report = repair_mod.run_repair_cycle(
            noisy_df, enc, schema, thr, loo_stats, vcal, router, run_cfg, root,
            max_passes=2, independent=independent, fusion=fusion)
        rows = score_rows(report, final_df, noisy_df, truth_attrs, truth_image)
        results[name] = {"split": split, "gamma": gamma, **summarise(rows), "rows": rows}
    return results


def to_frame(results: dict[str, dict]) -> pd.DataFrame:
    return pd.DataFrame([{"configuration": name, **{k: v for k, v in r.items() if k != "rows"}}
                         for name, r in results.items()])


def format_table(results: dict[str, dict], title: str) -> str:
    def cell(r, name, k, n):
        if not r[n]:
            return "n/a"
        return (f"{r[k]}/{r[n]} = {r[name + '_accuracy']:.0%} "
                f"[{r[name + '_low']:.0%}-{r[name + '_high']:.0%}]")

    head = (f"{'configuration':<34s}{'repaired':>9s}{'to human':>9s}{'clean chg':>10s}  "
            f"{'right side':<26s}{'colour correct':<26s}{'image correct':<26s}")
    lines = ["", title, "=" * len(head), head, "-" * len(head)]
    for name, r in results.items():
        lines.append(f"{name:<34s}{r['repaired']:>9d}{r['to_human']:>9d}{r['clean_changed']:>10d}  "
                     f"{cell(r, 'side', 'side_correct', 'repaired'):<26s}"
                     f"{cell(r, 'color', 'color_correct', 'color_scored'):<26s}"
                     f"{cell(r, 'image', 'image_correct', 'image_written'):<26s}")
    return "\n".join(lines)
