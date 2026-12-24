"""End-to-end repair ablation (roadmap 5.1).

This runs the full repair cycle under different configurations to prove the
necessity of the repair-side components (Arbiter, VLM Judge, Generative Fallback, Gamma Gate).

By default it runs on every row of the noisy split. Pass a sample size to run a
quick check on that many corrupted rows plus twice as many clean ones.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import random

import pandas as pd
import numpy as np

from tiger import arbiter as arbiter_mod
from tiger import text_views
from tiger import repair as repair_mod
from tiger import verify as verify_mod
from tiger import sieve as sieve_mod
from tiger.encoders import ClipEncoder
from tiger.schema import Schema


ATTR_FIELDS = ("color", "material", "pattern")


def truth_from_audit(audit: pd.DataFrame) -> tuple[dict, dict]:
    """Noise audit -> (row_id -> {field: correct value}, row_id -> original image).

    A5: the caller previously keyed on `field == "color"` alone, so material and
    pattern patches were committed but never scored. Handles the compound
    `image_path+color` key mixed_swap_color writes as "{image}|{colour}".
    `field == "title"` is ignored on purpose: title_contradiction leaves the
    attributes correct, so there is no attribute value to restore.
    """
    truth_attrs: dict[str, dict[str, str]] = {}
    truth_image: dict[str, str] = {}
    if audit is None or getattr(audit, "empty", True):
        return truth_attrs, truth_image
    for _, r in audit.iterrows():
        rid, fld = str(r["row_id"]), str(r.get("field", ""))
        raw = r.get("old_value", "")
        old = "" if raw is None or (isinstance(raw, float) and pd.isna(raw)) else str(raw)
        if fld in ATTR_FIELDS:
            truth_attrs.setdefault(rid, {})[fld] = old
        elif fld == "image_path":
            truth_image[rid] = old
        elif fld == "image_path+color":
            img, _, col = old.partition("|")
            truth_image[rid] = img
            if col:
                truth_attrs.setdefault(rid, {})["color"] = col
    return truth_attrs, truth_image


def image_provenance(noisy_df: pd.DataFrame, truth_attrs: dict, truth_image: dict) -> dict:
    """image path -> (category, colour) of the product that image actually depicts.

    A row's own image depicts it, unless the injector overwrote that path, in
    which case the audit's old_value names the image that does.

    Exists because A5's proposed T2V metric -- "did the swap return the
    originally correct product's image?" -- is unachievable by construction.
    noise.swap_image COPIES a donor path over the row's own (noise.py:158-178),
    leaving the row's true original referenced by no row, and CandidatePool holds
    in-use paths only (solver.py:135-141), so the original is absent from the
    pool by design: the F14 held-out protocol. Scoring recovery of it would
    report 0% forever. The measurable question is whether the installed image
    depicts something matching the row's true text.
    """
    depicts: dict[str, tuple[str, str]] = {}
    for _, r in noisy_df.iterrows():
        rid = str(r["row_id"])
        own = truth_image.get(rid) or str(r.get("image_path", ""))
        if not own:
            continue
        attrs = text_views.parse_attrs(r.get("attributes", {}))
        true_color = truth_attrs.get(rid, {}).get("color") or str(attrs.get("color", ""))
        depicts[own] = (str(r.get("category", "")), str(true_color))
    return depicts


def written_fields(before_attrs, after_attrs) -> set[str]:
    """Attribute fields whose value differs between the noisy row and the final row.

    Restoration accuracy is scored only over these. A row repaired by an image
    swap alone wrote no attribute: its declared colour is the one the injector
    left, so counting it would score a repair that was never made. The ABO
    seed-7 run had 7 such rows in the colour denominator (41/79 instead of
    41/72). A V2T patch always changes the value it writes (the Solver skips
    no-op patches), so a changed field is exactly a written field.
    """
    b, a = text_views.parse_attrs(before_attrs), text_views.parse_attrs(after_attrs)
    return {f for f in set(a) | set(b) if str(a.get(f, "")) != str(b.get(f, ""))}


class DummyArbiter(arbiter_mod.ArbiterModel):
    """Routes at random: the "no trained classifier" baseline.

    Two defects made the original neither random nor reproducible (A3, A3b):

      - it emitted an "E4" key. E4 is not a predicted class -- it is the state
        the gamma gate assigns (arbiter.CLASSES is E1/E2/E3/CLEAN). When E4 won
        the argmax, route() matched neither CLEAN nor E1, fell through to the
        final return, and was relabelled E3/BOTH. Those routes were not random,
        they were systematically pushed toward image swaps.
      - it hardcoded "CLEAN": 0.0, so the baseline could never dismiss a row.
        A router that cannot choose one of the four available outcomes is not a
        uniform baseline over the outcome space.
      - it drew from the global `random` module with no seed, so the row changed
        between runs and could not be reproduced for the paper.

    Now: a Dirichlet-flat draw over the four real classes from an instance-owned
    RNG, seeded from config so the seed travels with the run.
    """

    def __init__(self, *args, seed: int = 42, **kwargs):
        super().__init__(*args, **kwargs)
        self._rng = random.Random(seed)
        self.training_meta = dict(self.training_meta or {})
        self.training_meta["dummy_arbiter_seed"] = seed

    def predict_proba(self, x: np.ndarray) -> dict[str, float]:
        draws = [self._rng.random() for _ in arbiter_mod.CLASSES]
        total = sum(draws) or 1.0
        return {c: d / total for c, d in zip(arbiter_mod.CLASSES, draws)}

    def to_json(self) -> str:
        # ArbiterModel.to_json serialises self.__dict__, which here holds a
        # random.Random. A baseline router is never a persisted artifact, so
        # fail loudly rather than emit something that cannot be loaded back.
        raise NotImplementedError(
            "DummyArbiter is an evaluation baseline and is not serialisable; "
            "persist the trained ArbiterModel instead."
        )


def _persist_full_run(final_df: pd.DataFrame, report: dict, cfg: dict, root: Path) -> None:
    """Write the Full System run's per-row frame and outcome log to disk (D10).

    The ablation is the only place that knows which of the five configurations
    is the real system, and it is the only command the corrected notebooks run
    -- so without this, a full pipeline run leaves behind counts and no
    per-row record at all. Filenames match the `repair` subcommand's.
    """
    seed = cfg.get("noise", {}).get("seed", 7)
    processed = root / cfg["data"]["processed_dir"]
    outputs = root / cfg["data"]["outputs_dir"]
    processed.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    frame = processed / f"repaired_report_seed{seed}.parquet"
    log = outputs / f"repair_report_seed{seed}.json"
    final_df.to_parquet(frame, index=False)
    log.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print(f"  wrote {frame.name} and {log.name} (Full System, per-row)")


def run_repair_ablations(noisy_df: pd.DataFrame, enc: ClipEncoder, schema: Schema,
                         thr: sieve_mod.SieveThresholds, loo_stats: dict,
                         vcal: verify_mod.VerifyCalibration, trained_model: arbiter_mod.ArbiterModel,
                         cfg: dict, root: Path, generator=None, independent=None,
                         vlm_judge=None, sample_size: int | None = 20,
                         fusion=None) -> dict:
    """Repair-side ablations.

    `independent` is the encoder-family cross-check (SigLIP by default);
    `vlm_judge` is a multimodal LLM judge (Gemini). They are separate
    parameters because they answer different questions and, when both are
    supplied, get separate ablation rows.

    E13: these used to be one parameter named `vlm_judge` into which the CLI
    passed whichever verifier it had built. Both notebooks run `--independent`,
    so every committed "No VLM Judge" row actually ablated SigLIP and no VLM was
    involved in any reported number. The row is now named for what it ablates.
    """
    
    # 1. With no sample size, use every row. This used to keep the 2:1 cap on
    #    clean rows even for a full run, which left 549 clean ABO rows out.
    #    A sample takes corrupted rows plus twice as many clean ones, because a
    #    plain random sample is mostly clean rows.
    if sample_size is None:
        noisy_sample = noisy_df.reset_index(drop=True)
        print(f"  Using all {len(noisy_sample)} rows")
    elif "noise_label" in noisy_df.columns:
        noisy_rows = noisy_df[noisy_df["noise_label"] != "clean"]
        clean_rows = noisy_df[noisy_df["noise_label"] == "clean"]
        
        # Take up to sample_size corrupted rows
        n_noisy = min(sample_size, len(noisy_rows))
        sampled_noisy = noisy_rows.sample(n=n_noisy, random_state=42)
        
        # Pad with clean rows so the Sieve has context (clean neighbours)
        # We need roughly 2x clean rows as noisy for realistic detection
        n_clean = min(n_noisy * 2, len(clean_rows))
        sampled_clean = clean_rows.sample(n=n_clean, random_state=42)
        
        noisy_sample = pd.concat([sampled_noisy, sampled_clean], ignore_index=True)
        print(f"  Sampled {n_noisy} corrupted + {n_clean} clean = {len(noisy_sample)} total rows")
    else:
        noisy_sample = noisy_df.sample(n=min(sample_size * 3, len(noisy_df)), random_state=42).reset_index(drop=True)
        print(f"  Sampled {len(noisy_sample)} rows (no noise_label column found)")
    
    # Build ground-truth lookup from the noise audit log
    seed = cfg.get("noise", {}).get("seed", 7)
    audit_path = root / cfg["data"]["processed_dir"] / f"noise_audit_seed{seed}.csv"
    if not audit_path.exists():
        # Try alternate naming convention
        audit_path = root / cfg["data"]["processed_dir"] / f"noise_audit_report_seed{seed}.csv"
    audit = pd.read_csv(audit_path) if audit_path.exists() else pd.DataFrame()
    truth_attrs, truth_image = truth_from_audit(audit)
    # colour-only view, retained so the existing CSV schema keeps working
    truth_color = {rid: v["color"] for rid, v in truth_attrs.items() if "color" in v}
    depicts = image_provenance(noisy_df, truth_attrs, truth_image)
    # each row's attributes before repair, to tell which fields a repair wrote
    attrs_before = (noisy_df.assign(row_id=noisy_df["row_id"].astype(str))
                    .drop_duplicates("row_id").set_index("row_id")["attributes"])

    def _evaluate_run(report: dict, final_df: pd.DataFrame,
                      config_name: str = "") -> tuple[dict, list[dict]]:
        """Aggregate metrics plus one diagnostic row per scored V2T repair.

        The per-case rows carry both estimator candidates and whether each would
        have been correct, so operator error can be attributed to the pixel path
        or the CLIP path independently of routing accuracy.
        """
        v2t_correct = v2t_total = 0
        cases: list[dict] = []
        after = final_df.set_index("row_id")
        by_status = report["summary"].get("by_status", {})
        repaired_c = by_status.get("repaired", 0)
        escalated_c = by_status.get("escalated", 0)
        # E8: total_attempted previously only summed these two, so a run where
        # dismissed/acquire_image/unrepaired rows exist would silently under-
        # report the true total -- the table then presented two columns as
        # exhaustive when they were not.
        dismissed_c = by_status.get("dismissed", 0)
        acquire_c = by_status.get("acquire_image", 0)
        unrepaired_c = by_status.get("unrepaired", 0)

        def _cell(rid: str, col: str):
            v = after.at[rid, col]
            return v.iloc[0] if isinstance(v, pd.Series) else v

        def _attrs_of(rid: str) -> dict:
            return text_views.parse_attrs(_cell(rid, "attributes"))

        def _written(rid: str) -> set[str]:
            return written_fields(attrs_before.get(rid), _cell(rid, "attributes"))

        for rid, oc in report["outcomes"].items():
            if oc["final_status"] == "repaired" and rid in truth_color:
                if "color" not in _written(rid):
                    continue  # no colour was written (e.g. an image-only repair)
                import json as _json
                attrs_str = _cell(rid, "attributes")
                new_color = str(_json.loads(attrs_str).get("color", ""))
                truth = truth_color[rid]
                ok = int(new_color == truth)
                v2t_total += 1
                v2t_correct += ok

                # the last V2T attempt carries the estimator attribution
                v2t_logs = [e for e in (oc.get("log") or []) if e.get("direction") == "V2T"]
                d = v2t_logs[-1] if v2t_logs else {}
                pv, bv = str(d.get("pixel_value") or ""), str(d.get("probe_value") or "")
                cases.append({
                    "config": config_name,
                    "row_id": rid,
                    "true_color": truth,
                    "written_color": new_color,
                    "correct": ok,
                    "value_source": d.get("value_source", ""),
                    "pixel_value": pv,
                    "pixel_conf": d.get("pixel_conf"),
                    "pixel_region": d.get("pixel_region", ""),
                    "pixel_declined": d.get("pixel_declined", False),
                    "probe_value": bv,
                    "estimators_agree": d.get("estimators_agree"),
                    # counterfactuals: would each estimator alone have been right?
                    "pixel_correct": (int(pv == truth) if pv else None),
                    "probe_correct": (int(bv == truth) if bv else None),
                })
            elif oc["final_status"] == "escalated" and rid in truth_color:
                # B6: a genuine estimator disagreement escalates instead of
                # committing -- nothing was written, so `correct`/`written_color`
                # are None, but this is exactly the row this report exists to
                # explain. Without this branch, B6 silently empties every
                # "disagree" case out of the report that is supposed to
                # attribute pixel-vs-probe error, since disagreements no
                # longer reach the "repaired" branch above at all.
                d = next((e for e in (oc.get("log") or []) if e.get("estimators_agree") is False), None)
                if d is None:
                    continue
                truth = truth_color[rid]
                pv, bv = str(d.get("pixel_value") or ""), str(d.get("probe_value") or "")
                cases.append({
                    "config": config_name,
                    "row_id": rid,
                    "true_color": truth,
                    "written_color": None,
                    "correct": None,
                    "value_source": d.get("value_source", ""),
                    "pixel_value": pv,
                    "pixel_conf": d.get("pixel_conf"),
                    "pixel_region": d.get("pixel_region", ""),
                    "pixel_declined": d.get("pixel_declined", False),
                    "probe_value": bv,
                    "estimators_agree": d.get("estimators_agree"),
                    "pixel_correct": (int(pv == truth) if pv else None),
                    "probe_correct": (int(bv == truth) if bv else None),
                })

        # ---- attribute restoration across every audited field (A5) ----
        # scored only for fields the repair wrote, like colour accuracy above
        per_field: dict[str, dict[str, int]] = {}
        for rid, oc in report["outcomes"].items():
            if oc["final_status"] != "repaired" or rid not in truth_attrs:
                continue
            got, written = _attrs_of(rid), _written(rid)
            for fld, truth in truth_attrs[rid].items():
                if fld not in written:
                    continue
                b = per_field.setdefault(fld, {"correct": 0, "n": 0})
                b["n"] += 1
                b["correct"] += int(str(got.get(fld, "")) == str(truth))
        attr_n = sum(b["n"] for b in per_field.values())
        attr_k = sum(b["correct"] for b in per_field.values())

        # ---- image restoration (A5); see image_provenance for the metric ----
        t2v_k = t2v_n = 0
        for rid, oc in report["outcomes"].items():
            if oc["final_status"] != "repaired":
                continue
            if not any(e.get("direction") == "T2V" for e in (oc.get("log") or [])):
                continue
            t2v_n += 1
            installed = depicts.get(str(_cell(rid, "image_path")))
            if installed is None:
                continue  # synthesised image: depicts no catalogue product
            # the row's true colour, read as image_provenance reads it: from the
            # audit, else the colour declared BEFORE repair. The repaired colour
            # would let an image that matches a wrongly written colour score as
            # correct.
            want_col = str(truth_attrs.get(rid, {}).get("color")
                           or text_views.parse_attrs(attrs_before.get(rid)).get("color", ""))
            t2v_k += int(installed == (str(_cell(rid, "category")), want_col))

        # ---- D4: direct evidence the two-pass re-entry loop actually ran ----
        # passes_used alone is ambiguous (a row can reach pass 2 by being
        # re-flagged for an unrelated reason); a row whose log contains BOTH
        # a T2V and a V2T entry is unambiguous -- it got both repair types
        # across passes, which is exactly what D4 was built to make possible.
        passes_used_distribution: dict[int, int] = {}
        both_directions_rows = 0
        for oc in report["outcomes"].values():
            pu = int(oc.get("passes_used", 0) or 0)
            passes_used_distribution[pu] = passes_used_distribution.get(pu, 0) + 1
            directions = {e.get("direction") for e in (oc.get("log") or []) if e.get("direction")}
            if "T2V" in directions and "V2T" in directions:
                both_directions_rows += 1

        return {
            "total_attempted": repaired_c + escalated_c,
            "repaired": repaired_c,
            "escalated": escalated_c,
            "dismissed": dismissed_c,
            "acquire_image": acquire_c,
            "passes_used_distribution": passes_used_distribution,
            "multi_pass_rows": sum(v for k, v in passes_used_distribution.items() if k >= 2),
            "both_directions_rows": both_directions_rows,
            "unrepaired": unrepaired_c,
            # sum of every status -- the honest total (E8); should equal
            # total_attempted only when dismissed/acquire_image/unrepaired are 0
            "total_all_statuses": repaired_c + escalated_c + dismissed_c + acquire_c + unrepaired_c,
            # colour-only view, retained for existing CSV consumers
            "color_accuracy": (v2t_correct / max(1, v2t_total)),
            "v2t_total": v2t_total,
            # A5: every audited attribute field, N reported per metric
            "attr_accuracy": (attr_k / attr_n) if attr_n else float("nan"),
            "attr_total": attr_n,
            "attr_by_field": {k: {**v, "accuracy": (v["correct"] / v["n"]) if v["n"] else float("nan")}
                              for k, v in sorted(per_field.items())},
            # A5: image repairs, previously not scored at all
            "t2v_accuracy": (t2v_k / t2v_n) if t2v_n else float("nan"),
            "t2v_total": t2v_n,
        }, cases

    results = {}
    v2t_cases: list[dict] = []
    sample_str = "the full dataset" if sample_size is None else f"a {sample_size}-item sample"
    print(f"\nRunning repair ablations on {sample_str}...")

    # Config 1: Full System
    print("1/5: Running 'Full System'...")
    cfg_full = copy.deepcopy(cfg)
    rep_full, rep_full_report = repair_mod.run_repair_cycle(
        noisy_sample, enc, schema, thr, loo_stats, vcal, trained_model, cfg_full, root,
        max_passes=2, independent=independent, generator=generator, fusion=fusion)
    results["full"], _c = _evaluate_run(rep_full_report, rep_full, "full")
    v2t_cases += _c

    # D10: persist the Full System run's per-row frame and outcome log. The
    # ablation summarises them and then dropped them, which is why nothing
    # downstream could rebuild the qualitative grid: the summary keeps counts
    # and estimator diagnostics, not image paths or per-row repair actions.
    # Same filenames the `repair` subcommand writes, so a consumer does not
    # care which command produced them.
    _persist_full_run(rep_full, rep_full_report, cfg, root)

    # Config 2: No Arbiter (Random Routing)
    print("2/5: Running 'No Arbiter (Random Routing)'...")
    cfg_no_arbiter = copy.deepcopy(cfg)
    dummy_model = DummyArbiter(
        feature_names=trained_model.feature_names, classes=trained_model.classes,
        mean=trained_model.mean, scale=trained_model.scale, coef=trained_model.coef,
        intercept=trained_model.intercept,
        seed=int(cfg_no_arbiter.get("eval", {}).get("random_baseline_seed", 42)),
    )
    rep_no_arb, rep_no_arb_report = repair_mod.run_repair_cycle(
        noisy_sample, enc, schema, thr, loo_stats, vcal, dummy_model, cfg_no_arbiter, root,
        max_passes=2, independent=independent, generator=generator, fusion=fusion)
    results["no_arbiter"], _c = _evaluate_run(rep_no_arb_report, rep_no_arb, "no_arbiter")
    v2t_cases += _c

    # Config 3: No Independent Verifier
    print("3/5: Running 'No Independent Verifier'...")
    rep_no_iv, rep_no_iv_report = repair_mod.run_repair_cycle(
        noisy_sample, enc, schema, thr, loo_stats, vcal, trained_model, cfg_full, root,
        max_passes=2, independent=None, generator=generator, fusion=fusion)
    results["no_independent"], _c = _evaluate_run(rep_no_iv_report, rep_no_iv, "no_independent")
    v2t_cases += _c

    # Config 4: No Generative Fallback
    print("4/5: Running 'No Generative Fallback'...")
    rep_no_gen, rep_no_gen_report = repair_mod.run_repair_cycle(
        noisy_sample, enc, schema, thr, loo_stats, vcal, trained_model, cfg_full, root,
        max_passes=2, independent=independent, generator=None, fusion=fusion)
    results["no_gen"], _c = _evaluate_run(rep_no_gen_report, rep_no_gen, "no_gen")
    v2t_cases += _c

    # Config 5: No Gamma Gate (Set gamma threshold to 0.0 so everything passes)
    #
    # arbiter.route() reads cfg["arbiter"]["gamma"] (tiger/arbiter.py:197). This
    # previously wrote cfg["fusion"]["gamma"], a key nothing reads and which does
    # not exist in configs/tiger.yaml, so the ablation ran the identical
    # configuration as Full System -- which is why the two rows matched exactly.
    print("5/5: Running 'No Gamma Gate (Accept All Routes)'...")
    cfg_no_gamma = copy.deepcopy(cfg)
    cfg_no_gamma.setdefault("arbiter", {})["gamma"] = 0.0
    rep_no_gamma, rep_no_gamma_report = repair_mod.run_repair_cycle(
        noisy_sample, enc, schema, thr, loo_stats, vcal, trained_model, cfg_no_gamma, root,
        max_passes=2, independent=independent, generator=generator, fusion=fusion)
    results["no_gamma"], _c = _evaluate_run(rep_no_gamma_report, rep_no_gamma, "no_gamma")
    v2t_cases += _c

    # Config 6: VLM Judge instead of the encoder cross-check (D16/D17).
    # Runs only when one is supplied. The encoder verifier cannot reject a T2V
    # swap on similarity grounds -- the candidate was selected to win exactly
    # that comparison -- so the question of whether an identity-aware judge can
    # is a different question, and it gets its own row rather than replacing
    # the reported configuration. Expect this row to be slow: the judge is
    # rate-limited, one API call per repair (LRU-cached).
    if vlm_judge is not None:
        print("6/6: Running 'VLM Judge (identity-aware)'...")
        rep_vlm, rep_vlm_report = repair_mod.run_repair_cycle(
            noisy_sample, enc, schema, thr, loo_stats, vcal, trained_model,
            copy.deepcopy(cfg), root, max_passes=2, independent=vlm_judge,
            generator=generator, fusion=fusion)
        results["vlm_judge"], _c = _evaluate_run(rep_vlm_report, rep_vlm, "vlm_judge")
        v2t_cases += _c

    results["_v2t_cases"] = v2t_cases
    return results


def format_repair_ablations(results: dict) -> str:
    lines = []
    lines.append("")
    lines.append("🛠️ Repair-Side Ablation Study: Component Impact")
    lines.append("=" * 75)
    lines.append("")
    lines.append(f"{'Configuration':<25s} | {'Repaired':<8s} | {'Escalated':<10s} | "
                 f"{'Attr restored':<16s} | {'Image restored':<16s}")
    lines.append("-" * 95)

    friendly_names = {
        "full": "Full System",
        "no_arbiter": "No Arbiter (Random)",
        "no_independent": "No Independent Verifier",
        "vlm_judge": "VLM Judge (identity-aware)",
        "no_gen": "No Generative Fallback",
        "no_gamma": "No Gamma Gate (γ=0)",
    }
    
    order = ["no_arbiter", "no_independent", "no_gen", "no_gamma", "vlm_judge", "full"]

    for name in order:
        if name not in results:
            continue
        r = results[name]
        label = friendly_names.get(name, name)
        def _cell(acc_key, n_key):
            n = r.get(n_key) or 0
            return f"{r[acc_key]:.1%} (n={n})" if n else "n/a"
        lines.append(f"{label:<25s} | {r['repaired']:<8d} | {r['escalated']:<10d} | "
                     f"{_cell('attr_accuracy', 'attr_total'):<16s} | "
                     f"{_cell('t2v_accuracy', 't2v_total'):<16s}")

    if "full" in results and results["full"].get("attr_by_field"):
        lines.append("")
        lines.append("Full System, attribute restoration by field:")
        for fld, b in results["full"]["attr_by_field"].items():
            lines.append(f"  {fld:<10s} {b['accuracy']:.1%}  ({b['correct']}/{b['n']})")
        lines.append("  Image repairs are scored separately: a T2V swap counts as restored")
        lines.append("  when the installed image depicts a product matching this row's true")
        lines.append("  category and colour. The row's own original is held out of the")
        lines.append("  candidate pool by design (F14), so recovering it is not the target.")

    if "full" in results and "passes_used_distribution" in results["full"]:
        r = results["full"]
        dist = r["passes_used_distribution"]
        multi = r.get("multi_pass_rows", 0)
        both = r.get("both_directions_rows", 0)
        lines.append("")
        lines.append("D4 check -- did any row actually get a second pass?")
        lines.append(f"  passes_used distribution (Full System): {dict(sorted(dist.items()))}")
        lines.append(f"  rows that reached pass 2+: {multi}")
        lines.append(f"  rows that got BOTH a T2V and a V2T repair (the direct signature "
                     f"of D4 working): {both}")
        lines.append("  Non-zero on both lines means the two-pass re-diagnosis loop fired on "
                     "real rows, not just in the unit tests." if multi and both else
                     "  Zero here does not mean D4 is broken -- it means no row in this sample "
                     "needed both an image and a text fix this run.")

    lines.append("")
    lines.append("Key Takeaways:")
    if "full" in results and "no_arbiter" in results:
        delta_acc = results["full"]["color_accuracy"] - results["no_arbiter"]["color_accuracy"]
        lines.append(f"  • Trained Arbiter vs Random: {delta_acc:+.1%} restoration accuracy")
    if "full" in results and "no_gamma" in results:
        delta_esc = results["no_gamma"]["escalated"] - results["full"]["escalated"]
        lines.append(f"  • Gamma Gate: Safely escalated {delta_esc} uncertain cases instead of forcing bad repairs")
    if "full" in results and "no_independent" in results:
        delta_acc = results["full"]["color_accuracy"] - results["no_independent"]["color_accuracy"]
        lines.append(f"  • Independent verifier (second encoder family): "
                     f"{delta_acc:+.1%} restoration accuracy")
    if "vlm_judge" in results and "full" in results:
        d_acc = results["vlm_judge"]["color_accuracy"] - results["full"]["color_accuracy"]
        d_rep = results["vlm_judge"]["repaired"] - results["full"]["repaired"]
        lines.append(f"  • VLM judge vs second encoder: {d_acc:+.1%} restoration accuracy, "
                     f"{d_rep:+d} repairs (it rejects what the encoder cannot -- D16/D17)")
    if "full" in results and "no_gen" in results:
        delta_rep = results["full"]["repaired"] - results["no_gen"]["repaired"]
        lines.append(f"  • Generative Fallback: Successfully repaired {delta_rep} products that would otherwise be dead ends")

    return "\n".join(lines)


def save_v2t_diagnostics_csv(results: dict, out_path: str | Path) -> None:
    """Write one row per scored V2T repair with full estimator attribution."""
    cases = results.get("_v2t_cases") or []
    if cases:
        pd.DataFrame(cases).to_csv(out_path, index=False)


def format_v2t_diagnostics(results: dict, config: str = "full") -> str:
    """Decompose V2T restoration error into pixel-path vs CLIP-path error.

    Restoration accuracy alone cannot distinguish 'the Arbiter routed the wrong
    field' from 'the operator wrote the wrong value'. This reports, for the rows
    that were actually repaired, how often each estimator would have been right
    on its own -- which determines whether effort belongs in colours.py or in
    the encoder.
    """
    cases = [c for c in (results.get("_v2t_cases") or []) if c.get("config") == config]
    L = ["", f"🔬 V2T Estimator Attribution  (config: {config})", "=" * 75]
    if not cases:
        L.append("  no scored V2T cases -- nothing to attribute.")
        return "\n".join(L)

    n = len(cases)  # committed + B6-escalated-disagreement rows, i.e. every V2T attempt
    committed = [c for c in cases if c["correct"] is not None]

    def pct(k, d):
        return f"{(k / d):.1%}" if d else "n/a"

    used = sum(c["correct"] for c in committed)
    L.append(f"  V2T attempts (committed + escalated) : {n}")
    L.append(f"  accuracy as shipped (committed only) : {pct(used, len(committed))}  ({used}/{len(committed)})")
    L.append("")

    # Which path supplied the written value, and how each did (committed only).
    L.append("  by path actually taken:")
    for src in ("pixel", "probe"):
        sub = [c for c in committed if c["value_source"] == src]
        if sub:
            k = sum(c["correct"] for c in sub)
            L.append(f"    {src:<6s} supplied {len(sub):>3d} values -> {pct(k, len(sub))} correct  ({k}/{len(sub)})")
    L.append("")

    # Counterfactual: how would each estimator have done across every attempt,
    # committed or escalated -- this is why escalated rows are scored too.
    L.append("  counterfactual (every attempt, one estimator throughout):")
    for key, label in (("pixel_correct", "always pixel"), ("probe_correct", "always probe")):
        sub = [c for c in cases if c.get(key) is not None]
        if sub:
            k = sum(c[key] for c in sub)
            L.append(f"    {label:<14s}: {pct(k, len(sub))}  ({k}/{len(sub)} scorable)")
    oracle = sum(int(bool(c.get("pixel_correct")) or bool(c.get("probe_correct"))) for c in cases)
    L.append(f"    {'either right':<14s}: {pct(oracle, n)}  ({oracle}/{n})  <- ceiling for any selection rule")
    L.append("")

    # Agreement gate (B6): live in this run, not hypothetical -- disagreement
    # rows below were actually escalated, not committed, so they carry no
    # "correct" (nothing was written); what they carry is which estimator
    # *would* have been right, which is the actual case for building anything
    # smarter than blanket escalation on disagreement.
    agree = [c for c in cases if c.get("estimators_agree") is True]
    disagree = [c for c in cases if c.get("estimators_agree") is False]
    L.append("  agreement gate (B6, live in this run):")
    if agree:
        k = sum(c["correct"] for c in agree)
        L.append(f"    agree    : {len(agree):>3d} rows ({len(agree)/n:.0%} coverage) -> {pct(k, len(agree))} correct (committed)")
    if disagree:
        pk = sum(int(bool(c.get("pixel_correct"))) for c in disagree)
        bk = sum(int(bool(c.get("probe_correct"))) for c in disagree)
        L.append(f"    disagree : {len(disagree):>3d} rows ({len(disagree)/n:.0%} coverage) -> escalated, nothing committed")
        L.append(f"               had one side been trusted anyway: pixel right {pct(pk, len(disagree))}, probe right {pct(bk, len(disagree))}")
    L.append("")
    L.append("  Reading: if 'agree' accuracy is high and disagree rows show pixel or probe")
    L.append("  systematically more often right, a smarter tie-break (not blanket escalation)")
    L.append("  could recover some of the coverage B6 currently trades away. If neither side")
    L.append("  is systematically better, blanket escalation is already the right call.")
    return "\n".join(L)


def save_repair_ablations_csv(results: dict, out_path: str | Path) -> None:
    rows = []
    friendly_names = {
        "full": "Full System",
        "no_arbiter": "No Arbiter (Random)",
        "no_independent": "No Independent Verifier",
        "vlm_judge": "VLM Judge (identity-aware)",
        "no_gen": "No Generative Fallback",
        "no_gamma": "No Gamma Gate (gamma=0)",
    }
    order = ["no_arbiter", "no_independent", "no_gen", "no_gamma", "vlm_judge", "full"]
    for name in order:
        if name in results:
            r = results[name]
            rows.append({
                "Configuration": friendly_names.get(name, name),
                "Repaired": r["repaired"],
                "Escalated": r["escalated"],
                "Dismissed": r.get("dismissed", 0),
                "Acquire Image": r.get("acquire_image", 0),
                "Unrepaired": r.get("unrepaired", 0),
                "Total Attempted": r["total_attempted"],
                "Total (All Statuses)": r.get("total_all_statuses", r["total_attempted"]),
                "Color Accuracy": r["color_accuracy"],
                "V2T Cases": r["v2t_total"],
                "Attr Accuracy": r.get("attr_accuracy"),
                "Attr Cases": r.get("attr_total"),
                "T2V Accuracy": r.get("t2v_accuracy"),
                "T2V Cases": r.get("t2v_total"),
            })
            for fld, b in (r.get("attr_by_field") or {}).items():
                rows[-1][f"Attr Accuracy ({fld})"] = b["accuracy"]
                rows[-1][f"Attr Cases ({fld})"] = b["n"]
    if rows:
        pd.DataFrame(rows).to_csv(out_path, index=False)
