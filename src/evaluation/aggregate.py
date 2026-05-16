"""Collect per-task ``results.json`` and produce a comparison table.

Layout expected on disk
-----------------------
    <finetune-output-dir>/
        cola/results.json
        sst2/results.json
        ...
        rte/results.json
        squad/results.json

We read each, look up the published BERT-base reference score in
``configs/sota_scores.yaml``, and emit:

    - ``<eval-output-dir>/summary.json``  (raw numbers + comparison)
    - ``<eval-output-dir>/summary.md``    (markdown table for papers)

Reference numbers come from Devlin et al., 2019 (Table 1, Table 2) plus the
HuggingFace ``bert-base-uncased`` model card. The deltas are signed (ours - SOTA),
positive means we exceeded the published number.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.utils.io import load_yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("aggregate")


GLUE_TASKS = ["cola", "sst2", "mrpc", "stsb", "qqp", "mnli", "qnli", "rte"]


def _read_results(path: Path) -> dict | None:
    if not path.exists():
        log.warning("missing %s", path)
        return None
    return json.loads(path.read_text())


def _score_or_nan(d: dict | None) -> float:
    if d is None:
        return float("nan")
    return float(d.get("primary_score", float("nan")))


def _compare(ours: float, sota: float, tol: float) -> str:
    if math.isnan(ours):
        return "missing"
    delta = ours - sota
    if abs(delta) <= tol:
        label = "OK"
    elif delta < 0:
        label = "BELOW"
    else:
        label = "ABOVE"
    return f"{label} ({delta:+.2f})"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--finetune-dir", required=True, help="Root dir of finetune outputs")
    p.add_argument("--sota-config", default="configs/sota_scores.yaml")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    sota = load_yaml(args.sota_config)
    finetune_root = Path(args.finetune_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    summary: dict = {"glue": {}, "squad": {}, "reference": sota}
    # GLUE results.json holds scores in [0,1]; sota_scores.yaml and the
    # tolerance config use percentage points. Compare in percentage points
    # so the markdown Δ matches the Ours/SOTA columns' units.
    per_task_tol = sota["tolerance"]["glue_per_task"]

    glue_scores: list[float] = []
    for task in GLUE_TASKS:
        r = _read_results(finetune_root / task / "results.json")
        ours = _score_or_nan(r)
        # MNLI dev split is reported as matched/mismatched; "mnli" -> matched.
        ref_key = "mnli_m" if task == "mnli" else task
        sota_score = sota["glue_dev"].get(ref_key, float("nan")) / 100.0
        cmp = _compare(ours * 100, sota_score * 100, per_task_tol)
        rows.append({"task": task, "metric": r.get("metric", "?") if r else "?",
                     "ours": ours, "sota": sota_score, "compare": cmp})
        summary["glue"][task] = {"ours": ours, "sota": sota_score, "compare": cmp,
                                  "all_metrics": r.get("all_metrics") if r else None}
        if not math.isnan(ours):
            glue_scores.append(ours)

        if task == "mnli" and r is not None and "mnli_mismatched" in r:
            mm = float(r["mnli_mismatched"].get("eval_mm_accuracy", float("nan")))
            mm_sota = sota["glue_dev"].get("mnli_mm", float("nan")) / 100.0
            cmp_mm = _compare(mm * 100, mm_sota * 100, per_task_tol)
            rows.append({"task": "mnli-mm", "metric": "accuracy",
                         "ours": mm, "sota": mm_sota, "compare": cmp_mm})
            summary["glue"]["mnli_mm"] = {"ours": mm, "sota": mm_sota, "compare": cmp_mm}

    avg_ours = sum(glue_scores) / len(glue_scores) if glue_scores else float("nan")
    ref_avg_scores = [sota["glue_dev"][k if k != "mnli" else "mnli_m"] for k in GLUE_TASKS]
    avg_sota = sum(ref_avg_scores) / len(ref_avg_scores) / 100.0
    summary["glue"]["average"] = {
        "ours": avg_ours, "sota": avg_sota,
        "compare": _compare(avg_ours * 100, avg_sota * 100,
                            sota["tolerance"]["glue_average"]),
    }

    r = _read_results(finetune_root / "squad" / "results.json")
    if r is not None:
        f1 = float(r["all_metrics"].get("f1", float("nan")))
        em = float(r["all_metrics"].get("exact_match", float("nan")))
        sota_f1 = sota["squad_v1_dev"]["f1"]
        sota_em = sota["squad_v1_dev"]["exact_match"]
        summary["squad"] = {
            "f1": f1, "exact_match": em,
            "sota_f1": sota_f1, "sota_em": sota_em,
            "f1_compare": _compare(f1, sota_f1, sota["tolerance"]["squad_f1"]),
            "em_compare": _compare(em, sota_em, sota["tolerance"]["squad_em"]),
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    md = ["# Baseline BERT-base reproduction\n",
          "Reference scores (SOTA column): Devlin et al., 2019 (Table 1/2) +",
          "HuggingFace `bert-base-uncased` model card.\n",
          "## GLUE (dev)\n",
          "| Task | Metric | Ours | SOTA | Δ |",
          "|---|---|---|---|---|"]
    for row in rows:
        md.append(f"| {row['task']} | {row['metric']} | {row['ours']*100:.2f} | "
                  f"{row['sota']*100:.2f} | {row['compare']} |")
    md.append(f"| **avg** | — | **{avg_ours*100:.2f}** | **{avg_sota*100:.2f}** | "
              f"{summary['glue']['average']['compare']} |")

    if summary["squad"]:
        s = summary["squad"]
        md.append("\n## SQuAD v1.1 (dev)\n")
        md.append("| Metric | Ours | SOTA | Δ |")
        md.append("|---|---|---|---|")
        md.append(f"| F1 | {s['f1']:.2f} | {s['sota_f1']:.2f} | {s['f1_compare']} |")
        md.append(f"| EM | {s['exact_match']:.2f} | {s['sota_em']:.2f} | {s['em_compare']} |")

    md.append("\n## Verdict\n")
    n_below = sum(1 for row in rows if row["compare"].startswith("BELOW"))
    if n_below == 0:
        md.append("All per-task scores are within tolerance of the published BERT-base numbers. ✅")
    else:
        noun = "task is" if n_below == 1 else "tasks are"
        md.append(f"{n_below} {noun} below tolerance vs. published BERT-base. ⚠️")
    (out_dir / "summary.md").write_text("\n".join(md))
    log.info("Wrote %s and summary.md", out_dir / "summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
