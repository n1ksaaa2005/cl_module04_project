
import csv
from pathlib import Path

from morph_compare import evaluate

ROOT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )
        writer.writeheader()
        writer.writerows(rows)


def apply_fallback(rows):
    pymorphy = {
        r["case_id"]: r
        for r in rows
        if r["tool"] == "pymorphy3"
    }

    improved = []
    audit = []

    for row in rows:
        result = dict(row)
        tool = row["tool"]

        result["original_raw_features"] = row["raw_features"]
        result["fallback_used"] = "NO"
        result["prediction_source"] = tool

        if tool in {"spacy", "mystem"}:
            result["tool"] = tool + "_fallback"

        backup = pymorphy.get(row["case_id"])

        if (
            tool in {"spacy", "mystem"}
            and "-" in row["target"]
            and not row["tool_error"]
            and row["raw_features"] == "TARGET_NOT_ALIGNED"
            and backup is not None
            and not backup["tool_error"]
            and backup["raw_features"] != "TARGET_NOT_ALIGNED"
            and backup["pred_lemma"]
            and backup["pred_upos"] not in {"", "X"}
        ):
            for field in [
                "pred_lemma",
                "pred_upos",
                "raw_features",
                "confidence",
                "alternatives"
            ]:
                result[field] = backup[field]

            result["fallback_used"] = "YES"
            result["prediction_source"] = "pymorphy3"

            audit.append({
                "case_id": row["case_id"],
                "tool": tool,
                "target": row["target"],
                "before_lemma": row["pred_lemma"],
                "before_upos": row["pred_upos"],
                "after_lemma": result["pred_lemma"],
                "after_upos": result["pred_upos"],
                "reason": "TARGET_NOT_ALIGNED",
                "fallback_source": "pymorphy3"
            })

        improved.append(result)

    return improved, audit


def main():
    gold = read_csv(
        ROOT / "data/student/gold_morphology.csv"
    )

    predictions = read_csv(
        ROOT / "outputs/tool_predictions.csv"
    )

    baseline_details, baseline_summary = evaluate(
        gold, predictions
    )

    improved, audit = apply_fallback(predictions)

    details, summary = evaluate(gold, improved)

    write_csv(
        ROOT / "outputs/improvement_predictions.csv",
        improved
    )

    write_csv(
        ROOT / "outputs/improvement_details.csv",
        details
    )

    write_csv(
        ROOT / "outputs/improvement_summary.csv",
        summary
    )

    if audit:
        write_csv(
            ROOT / "outputs/improvement_audit.csv",
            audit
        )

    print("BASELINE")

    for row in baseline_summary:
        print(
            row["tool"],
            "joint:", round(row["joint_accuracy"] * 100, 2),
            "alignment:", row["alignment_failures"]
        )

    print("\nIMPROVED")

    for row in summary:
        print(
            row["tool"],
            "joint:", round(row["joint_accuracy"] * 100, 2),
            "alignment:", row["alignment_failures"]
        )

    print("\nFALLBACK_ROWS:", len(audit))

    for row in audit:
        print(row)


if __name__ == "__main__":
    main()
