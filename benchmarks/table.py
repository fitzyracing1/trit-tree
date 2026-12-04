"""Print markdown tables from the result CSVs (pasted into the README)."""
import csv
import json

from common import RESULTS


def table(name, cols):
    with open(RESULTS / f"{name}.csv") as f:
        R = list(csv.DictReader(f))
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in R:
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


base = ["block", "seed_bits", "scale_bits", "stages", "searched", "bits_per_weight"]
print(table("mnist_sweep", base + ["acc_post", "acc_finetuned"]))
print()
print(table("charlm_sweep", base + ["ppl_post", "ppl_finetuned"]))
print()
print(json.dumps(json.loads((RESULTS / "extreme.json").read_text()), indent=1))
