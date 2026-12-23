# Experiment 3 worker, written by hqcnn-circuits-local.ipynb (section 9): runs the notebook's cells tagged
# "hqcnn-lib", then claims and trains jobs until none is left
import argparse, json
ap = argparse.ArgumentParser()
for a in ("--nb", "--jobs", "--out", "--claims", "--data", "--weights"):
    ap.add_argument(a, required=True)
a = ap.parse_args()
ns = {"__name__": "hqcnn_exp3_worker"}
for c in json.load(open(a.nb, encoding="utf-8"))["cells"]:
    if "hqcnn-lib" in c.get("metadata", {}).get("tags", []):
        exec("".join(c["source"]), ns)
ns["exp3_worker_main"](a.jobs, a.out, a.claims, a.data, a.weights)
