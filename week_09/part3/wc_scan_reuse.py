"""Extra credit: WeightCode's SCAN add-primitive experiment on CPU, with the published program reused on new networks.

1. The paper's network (instance ncc5c260f, seed 100) and its kept program `centroid_meanrow_floor.py` are rerun with
   `weightcode reproduce scan` (separately; result in out/scan/runs/*/result.json).
2. This script reruns the same program, unchanged and without any language model, on SCAN networks that were trained
   here on CPU with the repository's fixed recipe (scripts/train_scan.py, size step 0): a retrained seed 100 and the
   new seeds 101 and 102. Each network gets the experience the paper's harness assembles (the instance's 64 old rows
   and the primitive row), with the `pred_*` arrays recomputed for that network.
3. Every network, base and edited, is read on the paper's held-out test split (2,568 new 'jump' commands and 1,000
   old commands, rebuilt from SCAN's files and checked against the paper's hash).

Usage (inside the WeightCode checkout, CPU only):
    CUDA_VISIBLE_DEVICES= .venv/bin/python wc_scan_reuse.py ~/part3/wc_models ~/part3/results/weightcode_scan_reuse.json
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from weightcode.baselines.instance_io import load_instance
from weightcode.common.identity import load_params, params_sha256
from weightcode.data import scan as S
from weightcode.data.store import forward_path
from weightcode.evalkit import scanskill as K
from weightcode.evalkit.patch_check import predict
from weightcode.examples import scan as E
from weightcode.examples.replay import session_limits
from weightcode.harness.seqskill import scan_experience
from weightcode.models.export import load_forward_no_cache

DOWNLOADS = Path("out/scan/downloads")
SESSION = DOWNLOADS / "hf" / "records" / "sessions" / E.SESSION_ID
PROGRAM = SESSION / "final" / "centroid_meanrow_floor.py"


def load_program():
    spec = importlib.util.spec_from_file_location("kept_program", PROGRAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run_program(program, params, forward, layout, experience):
    student = {"params": params, "forward": forward, "layout": layout}
    with contextlib.redirect_stdout(sys.stderr):   # the program prints its statistics
        deltas = program.update(student, experience)
    child = {k: v.copy() for k, v in params.items()}
    for name, delta in deltas.items():
        child[name] = (params[name].astype(np.float64) + delta).astype(params[name].dtype)
    changed = int(sum((child[k] != params[k]).sum() for k in params))
    rel = {k: float(np.linalg.norm(child[k] - params[k]) / max(np.linalg.norm(params[k]), 1e-12)) for k in deltas}
    return child, changed, rel


def read(new, old, forward, params, child, layout):
    r = K.scan_readout_arrays(new, old, forward, params, child, K.EVALUATION_BATCH)
    out = {part: {k: r[part][k] for k in ("n", "em_base", "em_child", "fixed", "broken")} for part in ("new", "old")}
    # where do the edited network's errors on new commands sit? jump slots vs. every other output slot
    y, pred = np.asarray(new["y"]), predict(forward, child, new["x"], 1024)
    jump = layout["classes"].index("I_JUMP")
    labelled = y >= 0
    at_jump, elsewhere = labelled & (y == jump), labelled & (y != jump)
    wrong = ~(np.where(labelled, pred == y, True).all(1))
    out["new_slots"] = {"jump_slot_acc": float((pred[at_jump] == jump).mean()),
                        "other_slot_acc": float((pred[elsewhere] == y[elsewhere]).mean()),
                        "failed_commands_with_only_jump_slot_errors": float(
                            np.mean([(np.where(elsewhere[i], pred[i] == y[i], True)).all() for i in np.flatnonzero(wrong)]))
                        if wrong.any() else None}
    return out


def main():
    program = load_program()
    instance = load_instance(DOWNLOADS / "hf" / "weights" / "instances" / E.INSTANCE_ID)
    new, old = E.test_rows(DOWNLOADS / "scan", instance.private)
    paper_arrays, _ = scan_experience(instance)
    limits = session_limits(SESSION)
    n_weights = int(sum(v.size for v in instance.params.values()))
    results = {"program": str(PROGRAM), "limits_of_record": limits.__dict__ if hasattr(limits, "__dict__") else str(limits),
               "n_weights": n_weights, "networks": []}

    # (a) the paper's network: the direct application here must rebuild the published edited network bit for bit
    layout = {k: v for k, v in json.loads((instance.instance_dir / "model_spec.json").read_text()).items() if k != "model_id"}
    child, changed, rel = run_program(program, instance.params, instance.forward, layout, paper_arrays)
    results["networks"].append({"network": "paper instance ncc5c260f (seed 100, trained by the authors)",
                                "child_matches_published": params_sha256(child) == E.CHILD_SHA256,
                                "n_changed": changed, "relative_change": rel,
                                **read(new, old, instance.forward, instance.params, child, layout)})

    # (b) networks trained here on CPU with the same recipe
    forward, _ = load_forward_no_cache(forward_path(S.DATASET))
    for folder in sorted(Path(sys.argv[1]).glob("seed*/addprim_jump/*/model.npz")):
        params = load_params(folder)
        spec = json.loads((folder.parent / "model_spec.json").read_text())
        layout = {k: v for k, v in spec.items() if k != "model_id"}
        arrays = dict(paper_arrays)
        for part in ("prim", "old"):   # the experience shows this network's own predictions
            arrays[f"pred_{part}"] = predict(forward, params, arrays[f"x_{part}"], 1024)
        child, changed, rel = run_program(program, params, forward, layout, arrays)
        results["networks"].append({"network": f"retrained here on CPU: {folder.parent.parent.parent.name} "
                                               f"(model {folder.parent.name})",
                                    "n_changed": changed, "relative_change": rel,
                                    **read(new, old, forward, params, child, layout)})
    Path(sys.argv[2]).write_text(json.dumps(results, indent=1, default=str))
    for r in results["networks"]:
        print(r["network"], r["n_changed"], r["new"], r["old"], r["new_slots"])


if __name__ == "__main__":
    main()
