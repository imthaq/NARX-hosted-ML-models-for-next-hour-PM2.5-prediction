"""Build a clean submission zip (run from the project root):  python make_submission.py [--no-preds] [--out phase2_submission.zip]
Excludes __pycache__, *.pyc, results/results_zip (raw Kaggle download zips), and Phase 1 leftovers that Phase 2 does not use.
Prints the total size so you can check it against the submission limit."""
import argparse, os, zipfile

ap = argparse.ArgumentParser()
ap.add_argument("--no-preds", action="store_true", help="also drop results/preds (saved predictions)")
ap.add_argument("--out", default="phase2_submission.zip")
a = ap.parse_args()

EXCLUDE_DIRS = {"__pycache__", ".git", ".ipynb_checkpoints", "results_zip", "results_zip"}
LEGACY = {"src/make_assets.py", "src/run_experiments.py", "src/make_report_figures.py", "src/shap_extra.py",
          "results/fold_results.csv", "results/fold5_predictions.csv", "results/table_main_common_folds.csv",
          "results/table_main_std_over_folds.csv", "results/table_10fold_models.csv", "results/summary_checks.txt"}
LEGACY_DIRS = ("results/figures_report",)
n = 0
with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk("."):
        dirs[:] = [d for d in dirs if d not in EXCLUDE_DIRS]
        for f in files:
            p = os.path.join(root, f)[2:].replace(os.sep, "/")
            if f.endswith(".pyc") or p == a.out or p in LEGACY or p.startswith(LEGACY_DIRS):
                continue
            if a.no_preds and p.startswith("results/preds/"):
                continue
            z.write(p); n += 1
print(f"{n} files -> {a.out} ({os.path.getsize(a.out) / 1e6:.1f} MB)")
