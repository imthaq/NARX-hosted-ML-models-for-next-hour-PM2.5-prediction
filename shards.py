"""Shard definitions (workflow Section 5). Usage:  python shards.py list | python shards.py S1 [--dry-run]
Each shard writes results/shards/<name>.csv. Copy configs/narx_search.yaml (after S6a) into sessions that run PV settings."""
import subprocess, sys
R = "python src/run_phase2.py"
T4 = "XGB XGBRF ET RF"
FIX = "none NARX_d0_o1 NARX_d0_o24 NARX_d8_o1 NARX_d24_o24"
BOTH = "--targets absolute residual"
SHARDS = {
 "S1":  [f"{R} --shard S1 --models PERSIST SNAIVE RIDGE --protocols P2 --settings none NARX_d0_o1 NARX_d0_o24 NARX_d8_o1 NARX_d24_o24 --policies drop --horizons 1",
         f"{R} --shard S1 --models {T4} --protocols P2 {BOTH}"],
 "S2":  [f"{R} --shard S2 --models GB --protocols P2 {BOTH} --n-jobs 1"],
 "S3":  [f"{R} --shard S3 --models LSTM --protocols P2 {BOTH}"],
 "S4a": [f"{R} --shard S4a --models PERSIST SNAIVE RIDGE {T4} --protocols P1 {BOTH}"],
 "S4b": [f"{R} --shard S4b --models GB --protocols P1 {BOTH} --n-jobs 1"],
 "S5":  [f"{R} --shard S5 --models LSTM --protocols P1 {BOTH}"],
 "S6a": ["python src/narx_search.py --target absolute", "python src/narx_search.py --target residual",
         f"{R} --shard S6a --models {T4} --settings PV --protocols P2 P1 {BOTH}"],
 "S6b": [f"{R} --shard S6b --models LSTM --settings PV --protocols P2 P1 {BOTH}"],      # needs configs/narx_search.yaml from S6a
 "S6c": [f"{R} --shard S6c --models GB --settings PV --protocols P2 P1 {BOTH} --n-jobs 1"],
 "S7a": [f"{R} --shard S7a --models RF ET XGBRF --settings {FIX} PV --protocols P2 {BOTH} --seeds 42 43 44"],
 "S7b": [f"{R} --shard S7b --models LSTM --settings {FIX} PV --protocols P2 {BOTH} --seeds 42 43 44"],
 "S8a": [f"{R} --shard S8a --models PERSIST --settings none --policies drop strict impute --horizons 1 3 6 12 24 --targets absolute",
         f"{R} --shard S8a --models {T4} --settings NARX_d0_o1 --policies strict impute {BOTH}",
         f"{R} --shard S8a --models {T4} --settings NARX_d0_o1 --horizons 3 6 12 24 {BOTH}",
         f"{R} --shard S8a --models GB --settings NARX_d0_o1 --policies strict impute {BOTH} --n-jobs 1",
         f"{R} --shard S8a --models GB --settings NARX_d0_o1 --horizons 3 6 12 24 {BOTH} --n-jobs 1"],
 "S8b": [f"{R} --shard S8b --models LSTM --settings NARX_d0_o1 --policies strict impute {BOTH}",
         f"{R} --shard S8b --models LSTM --settings NARX_d0_o1 --horizons 3 6 12 24 {BOTH}"],
 "S9a": [f"{R} --shard S9a --models {T4} GB --settings PV --policies strict impute --targets residual"],
 "S9b": [f"{R} --shard S9b --models LSTM --settings PV --policies strict impute --targets residual"],
 "S10": [f"{R} --shard S10 --models {T4} GB LSTM --protocols P0 {BOTH} --skip-phase1"],   # last: only P0 rows Phase 1 did not cover
 # ---- post-run additions (cheap, run after the main shards; see RUN_GUIDE section 10) ----
 # S11: persistence / seasonal-naive / ridge on the paper protocol P0 (10 folds, seconds). Needed for skill-vs-persistence on P0.
 "S11": [f"{R} --shard S11 --models PERSIST SNAIVE RIDGE --protocols P0 --settings {FIX} {BOTH}"],
 # S12: diagnostic for the LSTM + PV + absolute failure: LSTM with inputs clipped to +-5 sigma (LSTMC), P2, 3 seeds, 9 fits.
 "S12": [f"{R} --shard S12 --models LSTMC --protocols P2 --settings NARX_d0_o1 NARX_d8_o1 PV --targets absolute --seeds 42 43 44"],
 # S13: separates the two changes bundled in PV. ALL7_d0_o1 = all seven variables with the SAME fixed (d,q)=(0,1) as NARX_d0_o1.
 #   extra-variables effect = ALL7_d0_o1 - NARX_d0_o1 ;  per-variable (d,q) effect = PV - ALL7_d0_o1  (table t12, DM families in dm_tests.csv)
 "S13a": [f"{R} --shard S13a --models {T4} --protocols P2 --settings ALL7_d0_o1 {BOTH} --seeds 42 43 44"],
 "S13b": [f"{R} --shard S13b --models GB --protocols P2 --settings ALL7_d0_o1 {BOTH} --n-jobs 1"],
 "S13c": [f"{R} --shard S13c --models LSTM --protocols P2 --settings ALL7_d0_o1 {BOTH} --seeds 42 43 44"],
 # S14: leave-one-variable-group-out / add-one-in diagnostic for LSTM + PV + absolute (writes results/tables/lstm_logo.csv; NOT merged into all_results.csv)
 "S14": ["python src/lstm_logo.py"],
}
def _gb(shard, extra, settings=FIX.split()):          # GB is single-threaded: one process per setting
    return [f"{R} --shard {shard}_{k} --models GB --settings {k} {extra} --n-jobs 1" for k in settings]
PAR = {   # run ALL commands of the entry at the same time (4-core CPU session)
 "S2p":  _gb("S2p", f"--protocols P2 {BOTH}"),
 "S4bp": _gb("S4bp", f"--protocols P1 {BOTH}"),
 "S6cp": [f"{R} --shard S6cp_{t} --models GB --settings PV --protocols P2 P1 --targets {t} --n-jobs 1" for t in ("absolute", "residual")],
}
if __name__ == "__main__":
    dry = " --dry-run" if "--dry-run" in sys.argv else ""
    if len(sys.argv) < 2 or sys.argv[1] == "list":
        for k, v in {**SHARDS, **PAR}.items(): print(k, *v, sep="\n  ")
    elif sys.argv[1] in PAR:
        ps = [subprocess.Popen(c + dry, shell=True) for c in PAR[sys.argv[1]]]
        sys.exit(max(p.wait() for p in ps))
    else:
        for c in SHARDS[sys.argv[1]]:
            c = c + (dry if "run_phase2" in c else "")
            print(">>", c, flush=True); subprocess.run(c, shell=True)   # no check: keep going, results are saved per fit
