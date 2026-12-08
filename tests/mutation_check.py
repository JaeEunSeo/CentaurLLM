#!/usr/bin/env python3
"""Targeted mutation check for the Wilson-fit validation and steering dtype guards.

Each mutant deliberately breaks one guard in a temporary copy of the repo, and
the synthetic test suite is run against it. A mutant is "killed" when the
suite fails; a "survived" mutant means no test would notice that bug.

    python tests/mutation_check.py            # all mutants
    python tests/mutation_check.py -k steer   # mutants whose id contains "steer"

Exit code 0 only if the unmutated suite passes and every mutant is killed.
Not collected by `unittest discover` (file name does not start with "test").
"""
from __future__ import annotations
import argparse, shutil, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COPY_DIRS = ["src", "scripts", "tests", "artifacts"]
TEST_CMD = [sys.executable, "-m", "unittest", "tests.test_pipeline_synthetic"]

# (id, file, original text, mutated text, bug it simulates)
MUTANTS = [
    ("cog-no-finite-check", "src/centaur_pipeline/cognitive.py",
     "if not np.all(np.isfinite(arr)):raise", "if False:raise",
     "NaN/inf covariates accepted"),
    ("cog-expected-nan-allowed", "src/centaur_pipeline/cognitive.py",
     "not np.all(np.isfinite(y)) or ", "",
     "NaN expected probabilities accepted"),
    ("cog-alpha-always-identifiable", "src/centaur_pipeline/cognitive.py",
     "alpha_identifiable=bool(np.any(info!=0))", "alpha_identifiable=True",
     "information bonus fitted in [2,2] games"),
    ("cog-side-always-identifiable", "src/centaur_pipeline/cognitive.py",
     "side_identifiable=bool(np.any(side!=0))", "side_identifiable=True",
     "side bias fitted with all-zero side covariate"),
    ("cog-no-all-zero-guard", "src/centaur_pipeline/cognitive.py",
     "if not np.any(x!=0) and not fit_information and not fit_side_bias:", "if False:",
     "all-zero covariates 'succeed' with alpha=0"),
    ("cog-unidentified-alpha-as-zero", "src/centaur_pipeline/cognitive.py",
     "alpha if fit_information else None", "alpha if fit_information else 0.0",
     "unidentifiable alpha reported as 0.0"),
    ("fit-nonfinite-parsed", "scripts/fit_wilson_model.py",
     "        if not math.isfinite(v):raise ValueError\n", "",
     "'nan'/'inf' strings accepted as covariates"),
    ("fit-no-missing-column-check", "scripts/fit_wilson_model.py",
     "if missing:raise SystemExit(", "if False:raise SystemExit(",
     "missing covariate columns not reported"),
    ("fit-no-label-check", "scripts/fit_wilson_model.py",
     "if h not in (la,lb) or not h:", "if False:",
     "human choice matching neither arm silently coded as B"),
    ("fit-errors-ignored", "scripts/fit_wilson_model.py",
     "    if errors:\n", "    if False:\n",
     "invalid rows silently dropped"),
    ("fit-info-sign-flipped", "scripts/fit_wilson_model.py",
     "(-1.0 if i>0 else 1.0)", "(1.0 if i>0 else -1.0)",
     "n_A-n_B converted with the wrong sign"),
    ("fit-no-target-choice-fallback", "scripts/fit_wilson_model.py",
     "choice_col='human_choice' if 'human_choice' in header else 'target_human_choice'",
     "choice_col='human_choice'",
     "contexts CSV (target_human_choice) rejected"),
    ("steer-no-cast-to-sae-dtype", "src/centaur_pipeline/steering.py",
     ".to(device=param.device,dtype=param.dtype)", "",
     "bf16 activations fed into a float32 SAE"),
    ("steer-delta-not-cast-back", "src/centaur_pipeline/steering.py",
     "return x+delta.reshape(orig_shape).to(device=x.device,dtype=orig_dtype)",
     "return x+delta.reshape(orig_shape)",
     "steered hidden state silently promoted to float32"),
    ("steer-reconstruction-not-cast-back", "src/centaur_pipeline/steering.py",
     ".reshape(orig_shape).to(device=x.device,dtype=orig_dtype)\n    elif mode==\"random_feature\"",
     ".reshape(orig_shape)\n    elif mode==\"random_feature\"",
     "reconstruction_only returns float32"),
]


def run_suite(workdir: Path) -> tuple[bool, float]:
    t = time.time()
    res = subprocess.run(TEST_CMD, cwd=workdir, capture_output=True, text=True)
    return res.returncode == 0, time.time() - t


def make_copy(dest: Path):
    for d in COPY_DIRS:
        shutil.copytree(ROOT / d, dest / d, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-k", default="", help="only run mutants whose id contains this text")
    a = ap.parse_args()
    mutants = [m for m in MUTANTS if a.k in m[0]]
    with tempfile.TemporaryDirectory() as td:
        base = Path(td) / "base"
        make_copy(base)
        ok, secs = run_suite(base)
        print(f"baseline (unmutated): {'PASS' if ok else 'FAIL'} ({secs:.1f}s)")
        if not ok:
            print("Unmutated suite fails; fix tests before mutation checking.")
            sys.exit(2)
        survived = []
        for mid, rel, old, new, desc in mutants:
            work = Path(td) / mid
            shutil.copytree(base, work)
            path = work / rel
            text = path.read_text(encoding="utf-8")
            count = text.count(old)
            if count != 1:
                print(f"  STALE    {mid}: pattern found {count}x in {rel} (update MUTANTS)")
                survived.append(mid)
                continue
            path.write_text(text.replace(old, new), encoding="utf-8")
            passed, secs = run_suite(work)
            status = "SURVIVED" if passed else "killed"
            print(f"  {status:8} {mid} ({secs:.1f}s): {desc}")
            if passed:
                survived.append(mid)
            shutil.rmtree(work)
    print(f"\n{len(mutants) - len(survived)}/{len(mutants)} mutants killed")
    if survived:
        print("survived/stale: " + ", ".join(survived))
        sys.exit(1)


if __name__ == "__main__":
    main()
