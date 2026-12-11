# Restore the twelve-cell τ² retail experiment

The December retail experiment used Hermes, Qwen3.5-27B as the customer and Mistral Small 3.2 24B as the agent. The four-card preregistration contains 14 hashed source files, a launch script, the plan and two symlinks. The completed twelve cells used the companion two-card launcher with physical cards 2 and 3 and 65,536 tokens per slot. The public archive contains the three templates needed in addition to the 14 source files in Git commit `8c87a4adb5d23f8883bf26df963efb72d85b7b38`. [Scoring results](tau2-results.md)

Use the historical account’s home and data roots as the two original absolute mount prefixes. For a shallow clone of the archive branch, fetch its history with `git fetch --unshallow origin` before restoring. Check that `git cat-file -e 8c87a4adb5d23f8883bf26df963efb72d85b7b38^{commit}` succeeds. Set `ORIGINAL_HOME` and `ORIGINAL_DATA` to those values. Set `PACKAGE` to a new directory in an existing private parent, using the original package basename `20261203-tau2-retail-sase-ablation` when restoring the sibling results. Run the following CPU-only command to reconstruct the original bytes and verify every SHA-256.

```bash
python3 -B scripts/tau2-retail-freeze/restore.py \
  --original-home "$ORIGINAL_HOME" --original-data "$ORIGINAL_DATA" --output "$PACKAGE"
```

The old mount names are part of the hashed files. On a new host, mount or link the private dependencies at the paths in the restored plan. Preserve the preregistered τ² and Hermes environments and checkouts, the baseline rescore JSON and every historical trajectory it references. The companion launcher also checks for the registered GGUFs and executable on disk. With these inputs in place, use `python3 -B "$PACKAGE/launch-four.py" --check` and `python3 -B "$PACKAGE/launch-two.py" --check` to verify the registrations on CPU.

For an independent official replay, use a **working copy** of the completed private results, including the trial simulations, attempt provenance and service readiness evidence. Place that copy in the sibling directory named `${PACKAGE}-two-gpu`, retaining compatible aliases for the original absolute paths referenced inside. The historical launcher republishes its rescore and completion marker in the working copy. The paired report can be written to a separate directory.

```bash
python3 -B "$PACKAGE/launch-two.py" --rescore
python3 -B scripts/tau2-compare-report.py "${PACKAGE}-two-gpu" --output-dir "$REPORT_DIR"
```

This restoration requires private inputs for replay. Git contains the approved skill bodies, launcher templates, registration and scoring summaries. A score-only review uses the archived results. Replaying the historical trajectories is possible only while the original private inputs are available. [Registration procedure](../scripts/tau2-prereg.md)
