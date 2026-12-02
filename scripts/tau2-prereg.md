# τ² retail matched-ablation preregistration

The four public v0.1.3 retail tasks have already been observed. This package freezes a 12-conversation mechanism check on Hermes 0.23.5, with Mistral Small 3.2 24B Q4_K_M as the agent and Qwen3.5-27B Q4_K_M as the official simulated customer. The task order, weights, inference arguments, rubric, hashes and external dependencies are in [preregistration.json](preregistration.json).

## Offline check

In the frozen package, run either command below. Its absolute path can also be invoked from any directory on Shichao. Both commands verify local files and print the plan size. They do not connect to services, load models, create a results directory or run conversations.

```sh
./run.sh
./run.sh --check
```

## Frozen procedure

Each arm starts in a fresh official retail world, Hermes session and private customer dialogue. Both policies draw from the same three approved SaSe Core skill versions. All arms observe the first nonterminal customer message that reaches the agent after a completed official tool batch. Static selects using the initial customer instruction. Dynamic uses the latest customer message and the most recent batch's error flags. Corrections take precedence over recovering a failed lookup, confirmation and a change request. The exact matching rules appear in scripts/tau2_policy.py. A confirmation keyword only selects the relevant procedure. The retail policy and genuine customer authorization determine whether a write is permitted.

Native records the same boundary with zero skill text. The agent-side HTTP relay appends the approved procedure once to a temporary copy of the unique leading system message in the next matching outgoing request. The original system prefix and all customer-role messages are preserved. Every arm records the full pre/post system text and the other-message hashes at the opportunity. The final report also compares native system hashes across arms and marks unknown or differing pairs. The simulation history and user-side endpoint retain the customer's original text. An attempt consumes the opportunity even on a provider error. Missing or mismatched request bodies, incomplete streams and ambiguous tool evidence stay visible. A terminal customer message provides no new opportunity.

Score all 12 planned simulations with the official evaluator. Compare Dynamic with Native and Static by task, record wins, ties and losses and retain scored failures. Preserve the database indicator and the actual communication checklist. An empty checklist receives the evaluator's default communication score of 1. For local credit, match the exposed request to the next official assistant reply, then the returned tools by their original IDs. Report counts of supported single-tool results, parallel calls, text-only replies and unverified replies. Include no-opportunity trials in the official denominator. Earlier Native results supply historical context, while the 12 new cells provide the paired comparison. Offline replay of the previously observed Mistral dialogues found an opportunity on all four tasks; Static and Dynamic would select different procedures on tasks 0 and 48 and the same procedure on 24 and 72. These are retrospective design diagnostics. A successful next tool measures execution without a reported environment error. The local-by-official cross-tabulation shows how often this coincides with the correct final business state; missing, ambiguous and text-only local actions remain unidentified.

## One-command construction and run

From the frozen directory, `python3 -B launch-four.py --check` validates the saved service recipes offline. An operator can explicitly start the frozen 2+2-card configuration, run the 12 cells, then release those two providers with `python3 -B launch-four.py --run`. Use a separate output directory via `--output /path/to/new-retail-results`.

## Explicit launch after two services are ready

The package consumes two independently started local llama.cpp b12823 services on Shichao. Its launcher never allocates GPUs or starts providers. The machine needs the preregistered tau2 and Hermes checkouts/environments, two disjoint pairs of RTX 3090s, one provider slot per model, 65,536 tokens per slot, and both registered GGUF weights. A single conversation alternates between the agent and simulated user. The Qwen service also supplies the entire customer simulation.

The provider operator can construct the two server commands from the `services.qwen.argv` and `services.mistral.argv` arrays in preregistration.json. Substitute each canonical weight path from `weights` for `<weight>`, choose a free loopback port for `<port>`, and set CUDA_VISIBLE_DEVICES to the two distinct physical indices or UUIDs in logical split order (Qwen 0.58/0.42, Mistral 0.62/0.38). Use the recorded executable and options. Confirm that each model can return a tool call and consume its official-style result before publishing readiness. The file contract below expects the same readiness schema as the original Shichao provider controller.

Place `qwen/ready.json` and `mistral/ready.json` inside a fresh provider directory. Each file needs `pid`, `model`, `model_sha256`, `endpoint` ending in `/v1`, the actual process `args`, and `gpu` as ordered rows whose first two elements are physical GPU index and UUID. The launcher checks the live process arguments, executable and GGUF content digests, disjoint card order, live model alias, slot count and context. Reuse the same deployment settings throughout all arms. Sampled old ready files identify terminated processes.

Start explicitly, using paths chosen for that deployment. The output directory must be separate from this package, empty for a new run, or an existing result directory for the very same registration.

```sh
./run.sh --run \
  --ready-dir /path/to/current-provider-readiness \
  --output /path/to/new-retail-results
```

The runner saves run.json, per-cell official simulation.json, Core skills.sqlite3, outbound receipt.json, summary.json and attempt logs. The final rescore.json, report.md and finished.json appear after all 12 cells verify. Rerunning the explicit command independently rescores completed cells. A partially published score requires inspection if its receipt or summary is missing. Historical Mistral conversations took 514 seconds across four tasks, or approximately 26 minutes for three arms at the same lengths with warm providers. Loading, queueing and intervention-dependent dialogue lengths add uncertainty.
