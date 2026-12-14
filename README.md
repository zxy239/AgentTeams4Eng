# Management-Driven AI Agent Teams for Accelerating Computational Engineering Research

This repository contains the official implementation for the paper:
**"Management-Driven AI Agent Teams for Accelerating Computational Engineering Research."**

All results reported in the paper were obtained with **version V1** of the framework, in the folder [`V1/`](V1).

---

## Overview

Many computational engineering problems require integrating domain knowledge, physical principles, sensing and
machine learning. This framework lets a team of large language model (LLM) agents carry out such research by
themselves. A human engineer defines only the task package (the task description, the objective, the evaluation metric and the
data partition); the agents propose, implement, review and test methods, and a manager decides how the compute is
spent. The framework never sees the expert methods it is compared with.

<p align="center">
  <img src="./resources/framework.png" alt="Framework overview" width="90%">
</p>

<p align="center">
  <em>Figure 1. Overview of the framework: a deterministic orchestrator runs the management loop (C), the research
  loop (B) and the tuning loop (A); LLM agents fill bounded slots, and a trusted evaluator scores every job.</em>
</p>

### How it works

- **Task package.** The human engineer writes the brief: goal and metric, data partition, task description and constraints
  (for example a limit on inference cost). The package also holds the program contract, the data rules, the data view
  the agents may read (labels hidden), a cost meter and the trusted evaluator, which the agents never see.
- **Orchestrator.** Ordinary deterministic code owns the run state, submits and monitors the GPU jobs, enforces budgets
  and caps, and calls the agents only to fill bounded slots. Every event is appended to a log from which the state is
  rebuilt, so each run can be traced, audited and replayed.
- **Research loop (B).** One evaluated candidate per cycle: the strategist keeps rules and records, the researcher
  proposes a method, the prechecker checks it against the data rules, the developer writes the code (the `engineer` role in the
  code) and the reviewer checks it. The job trains in a sandbox, the evaluator scores it, the auditor examines negative results and the
  analyst writes an experiment card.
- **Tuning loop (A).** The tuner tunes each new leading candidate in a few trials.
- **Management loop (C).** The manager decides what to try next, when to move to the next stage of the search and
  when to stop. It decides from a dossier computed in code and follows research-management principles: stage-gate
  portfolios, real-options appraisal, S-curve pacing, ranking and selection for the endgame, and plan-do-check-act
  reviews.
- **Memory.** Raw records, experiment cards, rules, family records and a run notebook are append-only and are read back
  into the context of later agent calls.

### Results

The same frozen framework (version V1) outperformed recent expert-designed baselines on
three tasks:

| task | metric | framework | expert baseline |
|---|---|---|---|
| one-shot water-seepage segmentation in tunnel inspection images | val mIoU (%) | 88.5-90.4 | 84.67 |
| ground-penetrating radar (GPR) forward surrogate | test SSIM | 0.950 | 0.906 |
| physics-informed neural network (PINN) for a tunnel lining on non-linear soil springs | median error, relative to the baseline | 1/42 to 1/20 | 1 |

### Search trees

The search trees are in [`V1/search_trees/`](V1/search_trees). Each figure traces one run of the paper from the seed program to the final method. Every box is an evaluated
candidate under the candidate it built on, the background marks the stage in which it was proposed, and dashed links
show compositions of several candidates. The orange path leads to the final method. Each PNG has a PDF beside it for
zooming.

| task | manager | run 1 | run 2 | run 3 |
|---|---|---|---|---|
| seepage segmentation | proposed | [tree](V1/search_trees/seepage_proposed_run1.png) | [tree](V1/search_trees/seepage_proposed_run2.png) | [tree](V1/search_trees/seepage_proposed_run3.png) |
| seepage segmentation | plain LLM | [tree](V1/search_trees/seepage_plain_run1.png) | [tree](V1/search_trees/seepage_plain_run2.png) | [tree](V1/search_trees/seepage_plain_run3.png) |
| GPR forward surrogate | proposed | [tree](V1/search_trees/gpr_surrogate.png) | | |
| tunnel-lining PINN | proposed | [tree](V1/search_trees/pinn_tunnel_lining.png) | | |

<p align="center">
  <img src="./V1/search_trees/seepage_proposed_run1.png" alt="Search tree, seepage segmentation, proposed manager, run 1" width="100%">
</p>

## Versions

Each version is a self-contained folder: its framework, orchestrator, task packages and run configurations. Versions
do not share files, so one folder can be copied or run on its own.

| version | folder | status |
|---|---|---|
| V1 | [`V1/`](V1) | frozen; the version used for every run reported in the paper |
| V2 | [`V2/`](V2) | improves some details of V1 ([changes](V2/CHANGELOG.md)) |

V2 improves and fixes some details of V1. The agents now write the first program themselves, every program trains to
its own convergence criterion, an optional composer agent turns several objectives into one decision score for
multi-objective tasks, confirmation seeds train in parallel, code tests run as cluster jobs, and the coding agent is
called the developer throughout.

Later versions are added as new folders; earlier folders stay unchanged. To download only one version:

```
git clone --depth 1 --filter=blob:none --sparse https://github.com/zxy239/AgentTeams4Eng.git
cd AgentTeams4Eng
git sparse-checkout set V1
```

Each version folder has its own README with the requirements and the commands to run it.

---

## Citation

The paper is under review. Citation details will be added when it is published. 

Here is the preprint version from ArXiv: https://arxiv.org/abs/2612.18238

## License

This project is released under the [Apache License 2.0](LICENSE).
