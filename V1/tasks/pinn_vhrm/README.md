# pinn_vhrm task package

Parametric forward PINN of a continuous circular tunnel lining with nonlinear VHRM-1 soil springs. The task
(`task.yaml`) gives the governing equations, the parameter ranges, the preprocessing and output scaling every method
must use, and the 45 evaluation cases (`data_view/points/`, inputs only).

The formulation, preprocessing and scaling follow the human baseline, VHRM V5 (M. Bahri,
https://github.com/mazibahri/PIMEX/tree/main/VHRM_PINN).

- `eval/evaluate.py`, `eval/score.py`: the trusted scorer (relative L2 error of u_r, u_t, N and M against a
  finite-element reference, combined into `ref/score`).
- `eval/cost_meter.py`: timing of one full prediction pass.
- `seed_noprior/`: an optional first program (see `seed_program` in `task.yaml`).

The finite-element reference solutions are not distributed. The scorer expects them as
`dataset/pinn_vhrm/reference.csv` (columns case, theta_deg, u_r, u_t, N, M in mm, mm, MN/m, MN m/m) in the version folder (V1/).
