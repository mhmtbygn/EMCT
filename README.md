# EMCT: flow-network, connectome and speed-map analysis code

This repository contains the Python code that checks the flow-network identities of the Electrofluidic Motif Connectome Theory (EMCT) and runs its structural, fluid-speed and synthetic analyses. The code reads two public archives and writes every result table and figure from them. The input archives are not redistributed; the result tables and figures of the reported run are included in `results/` and `figures/`.

## Inputs

Download the two archives from Zenodo. `run_all.py` verifies their SHA-256 checksums before extraction.

| Archive | Source | SHA-256 |
|---|---|---|
| Structural connectomes (68, 200 and 360 regions; 100 participants) | https://doi.org/10.5281/zenodo.4643074 | fb4ab259791cc718ac377a4cf0f5608eedf3ddf9e46ffd4b668875b09f8356ab |
| MR-AIV mouse speed maps (five NIfTI speed images) | https://doi.org/10.5281/zenodo.15345392 | 84563dd3b653cf48259b7c34932589c2a6df390ace15c22ed54a2782413e58bd |

The speed maps hold speed magnitudes, not vector velocity or neural recordings.

## Reproduction

Tested with Python 3.12.16 and the versions in `requirements.txt`.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python run_all.py --connectome /path/to/connectome.zip --speed /path/to/nifti_results.zip --output reproduced --workers 5
```

Use an empty output folder. Reduce `--workers` if memory is limited. The full structural, null-chain and design runs can take several hours on a small machine.

## Scripts

| Script | Writes | Seed |
|---|---|---|
| `theory.py` | identity and rank tests (including zero-source local rank), counterexamples, compliance, adaptive motif, memory trace, logic with single-output and joint full-adder errors, stability | 61731 |
| `adaptive_fixed_points.py` | fixed-point enumeration and stability of the floor-corrected adaptive motif | none (deterministic) |
| `structural.py` | participant statistics, four null families, ablation | 87321 + 1000n + i |
| `null_sensitivity.py` | long-chain diagnostics of the strength-preserving null | 7523 + 1000n + i |
| `probe_geometry.py` | participation ranks of source patterns | 49024 + 1000n + i |
| `fluid.py` | speed quantiles and maximum-entropy pattern models | none (deterministic) |
| `copula_validation.py` | Gaussian-copula benchmark | Sobol seed 21075 |
| `sequential.py` | latch, register and ring simulations | none (deterministic) |
| `summarize.py` | summary tables, planned power, summary figures | 92821 |
| `joint_power.py` | joint power of the prospective decision rule | 71920 |
| `active_design.py` | synthetic active source design | 904351 + 1000n + i; bootstrap 48367 |
| `design_robustness.py` | design under model mismatch | 515102 + 1000n + i |
| `ensemble_design.py` | ensemble design | 515102, 8924000 and 8929000 + 1000n + i |
| `boundary_observability.py` | synthetic boundary readout | 624001 + 1000n + i; 920001 + 1000n + 20i + b; 4409 |
| `external_validation.py`, `external_smoke.py`, `osf_curation.py` | pipeline for an external cohort (smoke test only) | 78502 + k; 61919 |
| `extension_figures.py`, `boundary_figures.py` | figures of the design and readout analyses | none |
| `fluid_pattern_figure.py` | speed slices and held-out pattern-model figure; per-mouse ratios are plane means, summarized by medians over mice | 4 (point jitter only) |

Here n is the number of regions, i the participant index within the archive, k a replicate index and b a boundary configuration index. Re-running a script with the same seed and library versions regenerates its table; values can differ slightly across platforms and linear-algebra libraries. Laplacian pseudo-inverses are computed as (L + 11ᵀ/n)⁻¹ − 11ᵀ/n, which is exact for a connected graph.

## Stored results

`results/` holds the CSV tables written by the reported run, and `figures/` the figures drawn from them, under the names that the scripts use. A fresh run with `run_all.py` writes the same files into a new output folder, so the stored copies can be compared with a reproduction. `SHA256SUMS.txt` lists the checksum of every stored file. `figures/fluid_pattern_panels.png` was drawn with `--slice-image`, using a prepared image of the speed slices in place of the NIfTI maps.

## Scope

The identity checks verify the algebra and its implementation on random graphs. The structural analyses treat tractography graphs as abstract transport networks; no neural edge is identified with a fluid vessel. The speed-map analyses use scalar speed only and infer no direction, vorticity or circulation. The logic, latch and design outputs are simulations of model systems and are not observations of brain tissue.

## Authors

Turker Tuncer and Sengul Dogan (Firat University) and Mehmet Baygin (Erzurum Technical University). Correspondence: Sengul Dogan.

## License

MIT; see `LICENSE`. Citation metadata are in `CITATION.cff`.
