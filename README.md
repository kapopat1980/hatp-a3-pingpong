# HATP-A3: ping-pong handover suppression in ultra-dense small-cell networks

Code, results and analysis scripts for the manuscript *History-Aware Hysteresis and Trend-Predictive Time-to-Trigger for Suppressing Ping-Pong Handovers in Ultra-Dense Small-Cell Networks* (Kalpesh Popat and Divyakant Meva, Faculty of Computer Applications, Marwadi University, Rajkot, Gujarat, India; corresponding author: Kalpesh Popat, kapopat@gmail.com).
Every number in the paper is generated from the CSV files in `results/` by `code/build_manuscript.py`; nothing is typed by hand.

## What is here
| Path | Content |
|---|---|
| `code/sim.py` | Vectorised small-cell simulator (Gauss-Markov mobility, PPP layout, UMi NLOS path loss, correlated shadowing, A3 with TTT, RLF/HOF model). Channel and mobility depend only on the seed, so all methods see identical realisations (paired design). |
| `code/methods.py` | Fixed A3, Adaptive-TTT, Adaptive-Hys, Load-aware, Fuzzy, Q-learning, and the proposed HATP-A3 (with ablation flags and the HATP-F variant). |
| `code/dqn.py`, `code/train_dqn.py` | NumPy deep Q-network baseline and its training script. |
| `code/run.py` | Protocol 1: `tune`, `tune2`, `test`, `sweep`. |
| `code/run6.py` | Protocol 5: frozen Protocol 4 configurations on random-waypoint, Manhattan and other-density scenarios, seeds 6001-6030. |
| `code/build_ieee.py` | Builds the IEEE Access LaTeX manuscript from the full paper. |
| `code/run5.py`, `code/p4_pareto.py` | Protocol 4: exhaustive fixed-A3 grid, HATP-R (post-hoc failure-aware variant), test seeds 5001-5030. |
| `code/run4.py`, `code/p3_pareto.py`, `code/p3_analysis.py` | Protocol 3: equal-failure tuning (minimum ping-pong subject to HOF/RLF limits), test seeds 4001-4030, Pareto figure. |
| `code/run2.py`, `code/p2_analysis.py` | Protocol 2: equal 40-evaluation tuning budget, three-speed development objective, fresh test seeds. |
| `code/run3.py` | Speed-class-conditioned variant HATP-S. |
| `code/sens.py`, `code/weights_analysis.py`, `code/runtime.py` | Sensitivity analysis, composite-cost weight analysis, runtime table. |
| `code/replay.py`, `code/replay_multi.py`, `code/prep_vienna.py` | Open-loop replay of real drive-test logs. |
| `code/analysis.py` | Protocol 1 statistics (Holm-corrected paired Wilcoxon, 95% t-intervals) and figures. |
| `code/build_manuscript.py`, `code/build_docx.py` | Build the manuscript text from the CSVs (needs `REFS.csv`) and convert to .docx/.pdf (needs pandoc and LibreOffice). |
| `results/` | All raw and summary CSVs, tuned parameters, tuning logs, DQN weights, Q-table. |
| `figures/` | Figures used in the paper. |
| `REFS.csv` | The 40 verified references (DOI, open-access evidence, Scopus source check). |
| `DECISIONS.md` | Log of every design decision with a one-line reason. |
| `kaggle/` | Notebook used to train the DQN and run the sensitivity analysis on Kaggle. |

## Reproduce
```bash
pip install -r requirements.txt
cd code
python run.py tune && python run.py tune2      # Protocol 1 tuning (dev seeds 1-6)
python run.py test && python run.py sweep      # Protocol 1 test seeds 1001-1030, sweeps 1001-1020
python analysis.py                             # statistics and figures
python run2.py tune && python run2.py test && python run2.py sweep   # Protocol 2 (test seeds 2001+)
python run4.py tune && python run4.py select && python run4.py selh && python run4.py test && python run4.py testh   # Protocol 3 (test seeds 4001-4030); then p3_pareto.py and p3_analysis.py
python run5.py tune && python run5.py select && python run5.py test; python run6.py   # Protocols 4 and 5   # Protocol 4 (test seeds 5001-5030); p4_pareto.py for the figure
python run3.py tune && python run3.py test     # HATP-S
python train_dqn.py 300 ../results             # DQN (about 1 h on CPU)
python p2_dqn.py                               # DQN on the test seeds
python sens.py ../results/sensitivity.csv
python weights_analysis.py && python runtime.py
python replay.py                               # Utah log
python replay_multi.py ../realdata/vienna_scanner_compact.csv.gz ../results/real_multi
python build_manuscript.py                     # writes ../manuscript/paper.md
```
Simulation runs are the slow part (hours on 2 CPU cores for the full pipeline); the committed `results/` files let you rerun only the analysis and manuscript build. The experiments were run in the order above; test seeds were used once per protocol after parameters were frozen on development seeds.

## Real data (not simulated)
* **Utah log:** *Cross-Layer UE-Base Station Dataset for Handover Analysis*, Zenodo record 19463551 (https://zenodo.org/records/19463551), CC BY 4.0. Files `realdata/gnb_side.csv`, `realdata/ue_side.csv` are unmodified copies. Cite as: S. M. A. Nawazish, D. Maas and J. Van der Merwe, "Cross-Layer UE-Base Station Dataset for Handover Analysis", version 0.1, Zenodo, 8 April 2026, doi: 10.5281/zenodo.19463551 (all versions: 10.5281/zenodo.19463550).
* **Vienna scanner log:** *The Vienna 4G/5G Drive-Test Dataset*, W. Wiedner, L. Eller, M. Mussbah, D. Rossler, V. Maresch, P. Svoboda, M. Rupp, Scientific Data (2026), doi:10.1038/s41597-026-08259-z; data: Zenodo doi:10.5281/zenodo.21372657, CC BY 4.0. `realdata/vienna_scanner_compact.csv.gz` is a column-reduced copy of `scanner_data_lte.csv` produced by `code/prep_vienna.py`. Please cite the original dataset.

## Important limitations (see the paper)
* Simulation results come from a simplified simulator (no fast fading, fixed interference activity, Shannon-based throughput proxy). Absolute numbers should not be compared with field data.
* HATP-A3 lowers the ping-pong rate but raises the handover-failure rate and does not lower the composite cost relative to a well-tuned fixed A3. Real-data replays are open-loop and cover macro LTE / two cells only.
* Baselines are re-implementations or interpretations; they describe our implementations, not the original methods.

## Licence
Code: MIT (see `LICENSE`). Data files under `realdata/` keep their original CC BY 4.0 licence.

## Second-simulator check (Protocols 6 and 7)
`code/sim2.py` is a second simulator with different layout, propagation, shadowing, fading, mobility, interference and failure models; it runs the unchanged methods in `code/methods.py`.
- Protocol 6 (frozen settings): `python code/run7.py 0` then `python code/p6_analysis.py` (only scenario 0 was completed and is reported).
- Protocol 7 (all methods retuned): `python code/run8.py tune && python code/run8.py select && python code/run8.py test`, then `python code/p7_analysis.py`.
