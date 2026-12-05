# Autonomous AI City

**Can five independent reinforcement-learning policies grow a settlement without a central planner?** Autonomous AI City is a CPU-first experiment in coordinating housing, healthcare, utilities, commerce, and public services through a shared treasury. Each policy proposes a build or waits once per quarter. The simulator allocates parcels, rotates spending priority, and evolves the city for 40 simulated years.

![Isometric city and live policy dashboard at year 20](experiments/ml-commitment/recordings/commitment/screenshots/quarter-0080.png)

[1080p demonstration](experiments/ml-commitment/recordings/commitment/videos/simulation.mp4) ? [Timelapse](experiments/ml-commitment/recordings/commitment/videos/timelapse.mp4) ? [Starting city](experiments/ml-commitment/recordings/commitment/screenshots/quarter-0000.png) ? [Final city](experiments/ml-commitment/recordings/commitment/screenshots/final.png)

## Results

The later study evaluated frozen checkpoints, uniform random, and a rule-based builder on the same three unseen cities. Final policies were fixed by the training budget. Each new variant used two training seeds and 120 episodes per seed. The original line uses the three 30-episode checkpoints. Scores are averaged across policy seeds within each test city, then across cities.

| Policy | Development score | Infrastructure reliability |
|---|---:|---:|
| Original Double DQN | 71.60 | 53.8% |
| Longer legacy training | 72.11 | 55.6% |
| Masked Double DQN | 88.79 | 70.3% |
| Capacity-balance Double DQN | **94.27** | 79.2% |
| Uniform random | 93.50 | **100.0%** |
| Rule-based | 93.98 | 95.1% |

The original infrastructure policies waited in 84.0% of funded test quarters with severe shortages. Capacity-balance reduced that rate to 14.6% and increased the mean development score by 22.67 points. Its reliability still trailed both baselines. Its score advantage over the rule-based policy was 0.29 points, and one of its two training seeds scored below the rule baseline.

The separate financial replay reconciled **1,920 quarterly settlements** across 12 runs. The commitment policy averaged 113,782.07 credits at year 40 from a 2,400-credit starting treasury. Taxes provided 99.5% of its revenue. Both baselines also finished with positive treasury growth and zero arrears. The rule-based policy finished with the largest treasury.

## Architecture and methodology

| Component | Design |
|---|---|
| Simulation | A quarterly, 20 by 20 city with construction lead times, service capacity, demographics, worker and resident taxes, mineral-parcel income, maintenance, and arrears |
| Actions | Housing proposes homes. Healthcare proposes hospitals. Infrastructure proposes roads, power, or water. Economy proposes shops or factories. Public services proposes schools or parks. Each role can wait. |
| Learning | Five PyTorch Double DQNs with independent replay, target networks, optimizers, and exploration |
| Observations | The legacy learner uses 32 normalized features. The later learners use 55, adding installed capacity, queued capacity, and financial context. |
| Rewards | Legacy rewards changes in score and service metrics. Masked learning adds dense service rewards and feasibility masks for action selection and target computation. Capacity-balance also rewards useful capacity when it is reserved and penalizes persistent over- or undersupply. |
| Evaluation | Fixed validation and held-out test seeds, uniform-random and rule-based comparators, frozen-policy evaluation, and periodic checkpoints |
| Presentation | Original procedural isometric sprites, interactive Pygame dashboard, and deterministic 1080p exports |

The development score combines satisfaction (25%), finance and population (15% each), healthcare, education, reliability and employment (10% each), and utility utilization (5%). The score formula and city dynamics are shared across variants. The financial ledger records the actual treasury debits and settles revenue, maintenance and arrears to the cent.

Source entry points include [city mechanics](src/city/simulation.py), [multi-agent environment](src/city/environment.py), [Gymnasium/PettingZoo adapter](src/city/pettingzoo_env.py), [legacy agent](src/city/agents.py), [masked agent](src/city/masked_dqn.py), [reward variants](src/city/learning.py), [benchmark runner](src/city/benchmark.py), [financial ledger](src/city/finance.py), and [isometric renderer](src/city/visualization.py).

## Run locally

PowerShell, Python 3.11, and a CPU are sufficient for the documented setup. The script also accepts `-UsePython312`. It installs CPU PyTorch, project dependencies, and development tools.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup.ps1
.venv/Scripts/python -m pytest
.venv/Scripts/python -m ruff check .
```

Play the committed capacity-balance checkpoint. The speed below gives a roughly 48-second interactive run before encoding overhead. Use Space to pause, drag or arrow keys to pan, scroll to zoom, Home to reset, F11 for fullscreen, and Esc to finish. Add `--headless` for an unpaced recording.

```powershell
$first = "experiments/ml-commitment/commitment/seed-11/episode-00120/checkpoints/policies.pt"
$second = "experiments/ml-commitment/commitment/seed-23/episode-00120/checkpoints/policies.pt"
.venv/Scripts/python -m city.cli play --learner commitment --checkpoint $first --seed 3001117 --years-per-hour 3000 --output experiments/replay-new
```

### Reproduce the studies

Keep the `$first` and `$second` variables from the playback section. Use new output directories for reruns. The original checkpoint audit and the financial comparison can run directly from the committed weights and logs.

```powershell
.venv/Scripts/python -m city.audit --output experiments/audit-new
.venv/Scripts/python -m city.finance_study --output experiments/finance-new --checkpoints $first $second
```

The following commands train fresh weights and regenerate the evaluation artifacts. The two duration studies total 720 training episodes. Include `--record` with a benchmark to render the matched policy recordings at the end.

```powershell
.venv/Scripts/python -m city.cli --config configs/default.toml experiment --seeds 11 23 37 --episodes 30 --output experiments/original-new
.venv/Scripts/python -m city.benchmark --output experiments/duration-new --episodes 120 --every 30
.venv/Scripts/python -m city.benchmark --output experiments/commitment-new --variants commitment --episodes 120 --every 30
.venv/Scripts/python -m city.compare experiments/duration-new experiments/commitment-new --output experiments/comparison-new
```

For a live four-hour-budget experiment, use `--hours 4 --episodes 100000 --every 60 --variants masked` with a new benchmark output directory. The budget is checked between episodes. Final evaluation and optional recording run after training. Checkpoints save policy weights for evaluation and playback.

## Reports and release evidence

| Study | Artifacts |
|---|---|
| Original experiment | [Report](experiments/study/report.md), [seed-level results](experiments/study/evaluation.csv), [population curves](experiments/study/population.png) |
| Diagnosis | [ML audit](ML_AUDIT.md), [original infrastructure Wait analysis](experiments/ml-original-audit/audit.md) |
| Duration and commitment | [Duration report](experiments/ml-duration/report.md), [commitment report](experiments/ml-commitment/report.md), [paired comparison](experiments/ml-comparison/report.md) |
| Model performance | [Validation curves](experiments/ml-comparison/validation-score.png), [training loss](experiments/ml-comparison/training-loss.png), [paired test scores](experiments/ml-comparison/paired-test-score.png), [infrastructure Wait rates](experiments/ml-comparison/infrastructure-wait.png) |
| Finance | [40-year report](experiments/financial-study/financial_report.md), [quarterly ledger](experiments/financial-study/financial_ledger.csv), [agent expenditure](experiments/financial-study/agent_expenditure.csv), [annual summary](experiments/financial-study/annual_financial_summary.csv) |
| Financial charts | [Revenue and expenditure](experiments/financial-study/revenue_vs_expenditure.png), [treasury growth](experiments/financial-study/treasury_growth.png), [agent spending](experiments/financial-study/agent_spending.png) |
| Reuse | [Capacity-balance weights, seed 11](experiments/ml-commitment/commitment/seed-11/episode-00120/checkpoints/policies.pt), [seed 23](experiments/ml-commitment/commitment/seed-23/episode-00120/checkpoints/policies.pt), [analysis notebook](notebooks/evaluation.ipynb), [development log](PROGRESS.md) |

Release artifacts include the original and final trained checkpoint bundles, study manifests, training and evaluation tables, raw decision logs, financial evidence, and one curated demo. The combined financial CSVs carry policy and seed identifiers. Duplicate replays and routine reruns stay local. [Git ignore rules](.gitignore) document the inclusion policy.

## Limitations

- Results come from a small number of test cities and training seeds. The masked learner bundles several changes, so its effect cannot be attributed to action masking alone.
- City service coverage and traffic are aggregate approximations. The financial model includes arrears but has no credit market, interest, or property valuation.
- Shared budget and co-learning create a nonstationary environment. There is no central AI supervisor. Archived checkpoints lack optimizer and replay state.
- Archived runs used CPU PyTorch 2.11.0 on Python 3.12.4 and recorded the environment in their manifests. The setup script pins PyTorch 2.6.0 and targets Python 3.11. Seeded reruns across versions can differ. Local runs used the OpenCV FFmpeg backend and CSV metrics when bundled FFmpeg and TensorBoard were unavailable.
- All isometric artwork is generated procedurally in the project. Rendered sprite artwork is available under CC0 1.0.
