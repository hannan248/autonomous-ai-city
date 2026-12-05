# Development progress

- Inspected the empty Windows workspace. Python 3.12.4 is available. Python 3.11 remains the target, with 3.12 used for local verification.
- Checked Windows wheel support before attempting installation. FFmpeg is supplied by the imageio-ffmpeg wheel.
- Validated initial settlement, construction debit, project completion and healthcare capacity with a deterministic smoke run.
- Implemented the Pygame renderer, PettingZoo parallel environment, rule/random comparators and independent Double DQN policies. Python compilation passed.
- Verified a headless Pygame render, notebook schema, full-duration city mechanics, and genuine DQN optimizer/target updates using the machine CPU installation.
- Passed the end-to-end integration smoke run using CPU PyTorch 2.11.0 and the OpenCV FFmpeg backend. Decoded MP4s had the expected frame counts and playback speeds. Six tests passed while the PettingZoo contract check awaited its dependency download.

## Compatibility review

PyTorch supports CPU-only wheels on Windows for the target Python versions. Pygame publishes Windows wheels, and Gymnasium and PettingZoo share a compatible API version range. The FFmpeg wheel supplies a Windows executable. [PyTorch installation](https://pytorch.org/get-started/locally/) [Pygame release files](https://pypi.org/project/pygame/2.6.1/) [PettingZoo dependencies](https://github.com/Farama-Foundation/PettingZoo/blob/main/pyproject.toml) [FFmpeg wheel documentation](https://github.com/imageio/imageio-ffmpeg)
- Installed the project into a local virtual environment backed by the existing CPU libraries. Verified SDL pause and resume, a complete 160-quarter visual run, and weight updates with an online checkpoint in a separate output folder.
- Completed the 40-year study with seeds 11, 23, and 37, using 30 training episodes each. Mean development scores were 71.65 for frozen DQN, 92.90 for random, and 94.07 for rule-based. Verified nine full decision logs, three checkpoint bundles, and all six MP4s. See experiments/study/report.md.
- Finished fetching the Farama wheels and reran the full test suite. Seven tests passed, including the PettingZoo parallel API contract. Also executed the notebook cells and verified a 161-frame timelapse.
- Local study environment: Python 3.12.4, PyTorch 2.11.0 CPU, OpenCV FFmpeg fallback, and CSV training logs. Network stalls prevented a full pinned install, so Python 3.11, Ruff, TensorBoard event generation, and the bundled FFmpeg executable were not exercised locally.

## Isometric portfolio demo

- Replaced the symbol grid with an original isometric sprite atlas and a live dashboard. Added camera pan, cursor-centered zoom, fullscreen, construction cranes, and completion transitions.
- Replayed all 160 quarters using the original seed-11 frozen checkpoints. City metrics and agent decisions matched the original evaluation CSVs byte for byte.
- Verified the 1920 x 1080 exports in experiments/isometric-portfolio. The main video is 40.25 seconds at 24 fps and the timelapse is 10.06 seconds at 16 fps. Both were encoded using the installed OpenCV FFmpeg backend.
- Ten tests passed, including sprite coverage, rendering a construction transition, and SDL window controls. On this machine, a warm 1080p render took 3.5 ms median. The full export took 28.3 seconds with 403.4 MiB peak sampled process memory.

## Machine learning audit and duration experiments

- Replayed the original city decisions and reproduced all frozen infrastructure Q-network actions at funded severe shortages. The original policies waited in 261 of 307 eligible quarters. Their median Wait advantage over the best shortage-relevant action was 0.014 in network value units.
- In a controlled eight-quarter rollout from those Wait decisions, 153 of 258 funded builds that could actually start improved legacy infrastructure return. This is a diagnostic with all agents waiting after the first quarter.
- Added versioned masked and capacity-balance learners. The original environment dynamics, score, isometric renderer, checkpoints, and results remain available.
- Verified the wall-limit path using a 3.6-second test budget. It stopped after six completed episodes, saved and evaluated the partial checkpoint, and generated the final report. The four-hour option uses the same path.
- Fourteen tests passed, including deterministic city dynamics across reward variants, feasible exploration and bootstrapping, and capacity accounting at project reservation.

### Measured results

- Finished 720 training episodes across six learners, using two training seeds per new variant and checkpoints at 30, 60, 90, and 120 episodes. Used three fixed validation cities for the curves and three different test cities for final scoring.
- On paired test cities, mean score was 71.60 for the original DQN, 72.11 for the longer legacy learner, 88.79 for the masked learner, 94.27 for the capacity-balance learner, 93.50 for random, and 93.98 for rule-based.
- The masked learner's validation mean fell from 75.87 at episode 30 to 61.80 at episode 90 and recovered by episode 120. The longer legacy schedule added just 0.51 points to the original score under this protocol.
- Infrastructure Wait under funded severe shortages fell from 84.0% for the original to 3.3% for masked and 14.6% for capacity-balance. Wait rate alone did not predict end-state reliability or overall score. Capacity-balance reliability was 79.2%, below random (100%) and rule-based (95.1%).
- Generated the combined report, paired test and validation plots, and infrastructure Wait chart under experiments/ml-comparison. The original 160-quarter replay still matches the archived city and decision CSVs byte for byte.
- Verified 24 saved checkpoints, 72 validation rollouts, 33 distinct paired final rollouts, and all 18 generated 1080p videos across the two studies. The four-hour run itself was not executed.

## Financial ledger and 40-year comparison

- Audited the existing quarterly revenue, construction, maintenance and arrears mechanics. Added automated ledger, agent expenditure, annual summary, charts and financial reports without changing cash calculations, policy features or score formulas.
- Ran both commitment checkpoints and both baselines on the same three evaluation seeds. The 12 rollouts produced 1,920 quarterly settlements, 9,600 agent records and 480 annual summaries. All reconciled to the cent. All 24 archived city and decision CSVs matched the new replays byte for byte.
- The commitment policy accumulated a mean 113,782.07 credits in treasury from 2,400 starting credits. Mean construction was 71,225.83 and maintenance was 80,683.00. All runs finished with zero arrears. See experiments/financial-study/financial_report.md.
