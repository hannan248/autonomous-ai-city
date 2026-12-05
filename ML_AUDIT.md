# Machine learning audit

## Original behavior

The original policy observes 32 scalars: normalized city finances and population, aggregate
coverage, time, and squashed building and project counts. Coverage already exposes shortages,
so the original Wait behavior cannot be attributed to a missing electricity or water flag.
Coverage clips at one and does not distinguish excess capacity. Squashed counts compress large
cities, and project counts do not say how soon capacity comes online. The treasury feature
also compresses large balances. Legacy inputs are unchanged for the original weights.

Legacy training credits the quarter-to-quarter change in score and role-specific utility.
Starting a facility costs reward immediately, and its benefits arrive after one to four
quarters. A persistent gap can remain at zero service-change reward. Completion rewards also
depend on other agents' bids, population growth, and construction already in the pipeline.
A failed proposal costs 0.13. Both greedy decisions and the training target could include
unaffordable or land-infeasible actions. This makes Wait low-risk and can put invalid
actions into replay, especially during early uniform exploration.

The initial study used 30 episodes, decaying epsilon to 0.06 around episode 23. Legacy replay
uniformly samples 64 from a 12,000-transition deque per role and copies the deque to a list
at each update. The capacity holds at most 75 full-city episodes with a 160-quarter horizon.
Every role trains every quarter after warm-up with AdamW at 0.001, discount 0.98, and a hard
target sync every 100 updates. The peers' policies change during learning, so observations and
rewards in the replay buffer come from a mix of partner policies.

Replay the audit with `python -m city.audit --output experiments/new-audit`. The audit
reconstructs pre-action budgets, future capacity, proposed actions, and Double DQN value
margins. Its eight-quarter counterfactual preserves the original first set of peer bids and
uses Wait thereafter. It measures local reward incentives under that continuation, not policy quality.

## Candidate

The masked candidate uses the same transitions, score, baselines, and project costs.
It adds effective per-capita installed capacity, time-weighted pending capacity, occupancy,
arrears, operating-cost pressure, finance, and score to the observation. Masks remove
only individually unaffordable or no-land actions. Wait is always available and
simultaneous bids can still conflict.

A dense service-level reward makes a gap matter every quarter. The unchanged evaluation
score enters as a shared reward, along with role-specific service levels and modest penalties
for expenses, rejected bids, and arrears. No rule baseline actions enter the learner or replay.
An array-based 20,000-entry replay buffer avoids a full-buffer copy. Each role learns from
its own data. The candidate uses a 256-step warm-up, batch 64, an update every other quarter,
0.0004 learning rate, 0.97 discount, and target sync every 250 updates. Epsilon decays from
0.95 to 0.08 across 90 episodes by default. Both greedy selection and the Double DQN online
bootstrap argmax apply the mask.

The study compares the full bundle against a longer legacy run. The extended legacy run
also uses a longer exploration schedule. The results do not isolate individual changes or
guarantee an advantage over random or rule-based policies.

## Capacity-balance follow-up

Early masked validation showed that avoiding impossible actions does not prevent overbuilding.
One 30-episode run provided 1,950 hospital places to a city of roughly 200 residents while
its schooling and electricity lagged. The follow-up uses the same network, exploration, and
mask as the masked candidate. It adds an immediate reward for improving service balance when
capacity is committed and a persistent penalty for relative over- or undersupply. The balance
uses installed and reserved capacity, so finishing a project does not credit the same
commitment a second time. The deployment policy is still a learned Q-network with free choice
among all feasible proposals and Wait.

The 120-episode capacity-balance run averaged 94.27 on the three held-out cities after
averaging its two policy seeds per city. Individual policy seeds averaged 95.28 and 93.26.
Its pooled score slightly exceeded the random and rule baselines, but both baselines had
higher final infrastructure reliability. On the paired test cities, the commitment learner
waited in 77 of 529 eligible quarters (14.6%) versus 761 of 906 (84.0%) for the original
checkpoints. These are descriptive rates from different policy-induced city trajectories.
