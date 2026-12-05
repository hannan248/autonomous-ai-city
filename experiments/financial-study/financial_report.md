# 40-year city financial comparison

12 completed rollouts with identical starting city settings and matched evaluation seeds. The table shows mean credits per rollout.

| Account | Commitment | Random | Rule |
|---|---:|---:|---:|
| Tax revenue | 261,998.91 | 265,398.97 | 530,476.65 |
| Industrial income | 1,292.00 | 8,188.00 | 6,626.00 |
| Maintenance expense | 80,683.00 | 124,076.00 | 139,647.33 |
| Construction expenditure | 71,225.83 | 84,611.67 | 85,915.00 |
| Operating income | 182,607.91 | 149,510.97 | 397,455.32 |
| Net income | 111,382.07 | 64,899.30 | 311,540.32 |
| Closing treasury | 113,782.07 | 67,299.30 | 313,940.32 |
| Closing arrears | 0.00 | 0.00 | 0.00 |

## Construction spending by agent

| Agent | Commitment | Random | Rule |
|---|---:|---:|---:|
| Housing | 14,280.00 | 11,520.00 | 21,060.00 |
| Healthcare | 10,706.67 | 17,600.00 | 13,200.00 |
| Infrastructure | 13,192.50 | 19,880.00 | 18,560.00 |
| Economy | 20,740.00 | 19,610.00 | 18,930.00 |
| Public Services | 12,306.67 | 16,001.67 | 14,165.00 |

### Commitment projects by building type

| Agent | Building | Mean projects | Mean credits |
|---|---|---:|---:|
| Economy | Factory | 2.0 | 660.00 |
| Economy | Shop | 83.7 | 20,080.00 |
| Healthcare | Hospital | 24.3 | 10,706.67 |
| Housing | House | 79.3 | 14,280.00 |
| Infrastructure | Power | 11.7 | 4,666.67 |
| Infrastructure | Road | 71.2 | 4,625.83 |
| Infrastructure | Water | 10.8 | 3,900.00 |
| Public Services | Park | 20.7 | 1,963.33 |
| Public Services | School | 35.7 | 10,343.33 |

## Sustainability

- **Commitment** ended with more cash than it started with in 6/6 runs and zero closing arrears in 6/6. Peak arrears across runs were 0.00 credits. On average, each run had 0.0 operating deficit quarters and 26.8 loss quarters after construction.
- **Random** ended with more cash than it started with in 3/3 runs and zero closing arrears in 3/3. Peak arrears across runs were 0.00 credits. On average, each run had 0.0 operating deficit quarters and 40.3 loss quarters after construction.
- **Rule** ended with more cash than it started with in 3/3 runs and zero closing arrears in 3/3. Peak arrears across runs were 0.00 credits. On average, each run had 0.0 operating deficit quarters and 19.7 loss quarters after construction.

All policies were financially sustainable over these simulated runs under the criterion of positive treasury growth and no unpaid maintenance at the end.

Tax revenue comes from the worker and resident levies. Industrial income is the bonus from active factories on mineral parcels. Those jobs also contribute to the worker levy.

Construction is charged when started and maintenance is incurred each quarter for completed buildings. Net income is revenue less maintenance and construction. The simulator has arrears but no loan or interest mechanism.

All **1,920 quarterly settlements** reconciled to the cent. Each closing treasury equals opening treasury plus net income plus the change in arrears. Agent-level debits match construction charges and the change in the simulator's cumulative spend.

These results cover the simulated 40-year window and the simulator's existing costs.
