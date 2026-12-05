# Frozen policy comparison

Every policy saw the same three unseen 40-year test cities. Checkpoint-seed results are averaged within each city before the mean and sample SD across cities. Final checkpoints were fixed by the training budget. Validation curves were monitored without selecting weights on the test seeds.

```text
variant                   commitment     legacy    masked  original    random       rule
score               mean      94.269     72.113    88.794    71.603    93.498     93.984
                    std        0.146      0.386     0.055     0.447     0.388      0.128
population          mean    2632.167   2878.333  1839.500  2097.222  2245.333   4253.000
                    std       20.763    282.990    51.892    76.888   468.519      8.660
budget              mean  113782.075 113589.642 16947.350 80086.594 67299.300 313940.317
                    std     1715.059   2179.228  2625.295  3314.982 44802.292   2626.737
reliability         mean       0.792      0.556     0.703     0.538     1.000      0.951
                    std        0.006      0.037     0.001     0.014     0.000      0.002
healthcare          mean       0.975      0.819     1.000     0.667     1.000      0.917
                    std        0.000      0.002     0.000     0.006     0.000      0.002
education           mean       1.000      0.539     0.940     0.677     1.000      0.916
                    std        0.000      0.006     0.012     0.051     0.000      0.002
employment          mean       1.000      0.357     1.000     0.388     1.000      0.988
                    std        0.000      0.011     0.000     0.010     0.000      0.002
satisfaction        mean       0.909      0.594     0.856     0.593     0.867      0.853
                    std        0.003      0.004     0.002     0.000     0.018      0.002
pollution           mean       0.000      0.040     0.000     0.000     0.833      0.378
                    std        0.000      0.042     0.000     0.000     0.075      0.000
resource_efficiency mean       0.830      0.990     0.593     1.000     0.508      1.000
                    std        0.004      0.017     0.007     0.000     0.040      0.000
```

```text
variant          commitment  legacy  masked  original  random   rule
evaluation_seed                                                     
3001117              94.236  71.709  88.739    71.955  93.581 94.058
3002339              94.429  72.477  88.850    71.100  93.839 94.058
3003751              94.143  72.153  88.792    71.754  93.076 93.836
```

Training curves and per-role losses are in validation.csv and training.csv. The masked variant bundles changes. Commitment adds a capacity-balance reward atop the masked variant.

## Infrastructure Wait under funded shortages

Coverage below 75% after pending capacity, with budget and land for a relevant project. Counts sum over test cities and available policy seeds. A missing rate indicates zero eligible quarters.

```text
            opportunities  waits  rate
variant                               
commitment            529     77 0.146
legacy                702    570 0.812
masked                645     21 0.033
original              906    761 0.840
random                 14      1 0.071
rule                    0      0   NaN
```

## Final score by policy seed

```text
                        mean    min    max
variant    train_seed                     
commitment 11.0       95.283 95.029 95.602
           23.0       93.256 93.256 93.256
legacy     11.0       71.236 70.851 71.977
           23.0       72.989 72.536 73.455
masked     11.0       89.375 89.161 89.529
           23.0       88.212 88.055 88.316
original   11.0       70.638 70.424 70.809
           23.0       71.761 71.626 71.829
           37.0       72.409 71.249 73.227
random     NaN        93.498 93.076 93.839
rule       NaN        93.984 93.836 94.058
```
