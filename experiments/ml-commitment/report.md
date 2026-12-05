# Frozen policy comparison

Every policy saw the same three unseen 40-year test cities. Checkpoint-seed results are averaged within each city before the mean and sample SD across cities. Final checkpoints were fixed by the training budget. Validation curves were monitored without selecting weights on the test seeds.

```text
variant                   commitment  original    random       rule
score               mean      94.269    71.603    93.498     93.984
                    std        0.146     0.447     0.388      0.128
population          mean    2632.167  2097.222  2245.333   4253.000
                    std       20.763    76.888   468.519      8.660
budget              mean  113782.075 80086.594 67299.300 313940.317
                    std     1715.059  3314.982 44802.292   2626.737
reliability         mean       0.792     0.538     1.000      0.951
                    std        0.006     0.014     0.000      0.002
healthcare          mean       0.975     0.667     1.000      0.917
                    std        0.000     0.006     0.000      0.002
education           mean       1.000     0.677     1.000      0.916
                    std        0.000     0.051     0.000      0.002
employment          mean       1.000     0.388     1.000      0.988
                    std        0.000     0.010     0.000      0.002
satisfaction        mean       0.909     0.593     0.867      0.853
                    std        0.003     0.000     0.018      0.002
pollution           mean       0.000     0.000     0.833      0.378
                    std        0.000     0.000     0.075      0.000
resource_efficiency mean       0.830     1.000     0.508      1.000
                    std        0.004     0.000     0.040      0.000
```

```text
variant          commitment  original  random   rule
evaluation_seed                                     
3001117              94.236    71.955  93.581 94.058
3002339              94.429    71.100  93.839 94.058
3003751              94.143    71.754  93.076 93.836
```

Training curves and per-role losses are in validation.csv and training.csv. The masked variant bundles changes. Commitment adds a capacity-balance reward atop the masked variant.
