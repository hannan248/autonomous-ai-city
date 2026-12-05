# Frozen policy comparison

Every policy saw the same three unseen 40-year test cities. Checkpoint-seed results are averaged within each city before the mean and sample SD across cities. Final checkpoints were fixed by the training budget. Validation curves were monitored without selecting weights on the test seeds.

```text
variant                      legacy    masked  original    random       rule
score               mean     72.113    88.794    71.603    93.498     93.984
                    std       0.386     0.055     0.447     0.388      0.128
population          mean   2878.333  1839.500  2097.222  2245.333   4253.000
                    std     282.990    51.892    76.888   468.519      8.660
budget              mean 113589.642 16947.350 80086.594 67299.300 313940.317
                    std    2179.228  2625.295  3314.982 44802.292   2626.737
reliability         mean      0.556     0.703     0.538     1.000      0.951
                    std       0.037     0.001     0.014     0.000      0.002
healthcare          mean      0.819     1.000     0.667     1.000      0.917
                    std       0.002     0.000     0.006     0.000      0.002
education           mean      0.539     0.940     0.677     1.000      0.916
                    std       0.006     0.012     0.051     0.000      0.002
employment          mean      0.357     1.000     0.388     1.000      0.988
                    std       0.011     0.000     0.010     0.000      0.002
satisfaction        mean      0.594     0.856     0.593     0.867      0.853
                    std       0.004     0.002     0.000     0.018      0.002
pollution           mean      0.040     0.000     0.000     0.833      0.378
                    std       0.042     0.000     0.000     0.075      0.000
resource_efficiency mean      0.990     0.593     1.000     0.508      1.000
                    std       0.017     0.007     0.000     0.040      0.000
```

```text
variant          legacy  masked  original  random   rule
evaluation_seed                                         
3001117          71.709  88.739    71.955  93.581 94.058
3002339          72.477  88.850    71.100  93.839 94.058
3003751          72.153  88.792    71.754  93.076 93.836
```

Training curves and per-role losses are in validation.csv and training.csv. The masked variant bundles changes, so this study does not isolate every component.
