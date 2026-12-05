# City evolution experiment

3 paired held-out evaluations over 40 simulated years. Each seed used 30 training episodes. Values are mean and sample SD.

Evaluation wall and CPU times for frozen runs include video encoding when enabled. RSS is sampled process memory.

Training episode time totaled 158.11 wall seconds and 157.19 CPU seconds. Peak sampled training RSS was 382.6 MiB.

## Final outcomes

```text
mode                         frozen    random       rule
score                mean    71.649    92.901     94.069
                     std      0.903     0.177      0.111
population           mean  2042.333  2386.333   4241.333
                     std    518.268   190.085      3.055
population_growth    mean  1974.333  2318.333   4173.333
                     std    518.268   190.085      3.055
budget               mean 74282.400 60534.383 310865.133
                     std  49119.266 27972.015   2384.549
finance              mean     0.966     0.972      0.995
                     std      0.034     0.012      0.000
satisfaction         mean     0.594     0.850      0.855
                     std      0.003     0.007      0.002
healthcare           mean     0.659     1.000      0.920
                     std      0.101     0.000      0.001
education            mean     0.686     1.000      0.918
                     std      0.204     0.000      0.001
reliability          mean     0.547     1.000      0.949
                     std      0.066     0.000      0.008
unemployment         mean     0.623     0.000      0.010
                     std      0.094     0.000      0.000
resource_efficiency  mean     1.000     0.441      1.000
                     std      0.000     0.015      0.000
pollution            mean     0.000     0.926      0.378
                     std      0.000     0.034      0.000
wall_seconds         mean     2.699     0.061      0.073
                     std      0.283     0.006      0.001
cpu_seconds          mean     4.490     0.052      0.078
                     std      0.664     0.009      0.000
peak_sampled_rss_mib mean   394.428   369.263    369.375
                     std     13.703    24.726     24.574
```

## Paired score differences

```text
mode  frozen  random   rule  frozen_minus_random  frozen_minus_rule
seed                                                               
11    70.735  92.761 94.118              -22.027            -23.383
23    71.672  93.100 94.148              -21.428            -22.476
37    72.540  92.841 93.942              -20.301            -21.402
```

## Training reward and loss across episodes

```text
                 reward          loss       
                   mean    std   mean    std
role                                        
economy         -2.7618 1.9816 0.0006 0.0005
healthcare      -1.2217 1.5522 0.0015 0.0020
housing         18.1813 4.1714 0.0110 0.0056
infrastructure  -3.6458 1.4336 0.0006 0.0004
public_services -2.3593 1.0862 0.0007 0.0004
```
