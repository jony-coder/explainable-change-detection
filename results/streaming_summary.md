# Streaming benchmark

25 streams x 3,000 samples, 20 channels, 600-sample warm-up, 4 changes per stream (100 changes), 3 affected channels per change. Hit = estimated change time within 50 samples. Runtime 59 s.

### Sensitivity sweep (detection only)

|   sensitivity |   recall |   precision |   false_alarms_per_1000 |   median_delay |   median_loc_error |
|--------------:|---------:|------------:|------------------------:|---------------:|-------------------:|
|             4 |     0.77 |       0.846 |                   0.233 |             62 |                7   |
|             6 |     0.78 |       0.951 |                   0.067 |             65 |                5.5 |
|             8 |     0.7  |       1     |                   0     |             66 |                5   |


### Default sensitivity 6: by change type (with explanations)

Chance level for precision@3 is 0.15.

| change_type   |   recall |   median_delay |   p_at_3 |   deletion_adv |
|:--------------|---------:|---------------:|---------:|---------------:|
| drift         |     0.73 |             87 |     0.7  |           0.81 |
| frequency     |     0.65 |             54 |     0.7  |           0.83 |
| mean_shift    |     0.82 |             65 |     0.72 |           0.77 |
| variance      |     0.86 |             56 |     0.95 |           0.86 |


Explanations of detected changes: precision@3 0.79, IG deletion advantage +0.82, 97% significant at p < 0.05.

Throughput incl. explanations: median 3060 samples/s on this machine.
