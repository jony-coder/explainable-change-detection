# Synthetic benchmark

25 cases x 4 change types = 100 recordings, 20 channels, 3 affected, window 50, 30 random orderings. Detectors: window-stat smooth-max, window-stat mean. Runtime 106 s.

### Head-to-head: detectors (IG signed, reference no_change, all change types)

hit = boundary within 25 samples; chance level for precision@k is 0.15.

| variant                | hit_rate   | median_error   | deletion_adv   | insertion_adv   | share_p_below_0_05   | p_at_k   | p_at_k_oracle   | fit_seconds   | completeness_gap_median   |
|:-----------------------|:-----------|:---------------|:---------------|:----------------|:---------------------|:---------|:----------------|:--------------|:--------------------------|
| window-stat mean       | 0.63       | 18.5           | 0.32           | 0.32            | 0.97                 | 0.5      | 0.7             | 0.005         | 8.8e-06                   |
| window-stat smooth-max | 0.78       | 5.5            | 0.763          | 0.77            | 0.9                  | 0.573    | 0.67            | 0.005         | 1.5e-05                   |


### Detection (hit = within 25 samples of the true boundary)

|                                          |   median_error |   hit_rate |
|:-----------------------------------------|---------------:|-----------:|
| ('window-stat mean', 'drift')            |             32 |       0.36 |
| ('window-stat mean', 'frequency')        |             18 |       0.6  |
| ('window-stat mean', 'mean_shift')       |             17 |       0.68 |
| ('window-stat mean', 'variance')         |              5 |       0.88 |
| ('window-stat smooth-max', 'drift')      |             25 |       0.52 |
| ('window-stat smooth-max', 'frequency')  |              4 |       0.72 |
| ('window-stat smooth-max', 'mean_shift') |              3 |       0.88 |
| ('window-stat smooth-max', 'variance')   |              3 |       1    |


### Explanation quality (reference: no_change, k = number of affected channels)

Chance level for precision@k is 0.15.

|                                         |   deletion_adv |   insertion_adv |   share_p_below_0_05 |   p_at_k |   p_at_k_oracle |
|:----------------------------------------|---------------:|----------------:|---------------------:|---------:|----------------:|
| ('window-stat mean', 'gxi')             |           0.21 |            0.21 |                 0.56 |     0.36 |            0.61 |
| ('window-stat mean', 'ig-abs')          |           0.23 |            0.23 |                 0.58 |     0.34 |            0.42 |
| ('window-stat mean', 'ig-signed')       |           0.32 |            0.32 |                 0.97 |     0.5  |            0.7  |
| ('window-stat mean', 'occlusion')       |           0.32 |            0.32 |                 0.97 |     0.5  |            0.7  |
| ('window-stat smooth-max', 'gxi')       |           0.76 |            0.77 |                 0.86 |     0.61 |            0.73 |
| ('window-stat smooth-max', 'ig-abs')    |           0.69 |            0.76 |                 0.75 |     0.5  |            0.52 |
| ('window-stat smooth-max', 'ig-signed') |           0.76 |            0.77 |                 0.9  |     0.57 |            0.67 |
| ('window-stat smooth-max', 'occlusion') |           0.77 |            0.77 |                 0.94 |     0.62 |            0.7  |


### IG (signed) by change type

|                                          |   deletion_adv |   insertion_adv |   p_at_k |   p_at_k_oracle |
|:-----------------------------------------|---------------:|----------------:|---------:|----------------:|
| ('window-stat mean', 'drift')            |           0.25 |            0.25 |     0.31 |            0.53 |
| ('window-stat mean', 'frequency')        |           0.32 |            0.32 |     0.36 |            0.56 |
| ('window-stat mean', 'mean_shift')       |           0.3  |            0.3  |     0.56 |            0.85 |
| ('window-stat mean', 'variance')         |           0.41 |            0.41 |     0.77 |            0.85 |
| ('window-stat smooth-max', 'drift')      |           0.75 |            0.78 |     0.39 |            0.53 |
| ('window-stat smooth-max', 'frequency')  |           0.79 |            0.79 |     0.48 |            0.59 |
| ('window-stat smooth-max', 'mean_shift') |           0.72 |            0.76 |     0.61 |            0.73 |
| ('window-stat smooth-max', 'variance')   |           0.79 |            0.74 |     0.81 |            0.83 |


### Sensitivity to the reference input (IG signed)

|                                         |   deletion_adv |   insertion_adv |   p_at_k |
|:----------------------------------------|---------------:|----------------:|---------:|
| ('window-stat mean', 'no_change')       |           0.32 |            0.32 |     0.5  |
| ('window-stat mean', 'zeros')           |           0.32 |            0.32 |     0.5  |
| ('window-stat smooth-max', 'no_change') |           0.76 |            0.77 |     0.57 |
| ('window-stat smooth-max', 'zeros')     |           0.76 |            0.77 |     0.57 |


IG completeness gap: median 8.8e-06, 95th percentile 6.2e-05.
