| Set | Shift axis | Resolution | Median motion (px) | p95 motion (px) | Median % width | Median % diagonal |
|---|---|---|---|---|---|---|
| vimeo_train | training data | 448x256 | 5.7 | 10.9 | 1.26 | 1.10 |
| vimeo_val | tuning | 448x256 | 5.2 | 10.8 | 1.15 | 1.00 |
| vimeo_test | in-distribution (test_id) | 448x256 | 5.1 | 11.0 | 1.13 | 0.98 |
| davis_dev78 | context only (used in development) | 854x480 | 11.8 | 19.7 | 1.39 | 1.21 |
| davis_test | LOCKED: real-world video / source | 854x480 | 9.8 | 17.5 | 1.15 | 1.00 |
| skip_k3 | LOCKED: motion (same scenes as davis_test) | 854x480 | 33.5 | 52.4 | 3.92 | 3.42 |
| snu_easy | context | mixed, mostly 1280×720 | 1.4 | 4.0 | 0.13 | 0.11 |
| snu_medium | context | mixed, mostly 1280×720 | 2.8 | 8.2 | 0.28 | 0.23 |
| snu_hard | LOCKED: camera/resolution | mixed, mostly 1280×720 | 5.7 | 16.5 | 0.59 | 0.45 |
| snu_extreme | LOCKED: camera/resolution | mixed, mostly 1280×720 | 12.0 | 33.3 | 1.24 | 0.94 |
