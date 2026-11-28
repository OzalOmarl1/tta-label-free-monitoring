Regret = oracle accuracy − accuracy of the selected method (pp); 16 shifted domains, 5 models; mean ± std (over seeds).

| policy              | iid64        | sorted64     | all conditions   |
|:--------------------|:-------------|:-------------|:-----------------|
| always_Source       | 23.70 ± 0.37 | 0.00 ± 0.00  | 11.85 ± 0.18     |
| always_BN-adapt     | 3.41 ± 0.31  | 35.34 ± 0.56 | 19.38 ± 0.39     |
| always_TENT         | 0.21 ± 0.06  | 36.59 ± 0.35 | 18.40 ± 0.16     |
| gate_GDE            | 0.12 ± 0.09  | 0.00 ± 0.00  | 0.06 ± 0.05      |
| gate_AC_src         | 0.06 ± 0.04  | 3.42 ± 2.27  | 1.74 ± 1.14      |
| gate_AC-TS_src      | 0.06 ± 0.04  | 3.42 ± 2.27  | 1.74 ± 1.14      |
| gate_AC-TS_matched  | 0.06 ± 0.04  | 1.65 ± 1.77  | 0.85 ± 0.89      |
| gate_DoC_src        | 0.06 ± 0.04  | 3.42 ± 2.27  | 1.74 ± 1.14      |
| gate_DoC_matched    | 0.09 ± 0.07  | 1.65 ± 1.77  | 0.87 ± 0.89      |
| gate_ATC-MC_src     | 0.06 ± 0.04  | 3.57 ± 2.21  | 1.82 ± 1.11      |
| gate_ATC-MC_matched | 0.06 ± 0.04  | 1.65 ± 1.77  | 0.85 ± 0.89      |
| gate_ATC-NE_src     | 0.06 ± 0.04  | 3.42 ± 2.27  | 1.74 ± 1.14      |
| gate_ATC-NE_matched | 0.06 ± 0.04  | 1.65 ± 1.77  | 0.85 ± 0.89      |
