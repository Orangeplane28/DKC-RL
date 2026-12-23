| run | policy | mean x | median x | std (episodes) | std (seed means) | deaths | completions |
|---|---|---|---|---|---|---|---|
| random |  | 1440 | 1420 | 519 |  | 27/31 | 0/31 |
| base_s0 | stochastic | 2171 | 1741 | 1281 |  | 27/31 | 0/31 |
| sect_s0 | stochastic | 3274 | 3552 | 1393 |  | 25/31 | 4/31 |
| sectv2_s0 | stochastic | 2228 | 2361 | 952 |  | 30/31 | 1/31 |
| base_s1 | stochastic | 1681 | 1793 | 628 |  | 22/31 | 0/31 |
| sect_s1 | stochastic | 2247 | 1871 | 1158 |  | 29/31 | 1/31 |
| sectv2_s1 | stochastic | 2206 | 1857 | 1142 |  | 30/31 | 1/31 |
| base_s2 | stochastic | 141 | 141 | 0 |  | 0/31 | 0/31 |
| sect_s2 | stochastic | 2991 | 3552 | 1402 |  | 29/31 | 1/31 |
| sectv2_s2 | stochastic | 2109 | 1756 | 1168 |  | 30/31 | 1/31 |
| **baseline** | stochastic | 1331 | 1251 | 1195 | 1059 | 49/93 | 0/93 |
| **section reward (DK x)** | stochastic | 2837 | 2721 | 1392 | 531 | 83/93 | 6/93 |
| **section reward (fixed x)** | stochastic | 2181 | 1862 | 1093 | 63 | 90/93 | 3/93 |
| base_s0 | deterministic | 363 | 275 | 308 |  | 3/31 | 0/31 |
| sect_s0 | deterministic | 876 | 876 | 0 |  | 31/31 | 0/31 |
| sectv2_s0 | deterministic | 1652 | 1735 | 317 |  | 31/31 | 0/31 |
| base_s1 | deterministic | 891 | 927 | 140 |  | 0/31 | 0/31 |
| sect_s1 | deterministic | 3629 | 3714 | 315 |  | 29/31 | 0/31 |
| sectv2_s1 | deterministic | 3458 | 3590 | 460 |  | 31/31 | 0/31 |
| base_s2 | deterministic | 141 | 141 | 0 |  | 0/31 | 0/31 |
| sect_s2 | deterministic | 3717 | 3717 | 0 |  | 0/31 | 0/31 |
| sectv2_s2 | deterministic | 458 | 458 | 0 |  | 31/31 | 0/31 |
| **baseline** | deterministic | 465 | 275 | 370 | 385 | 3/93 | 0/93 |
| **section reward (DK x)** | deterministic | 2741 | 3714 | 1331 | 1615 | 60/93 | 0/93 |
| **section reward (fixed x)** | deterministic | 1856 | 1735 | 1275 | 1510 | 93/93 | 0/93 |
