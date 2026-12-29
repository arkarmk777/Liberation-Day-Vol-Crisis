# Review log

Three independent reviews (quant research, software engineering, hiring) were run on the first version of this project, without sight of each other. The quant review rebuilt the main measurements from the raw files with separate code and matched them. This log lists what was changed.

| Finding | What was done |
|---|---|
| The unit-root result leans on one level shift, 9 April | Two sensitivity rows added; the claim that half-lives under about six hours are rejected was removed |
| 62% of the VIX rise was credited to the pause; 17 points of that came before it | Now measured from 13:17: 45% |
| "The crash was not recorded" | Wrong: the announcement gap is about a quarter of the fall. Rewritten |
| One pooled slope hides two expiries | Slopes are given per expiry; the pooled value is only a robustness row |
| Asymmetry was reported for one of three series | All three intervals are reported |
| "The skew did not flatten" depends on the measure | Relative skew, absolute skew and SABR rho are all given |
| Realised and fitted vol-of-vol used different clocks | Realised value now covers the full trading day |
| The ten-minute pause move ended on a local spike | The value one minute later is given beside it |
| Worst density disagreement (4.0 points) was not disclosed | Disclosed; the noise threshold was raised to 4 points |
| A sentence in the robustness section said the opposite of what was meant | Rewritten |
| Event ranks compared a move with windows overlapping itself | Overlapping windows are excluded |
| 24 of 35 injected bugs passed the tests | End-to-end and guard tests added |
| A missing session silently changed the report | The run now stops and names the missing file |
| Python 3.11 was claimed but the pins need 3.12 | Corrected; full lock file added |
| Time slices took in a whole extra minute | Exact time bounds |
| Text claims could go stale | Key verbal claims are checked before the report is written |
| The skew stickiness result was buried and unnamed | Named, tested out of sample as a hedging correction, and given its own section |

## Left open

- **Settlement time.** AM settlement is inferred from the calendar. The data provider's root symbol (SPX or SPXW) would settle it.
- **Implied rates.** Pooled parity rates of 5.3% and 4.9% look high. The effect on volatility is at most 0.03 points, but the cause was not found.
- **Trading costs.** The hedging test uses mid prices.
