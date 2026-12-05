# Paper experiments

Paper-figure experiments that live outside the main compiler. Each folder only
imports `frontend.near_mem`; nothing here changes the main methods or search.
Raw simulator runs go to `results/near_mem/` (not versioned); the condensed
data a figure is drawn from stays in the experiment's `data/` folder.

| Folder | Figure |
|---|---|
| `fig3_motivation/` | Figure 3: DRAM / NoC / compute busy time of the four sharing methods over core counts |

`results_digest/` mirrors the light part of `results/` (run summaries, reports and
small analysis files) so other machines see every result; its `NOTES.md` sums up
the experiments that have no report of their own.
