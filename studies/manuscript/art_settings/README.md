# ART with other settings, and the reference ART on the failed cases

A one-off exploration beside the manuscript study, and the source of Appendix A's "ART with fewer
points per node" and "Why some runs did not finish". It answers two questions about the study's ART
runs that ran out of memory:

1. Does ART with the reference ART's current defaults, `sample_multiplier = 10` and 20 soft-search
   steps (the study uses 50 and 200, the reference's earlier defaults), finish those cases, and what
   do the other cases cost and lose with it?
2. Does the reference ART, on the same cases, grow its tree as fast as this library's ART, which
   would make the failures a property of the method rather than of this library's engine?

## What runs

- `ours.py`: one of the study's ART cases through the study's `run_case`, with ARTSettings overrides
  (the case's `"art"` entry). Same sample, tolerance rule and test points as the study's record, so
  each run compares one to one with it. It prints every level's size, which survives a run that runs
  out of memory.
- `reference.py`: the reference ART (a separate checkout) on the same function, domain, tolerance
  rule and test points, with its own BFS builder. It writes the nodes prepared per depth, its memory
  and its evaluations every 10 s, so a run stopped by its time cap still records its growth. Its GPU
  sampler needs headers that the CuPy wheels used here lack (cuRAND's include path, C++17 and
  `math.h`), so `run.sh` falls back to its GPU optimizer with host sampling.
- `run.sh ours|reference`: the cases, each in its own process under a time cap, inside one GPU
  job's time. Seed 0 throughout, apart from the Wave d = 10 case whose seed 2 ran out of memory in
  the study.

Results go to `studies/manuscript/output/art_settings/` (git-ignored, like the study's records);
`make report-study` reads them into `docs/report/figures/study.json`.

## Running it

On a Vista GH200 node, from the repository root, inside a one-hour job for each phase:

```bash
PY=.venv/bin/python bash studies/manuscript/art_settings/run.sh ours
REFERENCE=<reference ART checkout> PY=.venv/bin/python bash studies/manuscript/art_settings/run.sh reference
```

The recorded runs used the study's code at commit `c14ed5b` and the reference ART at commit
`7aa9070`, on 2026-11-29. They are single runs: the times of small cases include a process's
start-up, and the reference ran with host sampling, which is slower than its best configuration.
