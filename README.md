# Nonogram Solver — make.fun bounty

Exact + belief-propagation portfolio solver for the
[Build the best nonogram solver](https://make.fun/bounty/nonogram-solver-01-run-20261202)
competition ($150, 50 paid places).

## Algorithm

- Exact line solver (forward/backward DP over block placements) with
  propagation to a fixed point, root probing, and deterministic DFS
  branching on the line with fewest placements.
- Belief-propagation portfolio fallback for instances the exact solver
  cannot finish: loopy BP → exact-distance descent → polish →
  kit-style seeded exact search → min-conflicts → polish → seeded
  search again.
- All budgets are deterministic operation counts, never wall-clock,
  so two runs produce byte-identical output.

## Practice score (official kit scorer)

**1,000,000 / 1,000,000** — all 10 practice instances solved
(house baseline: 200,000). Fresh generated sets: 1,000,000 / 900,000 /
900,000 / 1,000,000 / 1,000,000.

## Run

```sh
node main.ts   # reads /input/<id>/puzzle.txt, writes /output/<id>/solution.txt
```

Node 22, stdlib only, no network.
