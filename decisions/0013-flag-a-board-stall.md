---
title: Flag when CV keeps rising and the board does not follow
status: proposed
created: 2026-12-14
---

## Problem

Decision 0009 ended with a limit: nothing in the loop notices that CV and the board have stopped moving together. On
`playground-series-s6e11` CV rose from blend-r6 to blend-r30 while the public score barely moved, and a person had to see it.

## Decision

After each round, `slayer/board.py` compares the loop's own submissions made the current way, with no LLM. Mixes sent by hand
stay out: some of them record the mean of fold AUCs, which is not the loop's cross-fitted score.

1. The board moved at the last reading that beat its starting point by at least 0.0002, the size decision 0010 reads as a result.
2. With three or more readings since then, it takes the best CV gain and the best public gain.
3. When CV gained 0.0002 or more and is ahead of the board by at least as much, that is a stall. It goes to the ledger once
   per starting point, to the report, and to the Analyst, who must say so and may not present those CV gains as confirmed.

It changes no plan and blocks no submission. A stall says that something needs a look, not what is wrong.

## What it does on the recorded runs

Replayed over the two ledgers in `runs/`, one submission at a time, comparing only the loop's blends of one version:

| Run | Flagged | Cleared |
|---|---|---|
| Playground S6E11 | blend-r20: CV +0.00104, public +0.00007 in three readings since blend-r6 | blend-r29, public +0.00041 |
| CloudWalk | never | |

blend-r20 is two submissions before blend-r30, where decision 0009 measured the pattern by hand.

## Alternatives discarded

- **Blocking submissions during a stall.** A public reading is the only outside check on CV, so a stall is when one is worth most.
- **Comparing with the best public score so far.** A gain inside the noise would then restart the count and hide the stall: on
  Playground, blend-r13 and blend-r17 each set a new best by less than 0.0001.
- **Rank correlation between CV and public score.** It needs more readings than a run usually has.

## Limits

- 0.0002 was measured on Playground's public board, about 60,000 rows. A smaller board is noisier, so there the flag can fire
  by chance. The function takes the noise as a parameter, and the loop does not estimate it yet.
- It was designed after seeing these two runs, so the replay shows that it fires where it should, not how often it will be wrong.
- Changing how a blend is measured starts the count again.
