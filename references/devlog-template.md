# Devlog and report format

Keep one devlog file per tuning project, in the person's language, updated after every chapter. It is the memory of
the project: what was tried, by how much it helped or hurt, and why it was kept or dropped.

```markdown
# <project> devlog (<dates>)

## 0. Setup
| | |
| --- | --- |
| Engine / version | |
| Model / quantization | |
| GPU (memory bandwidth, SMs/CUs, PCIe link) | |
| CPU (core kinds) / RAM / disk | |
| Workload | e.g. agent sessions at 60-140k context, short answers |
| Rules | output identical by default; lossy only as switches; resources to leave free; test port and data |
| Physical floor | bytes per token, ms per step at peak bandwidth |

## 1. Totals (start → now)
| Metric | Start | Now | Change | From |
| --- | ---: | ---: | ---: | --- |

## 2. Chapters, in time order
### Chapter N: <topic> (<date, time>)
**What was done** ...
**Results**
| # | Change | Result (A-B-A, rounds, noise) | Correct? | Kept? |
| --- | --- | --- | --- | --- |
**Learned** ...

## 3. Ranking of gains
## 4. Tried and not worth it (with numbers)
## 5. Measurement traps met
## 6. Open questions and decisions waiting for the person
## 7. Commits / builds
```

## Chapter report to the person (short)

- What changed, in one or two sentences.
- A table: metric, before, after, change, noise.
- Correctness: which gate, passed or not, KLD if relevant.
- Tried and dropped, with the number that decided it.
- Decisions that are theirs (lossy switches, pushes, deletions), one line each.
- Say "on this machine" for every number.
