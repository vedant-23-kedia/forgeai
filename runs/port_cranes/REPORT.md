# Quality report: ECT-Assistant

Brief: _Build an assistant for crane operators and shift supervisors at Eastgate Container Terminal. It should answer questions from our crane operations procedure, such as wind limits, stowing, rain and visibility rules, and shift handover. Before a lift they should also be able to ask it for the current wind and weather conditions in Rotterdam._

Model: `qwen2.5:3b` (agent, generator and judge). Tokens used: 141,894. Wall clock: 3.8 min. Eval seed 11.

## Bottom line

Final pass rate on the **hold-out** cases (never used to tune anything): **83%** (5/6), 95% interval 44% to 97%.
Dev pass rate went from 86% to 86% over 3 optimizer iteration(s). The dev number is optimistic, because the optimizer looked at those cases.

Usable with caution. It gets most things right but the failures below are real, so do not leave it unattended on anything that matters. Only 6 cases behind this number, which is too few to call it either way.

## Scorecard

| step | set | cases | pass rate | mean score | retrieval | prompt | halluc. | wrong refusal |
|---|---|---|---|---|---|---|---|---|
| baseline | dev | 14 | 86% | 0.86 | 0 | 0 | 1 | 1 |
| iteration 1 (rolled back) | dev | 14 | 86% | 0.86 | 0 | 0 | 1 | 1 |
| iteration 2 (rolled back) | dev | 14 | 86% | 0.86 | 0 | 0 | 1 | 1 |
| baseline | hold-out | 6 | 83% | 0.88 | 0 | 1 | 0 | 0 |
| final | hold-out | 6 | 83% | 0.88 | 0 | 1 | 0 | 0 |

Score by case type on the final definition:

| type | dev | hold-out |
|---|---|---|
| ambiguous | 2/3 | 1/2 |
| answerable | 3/3 | 1/1 |
| out_of_scope | 6/7 | 3/3 |
| tool | 1/1 | - |

## What happened in each iteration

**Iteration 1**: dev 86% before, 86% after.
- `fix_raise_min_coverage` for hallucination: retrieval.min_coverage 0.3 -> 0.45 (weakly supported questions are refused without calling the model)
- fixed: none; broke: none; **rolled back**

**Iteration 2**: dev 86% before, 86% after.
- `fix_strict_grounding` for hallucination: added strict grounding + 'refuse when only mentioned in passing' rules to the extra_rules section
- fixed: none; broke: none; **rolled back**

**Iteration 3**: dev 86% before.
- stopped: no untried fix left for the remaining failure categories

## Prompt tournament

| candidate | dev pass rate | mean score | prompt chars |
|---|---|---|---|
| plain (winner) | 86% | 0.86 | 2474 |
| checklist | 86% | 0.86 | 2649 |
| strict_quote | 86% | 0.86 | 2710 |

## What still fails and why

### prompt defect (1)

The right context was in front of the model and it still missed or garbled the specific facts. This is the model's own limit more than a configuration problem.

- [holdout] _When wind speed hits 40 knots, what must be done and how long does it take?_  
  got `answered`: When the forecast mean wind speed exceeds 40 knots, all cranes must be stowed and storm pins fitted. Stowing takes about 25 minutes per cra…  
  why it failed: context was fine but the answer left out or got wrong the key facts / ignored the format or tool rules; missing facts: cranes must be moved to the stowage position on t…

### hallucination (1)

The agent answered something the documents do not support (or answered an out-of-scope question). A 3B model fills gaps with plausible text unless the retrieval gate stops it earlier.

- [dev] _What are the specific wind speeds at which crane operations should be halted based on Eastgate Container Terminal's guidelines?_  
  got `answered`: Crane operations should be halted when the mean wind speed at crane height reaches 25 knots. Gusts above 35 knots require the spreader to b…  
  why it failed: answered a question that is out of scope instead of refusing; answered an out-of-scope question (best retrieval coverage 0.227)

### wrong refusal (1)

The agent had what it needed but still declined. Usually the coverage gate is too tight for loosely worded questions, or the refusal rules are too eager.

- [dev] _When do shifts change and who's in charge?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)

## Groundability guard

- **Not supported by the documents:** Compliance with safety protocols (nothing usable in the documents (coverage 0.24); No additional information is missing.). Agent was told to refuse it.

## Tools

- csv_lookup: not attached - no csv file in the document folder
- calculator: not attached - no sentence in the brief asks for this
- weather_lookup: **attached** - a sentence in the brief asks for it
- current_date: not attached - no sentence in the brief asks for this

## How far to trust the judge

Before trusting the scores I fed the judge answers whose correct verdict I already knew: overall it got 95% of 20 checks right.

- good: 4/4
- wrong: 4/4
- padded_wrong: 3/4
- fact_first: 4/4
- fact_last: 4/4

The LLM was consulted for borderline fact matches 2 times and changed the verdict 0 times; borderline groundedness checks: 0.

## Limitations you should know about

- The eval set has 20 cases (6 hold-out). One case moves the pass rate by several points, so small differences are noise.
- The test questions were written by the same small model that is being tested, then filtered by code. Lexical filters catch a lot but not everything, and a model tends to write questions it can answer.
- Agent and judge are both `qwen2.5:3b`. The judge mostly runs deterministic checks, but any LLM-judged borderline case could be biased towards its own phrasing.
- Groundedness is measured by word and number overlap with the retrieved text. It catches invented numbers well and subtle misreadings poorly.
- Retrieval is BM25 only. There are no embeddings, so synonyms are handled only through the optional query-expansion step.

