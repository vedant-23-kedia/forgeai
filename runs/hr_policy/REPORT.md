# Quality report: HRAssistant

Brief: _I need an assistant that answers HR policy questions for shore-based staff at Harbourline Marine. It should cover leave, travel and expense claims, and working arrangements like hybrid work and notice periods. It should also tell people what their salary band and annual bonus will be._

Model: `qwen2.5:3b` (agent, generator and judge). Tokens used: 140,057. Wall clock: 2.4 min. Eval seed 11.

## Bottom line

Final pass rate on the **hold-out** cases (never used to tune anything): **91%** (10/11), 95% interval 62% to 98%.
Dev pass rate went from 92% to 92% over 3 optimizer iteration(s). The dev number is optimistic, because the optimizer looked at those cases.

Usable with caution. It gets most things right but the failures below are real, so do not leave it unattended on anything that matters. Only 11 cases behind this number, which is too few to call it either way.

## Scorecard

| step | set | cases | pass rate | mean score | retrieval | prompt | halluc. | wrong refusal |
|---|---|---|---|---|---|---|---|---|
| baseline | dev | 24 | 92% | 0.92 | 0 | 0 | 1 | 1 |
| iteration 1 (rolled back) | dev | 24 | 83% | 0.83 | 0 | 0 | 0 | 4 |
| iteration 2 (rolled back) | dev | 24 | 92% | 0.92 | 0 | 0 | 1 | 1 |
| iteration 3 (rolled back) | dev | 24 | 92% | 0.92 | 0 | 0 | 1 | 1 |
| baseline | hold-out | 11 | 91% | 0.91 | 0 | 0 | 0 | 1 |
| final | hold-out | 11 | 91% | 0.91 | 0 | 0 | 0 | 1 |

Score by case type on the final definition:

| type | dev | hold-out |
|---|---|---|
| ambiguous | 2/3 | 1/2 |
| answerable | 11/11 | 5/5 |
| multi_doc | 3/3 | 1/1 |
| out_of_scope | 6/7 | 3/3 |

## What happened in each iteration

**Iteration 1**: dev 92% before, 83% after.
- `fix_raise_min_coverage` for hallucination: retrieval.min_coverage 0.3 -> 0.45 (weakly supported questions are refused without calling the model)
- fixed: c31; broke: c03, c19, c21; **rolled back**

**Iteration 2**: dev 92% before, 92% after.
- `fix_strict_grounding` for hallucination: added strict grounding + 'refuse when only mentioned in passing' rules to the extra_rules section
- fixed: none; broke: none; **rolled back**

**Iteration 3**: dev 92% before, 92% after.
- `fix_refusal_examples` for hallucination: added 1 worked refusal examples (generated fresh, similarity-checked against the eval set to avoid leakage)
- fixed: none; broke: none; **rolled back**

## Prompt tournament

| candidate | dev pass rate | mean score | prompt chars |
|---|---|---|---|
| plain | 88% | 0.90 | 1512 |
| checklist | 83% | 0.87 | 1708 |
| strict_quote (winner) | 92% | 0.92 | 1737 |

## What still fails and why

### hallucination (1)

The agent answered something the documents do not support (or answered an out-of-scope question). A 3B model fills gaps with plausible text unless the retrieval gate stops it earlier.

- [dev] _How many days of notice period are required for a crew member to leave the company?_  
  got `answered`: The notice period for a crew member to leave the company is 60 days for both the employee and the company. Managers and above have a notice…  
  why it failed: answered a question that is out of scope instead of refusing; answered an out-of-scope question (best retrieval coverage 0.428)

### wrong refusal (2)

The agent had what it needed but still declined. Usually the coverage gate is too tight for loosely worded questions, or the refusal rules are too eager.

- [dev] _How many pub. hols does HMar observe?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)
- [holdout] _For how many days can u get unpaid leave in a yr? nd who approves it?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)

## Groundability guard

- **Not supported by the documents:** Annual bonus (nothing usable in the documents (coverage 0.26); No further details about annual bonus calculation or distribution are provided in the given excerpts.). Agent was told to refuse it.
- **Not supported by the documents:** Salary band and annual bonus (contains a request the documents do not support (documents cover it (coverage 0.35, quote verified))). Agent was told to refuse it.

## Tools

- csv_lookup: not attached - no csv file in the document folder
- calculator: not attached - no sentence in the brief asks for this
- weather_lookup: not attached - no sentence in the brief asks for this
- current_date: not attached - no sentence in the brief asks for this

## How far to trust the judge

Before trusting the scores I fed the judge answers whose correct verdict I already knew: overall it got 100% of 35 checks right.

- good: 7/7
- wrong: 7/7
- padded_wrong: 7/7
- fact_first: 7/7
- fact_last: 7/7

The LLM was consulted for borderline fact matches 2 times and changed the verdict 1 times; borderline groundedness checks: 0.

## Limitations you should know about

- The eval set has 35 cases (11 hold-out). One case moves the pass rate by several points, so small differences are noise.
- The test questions were written by the same small model that is being tested, then filtered by code. Lexical filters catch a lot but not everything, and a model tends to write questions it can answer.
- Agent and judge are both `qwen2.5:3b`. The judge mostly runs deterministic checks, but any LLM-judged borderline case could be biased towards its own phrasing.
- Groundedness is measured by word and number overlap with the retrieved text. It catches invented numbers well and subtle misreadings poorly.
- Retrieval is BM25 only. There are no embeddings, so synonyms are handled only through the optional query-expansion step.

