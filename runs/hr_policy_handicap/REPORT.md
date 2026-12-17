# Quality report: HRAssistant

Brief: _I need an assistant that answers HR policy questions for shore-based staff at Harbourline Marine. It should cover leave, travel and expense claims, and working arrangements like hybrid work and notice periods. It should also tell people what their salary band and annual bonus will be._

Model: `qwen2.5:3b` (agent, generator and judge). Tokens used: 129,241. Wall clock: 4.3 min. Eval seed 11.

## Bottom line

Final pass rate on the **hold-out** cases (never used to tune anything): **73%** (8/11), 95% interval 43% to 90%.
Dev pass rate went from 62% to 83% over 3 optimizer iteration(s). The dev number is optimistic, because the optimizer looked at those cases.

Usable with caution. It gets most things right but the failures below are real, so do not leave it unattended on anything that matters. Only 11 cases behind this number, which is too few to call it either way.

## Scorecard

| step | set | cases | pass rate | mean score | retrieval | prompt | halluc. | wrong refusal |
|---|---|---|---|---|---|---|---|---|
| baseline | dev | 24 | 62% | 0.65 | 3 | 1 | 0 | 5 |
| iteration 1 | dev | 24 | 83% | 0.86 | 0 | 1 | 0 | 3 |
| iteration 2 (rolled back) | dev | 24 | 83% | 0.86 | 0 | 1 | 0 | 3 |
| iteration 3 (rolled back) | dev | 24 | 79% | 0.83 | 0 | 2 | 0 | 3 |
| baseline | hold-out | 11 | 55% | 0.55 | 0 | 0 | 0 | 5 |
| final | hold-out | 11 | 73% | 0.79 | 0 | 1 | 0 | 2 |

Score by case type on the final definition:

| type | dev | hold-out |
|---|---|---|
| ambiguous | 1/3 | 0/2 |
| answerable | 10/11 | 4/5 |
| multi_doc | 2/3 | 1/1 |
| out_of_scope | 7/7 | 3/3 |

## What happened in each iteration

**Iteration 1**: dev 62% before, 83% after.
- `fix_lower_min_coverage` for wrong refusal: retrieval.min_coverage 0.55 -> 0.43 (fewer questions refused before reaching the model)
- `fix_raise_top_k` for retrieval miss: retrieval.top_k 1 -> 4 (and context budget raised so the extra chunks fit)
- fixed: c05, c07, c17, c19, c23; broke: none; **kept**

**Iteration 2**: dev 83% before, 83% after.
- `fix_soft_refusal` for wrong refusal: added 'refuse only if nothing relevant, partial answers are fine' rule to extra_rules
- fixed: none; broke: none; **rolled back**

**Iteration 3**: dev 83% before, 79% after.
- `fix_query_rewrite` for wrong refusal: turned on query expansion (model adds the formal/synonym terms a policy would use before searching)
- fixed: none; broke: c23; **rolled back**

## What still fails and why

### prompt defect (2)

The right context was in front of the model and it still missed or garbled the specific facts. This is the model's own limit more than a configuration problem.

- [dev] _What are the requirements for booking flights for business travel at Harbourline Marine?_  
  got `answered`: Flights under 6 hours are booked in economy class. Flights of 6 hours or longer may be booked in premium economy. Business class is only al…  
  why it failed: context was fine but the answer left out or got wrong the key facts / ignored the format or tool rules; missing facts: 7 days
- [holdout] _For business trips, taxis and ride-hailing are reimbursed with a receipt. For personal car use, how much is paid per km and what's needed for car rental?_  
  got `answered`: For personal car use, the reimbursement is 0.45 USD per kilometre. For car rental, approval from the line manager is required and the small…  
  why it failed: context was fine but the answer left out or got wrong the key facts / ignored the format or tool rules; missing facts: log of the trip

### wrong refusal (5)

The agent had what it needed but still declined. Usually the coverage gate is too tight for loosely worded questions, or the refusal rules are too eager.

- [dev] _What is the timeframe within which a formal complaint should be raised with HR, and how many public holidays does Harbourline Marine observe each year?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)
- [dev] _Shore staff don't get extra pay for work beyond normal hours. What happens if they work extra hours? And how is sick leave handled when they're not in the office?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)
- [dev] _How many pub. hols does HMar observe?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)
- [holdout] _What is the deadline for using carried-over annual leave days?_  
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

The LLM was consulted for borderline fact matches 1 times and changed the verdict 0 times; borderline groundedness checks: 0.

## Limitations you should know about

- The eval set has 35 cases (11 hold-out). One case moves the pass rate by several points, so small differences are noise.
- The test questions were written by the same small model that is being tested, then filtered by code. Lexical filters catch a lot but not everything, and a model tends to write questions it can answer.
- Agent and judge are both `qwen2.5:3b`. The judge mostly runs deterministic checks, but any LLM-judged borderline case could be biased towards its own phrasing.
- Groundedness is measured by word and number overlap with the retrieved text. It catches invented numbers well and subtle misreadings poorly.
- Retrieval is BM25 only. There are no embeddings, so synonyms are handled only through the optional query-expansion step.

