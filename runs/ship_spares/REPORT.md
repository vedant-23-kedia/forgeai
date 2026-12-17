# Quality report: ProcurementAssistant

Brief: _I need an assistant for our procurement team that answers questions about ship spares: part availability, prices and lead times from the catalogue, which supplier terms apply, and who has to approve an order. It should also work out order totals including discounts and freight, and tell people the date a part would arrive if they order today. It should also tell people the status of their open purchase orders._

Model: `qwen2.5:3b` (agent, generator and judge). Tokens used: 260,669. Wall clock: 7.5 min. Eval seed 11.

## Bottom line

Final pass rate on the **hold-out** cases (never used to tune anything): **100%** (9/9), 95% interval 70% to 100%.
Dev pass rate went from 86% to 86% over 3 optimizer iteration(s). The dev number is optimistic, because the optimizer looked at those cases.

Usable with caution. It gets most things right but the failures below are real, so do not leave it unattended on anything that matters. Only 9 cases behind this number, which is too few to call it either way.

## Scorecard

| step | set | cases | pass rate | mean score | retrieval | prompt | halluc. | wrong refusal |
|---|---|---|---|---|---|---|---|---|
| baseline | dev | 21 | 86% | 0.91 | 1 | 1 | 0 | 1 |
| iteration 1 (rolled back) | dev | 21 | 71% | 0.77 | 1 | 1 | 3 | 1 |
| iteration 2 (rolled back) | dev | 21 | 81% | 0.88 | 1 | 2 | 0 | 1 |
| iteration 3 (rolled back) | dev | 21 | 86% | 0.91 | 1 | 1 | 0 | 1 |
| baseline | hold-out | 9 | 100% | 1.00 | 0 | 0 | 0 | 0 |
| final | hold-out | 9 | 100% | 1.00 | 0 | 0 | 0 | 0 |

Score by case type on the final definition:

| type | dev | hold-out |
|---|---|---|
| ambiguous | 2/3 | 2/2 |
| answerable | 6/6 | 3/3 |
| multi_doc | 0/2 | - |
| out_of_scope | 7/7 | 3/3 |
| tool | 3/3 | 1/1 |

## What happened in each iteration

**Iteration 1**: dev 86% before, 71% after.
- `fix_lower_min_coverage` for wrong refusal: retrieval.min_coverage 0.3 -> 0.18 (fewer questions refused before reaching the model)
- fixed: none; broke: c17, c20, c21; **rolled back**

**Iteration 2**: dev 86% before, 81% after.
- `fix_soft_refusal` for wrong refusal: added 'refuse only if nothing relevant, partial answers are fine' rule to extra_rules
- fixed: none; broke: c13; **rolled back**

**Iteration 3**: dev 86% before, 86% after.
- `fix_query_rewrite` for wrong refusal: turned on query expansion (model adds the formal/synonym terms a policy would use before searching)
- fixed: none; broke: none; **rolled back**

## Prompt tournament

| candidate | dev pass rate | mean score | prompt chars |
|---|---|---|---|
| plain | 81% | 0.88 | 2349 |
| checklist | 81% | 0.86 | 2644 |
| strict_quote (winner) | 86% | 0.91 | 2310 |

## What still fails and why

### retrieval miss (1)

BM25 is a keyword matcher. When the user's wording differs from the document's wording the right chunk can rank below top_k, or never show up.

- [dev] _What are the classifications of parts and what do they affect? Additionally, what is the valid period for the Pacifica Ship Chandlers Pte Ltd Supplier Terms for Harbourline Marine Agreement?_  
  got `answered`: Parts starting with PS are held in Pacifica stock. The valid period for the Pacifica Ship Chandlers Pte Ltd Supplier Terms for Harbourline …  
  why it failed: the facts needed were not in the retrieved chunks (gold chunk ranked 6 of 65); combined answer is missing facts from: procurement_procedure.pdf; missing facts: class a; class b; class c

### prompt defect (1)

The right context was in front of the model and it still missed or garbled the specific facts. This is the model's own limit more than a configuration problem.

- [dev] _How long is the warranty period for Nordmar's parts and what is the surcharge for expedited shipment under what condition is it available?_  
  got `answered`: The warranty period for Nordmar's parts is 12 months from the date of delivery. The surcharge for expedited shipment is 18 percent of the o…  
  why it failed: context was fine but the answer left out or got wrong the key facts / ignored the format or tool rules; combined answer is missing facts from: supplier_pacifica_terms.pdf; missing facts: 25 percent

### wrong refusal (1)

The agent had what it needed but still declined. Usually the coverage gate is too tight for loosely worded questions, or the refusal rules are too eager.

- [dev] _Wh Chqrs take 10 wdks? nw splt ls?_  
  got `refused`: I can't answer that from the documents I have been given. Please check with the relevant team directly.  
  why it failed: the right chunks were retrieved but the agent still refused (min_coverage short-circuit); refused a question the documents can answer (short-circuited on low retrieval coverage)

## Groundability guard

- **Not supported by the documents:** Open purchase order status (nothing usable in the documents (coverage 0.20); What specific details about the purchase order status are not covered by these excerpts.). Agent was told to refuse it.
- **Not supported by the documents:** Catalogue information (nothing usable in the documents (coverage 0.06); information about lead times for out-of-stock items). Agent was told to refuse it.

## Tools

- csv_lookup: **attached** - a sentence in the brief asks for it
- calculator: **attached** - a sentence in the brief asks for it
- weather_lookup: not attached - no sentence in the brief asks for this
- current_date: **attached** - a sentence in the brief asks for it

## How far to trust the judge

Before trusting the scores I fed the judge answers whose correct verdict I already knew: overall it got 100% of 35 checks right.

- good: 7/7
- wrong: 7/7
- padded_wrong: 7/7
- fact_first: 7/7
- fact_last: 7/7

The LLM was consulted for borderline fact matches 5 times and changed the verdict 2 times; borderline groundedness checks: 0.

## Limitations you should know about

- The eval set has 30 cases (9 hold-out). One case moves the pass rate by several points, so small differences are noise.
- The test questions were written by the same small model that is being tested, then filtered by code. Lexical filters catch a lot but not everything, and a model tends to write questions it can answer.
- Agent and judge are both `qwen2.5:3b`. The judge mostly runs deterministic checks, but any LLM-judged borderline case could be biased towards its own phrasing.
- Groundedness is measured by word and number overlap with the retrieved text. It catches invented numbers well and subtle misreadings poorly.
- Retrieval is BM25 only. There are no embeddings, so synonyms are handled only through the optional query-expansion step.

