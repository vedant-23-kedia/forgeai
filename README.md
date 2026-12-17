# ForgeAI

**Vedant Kedia, UPES Dehradun** - submission for the OceanAI Jr. GenAI Engineer assignment, "The Agent That Builds Agents".

ForgeAI takes a one-paragraph brief and a folder of documents, interviews the requester, writes a requirements document, builds a small RAG agent, generates a test set from the documents, scores the agent, fixes what it can (at most 3 rounds) and hands everything back with a report that says what still fails. Everything runs locally on a small open model (`qwen2.5:3b` through Ollama, on a 4 GB laptop GPU).

I tried to build the checks first and the clever parts second. A 3B model lies a lot, so most stages have a plain-code check standing behind the model.

## Run it

```bash
ollama pull qwen2.5:3b
pip install -r requirements.txt

# unattended, the model answers its own clarifying questions
python -m forgeai.factory --brief demos/port_cranes/brief.txt --docs demos/port_cranes/docs --out runs/my_run --auto

# with a person: clarifying questions on the terminal + approve/edit requirements before anything is generated
python -m forgeai.factory --brief demos/hr_policy/brief.txt --docs demos/hr_policy/docs --out runs/hr --interactive --review

# chat with whatever came out
python -m forgeai.chat runs/hr_policy/agent_definition.json

# or the web UI (factory + chat)
streamlit run app.py

python -m pytest tests          # 14 tests, no model needed
```

Useful flags: `--answers file.json` (scripted requester), `--no-tournament`, `--max-minutes N` / `--max-tokens N` (budget), `--handicap` (see below).

## What happens in a run

1. **Intake** (`intake.py`). Reads the brief and a profile of the folder, asks at most 5 questions (the cap is enforced in code), writes `requirements.json/.md`: scope, audience, tone, must-answer, must-refuse, assumptions.
2. **Tool selection** (`groundability.py`). For each tool in the registry (csv lookup, calculator, open-meteo weather, current date) the model gets a yes/no for every sentence of the brief: does *this* sentence ask for *this* ability? No sentence, no tool. The evidence sentence is saved.
3. **Groundability guard** (`groundability.py`). Each thing the brief asks for is checked against the documents with retrieval coverage and a model verdict that has to include a quote I can find in the text. Unsupported requests are flagged, moved to the refuse list, and become out-of-scope test cases. If most of the brief is unsupported nothing is built.
4. **Eval generator** (`evalgen.py`). Cases are generated from the documents and then filtered by code: key facts have to be verbatim in the source, they have to actually answer the question (checked on the source sentence), no duplicates. Types: answerable, multi-document, ambiguous, out-of-scope, tool. Calculation answers are computed in Python, not by the model. Split into dev and hold-out; the optimizer never sees hold-out. Prompts are in `forgeai/prompts/evalgen_*.txt`.
5. **Agent generator** (`generator.py`). Writes `agent_definition.json`: system prompt (stored as named sections), chunking and BM25 settings (derived from the corpus), tools, output contract (json with `status` answered/refused/clarify + sources), refusal message. Three candidate prompt styles are tried on the dev set and the best one wins (the prompt tournament).
6. **Judge** (`judge.py`). Mostly deterministic: facts matched after normalising, numbers must match exactly, groundedness = numbers and words must appear in the retrieved text or tool output, refusal read from the structured status. The model is only asked about borderline facts and can only upgrade them, one yes/no per fact, never comparing two answers and never rating "quality". That is how I kept position, verbosity and (mostly) self-preference bias out. A self-test feeds it answers I know the verdict of (good, wrong, padded, reordered) and reports its accuracy.
7. **Critic-optimizer** (`optimizer.py`, `evaluate.py`). Every failure gets one of four categories by fixed rules (retrieval miss, prompt defect, hallucination, wrong refusal). The biggest category gets its next untried fix (e.g. more top_k, query expansion, stricter grounding rules, a rewritten style section), then the dev set is re-run. If the dev score didn't improve the change is rolled back and never retried. Max 3 iterations, set as a constant. All of it goes to `iteration_log.json`.
8. **Report** (`report.py`). Built from the artifacts, no model involved: scorecard per step, hold-out score with a confidence interval, each remaining failure with its reason, judge accuracy, limitations.

## The demo runs

All three are committed in full under `runs/` (requirements, tool and groundability decisions, eval set, both agent definitions, iteration log, scorecard, report). Documents are synthetic, made up for a fictional company; the prompts used to write them are in `synthesis/PROMPTS.md`. `requester_answers.json` in each demo folder are scripted answers I wrote to play the requester.

| run | what it is | cases (dev/hold-out) | dev pass rate | hold-out pass rate | optimizer |
|---|---|---|---|---|---|
| `runs/hr_policy` | 3 HR policy PDFs, no tools, brief also asks for salary and bonus (not in the docs) | 35 (24/11) | 92% -> 92% | 91% (10/11) | all 3 changes rolled back |
| `runs/ship_spares` | catalogue CSV + 3 PDFs, csv lookup + calculator + date tools, brief also asks for open PO status (not in the docs) | 30 (21/9) | 86% -> 86% | 100% (9/9) | all 3 changes rolled back |
| `runs/port_cranes` | one plain-text crane SOP, weather tool (live open-meteo call), run fully `--auto` | 20 (14/6) | 86% -> 86% | 83% (5/6) | all 2 changes rolled back |
| `runs/hr_policy_handicap` | HR again but starting from a deliberately weak config (`--handicap`: top_k 1, big chunks, strict coverage gate) | 35 (24/11) | 63% -> 83% | 55% -> 73% | 1 change kept, 2 rolled back |

How to read this honestly:

- On the normal runs the starting agent was already decent, so the optimizer mostly *rejected* its own ideas because they did not help on the dev set (in the spares run one of them pushed hallucinations from 0 to 3, which is exactly what the rollback is for). I did not want to hide that behind a number that goes up.
- The handicap run is there to show the loop does something real: starting from a bad configuration it lifted the dev set and, more convincingly, the untouched hold-out set (55% -> 73%).
- Hold-out sets are 6 to 11 cases. The report prints a 95% interval (e.g. 44%-97% for the crane run) and says "too few cases" itself. Please do not read 100% as 100%.
- Judge self-test accuracy: 100%, 100%, 95%, 100%.
- Groundability: both gaps I planted were caught (salary/bonus in HR, purchase-order status in spares). It is not perfect: "salary band" on its own slipped through as supported and was only caught as part of "salary band and annual bonus". Details are in each run's `groundability.json`.
- The ship-spares multi-document cases fail on dev (0/2). They are compound questions that need two supplier documents and the 3B model often answers from just one.

## Things that went wrong on the way (and what I changed)

These are real, and the evals are what found them:

- My first judge self-test scored 52%. The controls were badly designed, not the judge. Fixed and now 95-100%.
- Some generated test cases had facts that did not answer their own question (taxi reimbursement vs. the mileage rate). Added a relevance check on the source sentence.
- The agent invented unit prices for the calculator because its tool planner never saw the retrieved rows. The judge flagged it as ungrounded. The planner now sees the excerpts and must take numbers from them; the four calculation cases went from 0/4 to 4/4.
- Asking a 3B model "is this tool needed?" gave "no" to everything; asking it per sentence worked. Also, trusting the model's own labels for "this topic needs a calculator" made the guard abort a perfectly good HR run, so that was removed.
- Two-source questions written in one shot were nonsense, so multi-doc cases are now built by merging two validated single-source questions.

## Limits

- Agent, test writer and judge are the same 3B model. Verbatim-fact validation and deterministic judging reduce the problem, they do not remove it.
- Retrieval is BM25 only. Typos and slang ("Wh Chqrs take 10 wdks?") are the main reason for the wrong refusals that remain.
- Groundedness is word/number overlap, so invented numbers are caught well and subtle misreadings are not.
- The unattended `--auto` mode lets the model answer its own clarifying questions. Those answers are labelled as assumptions in the requirements.

## Not done

Stretch goals I did: human checkpoint (CLI `--review` and the Streamlit approve/edit step), prompt tournament, budget enforcement (token/time caps, early stop when an iteration stops paying), Streamlit UI.
Not done: hosting (the app needs a local Ollama, which free tiers cannot run), the hand-written baseline comparison, regression mode.

## Layout

```
forgeai/            the package (one module per stage, prompts/ holds every prompt as a text file)
demos/              briefs, documents, scripted requester answers for the demos
synthesis/          prompts + sources used to synthesise the demo documents, and the script that builds the PDFs/CSV
runs/               full artifacts of every demo run
tests/              unit tests (fake model, no Ollama needed)
app.py              Streamlit UI
```
