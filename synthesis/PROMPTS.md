# Synthesis prompts

All demo documents are fictional and were synthesized by an LLM, not taken from a real company.
The assignment allows this as long as the prompts are committed, so here they are. The generated text
is in `hr_src/` and `spares_src/`; `make_demo_docs.py` turns it into the PDFs/CSV in `demos/*/docs/`.

## HR policy set (3 PDFs)

> Write three short internal HR policy documents for a made-up shipping company called Harbourline Marine
> Services, for its shore-based staff: (1) a Leave Policy, (2) a Travel and Expense Policy, (3) a document on
> Working Arrangements and Conduct. Each should be 9-10 numbered sections of 2-5 sentences, plain business
> English, with concrete numbers (days, amounts in USD, deadlines, approval limits) so that questions can have
> exactly one right answer. Make the documents touch each other in a few places (for example weekend business
> travel and compensatory off, sick leave while working remotely) so that some questions need two documents.
> Deliberately do NOT include salary scales, bonus rules, pension or health insurance: the demo needs
> topics the documents cannot support.

## Ship-spares procurement set (1 CSV + 3 PDFs)

> For the same fictional company, write: (1) supplier terms from a Rotterdam-based supplier "Nordmar Marine
> Supplies AS", (2) supplier terms from a Singapore-based supplier "Pacifica Ship Chandlers Pte Ltd", (3) an
> internal spares procurement procedure. Numbered sections, concrete numbers (payment days, discount
> thresholds, freight rules, expedite surcharges, return windows, approval limits). The two suppliers should
> have different terms on the same topics so comparisons are possible. Also produce a 40 row spares catalogue
> csv with columns part_no, description, category, supplier, unit_price_usd, stock_qty, lead_time_days,
> min_order_qty, criticality (A/B/C). Do not include anything about tracking the status of open purchase
> orders: the demo needs a request the documents cannot support.

## Unseen-brief smoke test (port crane operations)

> Write a short 2 page standard operating procedure for ship-to-shore crane operations at a fictional port
> terminal, as plain text with numbered headings: wind limits for lifting, rain and visibility rules, who can
> suspend operations, handling of out-of-service cranes, and shift handover. Include concrete wind speed
> limits in knots.
