from forgeai import docs as D
from forgeai.judge import fact_match, is_refusal, Judge
from forgeai.retrieval import BM25Index
from forgeai.tools import calculator, csv_lookup, run_tool
from forgeai.util import tokens


def test_stemming_joins_related_words():
    assert tokens("approves") == tokens("approval") == tokens("approved")


def test_calculator_is_safe():
    assert calculator("12 * 45.5")["result"] == 546.0
    assert calculator("3% of 400")["result"] == 12.0
    assert "error" in calculator("__import__('os').system('echo hi')")
    assert "error" in calculator("9**99999")
    assert "error" in calculator("1/0")


def test_unknown_tool_does_not_crash():
    assert "error" in run_tool("does_not_exist", {})


def test_csv_lookup_matches_rows():
    rows = [{"part_no": "PS-5002", "description": "Lifebuoy with light", "unit_price_usd": "118"},
            {"part_no": "NM-1001", "description": "Fuel injector nozzle", "unit_price_usd": "412"}]
    out = csv_lookup(rows=rows, query="lifebuoy price")
    assert out["count"] == 1 and out["matches"][0]["part_no"] == "PS-5002"


def _chunks():
    d1 = D.Doc("leave.txt", "", "txt", "1. Annual leave entitlement\nFull time staff get 24 working days of paid annual leave each year, pro rata for joiners.\n"
               "2. Sick leave\nStaff get 10 days of paid sick leave per year and need a certificate after 2 days of absence.")
    d2 = D.Doc("travel.txt", "", "txt", "1. Expense claims\nClaims must be submitted within 30 days of return from the trip, with receipts above 25 USD.\n"
               "2. Hotel limits\nHotels are capped at 140 USD per night in tier one cities and 95 USD elsewhere.")
    return D.chunk_docs([d1, d2], {"strategy": "heading", "size": 500, "overlap": 50})


def test_retrieval_finds_right_chunk_and_flags_unknown_terms():
    idx = BM25Index(_chunks())
    top = idx.search("how many days annual leave", 2)[0]
    assert top.chunk.doc == "leave.txt" and top.coverage > 0.9
    far = idx.search("what is the capital of france", 2)
    assert not far or far[0].coverage < 0.3
    assert tokens("bonus")[0] in idx.unknown_terms("what is my annual bonus")   # terms come back stemmed


def test_fact_match_is_strict_about_numbers():
    ok, _ = fact_match("24 working days", "You get 24 working days of leave")
    assert ok
    bad, _ = fact_match("24 working days", "You get 25 working days of leave")
    assert not bad
    ok, _ = fact_match("30 days", "Claims are due within 30 days.")
    assert ok


def test_refusal_detection():
    assert is_refusal("refused", "")
    assert is_refusal("answered", "Sorry, I can't answer that from the documents.")
    assert not is_refusal("clarify", "Which leave type do you mean?")


def test_groundedness_flags_invented_numbers():
    j = Judge(llm=None, use_llm=False)
    ctx = "Staff get 24 working days of paid annual leave each year."
    assert j.check_grounded("Staff get 24 working days of annual leave.", ctx, "how many days leave")["grounded"]
    g = j.check_grounded("Staff get 30 working days of annual leave.", ctx, "how many days leave")
    assert not g["grounded"] and "30" in g["unsupported_numbers"]
