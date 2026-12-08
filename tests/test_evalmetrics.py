from trident import evalmetrics as em
from trident.llm import HashEmbedder


class Judge:
    """Scripted judge: generation prompts return canned lines; verdict prompts say yes iff an item contains 'good'."""

    name = "judge"

    def __init__(self, claims="good one\nbad one\ngood two\ngood three"):
        self.claims = claims

    def complete(self, messages, temperature=0.0, max_tokens=None):
        sys_, user = messages[0]["content"], messages[-1]["content"]
        if "factual claims" in sys_ or "questions that the given answer" in sys_:
            return self.claims
        items = user.split("ITEMS:\n")[-1].splitlines()
        return "\n".join(f"{ln.split('.')[0]}: {'yes' if 'good' in ln else 'no'}" for ln in items if ln.strip())

    stream = complete


def test_faithfulness_fraction_and_refusal():
    assert em.faithfulness(Judge(), "x [1]", ["ctx"], llm_claims=True) == 0.75
    assert em.faithfulness(Judge(), "I couldn't find that in the indexed documents.", []) == 1.0


def test_context_precision_is_rank_sensitive():
    j = Judge()
    good_first = em.context_precision(j, "q", "good ref", ["good a", "bad b"])
    good_last = em.context_precision(j, "q", "good ref", ["bad b", "good a"])
    assert good_first == 1.0 and good_last == 0.5
    assert em.context_precision(j, "q", "r", []) == 0.0


def test_context_recall_and_correctness():
    assert em.context_recall(Judge(), "good. bad.", ["good ctx"]) in (0.0, 0.5, 1.0)
    emb = HashEmbedder()
    same = em.answer_correctness(emb, "24 days of leave [1]", "24 days of leave")
    diff = em.answer_correctness(emb, "unrelated words entirely", "24 days of leave")
    assert same > 0.9 > diff


def test_answer_relevancy_prefers_on_topic_regeneration():
    emb = HashEmbedder()
    on = em.answer_relevancy(Judge("How many days of annual leave do employees get?"), emb, "How many days of annual leave do employees get?", "24 days")
    off = em.answer_relevancy(Judge("What is the boiling point of mercury?"), emb, "How many days of annual leave do employees get?", "24 days")
    assert on > off and on > 0.95


def test_token_f1_edges():
    assert em.token_f1("", "a b") == 0.0 and em.token_f1("a b", "a b") == 1.0


class Rambler(Judge):
    """Ignores the batch format (like a small model); answers single items correctly."""

    def complete(self, messages, temperature=0.0, max_tokens=None):
        user = messages[-1]["content"]
        if "ITEMS:" in user:
            return "Sure! Here is my analysis of the items you provided."
        return "Yes." if "good" in user.split("ITEM:")[-1] else "No."


def test_unparseable_batch_falls_back_to_single_calls():
    assert em.context_precision(Rambler(), "q", "r", ["good a", "bad b"]) == 1.0
    assert em.context_recall(Rambler(), "good. bad.", ["ctx"]) == 0.5
