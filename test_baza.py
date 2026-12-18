import json
from pathlib import Path

import numpy as np
import pytest

from baza import (NOT_FOUND, Desk, RecordedReplies, RecordedScores, answer, best_quote, build_index, cache_key, changes,
                  check_answer, chunk_all, chunk_document, claims, desk_report, evaluate, expected, fingerprint, gate_failures,
                  is_relevant, main, normalise, numbers, read_questions, readable, refresh_vectors, scores, search, sections,
                  stem, tokenize, trace, unpack, vector_search)

HERE = Path(__file__).parent
DOCS = [
    {"id": "umuganda", "title": "Umuganda", "url": "https://example.org/umuganda",
     "text": "Umuganda is a day of community work on the last Saturday of every month.\n"
             "== History ==\nIt was re-established in 2009. People clean streets and build schools.\n"},
    {"id": "kivu", "title": "Lake Kivu", "url": "https://example.org/kivu",
     "text": "Lake Kivu lies between Rwanda and Congo.\n== Geography ==\nThe lake has a maximum depth of 475 m.\n"},
    {"id": "franc", "title": "Rwandan franc", "url": "https://example.org/franc",
     "text": "The franc is the currency of Rwanda. Its ISO code is RWF.\n"},
]


def test_sections_follow_the_headings():
    found = sections("Intro text.\n== A ==\nAbout A.\n=== A1 ===\nDeeper.\n== B ==\nAbout B.")
    assert found == [("", "Intro text."), ("A", "About A."), ("A > A1", "Deeper."), ("B", "About B.")]


def test_chunks_overlap_and_keep_every_word():
    doc = {"id": "d", "title": "D", "text": " ".join(f"w{i}" for i in range(10))}
    chunks = chunk_document(doc, size=4, overlap=1)
    assert [c["text"].split() for c in chunks] == [["w0", "w1", "w2", "w3"], ["w3", "w4", "w5", "w6"],
                                                    ["w6", "w7", "w8", "w9"]]
    assert [c["id"] for c in chunks] == ["d#1", "d#2", "d#3"]


def test_chunks_never_cross_a_heading():
    chunks = chunk_document(DOCS[0], size=50, overlap=10)
    assert [c["section"] for c in chunks] == ["", "History"]


def test_overlap_must_be_smaller_than_the_chunk():
    with pytest.raises(ValueError):
        chunk_document(DOCS[0], size=10, overlap=10)


def test_tokenize_lowercases_stems_and_drops_common_words():
    assert tokenize("When were the Schools covered?") == ["school", "cover"]
    assert stem("covering") == stem("covered") == stem("covers") == "cover"
    assert stem("bus") == "bus"


def test_bm25_matches_the_formula_for_one_word():
    chunks = chunk_all(DOCS, size=100, overlap=0)
    index = build_index(chunks, k1=1.2, b=0.75)
    tokens = [tokenize(f"{c['title']} {c['section']} {c['text']}") for c in chunks]
    n, avg = len(chunks), np.mean([len(t) for t in tokens])
    df = sum("depth" in t for t in tokens)
    idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
    expected_scores = [idf * t.count("depth") * 2.2 / (t.count("depth") + 1.2 * (0.25 + 0.75 * len(t) / avg)) for t in tokens]
    assert np.allclose(scores(index, "depth"), expected_scores)


def test_search_ranks_the_right_chunk_first_and_skips_zero_scores():
    chunks = chunk_all(DOCS)
    index = build_index(chunks)
    hits = search(index, "What is the maximum depth of Lake Kivu?", k=10)
    assert chunks[hits[0][0]]["id"] == "kivu#2"
    assert all(score > 0 for _, score in hits)
    assert search(index, "xylophone", k=5) == []


def test_unpack_restores_int8_vectors_with_their_scales():
    import base64
    raw = np.array([[127, -64], [10, 127]], dtype=np.int8)
    packed = {"rows": 2, "dims": 2, "int8": base64.b64encode(raw.tobytes()).decode(), "scale": [0.5, 0.01]}
    assert np.allclose(unpack(packed), [[63.5, -32.0], [0.1, 1.27]])


def test_vector_search_ranks_by_cosine():
    chunks = normalise(np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]))
    found = vector_search(chunks, normalise(np.array([0.0, 2.0])), k=2)
    assert [i for i, _ in found] == [2, 1] and found[0][1] == pytest.approx(1.0)


def test_answer_quotes_a_sentence_and_cites_it():
    chunks = chunk_all(DOCS)
    result = answer("What is the ISO code of the currency?", build_index(chunks), chunks)
    assert result["answer"] == "Its ISO code is RWF."
    assert result["source"]["chunk"] == "franc#1"
    assert result["source"]["url"] == "https://example.org/franc"


def test_answer_prefers_the_kind_of_text_asked_for():
    chunks = chunk_all(DOCS)
    result = answer("When was umuganda re-established?", build_index(chunks), chunks)
    assert "2009" in result["answer"]
    assert expected("How many people?").pattern == r"\d"


def test_unknown_questions_get_not_in_the_documents():
    chunks = chunk_all(DOCS)
    index = build_index(chunks)
    assert answer("Who won the football league?", index, chunks)["answer"] == NOT_FOUND
    assert answer("What is the bus fare to Huye?", index, chunks, min_coverage=0.5)["source"] is None


def test_hit_rate_and_mrr_on_labelled_questions():
    chunks = chunk_all(DOCS)
    index = build_index(chunks)
    questions = [{"question": "maximum depth of the lake", "doc": "kivu", "answer": "475 m"},
                 {"question": "Saturday community work", "doc": "umuganda", "answer": "last Saturday"},
                 {"question": "speed limit", "doc": "", "answer": ""}]
    assert is_relevant(chunks[3], questions[0]) and not is_relevant(chunks[0], questions[0])
    assert evaluate(index, chunks, questions, k=3) == {"questions": 2, "hit_rate@3": 1.0, "mrr@3": 1.0}


def test_the_real_corpus_keeps_its_measured_quality():
    docs = json.loads((HERE / "rwanda_docs.json").read_text(encoding="utf-8"))
    chunks = chunk_all(docs)
    result = evaluate(build_index(chunks), chunks, read_questions(HERE / "questions.csv"), k=3)
    assert result["questions"] == 96
    assert result["hit_rate@3"] >= 0.70          # 0.7188 when written; a drop means retrieval got worse


def test_command_line(tmp_path, capsys):
    path = tmp_path / "docs.json"
    path.write_text(json.dumps(DOCS), encoding="utf-8")
    assert main([str(path), "What is the maximum depth of Lake Kivu?"]) == 0
    out = capsys.readouterr().out
    assert "475 m" in out and "Source: Lake Kivu > Geography" in out
    assert main([str(tmp_path / "missing.json"), "anything"]) == 1


def test_best_quote_cites_the_sentence_s_own_chunk_or_refuses():
    chunks = chunk_all(DOCS)
    kivu = next(i for i, c in enumerate(chunks) if c["section"] == "Geography")
    candidates = [(0, 0, 1.5), (kivu, 0, 7.2)]
    result = best_quote(candidates, chunks, threshold=2.0)
    assert result["answer"] == "The lake has a maximum depth of 475 m."
    assert result["answer"] in chunks[kivu]["text"] and result["source"]["where"] == "Lake Kivu > Geography"
    assert best_quote(candidates, chunks, threshold=8.0)["answer"] == NOT_FOUND     # nothing scores high enough
    assert best_quote([], chunks, threshold=0.0)["answer"] == NOT_FOUND


def test_numbers_ignore_thousands_commas():
    assert numbers("519 beds, 1,000 francs and 13.2 million") == {"519", "1000", "13.2"}


def test_claims_drop_citations_and_copied_headings():
    reply = "[2] Umuganda > Etymology\nUmuganda means coming together. It began in 2009 [1]."
    assert claims(reply) == ["Umuganda means coming together.", "It began in 2009"]


def test_a_claim_is_traced_to_one_sentence_with_its_numbers():
    chunks = chunk_all(DOCS)
    kivu = [c for c in chunks if c["doc"] == "kivu"]
    assert trace("The lake has a maximum depth of 475 m.", kivu) == (1, 0)
    assert trace("The lake has a maximum depth of 480 m.", kivu) is None          # a changed number
    question = "Which island lies in Lake Kivu?"
    assert trace("The island that lies in Lake Kivu is Zanzibar.", kivu, question) is None   # only the question's words


def test_words_from_different_sentences_do_not_support_a_claim():
    chunks = chunk_all(DOCS, size=100, overlap=0)
    umuganda = [c for c in chunks if c["doc"] == "umuganda"]
    assert trace("People clean streets on the last Saturday.", umuganda, min_share=0.9) is None
    report = check_answer("Umuganda is on the last Saturday of every month. It began in 1990.", umuganda)
    assert [found is not None for _, found in report] == [True, False]


def test_readable_chunks_are_filtered_before_ranking():
    chunks = chunk_all(DOCS)
    index = build_index(chunks)
    owners = {"franc": "finance"}
    visitor = readable(chunks, owners, {"public"})
    assert visitor.tolist() == [c["doc"] != "franc" for c in chunks]
    assert all(chunks[i]["doc"] != "franc" for i, _ in search(index, "currency ISO code RWF", k=5, allowed=visitor))
    staff = readable(chunks, owners, {"public", "finance"})
    assert answer("What is the ISO code of the currency?", index, chunks, allowed=staff)["source"]["chunk"] == "franc#1"
    assert answer("What is the ISO code of the currency?", index, chunks, allowed=visitor)["source"] is None


def test_cache_key_separates_what_askers_may_read():
    assert cache_key("What is the ISO code?", {"public"}) == cache_key("what is the  ISO code", ["public"])
    assert cache_key("What is the ISO code?", {"public"}) != cache_key("What is the ISO code?", {"public", "finance"})


def test_fingerprints_follow_content_not_position():
    old = chunk_all(DOCS, size=100, overlap=0)
    edited = [dict(d) for d in DOCS]
    edited[0]["text"] = "Umuganda starts at 08:00.\n" + edited[0]["text"]          # a sentence added at the top
    new = chunk_all(edited, size=100, overlap=0)
    assert new[0]["id"] == old[0]["id"] and fingerprint(new[0]) != fingerprint(old[0])
    found = changes(old, new)
    assert [new[i]["id"] for i in found["added"]] == ["umuganda#1"]
    assert [old[i]["id"] for i in found["removed"]] == ["umuganda#1"]
    assert len(found["kept"]) == len(new) - 1


def test_refresh_encodes_only_new_content():
    old = chunk_all(DOCS, size=100, overlap=0)
    calls = []

    def encode(texts):
        calls.append(len(texts))
        return np.array([[len(t), 1.0] for t in texts])

    old_vectors = encode([c["text"] for c in old])
    edited = [dict(d) for d in DOCS]
    edited[2]["text"] = "The franc is the currency of Rwanda. Its ISO code is RWF. Coins and notes are issued.\n"
    new = chunk_all(edited, size=100, overlap=0)
    vectors, encoded = refresh_vectors(old, old_vectors, new, encode)
    assert encoded == 1 and calls == [len(old), 1]
    assert np.allclose(vectors, encode([c["text"] for c in new]))


class FixedScores:
    """A ranker that always returns the same passages and sentence scores."""
    name = "fixed"

    def __init__(self, passages, sentences):
        self.passages, self.sentences = passages, sentences

    def rank(self, question):
        return self.passages, self.sentences


class Says:
    name = "says"

    def __init__(self, reply):
        self.reply = reply

    def write(self, question, passages):
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def test_the_words_desk_answers_as_answer_does_and_the_model_desk_quotes_or_refuses():
    chunks = chunk_all(DOCS)
    index = build_index(chunks)
    question = "What is the maximum depth of Lake Kivu?"
    assert Desk(chunks, index).ask(question)["answer"] == answer(question, index, chunks)["answer"]
    kivu = next(i for i, c in enumerate(chunks) if c["section"] == "Geography")
    ranker = FixedScores([kivu, 0], [(kivu, 0, 7.5), (0, 0, 1.0)])
    assert Desk(chunks, index, ranker).ask(question)["answer"] == "The lake has a maximum depth of 475 m."
    assert Desk(chunks, index, ranker, threshold=8).ask(question)["answer"] == NOT_FOUND
    assert Desk(chunks, index, ranker, k=1).ask(question)["passages"][0]["chunk"] == chunks[kivu]["id"]


def test_a_written_answer_goes_out_only_when_every_claim_is_supported():
    chunks = chunk_all(DOCS)
    index = build_index(chunks)
    kivu = next(i for i, c in enumerate(chunks) if c["section"] == "Geography")
    ranker = FixedScores([kivu], [(kivu, 0, 7.5)])
    question = "How deep is Lake Kivu at most?"
    quote = "The lake has a maximum depth of 475 m."
    good = Desk(chunks, index, ranker, Says("Lake Kivu has a maximum depth of 475 m. [1]")).ask(question)
    assert good["written"] and good["support"][0][1] == chunks[kivu]["id"]
    for reply, reason in (("Lake Kivu is 485 m deep at most. [1]", "a claim no passage supports"),
                          ("[1]", "no claim in the reply"), ("Not in the documents.", "the writer refused"),
                          (None, "no reply"), (TimeoutError("server down"), "no reply")):
        result = Desk(chunks, index, ranker, Says(reply)).ask(question)
        assert (result["answer"], result["written"], result["fallback"]) == (quote, False, reason)
    silent = Desk(chunks, index, ranker, Says("Kivu. [1]"), threshold=9).ask(question)
    assert silent["answer"] == NOT_FOUND and silent["fallback"] is None             # no quote: the writer is not asked


def test_recorded_replies_answer_only_for_the_passages_they_were_given():
    calls = [{"id": "q1", "mode": "passages", "passages": [4, 7], "output": "Yes. [1]"},
             {"id": "q1", "mode": "closed-book", "passages": None, "output": "No."}]
    replies = RecordedReplies(calls, [{"id": "q1", "question": "Is it?"}])
    assert replies.write("Is it?", [{"number": 4}, {"number": 7}]) == "Yes. [1]"
    assert replies.write("Is it?", [{"number": 7}, {"number": 4}]) is None


def test_the_gate_asks_for_right_answers_and_a_cost_below_refusing_everything():
    report = {"questions": 10, "answerable": 8, "right_share": 0.75, "cost": 0.5}
    assert gate_failures(report) == []
    assert gate_failures({**report, "cost": 0.8})                                   # refusing all 8 also costs 0.8
    assert gate_failures({**report, "right_share": 0.4}, min_right=0.5)
    chunks = chunk_all(DOCS)
    refuse_all = Desk(chunks, build_index(chunks), FixedScores([0], [(0, 0, -5.0)]))
    questions = [{"question": "depth of Lake Kivu", "doc": "kivu", "answer": "475 m"},
                 {"question": "the bus fare", "doc": "", "answer": ""}]
    r = desk_report(refuse_all, questions)
    assert (r["refused"], r["silent refused"], r["cost"]) == (1, 1, 0.5) and gate_failures(r)


def test_the_shipped_desk_passes_its_gate_and_the_others_do_not():
    chunks = chunk_all(json.loads((HERE / "rwanda_docs.json").read_text(encoding="utf-8")))
    index = build_index(chunks)
    questions = read_questions(HERE / "questions.csv")
    recorded = RecordedScores(HERE / "sentence_scores.json", questions)
    shipped = desk_report(Desk(chunks, index, recorded), questions)
    assert gate_failures(shipped) == [] and shipped["right"] >= 61 and shipped["silent answered"] <= 2
    assert gate_failures(desk_report(Desk(chunks, index), questions))              # words alone: cost 1.66
    calls = json.loads((HERE / "llm_answers.json").read_text(encoding="utf-8"))["calls"]
    written = desk_report(Desk(chunks, index, recorded, RecordedReplies(calls, questions)), questions)
    assert written["written"] > 0 and gate_failures(written)                       # the small model stays off


def test_the_command_line_gate(capsys):
    docs, questions = str(HERE / "rwanda_docs.json"), str(HERE / "questions.csv")
    assert main([docs, "--evaluate", questions, "--scores", str(HERE / "sentence_scores.json"), "--gate"]) == 0
    assert json.loads(capsys.readouterr().out)["gate"] == "passes"
    assert main([docs, "--evaluate", questions, "--gate"]) == 1
    assert main([docs, "--evaluate", questions]) == 0                               # reports, does not gate
