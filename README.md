# Baza

> **Lab Academy starter.** This is the tested reference build of Retrieval Labs for AI Engineers, Lab 13:
> [Lab 13: ship it](https://claudistack.vercel.app/learn/rag-labs/lab-13-ship-it). Start your own copy with **Use this template** above, or:
>
> ```bash
> gh repo create my-baza --template HEKNOWSME/lab-academy-baza --public --clone
> ```
>
> Then follow the lesson: run the tests, push, and watch GitHub Actions go green. Make it yours by changing
> one thing the lesson's *Your project* asks for, and keep the tests passing.

*Baza* means "ask" in Kinyarwanda. It is a question desk for a public information office: it finds the passages of a document collection that answer a question, **quotes** the answer with its **source**, and says **"Not in the documents."** when they do not contain it.

```text
$ python baza.py rwanda_docs.json "When is Umuganda held?" --models rag_vectors.json
Umuganda is a national holiday in Rwanda taking place on the last Saturday of every month for mandatory
nationwide community service from 08:00 to 11:00.
Source: Umuganda (https://en.wikipedia.org/wiki/Umuganda)

$ python baza.py rwanda_docs.json "How much does a bus ticket to Huye cost?" --models rag_vectors.json
Not in the documents.
```

Without the models, the words desk quotes "In the pre-colonial era, there were two forms of what is now known as Umuganda day: Ubudehe and Umuganda." for the first question: a sentence full of the question's words that does not answer it. That is why the models are the shipped desk.

Every answer is a sentence of the documents, so it can be checked against its source. Nothing is generated unless you switch on a writer, and then a written answer goes out only when every claim traces to a passage.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest -q                          # 30 passed
python baza.py rwanda_docs.json --evaluate questions.csv --scores sentence_scores.json --gate
python baza.py rwanda_docs.json "When is Umuganda held?"                 # words only, NumPy only
pip install sentence-transformers                                        # optional: the model desk
python baza.py rwanda_docs.json "When is Umuganda held?" --models rag_vectors.json
```

`rwanda_docs.json` is a list of documents `{"id", "title", "url", "text"}` with headings as lines like `== History ==`. `questions.csv` has the columns `id`, `question`, `doc` and `answer`: `answer` is a short text a correct quote contains, and an empty `doc` marks a question the documents cannot answer. Exit code 0 means success; 1 means a file was wrong or, with `--gate`, that the desk may not ship.

## Three desks

| Desk | How | Needs |
|---|---|---|
| Words | BM25 search and the word rule: the sentence that carries most of the question | NumPy |
| Models (shipped) | MiniLM and BM25 mixed 80/20, the 20 best chunks reranked by a cross-encoder, every sentence of the 5 best scored with its title; the best sentence of the 3 best passages is quoted unless it scores below 4 | `sentence-transformers`, `rag_vectors.json`, about 180 MB of models |
| Models + writer | A language model may answer in its own words; its reply goes out only if every claim is supported by a sentence of the passages it was given, otherwise the visitor gets the quote | an OpenAI-compatible server (`--writer-url`) |

`--scores sentence_scores.json` replays the models' scores for the course questions, so tests and the workflow need no download. The live models were checked against them: the same 3 passages and the same quote for all 152 questions.

## The gate

`--evaluate questions.csv --gate` asks the desk every question as a visitor would, prices a wrong answer at 3 and a wrong refusal at 1, and lets the desk ship only if at least half of the answerable questions are right **and** it costs less than a desk that refuses everything. The workflow runs it on every push.

## Model card

**Intended use.** First answers to factual questions about Rwanda from 57 public articles, at an information desk where a person is available. **Not** for legal, medical or official decisions, and not a replacement for the documents: every answer shows its source so the visitor can read it.

**Data.** 57 English Wikipedia articles about Rwanda (text CC BY-SA 4.0; each with its URL and revision id), cut into 1,386 chunks of 120 words overlapping by 30. 112 questions written for the course: 96 with an exact answer text in the articles and 16 the articles cannot answer; 40 more in visitors' plain wording.

**Models.** [sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for question and chunk vectors, [cross-encoder/ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2) for reranking and sentence scores (both Apache-2.0).

**Results** (`desk_report`; cost 3 per wrong answer, 1 per wrong refusal; refusing everything costs 0.86 on the course questions and 1.00 on plain ones):

| Desk | Questions | Right | Wrong | Refused | Silent answered | Cost | Gate |
|---|---|---|---|---|---|---|---|
| Words | 112 course | 31 | 44 | 21 | 11 of 16 | 1.66 | fails |
| **Models, threshold 4** | 112 course | **61** | 21 | 14 | 2 of 16 | **0.74** | **passes** |
| Models + Qwen2.5-0.5B writer | 112 course | 53 | 29 | 14 | 2 of 16 | 0.96 | fails |
| Models, threshold 4 | 40 plain | 9 | 13 | 18 | – | 1.43 | fails |

**Limits.**

- **Plain wording.** On questions worded like a visitor rather than like the articles, the desk is right on 9 of 40 and costs more than sending everyone to a person. Offer a person next to every answer.
- **Faithful is not right.** A quote is always faithful to its source, but 21 of the course quotes do not hold the labelled answer (a few say it in other words; most quote the wrong sentence).
- **The writer stays off.** With Qwen2.5-0.5B-Instruct, 17 replies passed the faithfulness check but only 3 held the answer; they replaced 11 right quotes. Fragments like "2002" pass any word-share check. Any writer must pass the gate on your own questions first.
- **The articles change.** Answers are as of the articles' revisions; re-index with `changes` and `refresh_vectors` (fingerprints, not positions) and run the gate again.
- **English only.** The models and the stemmer are English; questions in Kinyarwanda are not supported.
- **16 silent questions** are few: the refusal rate on new silent questions is uncertain (Lab 9's interval).
