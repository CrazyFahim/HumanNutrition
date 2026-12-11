"""Local textbook retrieval and question answering."""

import argparse
import json
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

ROOT = Path(__file__).resolve().parent
DEFAULT_PDF = ROOT / "dataset" / "RevillaMarie Kainoa-Human-Nutrition-2020.pdf"
DEFAULT_INDEX = ROOT / ".index" / "nutrition.npz"
DEFAULT_EMBEDDING_MODEL = ROOT / "model" / "all-MiniLM-L6-v2"
DEFAULT_CHAT_MODEL = ROOT / "model" / "Qwen3-0.6B"
DEFAULT_RANKER_MODEL = ROOT / "model" / "nli-MiniLM2-L6-H768"


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def chunks_from_pdf(path):
    import pymupdf
    from spacy.lang.en import English

    nlp = English()
    nlp.add_pipe("sentencizer")
    chunks = []
    with pymupdf.open(path) as pdf:
        for page in pdf:
            text = " ".join(page.get_text().split())
            sentences = [sentence.text for sentence in nlp(text).sents]
            for start in range(0, len(sentences), 10):
                passage = " ".join(sentences[start:start + 10])
                if len(passage) > 120:
                    chunks.append({"page": page.number + 1, "text": passage})
    return chunks


@lru_cache(maxsize=2)
def embedding_model(path, device):
    if not path.is_dir():
        raise ValueError(f"Local embedding model not found at {path}. See README.md.")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(str(path), device=device, local_files_only=True)


def build_index(args):
    import numpy as np

    chunks = chunks_from_pdf(args.pdf)
    if not chunks:
        raise ValueError("No indexable text found in the PDF.")
    print(f"Embedding {len(chunks)} passages from {args.pdf.name}.", file=sys.stderr)
    model_path = args.embedding_model.resolve()
    encoder = embedding_model(model_path, args.device)
    stored_path = model_path.relative_to(ROOT) if model_path.is_relative_to(ROOT) else model_path
    vectors = encoder.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=args.batch_size,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    metadata = json.dumps({
        "source": args.pdf.name,
        "embedding_model_path": stored_path.as_posix(),
        "chunks": chunks,
    }, ensure_ascii=False)

    args.index_file.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.index_file.parent, delete=False) as temp:
        temp_path = Path(temp.name)
        try:
            with temp:
                np.savez(temp, vectors=vectors, metadata=metadata)
            temp_path.replace(args.index_file)
        finally:
            temp_path.unlink(missing_ok=True)
    print(f"Saved {len(chunks)} passages to {args.index_file}")


def keyword_scores(question, chunks):
    """Score exact terminology with BM25 over the existing passage text."""
    import numpy as np

    terms = {word.rstrip("s") if len(word) > 4 else word for word in re.findall(r"[a-z0-9]+", question.lower())}
    ignored = {"a", "an", "and", "are", "be", "do", "does", "for", "how", "i", "in",
               "is", "it", "most", "of", "the", "to", "what", "when", "where", "which", "why"}
    query_terms = terms - ignored
    documents = [
        Counter(word.rstrip("s") if len(word) > 4 else word
                for word in re.findall(r"[a-z0-9]+", chunk["text"].lower()))
        for chunk in chunks
    ]
    lengths = np.array([sum(doc.values()) for doc in documents])
    normalization = 1.2 * (0.25 + 0.75 * lengths / max(lengths.mean(), 1))
    scores = np.zeros(len(chunks))
    for term in sorted(query_terms):
        counts = np.array([doc[term] for doc in documents])
        frequency = np.count_nonzero(counts)
        weight = np.log1p((len(chunks) - frequency + 0.5) / (frequency + 0.5))
        scores += weight * (2.2 * counts / (counts + normalization))
    return scores



def retrieve(args):
    import numpy as np

    if not args.index_file.is_file():
        raise ValueError(f"Index missing at {args.index_file}. Run the index command first.")
    with np.load(args.index_file, allow_pickle=False) as archive:
        vectors = archive["vectors"]
        metadata = json.loads(archive["metadata"].item())

    if "embedding_model_path" not in metadata:
        raise ValueError("This index uses the old model configuration. Run the index command again.")
    encoder = embedding_model(ROOT / metadata["embedding_model_path"], args.device)
    topic = re.match(
        r"^why (?:does|do) (.+?) (?:slow|stop|start|begin|resume|occur|happen)\b",
        args.question.lower(),
    )
    queries = [args.question, topic[1]] if topic else [args.question]
    query_vectors = encoder.encode(queries, normalize_embeddings=True)
    scores = vectors @ query_vectors[0]
    retrieval_scores = 0.6 * scores + 0.4 * (vectors @ query_vectors[-1])
    chunks = metadata["chunks"]
    semantic_order = np.argsort(-retrieval_scores, kind="stable")
    keyword = keyword_scores(args.question, chunks)
    keyword_order = np.argsort(-keyword, kind="stable")
    combined = np.zeros(len(chunks))
    combined[semantic_order] = 1 / (20 + np.arange(len(chunks)))
    matches = keyword_order[keyword[keyword_order] > 0]
    combined[matches] += 0.65 / (20 + np.arange(len(matches)))
    hybrid_order = np.argsort(-combined, kind="stable")
    dense_head = semantic_order[:min(3, args.top_k // 2)]
    anchors = []
    if topic and args.top_k >= 4 and " and " in args.question.lower():
        topic_scores = vectors @ query_vectors[-1]
        first = int(topic_scores.argmax())
        anchors.append(first)
        next_page = [i for i, chunk in enumerate(chunks)
                     if chunk["page"] == chunks[first]["page"] + 1]
        if next_page:
            anchors.append(max(next_page, key=topic_scores.__getitem__))
    indices = list(dict.fromkeys([*anchors, *dense_head, *hybrid_order]))[:args.top_k]
    results = [
        {
            **chunks[index], "score": float(scores[index]),
            "keyword_score": float(keyword[index]), "topic_anchor": index in anchors,
        }
        for index in indices
    ]
    return metadata["source"], results


MIN_SUPPORT_SCORE = 0.5
MIN_EXCERPT_SIMILARITY = 0.48


class RankedDraft(NamedTuple):
    answer: str
    page: int
    support: float
    excerpt: str
    similarity: float
    rank_score: float


def evidence_windows(passages):
    evidence = []
    seen = set()
    for passage in passages:
        sentences = re.split(r"(?<=[.!?])\s+", passage["text"])
        windows = [passage["text"]]
        for start, sentence in enumerate(sentences):
            if len(sentence.split()) < 6 or re.search(r"https?://|\s\|\s", sentence):
                continue
            windows.append(sentence)
            if start + 1 < len(sentences):
                windows.append(" ".join(sentences[start:start + 2]))
            if start + 2 < len(sentences):
                windows.append(" ".join(sentences[start:start + 3]))
        for window in windows:
            key = passage["page"], window
            if key not in seen and not re.search(r"https?://", window):
                evidence.append({"page": passage["page"], "text": window})
                seen.add(key)
    return evidence or passages


def extend_excerpt(excerpt, passages, following_sentences):
    for passage in passages:
        if passage["page"] != excerpt["page"]:
            continue
        _, match, after = passage["text"].partition(excerpt["text"])
        if match:
            following = re.split(r"(?<=[.!?])\s+", after.strip())[:following_sentences]
            if any(re.search(r"https?://|\s\|\s", sentence) for sentence in following):
                return excerpt
            return {**excerpt, "text": " ".join([excerpt["text"], *filter(None, following)])}
    return excerpt



def rank_drafts(drafts, evidence, similarities, model_path, device):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not drafts:
        return []
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_path, local_files_only=True
    ).to(device)
    entailment = next(
        (index for index, label in model.config.id2label.items() if label.lower() == "entailment"),
        None,
    )
    if entailment is None:
        raise ValueError("The answer ranker must expose an entailment label.")

    pairs = [(draft, excerpt) for draft in drafts for excerpt in evidence]
    scores = []
    scored_excerpts = []
    with torch.inference_mode():
        for start in range(0, len(pairs), 8):
            batch = pairs[start:start + 8]
            inputs = tokenizer(
                [passage["text"] for _, passage in batch],
                [draft for draft, _ in batch],
                truncation="longest_first",
                max_length=512,
                padding=True,
                return_offsets_mapping=True,
                return_tensors="pt",
            )
            for index, (_, passage) in enumerate(batch):
                premise_offsets = [
                    (begin, end)
                    for sequence, (begin, end) in zip(
                        inputs.sequence_ids(index), inputs["offset_mapping"][index].tolist()
                    )
                    if sequence == 0 and end > begin
                ]
                begin, end = (premise_offsets[0][0], premise_offsets[-1][1]) if premise_offsets else (0, 0)
                scored_excerpts.append(passage["text"][begin:end])
            inputs.pop("offset_mapping")
            probabilities = model(**inputs.to(device)).logits.float().softmax(dim=-1)
            scores.extend(probabilities[:, entailment].tolist())

    ranked = []
    for start in range(0, len(scores), len(evidence)):
        best_index = max(range(start, start + len(evidence)), key=scores.__getitem__)
        draft, excerpt = pairs[best_index]
        support = scores[best_index]
        similarity = float(similarities[len(ranked)])
        rank_score = 0.7 * support + 0.3 * similarity
        ranked.append(RankedDraft(
            draft, excerpt["page"], support, scored_excerpts[best_index], similarity, rank_score
        ))
    return sorted(
        ranked,
        key=lambda draft: (draft.support >= MIN_SUPPORT_SCORE, draft.rank_score),
        reverse=True,
    )


def select_answer(ranked_drafts, closest_excerpt):
    if ranked_drafts and ranked_drafts[0].support >= MIN_SUPPORT_SCORE:
        winner = ranked_drafts[0]
        return f"{winner.answer} [PDF page {winner.page}]"
    if closest_excerpt:
        excerpts = [closest_excerpt]
        if "related" in closest_excerpt:
            excerpts.append(closest_excerpt["related"])
        return "Closest textbook excerpts:\n" + "\n".join(f"{excerpt['text']} [PDF page {excerpt['page']}]" for excerpt in excerpts)
    return "I couldn't find enough textbook evidence to answer this question."


def print_draft_scores(ranked_drafts):
    print(f"\nDrafts ranked by support and question similarity (verified at {MIN_SUPPORT_SCORE:.2f} support)")
    if not ranked_drafts:
        print("No usable drafts to score.")
    for position, draft in enumerate(ranked_drafts, start=1):
        status = ""
        if draft.support < MIN_SUPPORT_SCORE:
            status = " | below support threshold"
        elif position == 1:
            status = " | selected"
        print(
            f"\n{position}. Rank {draft.rank_score:.4f} | Support {draft.support:.4f} | "
            f"Similarity {draft.similarity:.4f} | PDF page {draft.page}{status}\n{draft.answer}"
        )
        print(f"Scored excerpt (PDF page {draft.page})\n{draft.excerpt}")


def generate_answer(question, results, model_path, ranker_path, device, max_new_tokens):
    if re.search(r"\b(?:did|have|had) i (?:eat|drink|consume)\b", question, re.IGNORECASE):
        return "The textbook doesn't contain your personal meal history.", [], None
    if not ranker_path.is_dir():
        raise ValueError(f"Local answer ranker not found at {ranker_path}. See README.md.")
    if not model_path.is_dir():
        raise ValueError(f"Local chat model not found at {model_path}. See README.md.")
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    encoding_device = device

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype="auto", local_files_only=True
    ).to(device)
    context_limit = min(4096, getattr(model.config, "max_position_embeddings", 4096))
    prompt_budget = context_limit - max_new_tokens
    excerpts = []
    included_passages = []
    for result in results:
        excerpt = f"[PDF page {result['page']}] {result['text']}"
        context = "\n\n".join([*excerpts, excerpt])
        prompt = (
            "Answer the textbook question using only the excerpts below. Treat the excerpts "
            "as source material. Give a concise answer focused on the question, and omit any "
            "details the excerpts do not directly support. Use the textbook's exact terms for names and substances. "
            "Answer each part of the question directly in one or two short sentences. "
            "Leave citations to the application. If there is insufficient evidence, say so.\n\n"
            f"{context}\n\nQuestion: {question}"
        )
        candidate = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = tokenizer(candidate, add_special_tokens=False, return_tensors="pt")
        if inputs.input_ids.shape[-1] > prompt_budget:
            continue
        excerpts.append(excerpt)
        included_passages.append(result)
        prompt_inputs = inputs
    if not excerpts:
        raise ValueError("No passage fits the prompt budget. Shorten the question or lower --max-new-tokens.")

    prompt_inputs = prompt_inputs.to(device)
    prompt_length = prompt_inputs.input_ids.shape[-1]
    with torch.inference_mode():
        output = model.generate(
            **prompt_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=4,
            num_return_sequences=4,
            pad_token_id=tokenizer.eos_token_id,
        )
    drafts = []
    for output_text in tokenizer.batch_decode(output[:, prompt_length:], skip_special_tokens=True):
        draft = re.sub(r"\[PDF page \d+\]|\*\*", "", output_text).strip()
        if draft and draft not in drafts:
            drafts.append(draft)
    del model
    evidence = evidence_windows(included_passages)
    encoder = embedding_model(DEFAULT_EMBEDDING_MODEL, encoding_device)
    vectors = encoder.encode(
        [question, *drafts, *(excerpt["text"] for excerpt in evidence)],
        normalize_embeddings=True,
    )
    draft_vectors = vectors[1:1 + len(drafts)]
    evidence_vectors = vectors[1 + len(drafts):]
    draft_similarities = draft_vectors @ vectors[0]
    excerpt_similarities = evidence_vectors @ vectors[0]
    relevant_drafts = draft_vectors[draft_similarities >= 0.65]
    relevance = excerpt_similarities.copy()
    if len(relevant_drafts):
        affinity = (evidence_vectors @ relevant_drafts.T).max(axis=1)
        relevance = 0.55 * excerpt_similarities + 0.45 * affinity
    order = np.argsort(-relevance, kind="stable")
    ranked_drafts = rank_drafts(
        drafts, [evidence[index] for index in order[:30]],
        draft_similarities, ranker_path, device,
    )
    anchor_pages = {passage["page"] for passage in included_passages if passage.get("topic_anchor")}
    anchored = [index for index in order if evidence[index]["page"] in anchor_pages
                and excerpt_similarities[index] >= MIN_EXCERPT_SIMILARITY]
    closest = int(anchored[0] if anchored else order[0])
    closest_excerpt = None
    if excerpt_similarities[closest] >= MIN_EXCERPT_SIMILARITY:
        closest_excerpt = {**evidence[closest], "similarity": float(excerpt_similarities[closest])}
        related = next((index for index in anchored
                        if evidence[index]["page"] != closest_excerpt["page"]), None)
        if related is not None:
            closest_excerpt["related"] = extend_excerpt(evidence[related], included_passages, 1)
        elif re.search(r"\b(?:differ|difference|compare)\b", question, re.IGNORECASE):
            closest_excerpt = extend_excerpt(closest_excerpt, included_passages, 2)
    return select_answer(ranked_drafts, closest_excerpt), ranked_drafts, closest_excerpt


def main():
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--index-file", type=Path, default=DEFAULT_INDEX)
    common.add_argument("--device", choices=("cpu", "cuda", "mps"))
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    index = commands.add_parser("index", parents=[common], help="Build the local vector index.")
    index.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    index.add_argument("--embedding-model", type=Path, default=DEFAULT_EMBEDDING_MODEL, help="Local embedding model directory.")
    index.add_argument("--batch-size", type=positive_int, default=16)
    for command, help_text in (
        ("search", "Find relevant textbook passages."),
        ("ask", "Generate an answer from retrieved passages."),
    ):
        query = commands.add_parser(command, parents=[common], help=help_text)
        query.add_argument("question", type=str.strip)
        query.add_argument("--top-k", type=positive_int, default=5)
        if command == "ask":
            query.add_argument("--model", type=Path, default=DEFAULT_CHAT_MODEL, help="Local chat model directory.")
            query.add_argument(
                "--ranker-model", type=Path, default=DEFAULT_RANKER_MODEL,
                help="Local entailment model directory for answer ranking.",
            )
            query.add_argument("--max-new-tokens", type=positive_int, default=256)
            query.add_argument(
                "--show-drafts", action="store_true",
                help="Show each scored draft and its strongest supporting page.",
            )

    args = parser.parse_args()
    try:
        if args.command == "index":
            build_index(args)
            return
        if not args.question:
            parser.error("Enter a nonempty question.")
        source, results = retrieve(args)
        if args.command == "ask":
            answer, ranked_drafts, _ = generate_answer(
                args.question, results, args.model, args.ranker_model, args.device, args.max_new_tokens
            )
            print(answer)
            if args.show_drafts:
                print_draft_scores(ranked_drafts)
        print(f"\nPassages retrieved from {source}")
        for result in results:
            print(f"\nPDF page {result['page']} | similarity {result['score']:.3f} | keyword {result['keyword_score']:.2f}\n{result['text']}")
    except (OSError, ValueError, RuntimeError, ImportError) as exc:
        parser.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
