"use strict";

const byId = (id) => document.getElementById(id);
const form = byId("ask-form");
const question = byId("question");
const submit = byId("submit");
const example = byId("example");
const status = byId("status");
const result = byId("result");

function textElement(tag, text) {
  const node = document.createElement(tag);
  node.textContent = text;
  return node;
}

function linkPage(link, page) {
  link.href = "/textbook.pdf#page=" + page;
  link.textContent = "PDF page " + page;
}

function showResult(data) {
  const winner = data.accepted ? data.drafts[0] : null;
  const closest = winner ? null : data.closestExcerpt;
  const citation = winner || closest;
  const answerPanel = byId("answer").parentElement;
  answerPanel.classList.toggle("has-answer", Boolean(citation));
  answerPanel.querySelector("h2").textContent = closest ? "Closest textbook excerpt" : "Answer";
  byId("answer").textContent = winner ? winner.answer : closest ? closest.text : data.answer;
  const pageLink = byId("answer-page");
  pageLink.hidden = !citation;
  if (citation) linkPage(pageLink, citation.page);
  const support = byId("support");
  support.parentElement.querySelector("h2").textContent = closest?.related ? "Related excerpt" : "Supporting excerpt";
  support.textContent = winner
    ? winner.excerpt
    : closest
      ? "No draft met the support threshold. The highlighted text is quoted from the textbook."
      : "No relevant excerpt met the minimum similarity. You can inspect the retrieved passages below.";

  if (closest?.related) {
    const relatedLink = document.createElement("a");
    relatedLink.className = "page-link";
    relatedLink.target = "_blank";
    relatedLink.rel = "noopener";
    linkPage(relatedLink, closest.related.page);
    support.replaceChildren(textElement("p", closest.related.text), relatedLink);
  }

  byId("draft-count").textContent = "(" + data.drafts.length + ")";
  byId("drafts").replaceChildren(...data.drafts.map((draft, index) => {
    const entry = document.createElement("article");
    entry.className = "entry";
    const selected = index === 0 && winner;
    if (selected) entry.classList.add("is-selected");
    const label = selected ? " · Selected"
      : index === 0 ? " · Top draft"
      : "";
    const supportLabel = draft.score < data.minimumSupport ? " · Below support minimum" : "";
    const heading = textElement("h3",
      (index + 1) + ". Rank " + draft.rankScore.toFixed(3) +
      " · Support " + draft.score.toFixed(3) +
      " · Question similarity " + draft.similarity.toFixed(3) + label + supportLabel);
    const link = document.createElement("a");
    link.className = "page-link";
    link.target = "_blank";
    link.rel = "noopener";
    linkPage(link, draft.page);
    entry.append(heading, textElement("p", draft.answer), textElement("blockquote", draft.excerpt), link);
    return entry;
  }));
  if (!data.drafts.length) byId("drafts").append(textElement("p", "No usable drafts to score."));
  byId("passages").replaceChildren(...data.passages.map((passage) => {
    const entry = document.createElement("article");
    entry.className = "entry";
    const heading = document.createElement("h3");
    const link = document.createElement("a");
    link.className = "page-link";
    link.target = "_blank";
    link.rel = "noopener";
    linkPage(link, passage.page);
    heading.append(link, " · Similarity " + passage.score.toFixed(3) + " · Keyword " + passage.keyword_score.toFixed(2));
    entry.append(heading, textElement("p", passage.text));
    return entry;
  }));
  result.hidden = false;
}

example.addEventListener("click", () => {
  question.value = "What enzyme in saliva helps digest starch?";
  question.focus();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  if (submit.disabled) return;
  if (!question.value.trim()) {
    status.textContent = "Enter a question first.";
    status.classList.add("error");
    question.focus();
    return;
  }
  submit.disabled = true;
  example.disabled = true;
  result.hidden = true;
  status.classList.remove("error");
  status.textContent = "Searching the textbook and ranking draft answers…";
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question: question.value.trim()}),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || "The question could not be answered.");
    showResult(data);
    status.textContent = "";
  } catch (error) {
    status.classList.add("error");
    status.textContent = error instanceof TypeError
      ? "The local app is offline. Double-click Open Nutrition Assistant.pyw in the project folder, then try again."
      : error.message;
  } finally {
    submit.disabled = false;
    example.disabled = false;
  }
});
