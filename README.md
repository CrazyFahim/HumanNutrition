# Human Nutrition RAG

Search the included *Human Nutrition: 2020 Edition* textbook or ask a local language model to answer using passages from it. The project follows [the notebook](rag-from-scratch.ipynb) from PDF extraction through sentence chunking, embeddings, vector search, and answer generation.

## Open the web app

On Windows, double-click [Open Nutrition Assistant.pyw](<Open Nutrition Assistant.pyw>) from the project folder. If Windows prompts for an app, choose Python. The launcher uses the installed Python environment and opens the assistant in your default browser. Use the setup commands below once if you still need to install dependencies or build the index.

The selected answer appears in red. Its strongest scoring excerpt appears alongside it, and the PDF page link opens the source. Expand **Draft answers and scores** to see each draft, its page, and the exact excerpt behind its score. The server binds to this computer and uses the local models.

If you installed dependencies in the virtual environment below, Windows can run the launcher with that environment directly:

```powershell
.\.venv\Scripts\pythonw.exe "Open Nutrition Assistant.pyw"
```

## Run on Windows

From this folder in PowerShell, with Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python nutrition_rag.py index
.\.venv\Scripts\python nutrition_rag.py search "What roles do carbohydrates play?"
.\.venv\Scripts\python nutrition_rag.py ask "What roles do carbohydrates play?"
```

## Local models

The project loads these folders directly:

| Purpose | Folder |
| --- | --- |
| Embeddings | `model/all-MiniLM-L6-v2` |
| Answer generation | model/Qwen3-0.6B |
| Answer ranking | model/nli-MiniLM2-L6-H768 |

Once the model files are in place, indexing, search, and generation run offline. Use `--embedding-model` on `index` or `--model` and `--ranker-model` on `ask` to select a different local model directory. Rebuild any index created by the previous version with `python nutrition_rag.py index`.

To download the files into a fresh checkout, run these commands after installing the requirements. The download cache path is scoped to this PowerShell session and points inside the project.

```powershell
$env:HF_HUB_CACHE = Join-Path (Get-Location) 'model/.download-cache'
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir model/all-MiniLM-L6-v2 --include '*.json' --include model.safetensors --include vocab.txt --include README.md --include 'LICENSE*'
hf download Qwen/Qwen3-0.6B --local-dir model/Qwen3-0.6B --include '*.json' --include '*.safetensors' --include merges.txt --include README.md --include 'LICENSE*'
hf download cross-encoder/nli-MiniLM2-L6-H768 --local-dir model/nli-MiniLM2-L6-H768 config.json model.safetensors tokenizer.json tokenizer_config.json special_tokens_map.json merges.txt vocab.json README.md
```

Use `--device cpu` to explicitly select CPU.

## How it works

1. `index` reads the supplied PDF page by page. It groups up to ten sentences per passage and drops passages of 120 characters or fewer, following the notebook's approximate token filter.
2. It embeds passages with `all-MiniLM-L6-v2` and saves the vectors and their source text together in `.index/nutrition.npz`. Rebuild after replacing the source PDF.
3. Retrieval blends cosine similarity and BM25 keyword ranking over the saved passages. The browser asks for up to twelve passages.
4. The ask command ranks drafts using 70% excerpt support and 30% similarity to the question. Drafts with support of 0.50 or higher take priority. If none qualifies, the app highlights a relevant textbook excerpt with a page link and labels it as a quote.

To inspect draft ranking, run:

```powershell
python nutrition_rag.py ask "What enzyme in saliva helps digest starch?" --show-drafts
```

Each distinct draft shows its combined rank score, question similarity, highest support score, and the exact excerpt and PDF page used for that support score. The score is the ranker's estimate that the evidence supports the draft.

Review generated answers against the retrieved passages. The local model can misread or add details even when it cites a page.

Run `python nutrition_rag.py <command> --help` for command options. To index another text-based PDF, pass `--pdf` and choose a separate `--index-file`. Use the same `--index-file` when querying it.
