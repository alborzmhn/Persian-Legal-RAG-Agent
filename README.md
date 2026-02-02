
## Persian Legal RAG with OCR Preprocessing, LanceDB, and LangGraph Agent

This notebook (`NLP_HW5_Q1.ipynb`) builds a **Persian legal question answering system** using a **Retrieval-Augmented Generation (RAG)** pipeline.
The system is designed around:

- **OCR-extracted legal documents (PDFs)**
- **Article-level segmentation (ماده)**
- **Vector storage + filtering in LanceDB**
- **A LangGraph agent with explicit nodes**
- **An evaluation pipeline using RAGAS**

---

## 1) Dataset and OCR Texts

The notebook starts from a dataset of legal documents where **some documents are PDFs** and at least two of them are **scanned (non-selectable)**.

### PDF Selectability Check

Using `fitz` (PyMuPDF), the notebook checks whether a PDF is selectable by trying to extract a minimum amount of text.

### OCR (DeepSeek-OCR via VLLM — described in notebook)

The notebook describes using **deepseek-ai/DeepSeek-OCR** served with **VLLM** for OCR extraction.
(Parts of the OCR serving code are present but commented; the notebook continues assuming OCR outputs exist.)

### OCR Output Directory

The notebook uses OCR outputs stored as `.txt` files under:

- `TXT_DIR = "/content/drive/MyDrive/NLP_HW5_Q1/CA5-ocr-texts"`

The OCR texts are formatted with page separators like:
`===== PAGE <num> =====`
so they can be split back into pages later.

---

## 2) Text Normalization and Article-Level Segmentation (ماده)

To support reliable splitting and metadata extraction, the notebook performs:

- Persian character normalization
- Converting Persian number-words in headings into Persian digits
- Normalizing digits (۰-۹) into consistent numeric form

### Splitting Strategy

The notebook defines regex rules for:

- Page markers: `PAGE_RE`
- Chapter markers (فصل): `FASL_RE`
- Articles (ماده): `MADDE_RE`

Then it splits each document into **articles (ماده‌ها)**, and ensures each retrieved unit is:

- one article per entry (row)
- with metadata attached

### Metadata stored per article

Each row is designed to store:

- `document_name`
- `page_numbers` (list)
- `fasl_number` (int)
- `madde_number` (int)
- `has_tabserah` (bool)

This matches the schema used for LanceDB indexing.

---

## 3) LanceDB Vector Store

The notebook uses:

- LanceDB database directory:
- `/content/drive/MyDrive/NLP_HW5_Q1/lancedb`
- Table name:
- `rag_pages`

Embedding model used in the notebook:

- `intfloat/multilingual-e5-large`

Each article is embedded and stored in LanceDB along with metadata fields.
The notebook emphasizes metadata usefulness for filtering and traceability (e.g., ماده, فصل, صفحه).

---

## 4) LangGraph Agent (Exact Node Names from Notebook)

The agent is implemented using `StateGraph`, with the following **exact nodes**:

1. `classify_intent`
2. `greeting`
3. `abusive`
4. `rewrite_query`
5. `extract_metadata`
6. `context_retrieve`
7. `rerank`
8. `generate_answer`

### Entry point

- `classify_intent`

### Intent routing

`classify_intent` routes to:

- `greeting` if intent == `"Greeting"`
- `abusive` if intent == `"Abusive"`
- otherwise → `rewrite_query` (LawQuestion)

### Main pipeline edges

- `rewrite_query` → `extract_metadata`
- `extract_metadata` → `context_retrieve`
- `context_retrieve` → `rerank`

### Retry logic after rerank (conditional)

After `rerank`, the notebook conditionally routes to:

- `context_retrieve` if `should_retry == True`
- otherwise → `generate_answer`

### End states

- `generate_answer` → `END`
- `greeting` → `END`
- `abusive` → `END`

---

## 5) Evaluation with RAGAS (as in notebook)

The notebook builds an evaluation pipeline using **RAGAS** and computes:

- `answer_relevancy`
- `faithfulness`

### How evaluation data is created

For a fixed list of Persian legal documents, the notebook:

- samples a few contexts from each document
- uses an LLM to generate **exactly 3 QA pairs per document**
- output must be JSON with keys:
- `"question"`
- `"ground_truth"`

### Evaluation run

For each evaluation question:

- the agent is executed
- retrieved contexts and generated answer are stored
- then RAGAS metrics are computed

The notebook’s expected final output is an Excel report containing:

- question
- retrieved contexts
- agent answer
- ground truth
- metric values

---

## Tools / Libraries (as used in notebook)

- Python
- LangGraph
- LanceDB
- SentenceTransformers (`intfloat/multilingual-e5-large`)
- PyMuPDF (`fitz`)
- PIL (image preprocessing utilities included)
- RAGAS

---

## Notes

- OCR serving code using DeepSeek-OCR is described but partially commented in the notebook.
- The indexing and agent pipeline operate using the OCR `.txt` outputs located in `CA5-ocr-texts`.
