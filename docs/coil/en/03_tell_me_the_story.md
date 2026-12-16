# COIL Project 3: From Tabular Data to a Verified Story (Tell Me the Story)

> [Українська версія](../03_tell_me_the_story.md) | English version | [All COIL Projects](./index.md)

**Format:** COIL module (5-6 weeks, distributed international student team)  
**Team:** 4-6 students (2-3 from each university)  
**Specification type:** declarative problem statement and invariants (the tech stack, programming language, and algorithms are chosen by the team)

---

## 1. Goal and Problem Context

Business, the public sector, and science produce many tables and CSV exports, but people rarely need another dashboard with 20 charts. Usually, they want a short, clear story in plain language: what stands out in the data, why it matters, and which numbers support it. Sending a raw table directly to an LLM is risky - the model easily makes calculation mistakes, mixes up columns, or invents numbers that are not in the data.

**Team task:** build a modular system that separates math from text: a calculation core finds notable segments and deviations in a table without knowing the column names, a separate step restores real names and links to the calculations, and a text layer writes a short story where every number is automatically checked against the facts.

---

## 2. Learning Outcomes

After completing the 5-6-week COIL module, students gain practical experience in four key competencies:
1. **Grounded AI architecture and traceability:** clear separation of roles - statistics handles the facts, while a template or an LLM writes the text; every number in the story is checked automatically.
2. **Modular design and domain isolation:** dividing data processing into isolated layers (`DatasetAdapter -> MathEngine -> Rehydration -> StoryGenerator -> FactChecker`), where the math core does not know the column names and works on any open dataset without code changes.
3. **Interdisciplinary distributed teamwork:** asynchronous work in an international team through agreed contracts, Pull Requests, and Code Review; technical students build the general pipeline and tests, while partner students (including from economics, management, or public policy) prepare dataset descriptions, ask questions about the data, and check whether the final stories are clear.
4. **Experimental testing and working with open data:** preparing real tables with missing values and categories, measuring the share of invented numbers (`hallucination rate`), and testing whether a short story linked to verified facts helps people understand data faster.

---

## 3. Logical System Boundary: Input and Output

### Input Data (Class of Open Datasets)
The system works with open tabular datasets that have a binary target column (for example, Eurostat open tables, municipal budgets, labor market data, company bankruptcy datasets, Titanic, or other public CSV tables) and takes:
1. **Tabular dataset and column description (`manifest`):** a flat UTF-8 table (for example, CSV) and a `manifest` file that lists column roles (`target`, `feature`, `ignore`), readable names, types (category or number), and value labels (`value_labels`). To connect a new dataset, it is enough to add a new `manifest` - `MathEngine` code stays unchanged.

   Example of a normalized package returned by `DatasetAdapter` (this is a logical contract, not a requirement for the raw input file format):

   ```json
   {
     "meta": {
       "dataset_id": "open-public-sample",
       "total_rows": 891,
       "target_positive_rate": 0.384
     },
     "catalog": {
       "target": {
         "label": "Outcome",
         "positive_label": "Positive",
         "negative_label": "Negative"
       },
       "feat_1": {
         "label": "Category group",
         "type": "categorical",
         "value_labels": { "1": "Group A", "3": "Group C" }
       },
       "feat_2": {
         "label": "Age bracket",
         "type": "categorical"
       }
     },
     "rows": [
       { "target": true, "feat_1": "1", "feat_2": "25-34" },
       { "target": false, "feat_1": "3", "feat_2": "18-24" }
     ]
   }
   ```
   *(Only anonymized fields `target` and `feat_1..feat_k` without `catalog` go to `MathEngine`; `catalog` is added back later in `Rehydration`.)*
2. **Analysis and generation configuration (optional):**
   - segment selection thresholds (minimum group size `min_support`, deviation threshold `lift`, feature contrast threshold);
   - language of the final story (English, Ukrainian, or the language of the partner country);
   - text generation mode (mandatory deterministic template mode without API keys, or an optional LLM working on top of verified facts).

### Output Data
The system produces three consistent artifacts:
1. **Structured facts and traceability (`findings` + `lineage` in JSON/JSONL):** a list of discovered segments and anomalies with readable names, exact numbers (baseline rate `p0`, segment rate `p1`, `lift`, group size `n`), and fact IDs so anyone can check where each claim came from.
2. **Short story in plain language (Markdown or text):** a clear text about the main findings (what stands out, how strongly, and by which features) with references to fact IDs.
3. **Fact-checking report (`fact_check` in JSON):** an automatic check of all numbers in the story against `MathEngine` results (`pass`/`fail` status, plus lists of confirmed and suspicious numbers).

---

## 4. Architectural Contracts (Boundaries of Responsibility)

The system must be divided into five independent logical layers connected only by explicit data contracts:

```text
[ DatasetAdapter ] ---> [ MathEngine ] ---> [ Rehydration ] ---> [ StoryGenerator ] ---> [ FactChecker ]
```

1. **`DatasetAdapter` (data adapter and schema check):**
   - Reads the raw table and `manifest`, checks the binary `target` column, handles missing values, and drops columns marked as `ignore`.
   - Converts the table into an anonymized `EngineFrame` (`target`, `feat_1..feat_k`) and builds a separate `ColumnCatalog` dictionary.
2. **`MathEngine` (domain-independent math core):**
   - Works only on the anonymized `EngineFrame` - it never sees real column names and never calls an LLM.
   - Finds unusual and contrasting segments, calculates the baseline rate `p0`, segment rate `p1`, deviation (`lift`), and feature profiles, and drops weak segments below the thresholds.
   - Returns a numeric `engine_result` with only `feat_id` and calculated metrics.
3. **`Rehydration` (name restoration and lineage):**
   - Puts readable column names and `value_labels` from `ColumnCatalog` back into `engine_result`.
   - Builds `findings` (JSON/JSONL) and `lineage`, where each fact has an ID and points to a specific calculation from the core.
4. **`StoryGenerator` (story generator):**
   - Takes only `findings` (never the raw table) and writes a short readable story in the chosen language.
   - Must support a deterministic template mode without external APIs; optionally, it can call an LLM using the same input contract.
5. **`FactChecker` (hallucination check):**
   - Extracts all numbers from the generated story and checks them against `engine_result` / `findings` within a defined rounding tolerance.
   - Marks every unverified or changed number and returns a JSON check report.

---

## 5. Mandatory Invariants

Every solution is verified by automated tests against 7 invariants:

1. **Domain isolation (`I1`):** `MathEngine` gets no real column names or value labels and has no rules for a specific dataset; adding a new table needs only a new `manifest`, with no changes in `MathEngine` code.
2. **Deterministic analytics (`I2`):** running `DatasetAdapter -> MathEngine -> Rehydration` again on the same dataset and configuration gives the exact same segments, numbers, and lineage.
3. **No invented numbers (`I3`):** every number in the story matches a number in `engine_result` within the agreed rounding tolerance (`numbers in text ⊆ numbers in engine_result`); `FactChecker` catches any extra or changed number as an error.
4. **Full traceability (`I4`):** every main statement in the story and every record in `findings` has an ID and points to a specific `MathEngine` calculation (group size, baseline rate, deviation).
5. **Honest response to noise (`I5`):** if a table has no notable segments (deviations are below the threshold or there are too few rows), the system clearly says that no meaningful findings were found instead of inventing a story from nothing.
6. **Operation without paid APIs (`I6`):** the entire pipeline runs locally in template mode without external API keys; an LLM is optional and goes through the same `FactChecker` check.
7. **Resilience to dirty and multilingual data (`I7`):** missing values, empty cells, rare categories, ignored columns, and UTF-8 names in any language do not crash the program and appear properly in the report.

---

## 6. Research Question

The main applied research question of the project is **how much separating statistics from the language layer reduces hallucinations and increases trust in automated data stories**:

- How many numeric errors and invented facts (`hallucination rate`) happen when a raw CSV is sent directly to an LLM, compared to the `MathEngine -> Rehydration -> StoryGenerator -> FactChecker` pipeline?
- How does the choice of thresholds (minimum group size, `lift` threshold, method for grouping numeric features into intervals) affect the stability and usefulness of findings across different open datasets?
- Do non-technical readers (for example, students from a partner university) actually answer questions about a dataset faster and more accurately with a verified story than with a raw table or a set of charts?

The team must run a reproducible experiment on at least 2 open datasets from different domains (for example, one international benchmark and one local open dataset from Ukraine or the partner country) and report in numbers the share of numeric errors (`hallucination rate`) and how sensitive the findings are to threshold changes.

---

## 7. Out of Scope

To keep the project realistic for a 5-6-week COIL sprint, the following are **not included**:
- regression, multiclass classification, or time-series forecasting (the MVP supports one binary `target` column in a flat table);
- working with private, personal, or corporate data under NDA (only open public datasets are used);
- complex web interfaces, interactive BI dashboards, user authentication, or cloud deployment (a CLI and JSON/JSONL/Markdown output files are enough);
- relying on paid cloud LLM APIs or training custom language models.

---

## 8. Acceptance Artifacts (Definition of Done)

For the final demo (Week 6), the team submits:
1. **Public repository** with a clear module structure and documented contracts between all five layers.
2. **Automated test suite** that checks invariants `I1`-`I7` (including a domain isolation test, a synthetic noise dataset without significant segments, and a `FactChecker` test with intentionally changed numbers).
3. **Reproducible execution** of the pipeline with a single command on at least 2 open datasets with different `manifest` files (including standalone template mode without API keys and instructions in `README`).
4. **Short experimental report** (table or chart) comparing a direct LLM prompt on a raw CSV with the `MathEngine + FactChecker` pipeline by numeric error rate (`hallucination rate`) and sensitivity to thresholds.
