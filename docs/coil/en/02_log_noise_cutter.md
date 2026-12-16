# COIL Project 2: Deterministic Noise Filter for Technical Logs (Log Noise Cutter)

> [Українська версія](../02_log_noise_cutter.md) | English version | [All COIL Projects](./index.md)

**Format:** COIL module (5-6 weeks, distributed international student team)  
**Team:** 4-6 students (2-3 from each university)  
**Specification type:** declarative problem statement and invariants (the tech stack, programming language, and algorithms are chosen by the team)

---

## 1. Goal and Problem Context

A typical server or application log contains thousands or millions of lines, but 95-99% of them are repetitive background noise: health checks, routine requests, and periodic telemetry. The real root cause of a failure is usually hidden in a few rare lines or stack traces. Sending raw logs to cloud LLMs is often not possible: it is expensive, slow, does not guarantee accuracy, and creates privacy risks for sensitive data.

**Team task:** build a modular system that reads a raw log without knowing its format in advance, merges multiline events, discovers recurring templates, removes background noise while keeping context around anomalies, and returns a compact reproducible result **using pure code only (zero LLMs or other AI models at runtime)**.

---

## 2. Learning Outcomes

After completing the 5-6-week COIL module, students gain practical experience in four key competencies:
1. **Algorithms and the limits of AI:** understanding when a simple linear (`O(n)`) algorithm is better than an LLM - because of speed, zero runtime cost, data privacy, reliability, and full determinism.
2. **Contract-based modular design:** dividing log processing into isolated layers (`LogSource -> Preprocessor -> TemplateMiner -> NoiseFilter -> Output`) so that sub-teams can work in parallel without blocking each other.
3. **Distributed teamwork and responsible AI-assisted engineering:** asynchronous work in an international team through agreed contracts, Pull Requests, and Code Review; using AI tools to help write code and tests while **the product itself runs without AI** and is verified by automated invariants.
4. **Working with real-world noisy logs and benchmarking:** handling different date/time formats, multiline stack traces, and UTF-8 text in any language (without relying on an English dictionary), as well as honest benchmarking (`compression ratio`, `recall` of critical events, and throughput in `lines/sec`).

---

## 3. Logical System Boundary: Input and Output

### Input Data (Class of Open Datasets)
The system works with open technical log datasets (for example, LogHub: HDFS, Apache, Linux/Syslog, OpenSSH, Android, Spark, or similar application text logs) and takes:
1. **Stream of raw technical log lines:** UTF-8 text (a single file, a directory of files, or `stdin`) that may contain:
   - different time formats (ISO-8601, syslog, Unix epoch, local time, or no timestamp at all);
   - multiline events (Java/Python stack traces, nested exceptions, indented continuation lines);
   - variable parameters (IP addresses, UUIDs, PIDs, hex codes, file paths, numbers);
   - messages in different languages in UTF-8 (the algorithm relies on token structure rather than an English dictionary).

   Example of normalized events returned by `Preprocessor` (this is a logical contract, not a requirement for the raw input file format):

   ```json
   {
     "meta": {
       "source_id": "app-node-01.log",
       "encoding": "UTF-8",
       "total_raw_lines": 12450
     },
     "events": [
       {
         "event_id": 1042,
         "line_start": 4810,
         "line_end": 4810,
         "timestamp": "2026-03-15T14:30:01Z",
         "level": "INFO",
         "raw_text": "2026-03-15T14:30:01Z INFO Connection from 10.0.4.18 established (pid=412)",
         "normalized_text": "INFO Connection from <IP> established (pid=<NUM>)"
       },
       {
         "event_id": 1043,
         "line_start": 4811,
         "line_end": 4818,
         "timestamp": "2026-03-15T14:30:02Z",
         "level": "ERROR",
         "raw_text": "2026-03-15T14:30:02Z ERROR TimeoutException: upstream closed\n  at Worker.run(Worker.java:94)\n  ...",
         "normalized_text": "ERROR TimeoutException: upstream closed <MULTILINE>"
       }
     ]
   }
   ```
   *(If the input log has no timestamp or log level, `timestamp` and `level` remain `null`.)*
2. **Filtering configuration (optional):**
   - noise-removal settings (frequency threshold, sensitivity to bursts or rare templates);
   - context window size `k` (how many events before and after an error or anomaly to keep);
   - processing mode (single-pass `streaming` or two-pass `batch`).

### Output Data
The system produces two consistent output formats (the `Output` contract):
1. **Reduced clean log (drop-in text format):** key events, anomalies, and their context windows with markers for collapsed repeats (for example, `[repeated N times over T]`), easy to read for an engineer or pass to other CLI tools.
2. **Machine-readable report (JSON):** timeline of kept events with references to original line numbers, list of discovered `templates` with frequencies, and a compression summary (`total_raw_lines`, `total_events`, `kept_events`, `compression_ratio`, `processing_time_ms`).

---

## 4. Architectural Contracts (Boundaries of Responsibility)

The system must be divided into five independent logical layers connected only by explicit data contracts:

```text
[ LogSource ] ---> [ Preprocessor ] ---> [ TemplateMiner ] ---> [ NoiseFilter ] ---> [ Output ]
```

1. **`LogSource`:**
   - Separates how data is read (file, directory, `stdin`, synthetic generator) from the rest of the system.
   - Returns raw lines with line numbers and basic source metadata.
2. **`Preprocessor`:**
   - Merges multiline records (stack traces, indented lines) into one logical event and keeps the original line range (`line_start`, `line_end`).
   - Extracts `timestamp` and `level` when available, and masks variable parts (IP, UUID, PID, hex, numbers, paths) without changing the original `raw_text`.
3. **`TemplateMiner` (deterministic template parser):**
   - Groups normalized events into stable templates without pre-training and without hardcoded rules for a specific log format (for example, an online algorithm like Drain or a prefix tree running in `O(n)`).
   - Assigns a `template_id` to each event and tracks template statistics.
4. **`NoiseFilter` (noise filter and anomaly detector):**
   - Collapses consecutive repeats (RLE) while recording the repeat count and time span.
   - Removes background noise using the chosen strategy (frequency threshold, template rarity, entropy, burst detection).
   - Keeps a context window of `+/- k` events around errors and detected anomalies.
5. **`Output`:**
   - Takes the filtered events, templates, and statistics.
   - Mandatory implementations: a compact text log (drop-in format) and a structured JSON report.

---

## 5. Mandatory Invariants

Every solution is verified by automated tests against 7 invariants:

1. **Data source isolation (`I1`):** replacing `LogSource` (for example, switching from a file to `stdin` or a synthetic generator) requires no changes in `Preprocessor`, `TemplateMiner`, `NoiseFilter`, or `Output`.
2. **Zero AI at runtime (`I2`):** during execution, the program makes no calls to LLMs, cloud APIs, or external networks - everything runs locally.
3. **Determinism (`I3`):** running the system again on the same log and configuration gives the exact same result (identical templates, kept events, and statistics).
4. **Integrity of stack traces and context (`I4`):** no multiline event is ever split in the middle; every kept error or anomaly includes the configured window of `+/- k` neighboring events (within file bounds).
5. **Chronology without invented records (`I5`):** every event in the output corresponds to a real line range in the input log (`line_start..line_end`), and event order is preserved.
6. **Honest line accounting (`I6`):** the total number of input lines in the report equals the sum of lines in kept events, collapsed repeats, and dropped noise - no line disappears without being accounted for.
7. **Resilience to dirty and multilingual data (`I7`):** empty lines, broken or missing timestamps, lines without a log level, and non-English UTF-8 text do not crash the program and are processed without relying on an English dictionary.

---

## 6. Research Question

The main applied research question of the project is **where the limit is between strong noise compression and the risk of losing the root cause of an incident when the log format is not known in advance**:

- How can a system keep **100% of critical incident events** (`recall`) while removing **95-99% of background noise**?
- How do different filtering strategies (RLE repeat collapsing, frequency threshold, burst detection) behave on different log types (system logs, web servers, Java/stack traces, distributed systems)?
- What is the practical trade-off between single-pass `streaming` processing (bounded memory per line) and two-pass `batch` analysis in terms of anomaly detection accuracy, compression ratio, and throughput (`lines/sec`)?

The team must run a reproducible benchmark on at least 3 open logs of different types (plus a synthetic log with labeled incidents) and quantitatively report `compression ratio`, `recall` of critical events, throughput (`lines/sec`), and memory usage.

---

## 7. Out of Scope

To keep the project realistic for a 5-6-week COIL sprint, the following are **not included**:
- calls to LLMs, external AI services, or neural network training at runtime;
- production log-collection infrastructure (Elasticsearch/ELK, Kafka, Loki, real-time log collection agents);
- web interfaces, user authentication, multi-user databases, or cloud deployment;
- manually writing separate hardcoded parsers for dozens of log formats instead of a general template-mining algorithm.

---

## 8. Acceptance Artifacts (Definition of Done)

For the final demo (Week 6), the team submits:
1. **Public repository** with a clear module structure and documented contracts between all five layers.
2. **Automated test suite** that checks invariants `I1`-`I7` (including a test run on a synthetic log with labeled incidents, multiline stack traces, and multilingual UTF-8 entries).
3. **Reproducible execution** of the system with a single command on open reference logs (with instructions in `README` for both text and JSON output).
4. **Short experimental report** (table or chart) with benchmark results (`compression ratio`, `recall`, `throughput`, memory usage) and a comparison of filtering strategies.
