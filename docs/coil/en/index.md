# COIL Projects: Catalog of International Engineering Modules

> [Українська версія](../index.md) | English version | [Back to Hub Home](../../en/index.md)

**Format:** COIL (Collaborative Online International Learning) - 5-6-week international online module  
**Team:** 4-6 students (2-3 from each partner university)  
**Approach:** declarative problem statement, module contracts, and automated invariant tests

---

## 1. What the COIL Format Means in This Catalog

COIL (Collaborative Online International Learning) connects students from two universities in different countries to solve one practical problem - fully online, without travel. In 5-6 weeks, the team designs, builds, and tests a small engineering system on open data.

All projects in this catalog support asynchronous work in an international team:
- **4-6 students per team:** usually 2-3 students from ONU (core system, algorithms, tests) and 2-3 students from the partner university (use cases, open datasets, checking results, or building separate layers together).
- **Free choice of tech stack:** the team chooses its own programming language and libraries. What matters is keeping the module boundaries, data formats, and tests.
- **Open data without paid services:** every project runs locally on public datasets - with no paid APIs, private data, or complex cloud setup.

---

## 2. Shared Engineering Rules

The topics are different, but the engineering rules are the same for all three projects:

1. **Contract-based modularity.** Every project splits the system into 4-5 isolated layers with clear input and output formats. Sub-teams work in parallel through Pull Requests and Code Review and do not block each other.
2. **Seven mandatory invariants (`I1`-`I7`).** Teams check their solutions with automated tests, not by eye. The tests verify 7 formal rules: data or domain isolation, repeatable results, safe handling of messy inputs, and honest math for numbers or energy.
3. **Responsible work with AI.** Students can use AI tools for design, code, and tests, but the result must pass all automated tests and invariants. Where AI at runtime is unnecessary or harmful (log filtering, the math core), the contract directly forbids it.
4. **Research question.** Besides working code, the team runs a short repeatable experiment on real data and shows the result in numbers (a table or a chart).

---

## 3. Active Catalog Projects

| No. | Project | What the System Does | Pipeline | Research Question |
|---|---|---|---|---|
| 1 | [Modular System for Power Consumption Analysis and Recommendations](./01_smart_energy.md) | Analyzes single-phase and three-phase smart-meter data, suggests how to shift loads, and estimates battery backup runtime. | `DataSource -> Analytics / NILM Engine -> Extension Plugins -> Output` | Where is the line between signal and noise when we coarsen the time step from `1 s` to `1 h`? |
| 2 | [Deterministic Noise Filter for Technical Logs (Log Noise Cutter)](./02_log_noise_cutter.md) | Finds templates and removes 95-99% of background noise in raw logs while keeping stack traces and context - using pure code only, with no LLM at runtime. | `LogSource -> Preprocessor -> TemplateMiner -> NoiseFilter -> Output` | How can we keep 100% of critical events (`recall`) under high compression and compare `streaming` vs `batch` modes? |
| 3 | [From Tabular Data to a Verified Story (Tell Me the Story)](./03_tell_me_the_story.md) | Finds notable segments in open tables without knowing column names, writes a short plain-language story, and automatically checks every number. | `DatasetAdapter -> MathEngine -> Rehydration -> StoryGenerator -> FactChecker` | How much does separating math from text reduce numeric errors (`hallucination rate`) compared to sending a table directly to an LLM? |

### How to Choose a Project

- **[COIL Project 1: Modular System for Power Consumption Analysis and Recommendations](./01_smart_energy.md)** - for teams interested in time series, energy systems, physical limits (energy balance, battery, inverter), and plugin architecture.
- **[COIL Project 2: Deterministic Noise Filter for Technical Logs (Log Noise Cutter)](./02_log_noise_cutter.md)** - for technical teams interested in fast algorithms (`O(n)`), text streams, parsing without manual rules, and speed benchmarks.
- **[COIL Project 3: From Tabular Data to a Verified Story (Tell Me the Story)](./03_tell_me_the_story.md)** - the best fit for mixed teams where partners from economics, management, sociology, or public policy prepare open datasets, ask questions about the data, and check if the final stories are easy to read.

---

## 4. How the Work Runs (5-6 Weeks) and What Teams Deliver

Typical COIL sprint pace:
- **Week 1:** meet the team, pick a project and open datasets, and agree on JSON contracts between layers in the repository.
- **Weeks 2-3:** build modules in parallel across sub-teams with regular Pull Requests and Code Review.
- **Week 4:** connect the pipeline and run automated tests for invariants `I1`-`I7`.
- **Week 5:** run the experiment for the research question, fix edge cases, and write `README`.
- **Week 6:** final joint demo and presentation of results.

At the final demo, each team submits four things (Definition of Done):
1. **Public repository** with a modular structure and documented layer contracts.
2. **Automated tests** that check all 7 mandatory invariants (`I1`-`I7`).
3. **One-command run** on open data with short setup steps in `README`.
4. **Short experiment report** (a table or a chart) that answers the project's research question.

---

[Back to Hub Home](../../en/index.md) | [Українська версія](../index.md)
