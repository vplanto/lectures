# COIL Project 1: Modular System for Power Consumption Analysis and Recommendations

> [Українська версія](../01_smart_energy.md) | English version | [All COIL Projects](./index.md)

**Format:** COIL module (5-6 weeks, distributed international student team)  
**Team:** 4-6 students (2-3 from each university)  
**Specification type:** declarative problem statement and invariants (the tech stack, programming language, and algorithms are chosen by the team)

---

## 1. Goal and Problem Context

A smart meter gives one total power consumption curve, but this curve hides the most important details: what causes the peaks, when it is better to shift loads to a lower tariff or lower grid carbon intensity, and how long a building can actually work on a backup battery during a power outage.

**Team task:** design a modular system that reads a time series through an abstract data source, extracts structured facts about the load structure, passes them to independent plugins (recommendations and autonomy), and returns a unified structured result.

---

## 2. Learning Outcomes

After completing the 5-6-week COIL module, students gain practical experience in four key competencies:
1. **Contract-based modular design:** dividing a system into isolated layers (`DataSource -> Analytics -> Plugins -> Output`) so that sub-teams can work in parallel without blocking each other.
2. **Distributed Agile engineering:** asynchronous teamwork in an international group using agreed interfaces, Pull Requests, Code Review, and short weekly iterations.
3. **Responsible AI-assisted engineering:** using modern AI tools for design, implementation, and test generation with strict engineering verification through automated invariants (instead of blindly trusting generated code).
4. **Working with real-world noisy data and signal physics:** normalizing heterogeneous time series (single-phase and three-phase, different time formats and measurement units) and experimentally finding the limit where the useful signal disappears in noise.

---

## 3. Logical System Boundary: Input and Output

### Input Data (Class of Open Datasets)
The system works with open power consumption time-series datasets (for example, UK-DALE, REDD, REFIT, three-phase ECO, or similar smart-meter CSV files) and takes:
1. **Power consumption time series (single-phase or multi-phase):** a sequence of records `(timestamp, total_value, channels?)`, where a single-phase system has one total value, and a three-phase system has phase channels (for example, `L1, L2, L3`) and/or a total value. The physical file structure (one file with multiple columns, three separate files per phase, or one aggregated column) and the input time format (ISO-8601, Unix epoch in seconds/milliseconds, local time) are internal details of `DataSource`. `DataSource` normalizes them into one standard format (UTC + explicit unit: power `W`/`kW` or interval energy `Wh`/`kWh`). Missing values, duplicate timestamps, and irregular time intervals are allowed.

   Example of a normalized record returned by `DataSource` (this is a logical contract, not a requirement for the raw input file format):

   ```json
   {
     "meta": {
       "timezone": "UTC",
       "unit": "kW",
       "step_seconds": 60,
       "channels": ["L1", "L2", "L3"]
     },
     "records": [
       {
         "timestamp": "2026-03-15T14:30:00Z",
         "total": 4.25,
         "channels": { "L1": 1.80, "L2": 0.95, "L3": 1.50 }
       },
       {
         "timestamp": "2026-03-15T14:31:00Z",
         "total": 4.10,
         "channels": { "L1": 1.70, "L2": 0.90, "L3": 1.50 }
       }
     ]
   }
   ```
   *(For a single-phase system, `channels` is omitted or has one channel. If the source meter records energy per interval instead of power, `meta.unit` explicitly states `"kWh"` or `"Wh"`.)*
2. **Scenario configuration (optional, for plugins):**
   - hourly tariff profile or grid carbon-intensity profile (for the recommendation plugin);
   - backup power parameters: battery capacity, maximum inverter power, generation profile, and load priorities (for the autonomy plugin).

### Output Data
The system produces a machine-readable result (the `Output` contract):
1. **Data passport:** time period, actual sampling step, and the share of missing values and anomalies in the input series.
2. **Analytics facts:** baseline load, peaks, daily profiles, and (when the sampling frequency allows it) disaggregation by appliance categories with an explicit confidence score.
3. **Active plugin results:** load-shifting recommendations and/or backup autonomy forecast with threshold risk conditions.

---

## 4. Architectural Contracts (Boundaries of Responsibility)

The system must be divided into four independent logical layers connected only by explicit data contracts:

```text
[ DataSource ] ---> [ Analytics / NILM Engine ] ---> [ Extension Plugins ] ---> [ Output ]
```

1. **`DataSource`:**
   - Separates the storage format and file structure (single CSV, separate files per phase, data stream, synthetic generator) from the rest of the system.
   - Returns a normalized time series with explicit metadata (timezone or UTC, measurement units, sampling step, list of channels/phases).
2. **`Analytics / NILM Engine`:**
   - Works only with the normalized time series from `DataSource` (both single-phase and three-phase profiles).
   - Produces structured consumption facts (baseline, peaks, patterns, load-category estimates, and confidence metrics; for multi-phase data, also phase imbalance and load distribution across phases).
   - Contains no logic for tariffs, recommendations, batteries, or UI formatting.
3. **`Extension Plugins` (independent modules using analytics facts):**
   - **Plugin A - Tariff / Carbon Shift Advisor:** generates recommendations on how to shift flexible loads according to dynamic tariffs, grid carbon intensity, or power limits.
   - **Plugin B - Blackout & Battery Autonomy Simulator:** simulates backup operating time (inverter, battery, generation) for a given load profile and determines the order for disconnecting non-critical loads.
   - Both plugins can be enabled, disabled, or replaced independently of each other.
4. **`Output`:**
   - Takes the unified result contract from the core engine and active plugins.
   - Mandatory implementation: a structured machine-readable report (for example, JSON). Optional implementation: a static HTML or text report based on the same contract.

---

## 5. Mandatory Invariants

Every solution is verified by automated tests against 7 invariants:

1. **Data source isolation (`I1`):** replacing `DataSource` (for example, switching from a CSV adapter to a synthetic generator) requires no changes in `Analytics`, `Plugins`, or `Output`.
2. **Plugin independence (`I2`):** the system works correctly with zero, one, or both plugins; disabling a plugin does not break the core engine or the `Output` contract.
3. **Energy conservation (`I3`):** the sum of estimated consumption categories (including an "unclassified / residual" category) equals the total consumption over the same interval within a defined tolerance; for three-phase data, `L1 + L2 + L3` matches the total consumption within the same tolerance.
4. **Honesty about uncertainty (`I4`):** if the sampling frequency is too low for reliable identification of individual appliances, the system does not report a false high confidence; instead, it lowers the confidence score or switches to a higher level of aggregation (baseline / peaks / daily profiles).
5. **Determinism (`I5`):** running the system again on the same input data and configuration gives the exact same result.
6. **Resilience to dirty data (`I6`):** missing values, duplicate timestamps, or zero-length intervals do not crash the program and are explicitly recorded in the data passport.
7. **Physical validity of simulation (`I7`, for Plugin B):** the battery charge level stays within `[0%, 100%]` at any moment, and power consumption does not exceed the inverter limit without explicitly reporting an overload.

---

## 6. Research Question

The main applied research question of the project is **the boundary between signal and noise depending on the sampling frequency**:

- How does the quality of analytics and load disaggregation change during step-by-step downsampling of the same dataset, for example: `1 s -> 1 min -> 10 min -> 30 min -> 1 h`?
- At what sampling frequency does appliance-level disaggregation lose statistical reliability so that noise becomes dominant, leaving only behavioral and aggregated metrics (baseline, day/night profile, peaks) valid?

The team must run a reproducible downsampling experiment on one open dataset and quantitatively report how quality metrics change (error, F1, or the share of unclassified energy).

---

## 7. Out of Scope

To keep the project realistic for a 5-6-week COIL sprint, the following are **not included**:
- connecting to physical hardware (real smart meters, inverters, or live MQTT brokers);
- production infrastructure (cloud deployment, user authentication, multi-user databases);
- complex interactive frontend dashboards (a CLI + structured output and, optionally, a static report are enough);
- paid external APIs for tariffs or LLMs.

---

## 8. Acceptance Artifacts (Definition of Done)

For the final demo (Week 6), the team submits:
1. **Public repository** with a clear module structure and documented contracts between layers.
2. **Automated test suite** that checks invariants `I1`-`I7` (including a test run on a synthetic dataset with known ground truth).
3. **Reproducible execution** of the system with a single command on an open reference dataset (with instructions in `README`).
4. **Short experimental report** (table or chart) answering the research question about how sampling frequency affects recognition quality.
