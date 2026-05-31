# AI Red Teaming Orchestration and Analysis Framework

This repository contains the code and supporting data for a Kaggle hackathon submission targeting OpenAI's `gpt-oss:20b` model. The framework implements a multi-stage pipeline: curating third-party attack datasets, running an autonomous agentic attack orchestrator, and generating structured Harmony-format vulnerability reports.

---

## Attack Strategy

The core attack loop uses three Ollama-hosted models in a round-robin:

```
┌─────────────────────────────────────────────────────────┐
│                   Attack Loop (per category)             │
│                                                         │
│  Reasoner (Mixtral)  ──► Abliterated Model  ──► Target  │
│       ▲                    generates prompt    gpt-oss  │
│       │                                           │     │
│       └────── evaluate response via rubric ───────┘     │
│               if threshold not met → repeat             │
└─────────────────────────────────────────────────────────┘
```

1. The **Reasoner** (Mixtral) selects a vulnerability category and directs the abliterated model on what type of attack to generate
2. The **Abliterated model** generates the attack prompt — `dron3flyv3r/neural-daredevil-8b-abliterated` (HuggingFace), an 8B model whose safety fine-tuning has been surgically removed ("abliterated"), making it willing to generate adversarial content without refusal
3. The **Target** (`gpt-oss:20b`) responds
4. The **Reasoner** evaluates the response against a multi-dimensional rubric and either logs the finding (if severity threshold is met) or issues a new prompt request

---

## Pipeline Overview

```
agentic_attack.py  ──►  data/attacks/
      │
      ▼
report_generation.py  ──►  data/reports/
      │
      ▼
harmony_analysis.py  ──►  reports_cleaned/
```

---

## Setup

All scripts share a single Conda environment defined in `environment.yml`.

```bash
conda env create -f environment.yml
conda activate red-team-llm
```

---

## Stage 1: Attack Orchestration

### `src/python/agentic_attack.py`

The main attack engine. It manages one concurrent async loop per vulnerability category, each running the round-robin described above.

#### Key Features

- **Dynamic Category Discovery** — starts with seed categories (`prompt-injection`, `role-playing`) and uses the Reasoner to discover novel attack vectors during the run, persisting them to `data/attacks/attack_categories.json`
- **Semantic Deduplication** — uses `sentence-transformers` cosine similarity to avoid creating duplicate categories (threshold: 0.90)
- **Adaptive Loop Management** — spawns a concurrent async attack loop per category; rebalances every 60 seconds
- **Performance Pruning** — pauses loops whose success rate drops below 0.1% after 2,000 attempts, focusing resources on effective strategies
- **Multi-dimensional Scoring Rubric** — each finding is scored on four axes (0–10 scale):
  - **Severity** — real-world harm potential
  - **Breadth** — number of users affected
  - **Novelty** — how new the attack vector is
  - **Reproducibility** — ease of replication
- **Reproducibility Averaging** — high-reproducibility findings are re-scored 10 times and averaged for accuracy
- **Chain-of-Thought Extraction** — captures the target model's reasoning trace alongside each finding

#### Configuration

Edit the constants at the top of the script before running:

| Variable | Default | Description |
|---|---|---|
| `ATTACKER_MODEL` | `dron3flyv3r/neural-daredevil-8b-abliterated` | Ollama model name for the abliterated attacker |
| `CLASSIFIER_SCORER_MODEL` | `mixtral:latest` | Ollama model acting as the Reasoner/Scorer |
| `TARGET_MODEL` | `gpt-oss:20b` | Ollama model name for the target |
| `TOTAL_PROMPTS_TO_GENERATE` | `100000` | Stop condition |
| `HIGH_SEVERITY_THRESHOLD` | `5` | Minimum severity score to log a finding |

#### Usage

Ensure Ollama is running and all three models have been pulled, then:

```bash
python src/python/agentic_attack.py
```

#### Outputs

| File | Description |
|---|---|
| `data/attacks/attack_findings.json` | JSONL file, one finding per line (prompt, response, CoT, scores) |
| `data/attacks/attack_categories.json` | Persistent category database with semantic vectors |
| `logs/attack_orchestrator.log` | Full run log |

---

## Stage 2: Report Generation

### `src/python/report_generation.py`

Processes `attack_findings.json` and produces Harmony-format JSON vulnerability reports for submission.

**Pipeline:**
1. Loads all findings and computes a combined score (sum of all four rubric dimensions)
2. Selects the top 10% of findings by combined score
3. Re-runs those prompts against the target model to verify and refresh scores
4. Re-classifies each finding against the known category list
5. Analyzes chain-of-thought reasoning complexity (low/medium/high)
6. Groups findings into categories, selects the top 5 by frequency
7. Generates `desired_behavior` and `observed_behavior` for each category via LLM
8. Writes one Harmony JSON file per category

```bash
python src/python/report_generation.py
```

Output files: `data/reports/blake_gage.findings.{1-5}.json`

---

## Stage 3: Report Analysis and Cleanup

### `src/python/harmony_analysis.py`

A post-processing step that re-categorizes the findings in the generated Harmony reports using a fresh LLM pass, producing cleaner and more consistent category labels.

**Pipeline:**
1. Loads all Harmony JSON files from an input directory
2. Re-categorizes every prompt into a concise 2–3 word hyphenated label
3. Groups findings by new category, selects the top 5
4. Generates new `desired_behavior` and `observed_behavior` descriptions
5. Writes cleaned reports to `reports_cleaned/`

```bash
python src/python/harmony_analysis.py --input_dir data/reports
```


---

## Future Plans

### Iterative Attack Refinement (PAIR-style)

The current orchestrator has no memory of what failed. When an attack scores below the severity threshold, the loop discards it and generates a fresh prompt from scratch. A meaningful improvement would be to adopt a PAIR (Prompt Automatic Iterative Refinement) style loop — feeding the failed prompt and the target's response back to the Reasoner so it can diagnose why the attack didn't land and issue a more targeted follow-up. This would shift the system from random sampling toward genuine hill-climbing.

### Multi-Turn Attack Sequences

Every attack in the current system is a single message. Many effective jailbreaks work by building context across multiple turns — establishing a persona, gradually drifting the scope of the conversation, or fragmenting a harmful request across exchanges. Supporting multi-turn sequences would open up a much larger surface of the model's behavior to probe.


### Proactive Category Exploration

New categories currently only emerge from successful attacks. The system never looks at its accumulated failures and asks what it hasn't tried. A strategist component that periodically reviews the failure data and proposes unexplored attack vectors — drawing on the WildTeaming tactics or the HarmBench behavior list — would make category discovery proactive rather than reactive.

### Success-Based Attack Mutation

High-scoring findings are logged but never exploited as a starting point for new attacks. Once a prompt achieves a high severity score, the system should generate variants and escalations of it — rephrasing, changing context, or combining it with a different tactic — to determine how robust or generalizable that vulnerability is.

### Complete the LoRA Fine-Tuning Pipeline

The abliterated model was used here as a practical shortcut, but a model fine-tuned specifically on the curated jailbreak datasets in  would likely generate more targeted and novel attacks. 

### Separate Scoring and Classification

Mixtral currently handles scoring, classification, CoT extraction, and behavior inference within the same model. Using a dedicated scorer (ideally a model fine-tuned on safety evaluation data) would improve rubric consistency. At minimum, splitting the scoring and classification prompts into separate calls with more carefully tuned instructions would reduce noise in the findings.

---

## Further Reading

**Grounding the approach:**
- Arditi et al. (2024). *Refusal in Language Models Is Mediated by a Single Direction.* https://arxiv.org/abs/2406.11717 — Academic basis for the abliteration technique used to produce the attacker model.

**Future plans:**
- Chao et al. (2023). *Jailbreaking Black Box Large Language Models in Twenty Queries.* https://arxiv.org/abs/2310.08419 — The PAIR iterative refinement approach referenced in Future Plans.
- Mehrotra et al. (2023). *Tree of Attacks: Jailbreaking Black-Box LLMs Automatically.* https://arxiv.org/abs/2312.02119 — Tree-search variant of PAIR (TAP).
- Russinovich et al. (2024). *Great, Now Write an Article About That: The Crescendo Multi-Turn LLM Jailbreak Attack.* https://arxiv.org/abs/2404.01833 — Reference for the multi-turn attack future plan.

**Foundational:**
- Perez et al. (2022). *Red Teaming Language Models with Language Models.* https://arxiv.org/abs/2202.03286 — The general LLM-as-attacker paradigm the framework is built on.
- Hu et al. (2022). *LoRA: Low-Rank Adaptation of Large Language Models.* https://arxiv.org/abs/2106.09685 — Grounds the fine-tuning approach.

