# lab_notes.md — Research Diary
# Cross-Dataset Generalization for Cervical Cell Classification

Keep this file updated every single day you work on the project.
When writing the paper 3 months from now, these notes are pure gold.
Record: what you ran, what numbers came out, what you think it means.

---

## Project Overview
**Title (draft):** Cross-Dataset Generalization in Cervical Cell Classification:
A Comparative Study of Domain Adaptation Strategies

**Supervisor:** [Your supervisor's name]
**Start date:** [Today's date]
**Target journal:** Computers in Biology and Medicine / Scientific Reports

---

## Key Hypothesis
A ResNet50 trained on Herlev achieves ~95% within-dataset accuracy but drops to
~72% on SIPaKMeD — a 22% collapse from domain shift. We hypothesize that domain-
adversarial training (DANN) combined with stain normalization can close this gap
significantly, producing a model that generalizes robustly across all four major
cervical cytology datasets.

---

## Dataset Access Links
- Herlev: http://mde-lab.aegean.gr/index.php/downloads
- SIPaKMeD: https://www.cs.uoi.gr/~marina/sipakmed.html
- CRIC Cervix: https://database.cric.com.br/downloads
- Mendeley LBC: https://data.mendeley.com/datasets/zddtpgzv63/4

---

## Experiment Log

### [DATE] — Environment setup
- Created conda environment: cervical_generalization
- Installed all dependencies from requirements.txt
- TODO: Download datasets

---

### [DATE] — Dataset exploration
- Downloaded: [list which ones]
- Class distributions found:
  - Herlev: [fill in]
  - SIPaKMeD: [fill in]
  - CRIC: [fill in]
  - Mendeley: [fill in]
- Issues found: [any label name mismatches, update label_mapping.py]

---

### [DATE] — Phase 5 Baseline (run_baseline.py)
- Command run: `python run_baseline.py --backbone resnet50`
- Results:

| Trained on | Tested on Herlev | Tested on SIPaKMeD | Tested on CRIC | Tested on Mendeley |
|------------|------------------|--------------------|----------------|--------------------|
| Herlev     |                  |                    |                |                    |
| SIPaKMeD   |                  |                    |                |                    |
| CRIC       |                  |                    |                |                    |
| Mendeley   |                  |                    |                |                    |

- Key observation: [Fill in the main drop you observed]
- Notes: [Any surprises, issues, or observations]

---

### [DATE] — Phase 6 DANN (run_dann.py)
- Command run: `python run_dann.py --backbone resnet50`
- Improvement over baseline:

| Source→Target | Baseline | DANN | Δ |
|---------------|----------|------|---|
| Herlev→SIPaKMeD |       |      |   |
| Herlev→CRIC    |        |      |   |
| Herlev→Mendeley|        |      |   |

- t-SNE observations (before vs after):
  - Before DANN: [describe cluster structure]
  - After DANN:  [describe cluster structure]

---

## Important Decisions Log
Record every methodological decision here, with your reasoning.
Reviewers will ask about these — having written reasoning helps you answer.

| Decision | Choice made | Why | Alternative considered |
|----------|-------------|-----|------------------------|
| Label mapping: SIPaKMeD "Metaplastic" | Mapped to NILM | Standard clinical interpretation | Could be ASCUS |
| Reference image for Macenko | [which image] | [reason] | Random average |
| Backbone | ResNet50 | Strong baseline, widely cited in field | EfficientNet |

---

## Numbers to Beat (from literature)
- Baseline Herlev within-dataset: ~95% (ResNet50, published 2025)
- Baseline Herlev→SIPaKMeD: ~72% (published Feb 2026 paper)
- Your goal: raise cross-dataset accuracy above 82% consistently

---

## TODO List
- [ ] Download all 4 datasets
- [ ] Run label_mapping.py self-test: `python label_mapping.py`
- [ ] Pick a reference image for stain normalization and save to data/herlev/reference_cell.png
- [ ] Run baseline: `python run_baseline.py`
- [ ] Verify Herlev within-dataset accuracy ~= 95% (confirms pipeline is correct)
- [ ] Run DANN: `python run_dann.py`
- [ ] Run pooling strategy: `python run_pooling.py`
- [ ] Compare all techniques
- [ ] Write Introduction section
- [ ] Write Methods section
- [ ] Write Results section
