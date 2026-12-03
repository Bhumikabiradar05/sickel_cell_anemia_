# AI-Based Genetic Risk Assessment for Inherited Diseases Using Genomic Data
### Focus: Sickle Cell Anemia (HbS) — *HBB* + HbF-modifier polygenic layer + sequence CNN + SHAP

> ⚠️ **RESEARCH & DECISION-SUPPORT PROTOTYPE ONLY.** Not a medical device. Uses a **1000 Genomes hybrid cohort** (real Phase 3 genotypes + **simulated** hematology labs and severity labels), plus a synthetic cohort mode.
> Not for diagnosis, treatment, or reproductive decisions. Consult a certified genetic counsellor / haematologist.

---

## 1. What this project does

A hybrid system in which a **deterministic Mendelian rule engine** (the clinical guardrail) and **machine-learning models** (the severity estimator) work side by side:

| Layer | Question it answers | Method |
|---|---|---|
| Mendelian (rules) | *What is the genotype / inheritance status?* | HBB diplotype from rs334 (HbS) + rs33930165 (HbC); ACMG/AMP evidence combining; exact offspring probabilities |
| Polygenic (modifiers) | *How much is severity likely to be buffered?* | HbF-raising alleles at *BCL11A* (rs1427407, rs766432) and *HBS1L-MYB* (rs9399137) |
| ML | *Which severity class is this patient in?* | XGBoost / LightGBM / HistGradientBoosting on dosages + labs (HbF, Hb, MCV, retic) |
| Sequence DL | *Does the 101-bp sequence around the variant look pathogenic?* | 1D-CNN (PyTorch) on one-hot GRCh38 DNA windows |
| XAI | *Why did the model say that?* | `shap.TreeExplainer` per-patient and class-level attributions |

**Severity classes:** 0 Wild-type/Low · 1 Carrier/Trait · 2 Moderate/Compensated · 3 High vaso-occlusive risk.

## 2. Project status & verified metrics

| Component | Deliverables | Status |
|---|---|---|
| **Phase 1 — Data & Mendelian rules** | `src/config.py`, `src/data_generator.py` (`--source real_1000g` & synthetic), `src/vcf_parser.py`, `tests/test_vcf_parser.py`, `tests/test_download_real_data.py` | ✅ Complete & tested |
| **Phase 2 — Sequence CNN** | `src/sequence_encoder.py`, `models/hbb_cnn_real.pt`, `tests/test_sequence_real.py` | ✅ Trained & tested (see real-data limitation below) |
| **Phase 2 — Tabular ML & XAI** | `src/model_types.py`, `src/train_model.py`, `models/severity_bundle.joblib`, `reports/metrics.json`, `reports/shap_*.png` | ✅ Trained & evaluated (XGBoost 5-fold CV + isotonic calibration) |
| **Phase 3 — API & Dashboard** | `src/api.py` (FastAPI `/health`, `/analyze-vcf`, `/parental-risk`), `src/app.py` (Streamlit 4-tab UI) | ✅ Complete & verified (`TestClient` + `AppTest`) |
| **Phase 4 — Pipeline Tests** | `tests/test_pipeline.py` (API endpoints + `train_model --backend hgb` leakage/guardrail check) | ✅ Complete & tested |

### Verified Tabular Severity Metrics (`models/severity_bundle.joblib` / `reports/metrics.json`)

Trained on `data/cohort/real_hybrid_cohort.csv` (4,004 rows: 2,504 real 1000G unrelated samples + 1,500 AFR-resampled affected rows; 5-fold stratified CV, XGBoost + isotonic calibration):

* **Raw CV:** accuracy `0.9111` · macro-F1 `0.8641` · macro ROC-AUC `0.9796` · log-loss `0.1907` · Brier `0.1241` · ECE `0.0200`
* **Calibrated CV:** accuracy `0.9093` · macro-F1 `0.8580` · macro ROC-AUC `0.9798` · log-loss `0.1989` · Brier `0.1199` · ECE `0.0053`
* **Guardrail audit:** `accuracy_before_guardrail = 0.9093` → `accuracy_after_guardrail = 0.9103` (`4` predictions overridden, `0` withheld)
* **Per-class calibrated ROC-AUC / PR-AUC:** Class 0 `1.0000 / 1.0000` · Class 1 `1.0000 / 0.9994` · Class 2 `0.9691 / 0.8816` · Class 3 `0.9500 / 0.7448`
* **Calibrated confusion matrix** (rows = true 0..3, cols = predicted 0..3):
  `[[2353, 0, 0, 0], [0, 145, 3, 0], [0, 1, 848, 119], [0, 0, 240, 295]]`

> **Interpreting these numbers honestly:** Classes **0** (wild-type) and **1** (carrier/trait) are **trivially separable by construction** from *HBB* dosages and baseline lab ranges (`ROC-AUC ≈ 1.0`). The real classification challenge is **Class 2 (Moderate/Compensated) vs Class 3 (High vaso-occlusive risk)** among affected individuals, where calibrated Class 3 PR-AUC is `0.7448` and `240` true Class 3 samples are predicted as Class 2 (`119` Class 2 predicted as Class 3).

### Sequence 1D-CNN Real-Data Limitation (`models/hbb_cnn_real.pt` — 12-channel `ref + alt + diff`)

Using the 12-channel architecture (reference 4-channel one-hot + alternate 4-channel one-hot + 4-channel `alt - ref` difference) with a leak-proof 200-bp genomic block split and class-weighted `BCEWithLogitsLoss`, the 1D-CNN evaluated on real GRCh38 + ClinVar *HBB* windows achieves `test_roc_auc = 0.6499`, `test_pr_auc = 0.4609`, `test_mcc = 0.3926`, and `test_balanced_accuracy = 0.6623` (test confusion matrix `[[25, 52], [0, 47]]`; 3-mer LR baseline: `ROC-AUC = 0.6394`, `PR-AUC = 0.5168`, `MCC = 0.1370`), with narrow allelic score separation (`score_hbb_allele("A") = 0.7756`, `"S" = 0.7715`, `"C" = 0.7703`). It provides only a weak auxiliary sequence signal and should **not** be interpreted as a high-precision variant classifier on real haplotypes.

## 3. Folder structure

```
sickle_cell_risk/
├── README.md
├── requirements.txt
├── pytest.ini
├── src/
│   ├── __init__.py
│   ├── config.py              # variant panel, effect sizes, ACMG curation, column lists
│   ├── data_generator.py      # 1000G hybrid (--source real_1000g) + synthetic cohort/VCF generator
│   ├── vcf_parser.py          # VCF ingestion, QC, ACMG-aligned Mendelian rule engine
│   ├── sequence_encoder.py    # one-hot GRCh38 DNA + 1D-CNN
│   ├── model_types.py         # ModelBundle and CVResult dataclasses
│   ├── train_model.py         # XGBoost/LightGBM/HGB, CV, calibration, guardrail, SHAP
│   ├── api.py                 # FastAPI: /health, /analyze-vcf, /parental-risk
│   └── app.py                 # Streamlit 4-tab dashboard
├── tests/
│   ├── test_vcf_parser.py     # parser + Mendelian + generator + hybrid cohort tests
│   ├── test_download_real_data.py # 1000G downloader tests
│   ├── test_sequence_real.py  # GRCh38 + 1000G CNN tests
│   └── test_pipeline.py       # FastAPI TestClient + train_model leakage/guardrail tests
├── scripts/                   # 1000G VCF/reference download & verification utilities
├── tools/                     # cohort & audit inspection helpers
├── data/
│   ├── raw/                   # 1000 Genomes Phase 3 VCFs, PED, GRCh38 reference FASTA
│   ├── cohort/                # real_hybrid_cohort.csv, sickle_cohort.csv, cohort_metadata.json
│   └── vcf/                   # 7 patient/parent VCFs + qc_failure_demo.vcf + patient_labs.json
├── models/                    # severity_bundle.joblib, hbb_cnn_real.pt
├── reports/                   # metrics.json, SHAP summary/bar PNGs
└── docs/
```

## 4. Quick start

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
python -m src.data_generator --source real_1000g --seed 42
python -m src.train_model --cohort data/cohort/real_hybrid_cohort.csv --backend xgboost --cv-folds 5
uvicorn src.api:app --port 8000
streamlit run src/app.py
python -m pytest -p no:faulthandler -o addopts="" -q
```

```python
from src.vcf_parser import parse_vcf, interpret_parsed, compute_offspring_risk

p = parse_vcf("data/vcf/compensated_HbSS_protective.vcf")
print(p.qc_summary())                         # per-locus QC
print(interpret_parsed(p).to_dict())          # HbSS, ACMG Pathogenic, modifier tier "favourable"

mom = parse_vcf("data/vcf/parent_mother_HbAS.vcf").dosages()
dad = parse_vcf("data/vcf/parent_father_HbAS.vcf").dosages()
print(compute_offspring_risk(mom, dad).summary)
# HbAS x HbAS: each pregnancy has 25% HbAA, 50% HbAS, 25% HbSS.
```

## 5. Variant panel (GRCh38, forward strand)

| rsID | Gene | Locus | REF>ALT | Role | Coordinates verified? |
|---|---|---|---|---|---|
| rs334 | *HBB* | chr11:5227002 | T>A | HbS, c.20A>T (Glu6Val legacy) | yes |
| rs33930165 | *HBB* | chr11:5227003 | C>T | HbC, c.19G>A (Glu6Lys legacy) | yes |
| rs1427407 | *BCL11A* | chr2:60490908 | T>G | HbF-raising: **T (REF)** | yes |
| rs766432 | *BCL11A* | chr2:60492835 | C>A | HbF-raising: **C (REF)**, LD with rs1427407 | yes |
| rs9399137 | *HBS1L-MYB* | chr6:135097880 | T>C | HbF-raising: **C (ALT)** | yes |

* **Strand & protective-allele orientation:** *HBB* is on the **minus strand**, so coding `c.20A>T` appears in a forward-strand VCF as `T>A`. For the modifiers, the HbF-raising (protective) allele is the **GRCh38 REF** allele at `rs1427407` (`T`) and `rs766432` (`C`), and the **ALT** allele at `rs9399137` (`C`). Raw VCF `<rsid>_dosage` columns store the ALT allele count (`0–2`), while `<rsid>_protective_dosage` (used in `FEATURE_COLUMNS`, rule-engine modifier scoring, and offspring risk) stores the HbF-raising allele count (`2 - alt_dosage` when the raising allele is REF).
* **LD double-counting (`rs1427407` & `rs766432`):** In 1000 Genomes AFR unrelated samples ($N=661$), `rs1427407` and `rs766432` have $r^2 = 0.7930$. Because `rs766432` is a correlated tag SNP, adding their marginal GWAS effects would double-count the *BCL11A* signal. `MODIFIER_LOG_HBF_EFFECT` therefore assigns `rs1427407` the primary *BCL11A* effect (`0.38` on $\ln(\text{HbF \%})$, from GWAS Catalog PMID 42816612 with $\text{SD}(\ln(\text{HbF \%})) = 0.70$) and `rs766432` only a small conditional residual (`0.04`); in downstream tree/SHAP models, SHAP credit will split between them.

## 6. Design decisions worth knowing

* **Absent ≠ reference.** A panel locus missing from the VCF, or failing QC, is *unknown*. `assume_ref_if_absent=True` exists for gVCF-style input only.
* **QC is explicit.** `FILTER==PASS`, `DP ≥ 10`, `GQ ≥ 20` (configurable). Every failure is a named `QCFlag`; `usable_dosage` is `None` when QC fails.
* **Guardrail clamps ML.** AA→0, AS/AC→1, SS/SC→2–3, CC→2. If HBB cannot be called, the ML result is *withheld* rather than trusted.
* **Cohort has two modes.** `enriched` (default; clinic-like quota so every class has samples, with `sampling_weight` to recover population frequencies) and `population` (true Hardy-Weinberg frequencies; very few HbSS).
* **Leakage control.** `config.LEAKAGE_COLUMNS` (latent severity, VOC rate, diplotype, haplotype, weights) must never be model inputs.
* **Generated VCFs** carry all five panel loci including `0/0`, like a targeted-panel export. A real whole-genome VCF would list only variant sites.

## 7. Known limitations (state these yourself before the examiner does)

1. **Hybrid cohort — real genotypes, simulated phenotypes.** In `real_hybrid_cohort.csv` (4,004 rows), genotypes come from the 2,504 unrelated 1000 Genomes Phase 3 samples plus 1,500 affected rows resampled with replacement from the 661 AFR unrelated modifier pools, while hematology labs (HbF, Hb, MCV, reticulocytes) and severity labels are simulated using GWAS effect directions.
2. **Trivial Class 0/1 separation vs Class 2/3 boundary & CNN limitations.** Because severity labels are simulated deterministically + noise from the same genetics and lab features seen by the tabular model, Classes 0 and 1 are trivially separable (`ROC-AUC ≈ 1.0`). The real test is distinguishing Class 2 from Class 3 (`PR-AUC = 0.7448` for Class 3; `240` true Class 3 misclassified as Class 2). Likewise, the 12-channel (`ref + alt + diff`) 1D-CNN achieves only `test_roc_auc = 0.6499` / `test_pr_auc = 0.4609` (`MCC = 0.3926`, `BalAcc = 0.6623`, CM `[[25, 52], [0, 47]]`) on real GRCh38 + ClinVar windows and should not be treated as clinically predictive.
3. Not modelled: α-thalassaemia co-inheritance, β-thalassaemia (HbS/β⁰, HbS/β⁺), the XmnI/HBG2 variant, hydroxyurea/transfusion therapy, age, and environment.
4. Modifier SNPs are segregated independently in the offspring calculator; rs1427407 and rs766432 are in LD, so an exact joint needs phased haplotypes.
5. The modifier "tier" cut-offs are a transparent heuristic, not a validated score.
6. ACMG evidence codes for rs334/rs33930165 are an *illustrative curation*; ClinVar and ClinGen are the authority.

## 8. Viva defense talking points

**Why this problem?**
Sickle cell disease is a textbook single-gene (autosomal recessive) disorder — Glu6Val in β-globin — yet severity varies enormously between genotype-identical patients. That gap is exactly where a genetics-aware ML system adds value over a lookup table.

**Why a rule engine *and* ML?**
Mendelian genotype is deterministic; letting a model "predict" it is wasteful and unsafe. The rule engine owns what is known with certainty (diplotype, inheritance, ACMG class, offspring ratios) and *constrains* the ML, which only estimates the uncertain part: severity within an affected genotype. In a clinical setting you want a guardrail that makes impossible outputs impossible.

**Why do the modifier SNPs matter biologically?**
*BCL11A* represses γ-globin (HbF) in adult erythroid cells; *HBS1L-MYB* also modulates HbF. HbF doesn't incorporate into HbS polymers, so higher HbF reduces sickling, hemolysis and vaso-occlusive crises. The ALT alleles of rs1427407, rs766432, rs9399137 raise HbF; this is the polygenic layer. (Also: *BCL11A* enhancer editing is the basis of exa-cel gene therapy — a good "real-world relevance" point.)

**Why dosage encoding (0/1/2)?**
Additive allele-dosage is the standard representation in GWAS and polygenic scores; it is compact, model-agnostic and directly interpretable by SHAP ("each extra T allele pushes risk down by X").

**What does the VCF QC do and why?**
Called genotypes are only as good as their evidence: `FILTER` records caller-level filters, `DP` is read support, `GQ` is the caller's confidence in the genotype. A low-confidence 0/1 could be a true carrier or noise, so the locus is treated as *unknown* and never silently as reference. Missing (`./.`), partial (`./1`), haploid, malformed and multi-allelic genotypes are each handled explicitly.

**Why synthetic data, and is that a weakness?**
Real labelled genotype–phenotype data for SCD are access-controlled (consent, privacy law). Synthetic data let us build and test the *whole pipeline* with known ground truth. The honest limitation: it cannot support clinical claims — only pipeline validity. We use HWE exact tests, LD checks and correlation-sign checks to show the generator is biologically coherent.

**How do you know the generator is realistic?**
Within each ancestry group the modifier SNPs pass Hardy-Weinberg (Wigginton exact test) by construction of haplotype sampling; the two *BCL11A* SNPs show LD; HbF rises with protective alleles and falls with VOC rate; median Hb/MCV/retic per diplotype resemble textbook ranges (HbSS Hb ≈ 8 g/dL, HbSC ≈ 11, HbCC microcytic). The `enriched` mode is reweightable to population frequencies.

**What is Hardy-Weinberg and why does it matter here?**
p² + 2pq + q² for genotype frequencies under random mating. It underlies carrier frequency (trait ≈ 2pq ≈ 10–15% in parts of West Africa) and the generator's genotype sampling. Pooling ancestries breaks it (Wahlund effect), which is why we test *within* population.

**Mendelian offspring maths?**
Each parent transmits one of two alleles with ½ probability. AS × AS → ¼ AA, ½ AS, ¼ SS; AS × AC → ¼ each of AA/AS/AC/SC. Computed with exact `Fraction`s, so the unit tests assert 1/4, not 0.2499999. Each pregnancy is independent.

**What does ACMG have to do with it?**
ACMG/AMP 2015 defines evidence codes (PVS/PS/PM/PP/BA/BS/BP) and combining rules to a five-tier classification. We implement Table 5 deterministically; rs334 and rs33930165 accumulate strong functional (PS3) and population (PS4) evidence → *Pathogenic*. Modifier SNPs are association variants and are deliberately **not** ACMG-classified.

**Why XGBoost / LightGBM, and why a CNN too?** *(Phase 2)*
Tabular dosages + labs suit gradient-boosted trees (fast, strong, exact TreeSHAP). The 1D-CNN complements this by learning from raw sequence context; here it is a sequence-pathogenicity score for the HBB variant window, not a replacement for the tabular model.

**How is the model evaluated?** *(Phase 2)*
Stratified k-fold CV; one-vs-rest ROC-AUC and PR-AUC (PR-AUC matters because class 3 is the minority); calibration curves/Brier score because a *risk* must be a trustworthy probability, not only a rank.

**Ethics.**
Every output carries the prototype disclaimer; no real patient data; no claim of clinical validity; reproductive-risk outputs are labelled as decision support for a genetic counsellor; known limitations (§7) are documented rather than hidden.

## 9. Dataset & literature references

*(Check volume/page details yourself before putting these in a formal bibliography.)*

**Databases**
* **NCBI ClinVar** — https://www.ncbi.nlm.nih.gov/clinvar/ (search `HBB`, `rs334`, `rs33930165`; clinical significance and review status)
* **dbSNP** — https://www.ncbi.nlm.nih.gov/snp/ (coordinates, alleles; verify the ⚠ rows here)
* **1000 Genomes Project (Phase 3)** — https://www.internationalgenome.org/ (population allele frequencies; use YRI/GWD/ESN/PJL etc.)
* **gnomAD** — https://gnomad.broadinstitute.org/ (allele frequencies by ancestry)
* **GWAS Catalog** — https://www.ebi.ac.uk/gwas/ (HbF associations; effect-allele direction)
* **ClinGen** — https://clinicalgenome.org/ ; **Ensembl** — https://www.ensembl.org/ (sequence windows for the CNN, Phase 2)
* **VCF specification (v4.2)** — https://samtools.github.io/hts-specs/VCFv4.2.pdf

**Key papers**
* Richards S. et al. (2015) *Standards and guidelines for the interpretation of sequence variants (ACMG/AMP)*. Genetics in Medicine.
* Landrum M.J. et al. *ClinVar: public archive of relationships among sequence variation and human phenotype*. Nucleic Acids Research.
* The 1000 Genomes Project Consortium (2015) *A global reference for human genetic variation*. Nature.
* Menzel S. et al. (2007) *A QTL influencing F cell production maps to a gene encoding a zinc-finger protein on chromosome 2p15*. Nature Genetics.
* Thein S.L. et al. (2007) *Intergenic variants of HBS1L-MYB are responsible for a major quantitative trait locus on chromosome 6q23 influencing fetal hemoglobin levels in adults*. PNAS.
* Lettre G. et al. (2008) *DNA polymorphisms at the BCL11A, HBS1L-MYB, and β-globin loci associate with fetal hemoglobin levels and pain crises in sickle cell disease*. PNAS.
* Piel F.B., Steinberg M.H., Rees D.C. (2017) *Sickle Cell Disease*. New England Journal of Medicine.
* Wigginton J.E., Cutler D.J., Abecasis G.R. (2005) *A note on exact tests of Hardy-Weinberg equilibrium*. American Journal of Human Genetics.
* Lundberg S.M., Lee S.-I. (2017) *A unified approach to interpreting model predictions* (SHAP). NeurIPS.

---
*Research & Decision-Support Prototype Only.*
