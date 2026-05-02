"""
label_mapping.py — Bethesda System harmonization for all four datasets.

WHY THIS FILE EXISTS:
Each dataset was annotated independently using different clinical classification
systems. Herlev uses 7 cytological grades, SIPaKMeD uses 5 morphological classes,
CRIC uses the Bethesda system with different granularity, and Mendeley LBC uses
its own convention. Before we can train a single model across all four datasets,
every image must carry the same label vocabulary.

We map everything to the 4-class Bethesda system:
  - NILM      : Negative for Intraepithelial Lesion or Malignancy (normal)
  - LSIL      : Low-grade Squamous Intraepithelial Lesion (mildly abnormal)
  - HSIL      : High-grade Squamous Intraepithelial Lesion (moderately/severely abnormal)
  - Carcinoma : Carcinoma in situ / invasive carcinoma

IMPORTANT METHODOLOGICAL NOTE (document this in your paper's Methods section):
Some mappings involve clinical judgment calls — e.g., SIPaKMeD's "metaplastic"
cells are mapped to NILM here, which is the most common clinical interpretation,
but some pathologists consider them borderline. Always acknowledge ambiguous
mappings explicitly so reviewers cannot challenge your choices as arbitrary.
"""

from config import CLASS_TO_IDX

# ─────────────────────────────────────────────────────────────────────────────
#  HERLEV → BETHESDA
#  Herlev has 7 classes named after cell type and dysplasia grade.
#  The 3 normal classes all map to NILM.
#  Mild dysplasia → LSIL (this is standard Bethesda equivalence).
#  Moderate + Severe → HSIL.
#  Carcinoma in situ → Carcinoma.
# ─────────────────────────────────────────────────────────────────────────────
HERLEV_TO_BETHESDA = {
    # ── NORMAL CELLS (3 types) → all map to NILM ──────────────────────────

    # Superficial squamous — multiple naming variants across Herlev mirrors
    "superficial_squamous_epithelial":   "NILM",
    "normal_superficial":                "NILM",
    "normal_superficiel":                "NILM",   # French spelling in your download
    "superficial":                       "NILM",

    # Intermediate squamous
    "intermediate_squamous_epithelial":  "NILM",
    "normal_intermediate":               "NILM",   # ← your Herlev uses this name
    "intermediate":                      "NILM",

    # Columnar epithelial
    "columnar_epithelial":               "NILM",
    "normal_columnar":                   "NILM",   # ← your Herlev uses this name
    "columnar":                          "NILM",

    # ── DYSPLASTIC CELLS → LSIL / HSIL ────────────────────────────────────

    # Mild dysplasia → LSIL (CIN1 equivalent)
    "mild_dysplasia":                    "LSIL",
    "light_dysplastic":                  "LSIL",   # ← your Herlev uses this name
    "mild":                              "LSIL",

    # Moderate dysplasia → HSIL (CIN2 equivalent)
    "moderate_dysplasia":                "HSIL",
    "moderate_dysplastic":               "HSIL",   # ← your Herlev uses this name
    "moderate":                          "HSIL",

    # Severe dysplasia → HSIL (CIN3 equivalent)
    "severe_dysplasia":                  "HSIL",
    "severe_dysplastic":                 "HSIL",   # ← your Herlev uses this name
    "severe":                            "HSIL",

    # ── CARCINOMA ──────────────────────────────────────────────────────────
    "carcinoma_in_situ":                 "Carcinoma",   # ← your Herlev uses this name
    "carcinoma":                         "Carcinoma",
}

# ─────────────────────────────────────────────────────────────────────────────
#  SIPAKMED → BETHESDA
#  SIPaKMeD has 5 classes described by cell morphology rather than dysplasia grade.
#  This makes the mapping slightly less direct — document each choice.
# ─────────────────────────────────────────────────────────────────────────────
SIPAKMED_TO_BETHESDA = {
    # Normal mature squamous cells — unambiguously NILM
    "im_Superficial-Intermediate": "NILM",
    "im_Parabasal":                "NILM",

    # Metaplastic: immature squamous metaplasia — benign reactive change.
    # AMBIGUOUS: some classify as ASCUS/borderline. We use NILM
    # consistent with most cytology textbooks. Flag this in paper.
    "im_Metaplastic":              "NILM",

    # Koilocytotic: HPV-infected cells with perinuclear halos → LSIL
    "im_Koilocytotic":             "LSIL",

    # Dyskeratotic: abnormal keratinization, associated with HSIL
    "im_Dyskeratotic":             "HSIL",
}

# ─────────────────────────────────────────────────────────────────────────────
#  CRIC CERVIX → BETHESDA
#  CRIC already uses Bethesda-aligned terminology, making this the cleanest
#  mapping. CRIC has 6 categories including ASC-US which we keep distinct.
# ─────────────────────────────────────────────────────────────────────────────
CRIC_TO_BETHESDA = {
    "Negative":           "NILM",
    "NILM":               "NILM",
    "ASC-US":             "LSIL",    # ASC-US is clinically closer to LSIL than NILM
    "LSIL":               "LSIL",
    "ASC-H":              "HSIL",    # ASC-H: cannot exclude HSIL — map to HSIL
    "HSIL":               "HSIL",
    "Carcinoma":          "Carcinoma",
    "SCC":                "Carcinoma",    # Squamous Cell Carcinoma
    "AGC":                "Carcinoma",    # Atypical Glandular Cells — conservative mapping
}

# ─────────────────────────────────────────────────────────────────────────────
#  MENDELEY LBC → BETHESDA
#  Mendeley LBC dataset uses folder names that vary by source.
#  These are the most common variants found in the dataset.
# ─────────────────────────────────────────────────────────────────────────────
MENDELEY_TO_BETHESDA = {
    "normal":             "NILM",
    "Normal":             "NILM",
    "NILM":               "NILM",
    "lsil":               "LSIL",
    "LSIL":               "LSIL",
    "hsil":               "HSIL",
    "HSIL":               "HSIL",
    "carcinoma":          "Carcinoma",
    "Carcinoma":          "Carcinoma",
    "cancer":             "Carcinoma",
}

# ─────────────────────────────────────────────────────────────────────────────
#  UNIFIED LOOKUP
#  This is the single interface the rest of the codebase uses.
#  Pass the dataset name and the original label to get the Bethesda class.
# ─────────────────────────────────────────────────────────────────────────────
ALL_MAPPINGS = {
    "herlev":   HERLEV_TO_BETHESDA,
    "sipakmed": SIPAKMED_TO_BETHESDA,
    "cric":     CRIC_TO_BETHESDA,
    "mendeley": MENDELEY_TO_BETHESDA,
}

def map_label(dataset_name: str, original_label: str) -> int:
    """
    Convert a dataset-specific label string to a Bethesda class index.

    Args:
        dataset_name:   One of "herlev", "sipakmed", "cric", "mendeley"
        original_label: The folder name / label string in the original dataset

    Returns:
        Integer class index (0=NILM, 1=LSIL, 2=HSIL, 3=Carcinoma)

    Raises:
        KeyError: If the label is not found in the mapping for that dataset.
                  This is intentional — unknown labels should be caught early,
                  not silently dropped, as they indicate a dataset format change.
    """
    mapping = ALL_MAPPINGS.get(dataset_name)
    if mapping is None:
        raise ValueError(f"Unknown dataset: '{dataset_name}'. "
                         f"Valid options: {list(ALL_MAPPINGS.keys())}")

    bethesda_class = mapping.get(original_label)
    if bethesda_class is None:
        raise KeyError(f"Label '{original_label}' not found in {dataset_name} mapping. "
                       f"Known labels: {list(mapping.keys())}\n"
                       f"Add this label to label_mapping.py before proceeding.")

    return CLASS_TO_IDX[bethesda_class]


def get_bethesda_name(dataset_name: str, original_label: str) -> str:
    """Same as map_label but returns the string name instead of integer."""
    mapping = ALL_MAPPINGS[dataset_name]
    return mapping[original_label]


def audit_mapping(dataset_name: str, found_labels: list) -> dict:
    """
    Audit utility — call this after scanning a dataset folder to check
    which labels you found vs. what's in the mapping.
    Returns a dict with 'mapped', 'unmapped', and 'unused' keys.
    This should be the FIRST thing you run after downloading a new dataset.
    """
    mapping = ALL_MAPPINGS[dataset_name]
    mapped   = [l for l in found_labels if l in mapping]
    unmapped = [l for l in found_labels if l not in mapping]
    unused   = [l for l in mapping if l not in found_labels]

    print(f"\n{'='*50}")
    print(f"Mapping audit for: {dataset_name}")
    print(f"  Labels found in folder:  {found_labels}")
    print(f"  Successfully mapped:     {mapped}")
    if unmapped:
        print(f"  ⚠ UNMAPPED (add to label_mapping.py): {unmapped}")
    if unused:
        print(f"  ℹ Unused mapping entries:  {unused}")
    print(f"{'='*50}\n")

    return {"mapped": mapped, "unmapped": unmapped, "unused": unused}


if __name__ == "__main__":
    # Quick self-test — run: python label_mapping.py
    # to verify all mappings are internally consistent.
    print("Testing label mappings...\n")
    test_cases = [
        # Your actual Herlev folder names (verified from screenshots)
        ("herlev", "light_dysplastic",     1),   # LSIL = 1
        ("herlev", "moderate_dysplastic",  2),   # HSIL = 2
        ("herlev", "severe_dysplastic",    2),   # HSIL = 2
        ("herlev", "carcinoma_in_situ",    3),   # Carcinoma = 3
        ("herlev", "normal_columnar",      0),   # NILM = 0
        ("herlev", "normal_intermediate",  0),   # NILM = 0
        ("herlev", "normal_superficiel",   0),   # NILM = 0  (French spelling)
        # SIPaKMeD
        ("sipakmed", "im_Koilocytotic",              1),   # LSIL = 1
        ("sipakmed", "im_Dyskeratotic",              2),   # HSIL = 2
        ("sipakmed", "im_Superficial-Intermediate",  0),   # NILM = 0
        ("sipakmed", "im_Parabasal",                 0),   # NILM = 0
        ("sipakmed", "im_Metaplastic",               0),   # NILM = 0
    ]

    all_passed = True
    for dataset, label, expected in test_cases:
        result = map_label(dataset, label)
        status = "✓" if result == expected else "✗ FAIL"
        print(f"  {status}  {dataset:10s} | {label:40s} → {result} (expected {expected})")
        if result != expected:
            all_passed = False

    print(f"\n{'All tests passed!' if all_passed else 'SOME TESTS FAILED — fix label_mapping.py'}")
