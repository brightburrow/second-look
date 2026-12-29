"""Held-out 3-case synthetic oncology generalization benchmark suite.

Contains 3 diverse 100% synthetic cases (`isMadeUp: true`, zero real patient data):
  - `cobalt_ridge_pine`: Stage IV EGFR exon 19 del NSCLC progressing oligometastatically on osimertinib
  - `silver_brook_ash`: HR+/HER2-low PIK3CA H1047R metastatic breast cancer on fulvestrant + alpelisib
  - `copper_vale_elm`: BRAF V600E MSS right-sided metastatic colorectal cancer on encorafenib + cetuximab

All answer keys (`gold_rubric.json`) are externalized and gitignored. The tracked
`grader.py` is 100% rubric-driven and contains zero case-specific clinical answers.
"""
