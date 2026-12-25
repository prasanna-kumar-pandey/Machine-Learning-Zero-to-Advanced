# Day 100 · Responsible AI: Fairness, Bias, Privacy and Ethics — A model card template
# Run: python example_3.py

from datetime import date

card = {
    "Model": "Loan repayment classifier v1.2",
    "Date": str(date(2026, 11, 24)),
    "Intended use": "Assist (not replace) loan officers in prioritising applications",
    "Out-of-scope": "Fully automated rejection; use outside India",
    "Training data": "2019-2025 applications (n=48,000); group B under-represented (30%)",
    "Metrics": "AUC 0.86 overall | AUC 0.84 for group A, 0.81 for group B",
    "Fairness": "Disparate impact 0.83; equal-opportunity gap 0.04 after threshold adjustment",
    "Limitations": "Performance unknown for applicants without a credit history",
    "Ethical considerations": "Income reflects historical inequality; human review is required for rejections",
    "Contact": "ml-team@example.com",
}
print("# MODEL CARD\n" + "\n".join(f"**{k}:** {v}" for k, v in card.items()))
