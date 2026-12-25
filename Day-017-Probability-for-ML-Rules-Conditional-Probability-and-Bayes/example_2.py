# Day 017 · Probability for ML: Rules, Conditional Probability and Bayes — Bayes' theorem: medical test and transformer fault alarm
# Run: python example_2.py

def bayes(prior, sensitivity, specificity):
    p_pos = sensitivity * prior + (1 - specificity) * (1 - prior)
    return sensitivity * prior / p_pos

for prior in [0.001, 0.01, 0.1, 0.5]:
    post = bayes(prior, sensitivity=0.99, specificity=0.99)
    print(f"disease prevalence {prior:>6.1%} -> P(disease | positive test) = {post:6.1%}")

# The fault detector fires. How likely is a real fault?
p = bayes(prior=0.02, sensitivity=0.95, specificity=0.97)
print(f"\nTransformer alarm: P(real fault | alarm) = {p:.1%}. Most alarms are false, so ML needs good precision!")
p2 = bayes(prior=p, sensitivity=0.95, specificity=0.97)
print(f"After a SECOND independent alarm: {p2:.1%}  (yesterday's posterior becomes today's prior)")
