"""Five-minute tour: detect a change, explain it, check the explanation.

    python examples/quickstart.py
"""

from xcd import explain_change, make_synthetic_case, precision_at_k

# 20 telemetry-like channels; a mean shift is injected into 3 of them.
case = make_synthetic_case(n_channels=20, change_type="mean_shift", seed=0)

exp = explain_change(case.X, window=50, method="ig", budget=3, channel_names=case.channel_names)

print(f"Detected boundary: {exp.tau} (true: {case.tau})")
print("Top channels:", exp.summary()["top_channels"])
print("Truly affected:", [case.channel_names[i] for i in case.affected])
print(f"Precision@3 vs truth: {precision_at_k(exp.attribution.ranking, case.affected):.2f}")

f = exp.faithfulness
print(f"Deletion: top-3 removes {f.deletion:.0%} of the score (random: {f.random_deletion_mean:.0%})")
print(f"Insertion: top-3 restores {f.insertion:.0%} (random: {f.random_insertion_mean:.0%})")
print(f"IG completeness gap: {exp.attribution.completeness_gap:.1e}")
print()
print(exp.top_channels(5).round(2).to_string(index=False))
