"""Four-chain convergence check (Task 9 Colab run). Usage: python3 -I analysis/task9_numbers.py <project root>
Reads results/task9/T9_convergence_summary.csv and asserts the numbers quoted in appendix 'Convergence'."""
import sys, pandas as pd
r = sys.argv[1]
s = pd.read_csv(f"{r}/results/task9/T9_convergence_summary.csv").set_index("variant")
f, g = s.loc["full"], s.loc["global_pool"]
assert round(f.max_rhat, 3) == 1.010 and round(f.min_bulk_ess) == 593 and round(f.min_tail_ess) == 817 and f.divergences_total == 0
assert round(g.max_rhat, 2) == 1.07 and round(g.min_bulk_ess) == 89 and g.divergences_total == 9
print("task 9 numbers OK")
