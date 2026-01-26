"""
Identify functional relationship with time delay between pre_CAS and pre_FAS
All samples share the same underlying relationship
"""

import pandas as pd
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

# Load data
cas = pd.read_csv('data/processed/pre_CAS.csv', index_col=0)
fas = pd.read_csv('data/processed/pre_FAS.csv', index_col=0)

# Validate column names match
cas_cols = set(cas.columns) - {'time'}
fas_cols = set(fas.columns) - {'time'}
assert cas_cols == fas_cols, "CAS and FAS must have matching column names"
print(f"Validated: {len(cas_cols)} matched sample pairs (CAS[i] -> FAS[i])")

# Define function types
def linear(x, a, b):
    return a * x + b

def quadratic(x, a, b, c):
    return a * x**2 + b * x + c

def cubic(x, a, b, c, d):
    return a * x**3 + b * x**2 + c * x + d

functions = {
    'linear': linear,
    'quadratic': quadratic,
    'cubic': cubic
}

# Test different delays and function types
max_delay = 10
results = []

sample_cols = [col for col in cas.columns if col != 'time']

for delay in range(max_delay + 1):
    for func_name, func in functions.items():
        # Pool data from all samples with given delay
        x_pooled = []
        y_pooled = []

        for col in sample_cols:
            cas_data = cas[col].values
            fas_data = fas[col].values

            if delay == 0:
                x_pooled.extend(cas_data)
                y_pooled.extend(fas_data)
            else:
                # FAS at time t depends on CAS at time t-delay
                x_pooled.extend(cas_data[:-delay])
                y_pooled.extend(fas_data[delay:])

        x_pooled = np.array(x_pooled)
        y_pooled = np.array(y_pooled)

        try:
            popt, _ = curve_fit(func, x_pooled, y_pooled, maxfev=10000)
            y_pred = func(x_pooled, *popt)
            r2 = r2_score(y_pooled, y_pred)

            results.append({
                'delay': delay,
                'function': func_name,
                'r2': r2,
                'params': popt
            })
        except:
            pass

# Find best combination
df_results = pd.DataFrame(results)
best_idx = df_results['r2'].idxmax()
best = df_results.loc[best_idx]

print("\nFunctional Relationship Analysis: pre_CAS -> pre_FAS")
print("=" * 60)
print(f"Using 30 matched sample pairs: CAS[i] -> FAS[i]")
print(f"Total data points: {len(sample_cols)} pairs × ~400 time points = {len(sample_cols) * 400} points")
print(f"\nBest function: {best['function']}")
print(f"Optimal delay: {best['delay']} time steps")
print(f"Pooled R² score: {best['r2']:.4f}")
print(f"\nFunction parameters: {best['params']}")

# Show R² for each delay at best function type
print(f"\nR² scores for {best['function']} function at different delays:")
delay_results = df_results[df_results['function'] == best['function']].sort_values('delay')
for _, row in delay_results.iterrows():
    print(f"  Delay {int(row['delay'])}: R² = {row['r2']:.4f}")

# Prepare pooled data with best delay
delay = int(best['delay'])
func = functions[best['function']]
params = best['params']

x_pooled = []
y_pooled = []
for col in sample_cols:
    cas_data = cas[col].values
    fas_data = fas[col].values
    if delay == 0:
        x_pooled.extend(cas_data)
        y_pooled.extend(fas_data)
    else:
        x_pooled.extend(cas_data[:-delay])
        y_pooled.extend(fas_data[delay:])

x_pooled = np.array(x_pooled)
y_pooled = np.array(y_pooled)

# Calculate per-sample-pair R²
print(f"\nPer-Sample-Pair Analysis (using best model: {best['function']}, delay={delay}):")
print("=" * 60)
per_pair_r2 = []
for col in sample_cols:
    cas_data = cas[col].values
    fas_data = fas[col].values

    if delay == 0:
        x_pair = cas_data
        y_pair = fas_data
    else:
        x_pair = cas_data[:-delay]
        y_pair = fas_data[delay:]

    y_pred_pair = func(x_pair, *params)
    r2_pair = r2_score(y_pair, y_pred_pair)
    per_pair_r2.append({'sample': col, 'r2': r2_pair})

per_pair_df = pd.DataFrame(per_pair_r2)
print(f"Mean R² across 30 pairs: {per_pair_df['r2'].mean():.4f} ± {per_pair_df['r2'].std():.4f}")
print(f"Min R²: {per_pair_df['r2'].min():.4f}")
print(f"Max R²: {per_pair_df['r2'].max():.4f}")
print(f"Median R²: {per_pair_df['r2'].median():.4f}")

print(f"\nBest fitting pairs:")
print(per_pair_df.nlargest(5, 'r2')[['sample', 'r2']].to_string(index=False))
print(f"\nWorst fitting pairs:")
print(per_pair_df.nsmallest(5, 'r2')[['sample', 'r2']].to_string(index=False))

# Create plots
fig = plt.figure(figsize=(16, 10))
gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

# Plot 1: Pooled scatter with fit
ax1 = fig.add_subplot(gs[0, :])
ax1.scatter(x_pooled, y_pooled, alpha=0.3, s=5, label='Pooled data (all samples)')
x_fit = np.linspace(x_pooled.min(), x_pooled.max(), 200)
y_fit = func(x_fit, *params)
ax1.plot(x_fit, y_fit, 'r-', linewidth=3, label=f'{best["function"]} fit')
ax1.set_xlabel('CAS', fontsize=12)
ax1.set_ylabel('FAS', fontsize=12)
ax1.set_title(f'Functional Relationship: FAS = f(CAS[t-{delay}])\nR² = {best["r2"]:.4f}',
              fontsize=14, fontweight='bold')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot 2-5: Example time series with delay alignment
example_samples = ['1', '8', '15', '22']
for i, col in enumerate(example_samples):
    ax = fig.add_subplot(gs[1 + i//2, i%2])

    time_axis = cas['time'].values
    cas_data = cas[col].values
    fas_data = fas[col].values

    ax.plot(time_axis, cas_data, 'b-', label='CAS', linewidth=2)
    if delay == 0:
        ax.plot(time_axis, fas_data, 'r-', label='FAS', linewidth=2)
    else:
        ax.plot(time_axis[delay:], fas_data[delay:], 'r-',
                label=f'FAS (shifted by {delay})', linewidth=2)

    ax.set_xlabel('Time')
    ax.set_ylabel('Value')
    ax.set_title(f'Sample {col}')
    ax.legend()
    ax.grid(True, alpha=0.3)

plt.suptitle(f'Time Delay Analysis: Delay = {delay} steps', fontsize=16, fontweight='bold', y=0.995)
plt.savefig('results/functional_relationship_delay.png', dpi=150, bbox_inches='tight')
print(f"\n✅ Plot saved to results/functional_relationship_delay.png")

# Save results
df_results.to_csv('results/functional_relationship_delay_results.csv', index=False)
print("✅ Results saved to results/functional_relationship_delay_results.csv")
