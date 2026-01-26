"""
Use Kolmogorov-Arnold Networks to extract analytic CAS-FAS relationship
"""

import pandas as pd
import numpy as np
import torch
import matplotlib.pyplot as plt
from kan import KAN
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# Load data
cas = pd.read_csv('data/processed/pre_CAS.csv', index_col=0)
fas = pd.read_csv('data/processed/pre_FAS.csv', index_col=0)

# Validate column names match
cas_cols = set(cas.columns) - {'time'}
fas_cols = set(fas.columns) - {'time'}
assert cas_cols == fas_cols, "CAS and FAS must have matching column names"

# Pool all samples (matched pairs only: CAS[i] -> FAS[i])
sample_cols = sorted([col for col in cas.columns if col != 'time'], key=lambda x: int(x))
x_all = []
y_all = []

for col in sample_cols:
    x_all.extend(cas[col].values)
    y_all.extend(fas[col].values)

x_all = np.array(x_all).reshape(-1, 1)
y_all = np.array(y_all).reshape(-1, 1)

print("KAN Analysis: CAS -> FAS Relationship")
print("=" * 60)
print(f"Using {len(sample_cols)} matched sample pairs: CAS[i] -> FAS[i]")
print(f"Total data points: {len(x_all)} ({len(sample_cols)} pairs × ~400 time points)")
print(f"CAS range: [{x_all.min():.4f}, {x_all.max():.4f}]")
print(f"FAS range: [{y_all.min():.4f}, {y_all.max():.4f}]")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    x_all, y_all, test_size=0.2, random_state=42
)

# Normalize
x_mean, x_std = X_train.mean(), X_train.std()
y_mean, y_std = y_train.mean(), y_train.std()

X_train_norm = (X_train - x_mean) / x_std
X_test_norm = (X_test - x_mean) / x_std
y_train_norm = (y_train - y_mean) / y_std
y_test_norm = (y_test - y_mean) / y_std

# Convert to torch tensors
dataset = {
    'train_input': torch.from_numpy(X_train_norm).float(),
    'train_label': torch.from_numpy(y_train_norm).float(),
    'test_input': torch.from_numpy(X_test_norm).float(),
    'test_label': torch.from_numpy(y_test_norm).float()
}

# Create KAN model
print("\nTraining KAN model...")
model = KAN(width=[1, 5, 1], grid=5, k=3, seed=42)

# Train
results = model.fit(dataset, opt="LBFGS", steps=20, lamb=0.01, lamb_entropy=10.)
print("Training complete!")

# Make predictions
with torch.no_grad():
    y_pred_train_norm = model(dataset['train_input']).numpy()
    y_pred_test_norm = model(dataset['test_input']).numpy()

# Denormalize
y_pred_train = y_pred_train_norm * y_std + y_mean
y_pred_test = y_pred_test_norm * y_std + y_mean

# Calculate R²
r2_train = r2_score(y_train, y_pred_train)
r2_test = r2_score(y_test, y_pred_test)

print(f"\nPooled Results:")
print(f"Train R²: {r2_train:.4f}")
print(f"Test R²: {r2_test:.4f}")
print(f"Comparison: Polynomial fit had pooled R² = 0.0865")

# Calculate per-sample-pair R²
print(f"\nPer-Sample-Pair Analysis:")
print("=" * 60)
per_pair_r2 = []
for col in sample_cols:
    x_pair = cas[col].values.reshape(-1, 1)
    y_pair = fas[col].values.reshape(-1, 1)

    # Normalize
    x_pair_norm = (x_pair - x_mean) / x_std
    y_pair_norm = (y_pair - y_mean) / y_std

    # Predict
    with torch.no_grad():
        y_pred_pair_norm = model(torch.from_numpy(x_pair_norm).float()).numpy()

    # Denormalize
    y_pred_pair = y_pred_pair_norm * y_std + y_mean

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

# Try to extract symbolic formula
print("\nAttempting symbolic extraction...")
try:
    model = model.prune()
    model = model.auto_symbolic()
    formula = model.symbolic_formula()[0][0]
    print(f"Symbolic formula: {formula}")
except Exception as e:
    print(f"Could not extract symbolic formula: {e}")
    print("The relationship may be too complex for symbolic representation")

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Scatter with predictions
ax = axes[0]
ax.scatter(X_test, y_test, alpha=0.3, s=10, label='Actual', color='blue')
# Sort for smooth line
sorted_idx = X_test.flatten().argsort()
ax.plot(X_test[sorted_idx], y_pred_test[sorted_idx], 'r-',
        linewidth=2, label='KAN prediction', alpha=0.8)
ax.set_xlabel('CAS')
ax.set_ylabel('FAS')
ax.set_title(f'KAN Model: CAS -> FAS\nTest R² = {r2_test:.4f}')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: KAN architecture
ax = axes[1]
try:
    model.plot(beta=10)
    plt.savefig('results/kan_temp.png', bbox_inches='tight')
    plt.close()
    img = plt.imread('results/kan_temp.png')
    ax.imshow(img)
    ax.axis('off')
    ax.set_title('KAN Architecture')
except:
    ax.text(0.5, 0.5, 'KAN architecture\nvisualization',
            ha='center', va='center', fontsize=14)
    ax.axis('off')

plt.tight_layout()
plt.savefig('results/kan_analysis.png', dpi=150, bbox_inches='tight')
print(f"\n✅ Results saved to results/kan_analysis.png")
