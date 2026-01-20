"""
Granger causality analysis between pre_CAS and pre_FAS time series
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests

# Load data
cas = pd.read_csv('data/processed/pre_CAS.csv', index_col=0)
fas = pd.read_csv('data/processed/pre_FAS.csv', index_col=0)

print("Granger Causality Analysis: pre_CAS vs pre_FAS")
print("=" * 60)

# Test causality for each sample pair
max_lag = 5
results = []

for col in cas.columns:
    if col == 'time':
        continue

    # Prepare data: [FAS, CAS] to test if CAS Granger-causes FAS
    data_cas_to_fas = pd.DataFrame({
        'FAS': fas[col].values,
        'CAS': cas[col].values
    })

    # Prepare data: [CAS, FAS] to test if FAS Granger-causes CAS
    data_fas_to_cas = pd.DataFrame({
        'CAS': cas[col].values,
        'FAS': fas[col].values
    })

    try:
        # Test CAS -> FAS
        gc_cas_to_fas = grangercausalitytests(data_cas_to_fas, max_lag, verbose=False)
        p_cas_to_fas = min([gc_cas_to_fas[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag+1)])

        # Test FAS -> CAS
        gc_fas_to_cas = grangercausalitytests(data_fas_to_cas, max_lag, verbose=False)
        p_fas_to_cas = min([gc_fas_to_cas[lag][0]['ssr_ftest'][1] for lag in range(1, max_lag+1)])

        results.append({
            'sample': col,
            'CAS->FAS_pval': p_cas_to_fas,
            'FAS->CAS_pval': p_fas_to_cas,
            'CAS_causes_FAS': p_cas_to_fas < 0.05,
            'FAS_causes_CAS': p_fas_to_cas < 0.05
        })
    except:
        pass

# Summary
df_results = pd.DataFrame(results)
print(f"\nSamples where CAS Granger-causes FAS (p<0.05): {df_results['CAS_causes_FAS'].sum()}/{len(df_results)}")
print(f"Samples where FAS Granger-causes CAS (p<0.05): {df_results['FAS_causes_CAS'].sum()}/{len(df_results)}")

# Show top 10 strongest relationships
print("\nTop 10 strongest CAS -> FAS relationships:")
print(df_results.nsmallest(10, 'CAS->FAS_pval')[['sample', 'CAS->FAS_pval', 'CAS_causes_FAS']])

print("\nTop 10 strongest FAS -> CAS relationships:")
print(df_results.nsmallest(10, 'FAS->CAS_pval')[['sample', 'FAS->CAS_pval', 'FAS_causes_CAS']])

# Save results
df_results.to_csv('results/granger_causality_results.csv', index=False)
print("\n✅ Results saved to results/granger_causality_results.csv")
