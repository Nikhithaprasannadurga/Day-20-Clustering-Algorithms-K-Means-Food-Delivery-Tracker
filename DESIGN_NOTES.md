# Design notes
1. Generate customer-level aggregates to segment customer behavior.
2. Validate data before modeling.
3. Standardize all seven numeric variables to avoid unit dominance.
4. Test k=2..8 with fixed random seed and n_init=10.
5. Use sampled silhouette evaluation to bound runtime.
6. Export customer labels and cluster profiles for interpretation.
