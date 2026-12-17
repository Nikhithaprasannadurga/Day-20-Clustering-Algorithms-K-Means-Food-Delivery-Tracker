# Trade-offs report
- K-Means is easy to explain and efficient, but favors compact/spherical clusters and is sensitive to outliers.
- StandardScaler handles different units, but extreme values can still influence means and standard deviations.
- Sampled silhouette is faster but approximate.
- Maximum silhouette is a heuristic, not a business decision rule.
- Synthetic latent segments are cleaner than many real customer populations.
- Validate stability, segment size, actionability and business outcomes before operational use.
