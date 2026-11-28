# Analysis B — Visualisation findings

- **B1:** PC1 alone correlates r=0.93 with log price. Price tiers form an ordered gradient along PC1, so the main direction of variation in the data *is* house size and quality. t-SNE shows Budget and Luxury clearly separated, with the middle tiers overlapping.
- **B4:** errors are highest in the **Budget** tier (13.4% average MAPE) and lowest in **Lower-mid** (6.2%). The hardest neighbourhoods are IDOTRR, Edwards, OldTown.
- **B5:** residuals are strongly correlated across models (median r=0.84), so most errors come from houses that are hard for *every* model. The least similar pair is PCA + Ridge / Decision Tree (r=0.55).
- The 10 hardest houses (saved to `reports/hardest_houses.csv`) include 5 non-normal sales (abnormal, family or partial). These are prices the features can't explain.
