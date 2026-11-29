# Analysis B: data & prediction visualisation

## What the plots show
- Predicted vs actual tracks the diagonal for every model. The ensemble and boosters are tightest, and the Decision Tree is blocky (one value per leaf).
- **Shrinkage towards the middle:** the cheapest decile is over-predicted (Ensemble (val-weighted): +17%) and the most expensive is under-predicted (-25%). Extremes are rare and partly driven by things the registry doesn't record (condition, views, distress), so every regression model pulls them towards the mean. This is the main valuation risk for luxury properties.
- **Temporal drift:** monthly predicted medians follow the actual ones through 2024-25, even though the models were trained only to 2022. The lagged Case-Shiller and mortgage-rate features carry the market level forward.
- **Geography of errors:** residuals cluster spatially, with over-prediction in parts of the outer boroughs and under-prediction in prime Manhattan and brownstone Brooklyn. That's a sign that finer location effects remain.
- **Class separation:** PC1 alone correlates r = 0.34 with log price. The leading components mostly capture building scale and property type, not price: price quartiles overlap heavily in 2-D, and property types form the visible structure. Price depends on interactions (location x type x size) that no single linear direction captures, which is why trees beat Ridge and why PCA + Ridge needs many components.
