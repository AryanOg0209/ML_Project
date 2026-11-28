# Analysis A — Feature ablation summary

**A1 Leave-one-group-out** (mean % RMSLE increase across models):
- − Size: +23.4%
- − Quality: +5.7%
- − Location: +3.1%
- − Age: +2.1%
- − Engineered: +2.1%
- − Sale: +2.0%
- − Building: +0.2%
- − Amenities: -0.4%

**A2 Single group only** (mean test R² across models):
- only Size: 0.889
- only Quality: 0.819
- only Location: 0.619
- only Building: 0.609
- only Amenities: 0.601
- only Age: 0.410
- only Sale: 0.169

**A4 Top-k MI features** (mean test RMSE across models): k=3: $29,358, k=5: $26,377, k=10: $23,801, k=20: $22,211, k=35: $21,497, k=50: $20,812, k=89: $20,103

**A5 PCA:** 61 of 224 components keep 95% of variance.
- Ridge (baseline): best with PCA $18,502 at 150 PCs vs $18,256 on original features
- Decision Tree: best with PCA $25,906 at 30 PCs vs $29,229 on original features
- Random Forest: best with PCA $24,399 at 2 PCs vs $20,386 on original features
- Gradient Boosting: best with PCA $23,135 at 2 PCs vs $18,169 on original features
- XGBoost: best with PCA $23,399 at 30 PCs vs $18,707 on original features
- LightGBM: best with PCA $25,131 at 75 PCs vs $18,622 on original features
- CatBoost: best with PCA $20,765 at 75 PCs vs $17,816 on original features
