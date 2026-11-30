# Release verification

- **Repository:** https://github.com/AryanOg0209/ML_Project
- **Final code checked:** `d98ed6adae73bf469e093f8cd1e6940da94016af`
- **Release branch:** `main`. The next commit adds only release documents, saved check results and the submission ZIP. A file cannot contain its own commit SHA, so compare the published SHA with `git ls-remote origin main`.

| Check | Result |
|---|---|
| Report | Eight A4 pages in Times New Roman. Every rendered page is greyscale and was inspected |
| Report details | Names, roll numbers, PID 7, Nexus, GitHub link, and captions checked. The reference list and citations were removed at the team's request |
| Report values | Values inserted from saved results appear in the PDF and Word files. Other fixed facts were checked separately |
| Fresh setup, Python 3.14 | All packages installed and all 10 app data files verified |
| Fresh test suite, Python 3.14 | **267 passed, 0 failed** ([result](reports/phase13b/fresh_clone_tests.txt)) |
| Project folder, Python 3.12 | 267 passed, 0 failed, before the final mortgage-download fix |
| Fresh app over HTTP | **51 passed, 0 failed**, before the download-only fix ([log](reports/phase13b/fresh_clone_http.txt)) |
| Fresh app in Chrome | **10 passed, 0 failed**, before the download-only fix ([log](reports/phase13b/fresh_clone_browser.txt)) |
| Streamlit | Started from the fresh checkout |
| Phase 04 files | Rebuilt with their exact recorded checksums |
| Phase 02 sources | All 33 checksums verified. In the fresh test, 32 were downloaded and an earlier verified copy of the large PLUTO file was reused |
| Locked model and original 2024 results | Unchanged |
| Repository safety | Limited secret and personal-path checks found nothing. No Parquet data is tracked |

## Requirement summary

The project has 106,270 cleaned records and 59 candidate features. It includes a leakage audit, time-based validation, baselines, PCA, Decision Tree, Random Forest and the implemented boosting models (AdaBoost, Gradient Boosting, XGBoost, LightGBM and CatBoost). It covers all six optional analyses and has a working app. [Full checklist](docs/REQUIREMENTS_TRACEABILITY.csv)

## Submission package

The ZIP contains the report in three formats, the project brief, README, key contracts, data source notes, requirement checklist, data file list, final evaluation and deliverables list. It contains no datasets or model files. Links in copied documents may need the full repository.

## Remaining limits

- New users must get the 43 MB app data package from the team. It is not public because the project requires private transfer. **Anyone without it cannot run predictions.**
- FRED and PLUTO are updated by their publishers. A later download may not match the saved checksum. The restore command will stop instead of using the changed file.
- Full retraining and the historical PLUTO, Census, ACRIS and leakage replay were not run. They need more archived data.
- The rebuilt Phase 02 dataset has no original file checksum. It matches three saved summary tables and is only for regression tests.
- The app covers past dates from 2023 to 2024. Price ranges are weak for luxury homes, very low prices and some boroughs.
- The Word report's page layout was not checked in Microsoft Word. Submit the PDF.

## Cleanup

Ten duplicate Ames model and metadata files were removed after byte-for-byte checks. Their copies remain in `models/ames_legacy/`. One duplicate masterplan was removed, and two Ames documents were moved to `docs/ames_legacy/`. Some older Ames reports remain in `reports/`. Original scientific results were kept.

## Action needed

Submit [PID7_Nexus.pdf](deliverables/final_report/PID7_Nexus.pdf). Give the data package privately to anyone who needs to run the app.
