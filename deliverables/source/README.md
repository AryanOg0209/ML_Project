# Build the report

The build reads saved project results and does not train any models. It needs Google Chrome, Times New Roman and the restored runtime data. If any dependency is missing, install the packages below in a separate Python environment.

```shell
python -m pip install -r deliverables/source/requirements.txt
python deliverables/source/build_report.py
```

This creates `PID7_Nexus.pdf`, `.docx` and `.md` in `deliverables/final_report/`. It stops if a value is missing and reports an error if the PDF has more than nine pages. Values inserted from saved results are listed in `report_values.json`. The app screenshot was taken separately.
