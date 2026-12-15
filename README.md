# Diabetes classification: independent AI implementations

Use separate Python environments for each implementation. Python 3.13 was used for the ChatGPT experiment. Run from the repository root. The workbook is included for local assessment; confirm permission before publishing it.

## ChatGPT

```bash
python -m pip install -r ChatGPT/requirements.txt
python ChatGPT/diabetes.py MLNN_assignment_data_2026A.xlsx --output results_chatgpt
```

Alternatively open ChatGPT/Diabetes_ChatGPT.ipynb in Colab and Run all (CPU). It embeds the original workbook and passes command-line arguments to the unchanged script. The original pipeline generates 23 PNGs and verifies the metrics. Comparative report images embedded in the notebook are archived, not regenerated.

## Claude

In a separate environment:

```bash
python -m pip install -r Claude/diabetes_final/requirements.txt
python Claude/diabetes_final/diabetes_pipeline.py --input MLNN_assignment_data_2026A.xlsx --output-dir results_claude
python Claude/diabetes_final/verify_results.py --input MLNN_assignment_data_2026A.xlsx --output-dir results_claude
python Claude/diabetes_final/report_figures.py --output-dir results_claude
```

See Claude/diabetes_final/README.md for original settings and limitations. Both original analytical scripts are unchanged. Fresh end-to-end execution and exact reproduction of comparative report graphics have not been certified in this packaging step.
