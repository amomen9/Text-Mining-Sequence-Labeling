# TM Assignment 2: sequence labelling

- `assmt2_task1to3.py`: Tasks 1–3, based on the Week 8 Hugging Face tutorial.
- `run_in_colab.ipynb`: run the script with a Colab GPU.
- `results/`: completed Colab run; predictions, test metrics, and training settings.
- `Preliminaries.md`: course tutorial links.

For Tasks 4–6, use `results/test_predictions.json`: each sentence has `tokens`, `true_labels`, and `predicted_labels` at the original word level. The tutorial metrics in `test_metrics.json` were calculated over labelled subtokens, so they may differ from word-level evaluation.

The final model is kept locally in `artifacts/model/`. Data, model weights, caches, and the assignment PDF are excluded from Git. The script downloads and prepares the data when run.
