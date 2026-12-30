# TM Sequence Labeling: named entity recognition in archaeological texts

Text Mining course at Leiden University, group 35 (Ali Momen and Shuxin Guan). Named entity recognition on the English archaeology data of Alex Brandsen (fold1 only), with **bert-base-cased** fine-tuned the way the Week 8 Hugging Face tutorial does it. Due 16 November 2026.

## Project structure

| Path | What it is |
|---|---|
| **Sequence_Labeling_TM_code.py** | The code to hand in: Tasks 1-6 and the data statistics, split into #%% cells |
| **Sequence_Labeling_TM_notebook.ipynb** | The same code in notebook cells, with a short note above each cell |
| **run_in_colab.ipynb** | Runs the script on a Colab GPU and downloads the outputs as a zip |
| **demos/iron_contextual_vectors.py** | Shows that BERT gives the word Iron/iron different vectors depending on the sentence around it |
| **requirements.txt** | Python packages the code needs |
| **results/** | The Colab run the report quotes: **test_predictions.json**, **test_metrics.json**, **training_args.json** and **evaluation_metrics.json** (Tasks 4-6) |
| **assignment_files/** | Task description and hand-in instructions of the course |
| **references/** | Links to the course tutorials (Hugging Face LLM course, chapters 2 and 3) |
| **README.md**, **LICENSE**, **.gitignore**, **.gitattributes** | Repository files |

## Naming conventions

- **Sequence_Labeling_TM_code.py** is the code file; its notebook has the same name with **_code** swapped for **_notebook**
- Cells carry the number of their task (e.g. "#%% Task 2"), the run cells come last
- **outputs/** is a new local run and **results/** the saved Colab run, with the same file names in both
- Labels follow the data: O, or B-X and I-X with X one of ART (artefact), CON (context), LOC (location), MAT (material), PER (time period), SPE (species)

## How to run

Run everything from the repository root. The Colab run used the Colab default Python; locally it was tested with Python 3.14.

1. Install the packages one time:

   ```
   python -m pip install -r requirements.txt
   ```

2. Reproduce the numbers of the report (no training, about a minute):

   ```
   python Sequence_Labeling_TM_code.py --evaluate-only
   ```

   This downloads fold1 into **data/fold1** when a file is missing (files already there are kept as is), converts and aligns the data, prints the entity statistics and scores **results/test_predictions.json**. The tables are printed and saved to **results/evaluation_metrics.json**, the statistics to **data/processed/data_statistics.json**.

3. Full run with fine-tuning (Task 3):

   ```
   python Sequence_Labeling_TM_code.py
   ```

   Same as step 2, plus the training. The model, test metrics and predictions land in **outputs/**, and Tasks 4-6 score those. Use a GPU if possible, a CPU is much slower. The time of the fine-tuning and testing and the GPU name are saved in **test_metrics.json** as well (49 s on an RTX 5070 Ti laptop GPU). Runs on the same machine repeat exactly, but another machine changes the last digits even with the same seed: the laptop gave an entity F1 of 0.625 against 0.631 in **results/** (Colab).

4. On Colab: open **run_in_colab.ipynb**, pick a GPU runtime, run the cells in order and upload **Sequence_Labeling_TM_code.py** when asked.

5. Cell by cell: open **Sequence_Labeling_TM_notebook.ipynb**, or run the #%% cells of the script in VS Code, with the repository root as working folder. In a notebook the training cell always runs.

## Demo: the word Iron in context

**demos/iron_contextual_vectors.py** compares the vectors that BERT gives to the word Iron in different sentences. "Iron Age" is labelled B-PER, but in "Late Iron Age" the same word is I-PER. The table shows the mean cosine similarity of the last-layer vectors, before and after fine-tuning:

| Pair of labels | bert-base-cased, train | bert-base-cased, test | Fine-tuned, train | Fine-tuned, test |
|---|---|---|---|---|
| B-PER and B-PER | 0.89 | 0.90 | 0.95 | 0.94 |
| I-PER and I-PER | 0.91 | 0.91 | 0.98 | 0.94 |
| B-PER and I-PER | 0.88 | 0.88 | 0.26 | 0.39 |

The input embeddings of the word are identical in every sentence (similarity 1.00). The pretrained model already makes the vectors depend on the sentence, but it hardly separates the two labels. That separation comes from the fine-tuning, and it also holds on test sentences the model has not seen.

The numbers come from 34 training and 19 test sentences and one local run of the model, so they illustrate the effect and do not measure the model. They are averages over the similarity matrices that these commands print:

```
python demos/iron_contextual_vectors.py --per-case 20
python demos/iron_contextual_vectors.py --per-case 20 --model outputs/model
```

Add **--data data/raw_not_converted/test.txt** for the test set. The folder **outputs/model** exists after a full run (step 3 above).

## Notes

- The tutorial metrics in **test_metrics.json** count labelled subtokens. Tasks 4-6 score the original words (label of the first subtoken), so the two sets of numbers differ.
- Data, model weights, caches and **outputs/** stay out of Git. The script downloads and prepares the data when it runs.
