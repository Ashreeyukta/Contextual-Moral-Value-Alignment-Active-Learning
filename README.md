# Contextual Moral Value Alignment Through Active Learning

**Author:** Shreeyukta Aryal

This is my NLP final project on uncertainty and diversity-based active learning for contextual moral value alignment. I used the Moral Integrity Corpus (MIC) dataset and Qwen2.5-0.5B-Instruct with LoRA.

## ## Files in this project

- `contextual_moral_value_alignment_project_Shreeyukta_Aryal.ipynb` — main Jupyter notebook containing the implementation, experiments, and saved outputs.
- `contexual_moral_value_alignment_project_Shreeyukta_Aryal.zip` — contains the experimental results, trained model adapters, evaluation metrics, predictions, graphs, and training logs.
- `contexual_moral_value_alignment_project_code_Shreeyukta_Aryal.pdf` — PDF version of the notebook for reference.
- `Contextual_Moral_Value_Alignment_Through_Uncertainty_and_Diversity_Based_Active_Learning__Report_Shreeyukta_Aryal.pdf` — final research report.
- `MIC.csv` — Moral Integrity Corpus dataset used for training and evaluation.
- `README.md` — instructions for setting up the environment, installing packages and running the project.

The ZIP file contains the completed experimental outputs, which can be reviewed without rerunning the entire notebook or retraining the models.

## 1. Requirements

I ran this project on Kaggle using two NVIDIA Tesla T4 GPUs. I recommend using the same environment because the notebook generates moral-agent responses and fine-tunes four aggregator models.

### Hardware and software

- Python 3 (use the Kaggle Python environment).
- Kaggle Notebook with GPU T4 ×2 enabled. One CUDA GPU can also be used, but training will take longer.
- Internet access for downloading packages and the pretrained model.
- Enough disk space for model weights, checkpoints and experimental outputs.
- The original `MIC.csv` dataset from the [Moral Integrity Corpus project](https://github.com/SALT-NLP/mic).

### Python packages

The following packages are used in the notebook:

| Package | Version or requirement | Purpose |
| --- | --- | --- |
| `torch` | CUDA-enabled Kaggle version | Model training and GPU computation |
| `transformers` | 4.51.3 | Loading the Qwen model and tokenizer |
| `peft` | 0.15.2 | LoRA fine-tuning and loading adapters |
| `accelerate` | 1.6.0 | Model execution and device support |
| `rouge-score` | 0.1.2 | Computing ROUGE evaluation metrics |
| `numpy` | Kaggle version | Numerical operations and sampling |
| `pandas` | Kaggle version | Dataset processing and CSV results |
| `scikit-learn` | Kaggle version | Text features, clustering, nearest neighbors, classification and evaluation |
| `matplotlib` | Kaggle version | Plotting results and architecture diagrams |
| `huggingface-hub` | Compatible with Transformers | Downloading model files and resolving model revisions |
| `ipython` | Kaggle version | Displaying tables and Markdown in the notebook |

The versions listed above for Transformers, PEFT, Accelerate and ROUGE Score are the versions specified in Section 1 of my notebook. The other packages use the existing Kaggle environment and are not pinned in the code.

### Installing the packages

Kaggle already provides most of the required packages, including PyTorch, NumPy, Pandas and Scikit-learn. Section 1 of the notebook checks for missing model and evaluation packages and installs them automatically. It also removes `torchao` as part of the environment setup.

If you want to install the specified packages manually, run the following in a Kaggle notebook cell before running the main code:

```python
%pip uninstall -y torchao
%pip install transformers==4.51.3 peft==0.15.2 accelerate==1.6.0 rouge-score==0.1.2
```

If any of the other libraries are missing, install them using:

```python
%pip install numpy pandas scikit-learn matplotlib huggingface-hub ipython
```

For PyTorch, use Kaggle's existing CUDA-enabled installation. If using another environment, install the CUDA-compatible build from [PyTorch](https://pytorch.org/get-started/locally/). Do not replace a working Kaggle GPU installation with a CPU-only build.

If packages were already imported before installation, restart the kernel before running the notebook. Standard Python modules such as `os`, `json`, `pathlib`, `pickle` and `zipfile` do not need to be installed separately.

### Checking the GPU

Run this in a notebook cell to check the environment:

```python
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(torch.cuda.get_device_name(i))
```

For the recommended setup, CUDA should be available and the GPU count should be 2. The notebook is designed for CUDA; a CPU-only or Mac MPS environment is not the recommended way to reproduce this experiment.

### Dataset and pretrained model

Download the original MIC dataset and upload `MIC.csv` as a Kaggle dataset. Keep the original columns and row order, including `Q`, `moral-vector`, `worker_answer` and `split`. The notebook handles cleaning, context grouping and train/validation/test selection automatically.

The pretrained model is [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). The notebook downloads it automatically through Hugging Face, so there is no need to download model weights manually. Internet access is needed for the initial download.

## 2. How to run the code

1. Create a new notebook on Kaggle and import the `.ipynb` file listed above.
2. Add the `MIC.csv` dataset using Add Input.
3. In Settings, select GPU T4 ×2 and turn on internet access.
4. In Section 1, change the dataset and checkpoint paths before running the notebook. For a fresh run, use:

   ```python
   CHECKPOINT_ENABLED = True
   RESUME_FROM = None
   DATA_PATH = None
   ```

   The notebook will search for the MIC CSV automatically. You can also enter the actual path of your uploaded dataset, for example:

   ```python
   DATA_PATH = '/kaggle/input/your-dataset/MIC.csv'
   ```

   To use the same model revision as my experiment, set:

   ```python
   MODEL_REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
   ```

5. Keep `USE_TWO_GPUS = True` in Section 7.1 if using two GPUs. If using one GPU, change it to `False`.
6. Click Run All and let the notebook run from top to bottom.
7. Once the execution is complete, download the results ZIP from the Kaggle output folder.

The full experiment is computationally expensive and may require multiple Kaggle sessions. Download checkpoint archives during execution because files in the working directory may be lost when a session ends. For a completely fresh experiment, use a clean working directory without old output files.

## 3. Experiment settings

I used 3,000 training contexts, 500 validation contexts and 1,000 test contexts. The reduced-data experiments use 70% of the training contexts. The maximum number of epochs is 3, the random seed is 17 and the effective batch size is 8. Keep the original notebook settings to reproduce the experiment.

## 4. Resuming the notebook (optional)

If the Kaggle session stops before training is complete, upload the saved checkpoint ZIP or extracted checkpoint folder as a Kaggle input. Set `RESUME_FROM` to its actual path in Section 1, keep `CHECKPOINT_ENABLED = True`, and run the notebook again with the same dataset and settings. A checkpoint is not needed when starting from scratch.

## 5. Results

The notebook saves the results in:

```text
/kaggle/working/contexual_moral_value_alignment_project/
/kaggle/working/contexual_moral_value_alignment_project.zip
```

The output includes ROUGE scores (`summary.csv`), classification results (`classification_results.csv`), graphs, predictions and trained LoRA adapters.

The submitted notebook already contains the outputs from my completed experiment, so it is not necessary to rerun the code just to view the results. If the results ZIP is provided separately, it can also be extracted to view the saved files.
