<h1 align="center">FedMust</h1>

<p align="center"><strong>Semi-Supervised Multi-Task Student-Teacher Federated Learning for Multi-Organ CT Segmentation</strong></p>

FedMust is a research implementation for federated multi-organ CT segmentation using task-specific teachers, a shared multi-task student, and both labeled and unlabeled CT data. The framework repeatedly trains and aggregates compatible teachers, uses them to generate task-specific feature targets at each client, trains a multi-task student from those targets, and uses the aggregated student to update the teachers for the next communication round.

<div align="center">
  <img src="imgs/fedmust_dynamic.png" width="600" alt="Multi-stage FedMust training workflow">
  <br>
  <em>Figure 1: Multi-stage training workflow of the proposed FedMust framework.</em>
</div>

<br>

<table>
<tr>
<td>
<h2 align="center">Abstract</h2>
<p align="justify">Multi-organ segmentation using deep learning requires access to large amounts of annotated patient data; however, in real-world settings, institutions often lack sufficiently large and diverse annotated datasets. Moreover, privacy constraints prevent institutions from sharing patient data to address this limitation. Additionally, due to the labor-intensive nature of data annotation and the scarcity of diverse expertise, institutions typically have labels for only a small portion of their local data, while the larger unlabeled portion remains unused. In this work, we propose a flexible semi-supervised federated multi-task student–teacher (FedMust) framework that leverages federated learning (FL) to improve multi-organ segmentation by utilizing both labeled and unlabeled data at participating sites. At each communication round, the proposed framework initiates local training in which clients with labels for the same task form a federation to produce an aggregated teacher model. The resulting teachers are then used to generate task-specific features for all data at each client. Subsequently, all clients form another federation to train a multi-task student model with a shared encoder and task-specific decoders that replicate the teacher-generated features for all segmentation tasks. The aggregated student model is then used to update the local teachers and initiate the next training round. Our extensive experiments demonstrated the effectiveness of the proposed method compared with local and federated single-organ models, yielding an average performance gain of $\sim$~13\% across clients. We also showed the impact of multi-tasking and unlabeled data, as well as the applicability of the framework in relaxing the requirements for labeled data for client participation.</p>
</td>
</tr>
</table>

## Repository and data organization

The repository separates experiment configuration, network definitions, training entry points, evaluation resources, and shared utilities. The configuration modules and `run_script.sh` contain the settings most readers will change when adapting an experiment.

```text
.
├── Dockerfile
├── .dockerignore
├── requirements.txt
├── run_script.sh
├── imgs/
│   ├── fedmust_dynamic.png
│   ├── data_distribution.png
│   └── qualitative_results.png
└── codebase/
    ├── config/
    │   ├── config_local.py
    │   └── config_stu_tea.py
    ├── networks/             
    ├── eval/                 
    ├── misc/                 
    ├── local_train_teachers.py
    ├── student_teacher_train_multitask.py
    ├── student_teacher_train_multitask_pretrained.py
    ├── student_teacher_train_multitask_5thclient.py
    └── utils.py
```

The default Docker configuration expects a writable dataset at `/workspaces/Dataset`. Each labeled client contains training images and labels, the fifth-client experiment additionally uses `Task10_Totalseg`, and the shared test data is stored under `Testset_AMOS`.

```text
Dataset/
├── Task03_Liver/
│   ├── imagesTr/*.nii.gz
│   └── labelsTr/*.nii.gz
├── Task04_Kidney/
│   ├── imagesTr/*.nii.gz
│   └── labelsTr/*.nii.gz
├── Task07_Pancreas/
│   ├── imagesTr/*.nii.gz
│   └── labelsTr/*.nii.gz
├── Task09_Spleen/
│   ├── imagesTr/*.nii.gz
│   └── labelsTr/*.nii.gz
├── Task10_Totalseg/
│   └── imagesTr/*.nii.gz
└── Testset_AMOS/
    ├── imagesTs/*.nii.gz
    ├── labelsTs_liver/*.nii.gz
    ├── labelsTs_kidney/*.nii.gz
    ├── labelsTs_pancreas/*.nii.gz
    └── labelsTs_spleen/*.nii.gz
```

During student training, the teachers write task-specific targets into directories such as `liver_features_Tr/`, `kidney_features_Tr/`, `pancreas_features_Tr/`, and `spleen_features_Tr/` inside each client directory. These generated directories can be replaced during training, so use a writable working copy rather than the only archival copy of the dataset. Images, labels, and feature files are paired after independently sorting their paths; consistent case identifiers are therefore required to keep the sorted lists aligned.

The following figure summarizes the distribution of the data used in the study across the participating clients and test sets.

<div align="center">
  <img src="imgs/data_distribution.png" width="700" alt="Data distribution across clients and test sets">
  <br>
  <em>Figure 2: Distribution of the study data across clients and test sets.</em>
</div>

## Installation

FedMust can be run in a local Python environment or in the provided Docker container. The reproducible environment uses Python 3.10 or 3.11, PyTorch 2.4.1, MONAI 1.3.2, NumPy, NiBabel, scikit-learn, Matplotlib, YACS, and Weights & Biases; the exact versions are pinned in `requirements.txt`. The code falls back to CPU when CUDA is unavailable, but an NVIDIA GPU is strongly recommended for full 3D segmentation training.

### Option 1: Python virtual environment

A local virtual environment is convenient for development, evaluation, and running individual entry points. Create it from the repository root and install the pinned dependencies as follows:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The training scripts log configurations and metrics to Weights & Biases. Authenticate once with `wandb login`, or set `WANDB_MODE=offline` if the experiment should remain local.

```bash
wandb login
```

### Option 2: Docker

The Docker image includes PyTorch 2.4.1, CUDA 12.4, and cuDNN 9. It starts an interactive shell by default so the dataset and output mounts can be checked before a long experiment begins.

Build the image from the repository root:

```bash
docker build --tag fedmust:latest .
```

To use an NVIDIA GPU, the host must have a compatible NVIDIA driver and NVIDIA Container Toolkit. Replace the two host-side paths below with absolute paths; if `WANDB_API_KEY` is exported on the host, the `--env` option passes it into the container without storing it in the image.

```bash
docker run --rm -it \
  --gpus all \
  --ipc=host \
  --volume "/absolute/path/to/Dataset:/workspaces/Dataset" \
  --volume "/absolute/path/to/Runs:/workspaces/Runs" \
  --env WANDB_API_KEY \
  fedmust:latest
```

The dataset mount is intentionally writable because teacher-feature files are generated inside the client directories. After the container opens, verify CUDA and start the configured experiments:

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
bash run_script.sh
```

The same image can be used without a GPU by omitting `--gpus all`. The following command also keeps Weights & Biases in offline mode:

```bash
docker run --rm -it \
  --ipc=host \
  --volume "/absolute/path/to/Dataset:/workspaces/Dataset" \
  --volume "/absolute/path/to/Runs:/workspaces/Runs" \
  --env WANDB_MODE=offline \
  fedmust:latest
```

The CUDA image targets Linux/AMD64. On Apple Silicon, add `--platform linux/amd64` to both the `docker build` and `docker run` commands. Docker Desktop on macOS uses CPU emulation for this image, which is useful for validation but not practical for full training.

## Configuration and usage

Standalone teacher defaults are defined in `codebase/config/config_local.py`, while federated student-teacher defaults are defined in `codebase/config/config_stu_tea.py`. Every training entry point accepts an experiment name, an optional YAML configuration file, and YACS command-line overrides using the same interface:

```text
python <entry-point>.py EXPERIMENT_NAME [-c CONFIG.yml] [--opts KEY VALUE ...]
```

The available configuration groups control the following parts of an experiment:

- `TRAIN` controls epochs, communication rounds, folds, batch sizes, labeled and unlabeled counts, mixed precision, and the student loss.
- `NETWORK` selects the model architecture.
- `DATA` defines the training data, test data, pretrained checkpoint, and output paths.
- `CLIENTS` identifies the clients used for standalone teacher training.
- `TEACLIENTS` and `STUCLIENTS` identify the clients used for federated teacher and student training.
- `TASKS` defines the segmentation tasks in the same positional order as the client lists.
- `WANDBPROJ` defines the Weights & Biases project name.

Command-line values take precedence over the defaults. List-valued settings must be passed as one quoted shell argument, for example `TRAIN.NLABELEDS "[60,60,60,60]"`.

### Running the predefined experiment suite

The complete experiment sequence is defined in `run_script.sh`. Before starting, review the dataset, test-set, output, pretrained-model, client, task, fold, network, data-count, and experiment-name variables at the beginning of the file. The Docker paths currently used by the script are:

```bash
DATASET_DIR="/workspaces/Dataset"
TEST_DATASET_DIR="/workspaces/Dataset/Testset_AMOS"
RUNS_DIR="/workspaces/Runs"
PRETRAINED_DIR="/workspaces/Runs/Pretrained_Models"
```

From the Docker container, run the full sequence with:

```bash
bash run_script.sh
```

The script executes four experiment families sequentially: standalone local teachers, FedMust with labeled and unlabeled data, FedMust initialized from pretrained teachers, and FedMust with an additional unlabeled fifth client. The pretrained workflow expects one checkpoint for each teacher client below `PRETRAINED_DIR`:

```text
PRETRAINED_DIR/
└── local_fold0/
    └── CLIENT_NAME/
        └── teacher_model_state_dict.pth
```

### Running individual experiments

In a local environment, enter `codebase/` and use command-line overrides to provide host paths without modifying the Python source. 

**Standalone local teachers.** This command trains local teachers for each configured client and task. The experiment uses the parameters specified in the configuration file unless they are explicitly overridden via the command line.
```bash
cd codebase
python local_train_teachers.py "local_fold0" \
  --opts \
  TRAIN.MAX_EPOCHS 300 \
  NETWORK.NAME "DynUNetMultiDecoder" \
  TRAIN.BATCH_SIZETRA 4 \
  TRAIN.BATCH_SIZEVAL 4 \
  TRAIN.FOLD 0 \
  TRAIN.NLABELEDS "[60,60,60,60]" \
  WANDBPROJ "FedMust_WandB_Project"
```

**FedMust with pretrained teachers and unlabeled data.** This command initializes the teachers from existing checkpoints and includes the configured unlabeled cases during student training.

```bash
cd codebase
python student_teacher_train_multitask_pretrained.py \
  "use_lbl_ulbl_pretrain_fold0" \
  --opts \
  TRAIN.FOLD 0 \
  TRAIN.USEUNLABELED True \
  DATA.PRETRAINED_USE True \
  TRAIN.NLABELEDS "[60,60,60,60]" \
  TRAIN.NUNLABELEDS "[71,150,221,41]" \
  WANDBPROJ "FedMust_WandB_Project"
```

**FedMust with an unlabeled fifth client.** This command adds `Task10_Totalseg` to the student federation with no local labeled-case allocation.

```bash
cd codebase
python student_teacher_train_multitask_5thclient.py \
  "fifth_client_fold0" \
  --opts \
  TRAIN.FOLD 0 \
  TRAIN.USEUNLABELED False \
  TEACLIENTS "['Task03_Liver','Task04_Kidney','Task07_Pancreas','Task09_Spleen']" \
  STUCLIENTS "['Task03_Liver','Task04_Kidney','Task07_Pancreas','Task09_Spleen','Task10_Totalseg']" \
  TASKS "['liver','kidney','pancreas','spleen']" \
  TRAIN.NLABELEDS "[60,60,60,60,0]" \
  TRAIN.NTOTAL "[60,60,60,60,405]" \
  WANDBPROJ "FedMust_WandB_Project"
```

## Evaluation and results

The evaluation workflow is located in `codebase/eval/`. The `prediction_folds.py` script evaluates configured checkpoints across folds, `prediction_ensemble.py` evaluates an ensemble of fold checkpoints, and `test_and_predictions.ipynb` supports interactive testing and visualization. These resources contain study-specific checkpoint paths and scenario selections, so review those values before execution.

The qualitative example below compares the outputs from the task-specific client models with the combined multi-organ prediction produced by the multi-task student.

<div align="center">
  <img src="imgs/qualitative_results.png" width="900" alt="Qualitative multi-organ segmentation results">
  <br>
  <em>Figure 3: Qualitative comparison of the task-specific client models and the multi-task student.</em>
</div>

## 📖 Citation

The method was developed at the [CIMORe](https://www.ntnu.edu/isb/mr-cancer) – Cancer Imaging and Multi-Omics Research Group at the Norwegian University of Science and Technology (NTNU) in Trondheim, Norway. For detailed information about the method, please read the accompanying [arXiv paper](https://arxiv.org/abs/2609.24627). If you use this work, please cite:

```bibtex
@article{moradi2026fedmust,
  title={FedMust: Semi-supervised Multi-task Student-Teacher Federated Learning for Multi-organ CT Segmentation},
  author={Moradi, Ashkan and Abrahamsen, Bendik Skarre and Elschot, Mattijs},
  journal={arXiv preprint arXiv:2609.24627},
  year={2026}
}
```

## Acknowledgements

The authors gratefully acknowledge the support and contributions of all individuals and organizations that facilitated this work.
