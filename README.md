# Does Expressiveness Help With Fairness? A Statistical and Regression Analysis
---
## Overview
This repository is part of a report for a MSc thesis at Imperial College. The aim of this thesis was to perform an exploritory work on whether GNN expressiveness systematically helps with fairness constraints.

> **Does Explainability Help With Fairness? A Statistical and Regression Analysis**
>
> Miguel Suriol and Islem Rekik
> 
> BASIRA Lab, Imperial-X, and Imperial College London Department of Computing
>
> **Abstract:** *Graph Neural Network (GNN) research has predominantly studied architectural expressiveness and fairness concerns as separate domains, yet to the best of our knowledge no work has investigated the intersection of the two. This gap is important for fairness literature as highly expressive architectures, from the $k$-WL hierarchy, could have inadvertent fairness implications on studies or deployments. 
We investigate whether higher theoretical expressiveness in GNN architectures leads to more biases (or improvements) in outcomes. This study was conducted on molecular datasets with a novel definition of scaffold fairness, which quantifies prediction disparities across Bemis-Murcko scaffold groups to capture biases between molecular frameworks. We used statistical tests and regression models across five molecular datasets and five architectures spanning different $k$-WL expressiveness levels to address the gap in the literature.
Our results reveal three distinct patterns in the expressiveness-fairness relationship. First, some datasets show consistent fairness improvements on every expressiveness step of the $k$-WL hierarchy, showing up to 35.65\% reduction in unfairness. The second pattern was observed in datasets that exhibited fairness gains only at the highest expressiveness level, with lower expressiveness architectures performing similarly to baselines. The third pattern emerged in classification tasks that initially showed expressiveness harming fairness due to group-wise prediction overconfidence; nevertheless, post-hoc calibrations eliminated these disparities.
Our findings demonstrate that architectural choices systematically affect fairness observations, with effects varying substantially across datasets. This points to future research on graph fairness to consider not only bias mitigation techniques in their studies, but also underlying architecture choices.*


---
## Environment setup
Before running any code you will need to setup the environment. 
To do this you will need either conda or mamba. 
We recomend mamba as that was what was used in this project.
To setup the env using mamba run the command:

```
mamba env create -f environment.yml
```
Then you can run:
```
mamba activate molenv
```


---
## Project Structure
```
./
├── data/                       # Dataset handling and preprocessing
│   ├── ames/                   # AMES mutagenicity dataset
│   ├── esol/                   # ESOL solubility dataset  
│   ├── lipophilicity/          # Lipophilicity dataset
│   ├── qm9/                    # QM9 quantum chemistry dataset
│   └── zinc/                   # ZINC molecular dataset
├── src/
│   ├── analysis/
│   │   ├── observations/       # Data observation tools
│   │   ├── regression/         # Mixed models analysis
│   │   └── statistical/        # Statistical testing (Friedman, Kendall, Wilcoxon)
│   ├── models/                 # Graph neural network implementations
│   └── scripts/                # Training and execution scripts
├── environment.yml             # Mamba/Conda environment
└── README.md                   # This file
```


---
## Data
Each dataset will be downloaded automatically (except for ZINC250k).
1) **ZINC250k**: ZINC250k was extracted from [Kaggle](https://www.kaggle.com/datasets/basu369victor/zinc250k) this was done as it contains the SMILES information that is not usually found in PyTorch. You don't need to manually download it, we have included the raw csv in the repo.
2) **Ames Mutagenicity**: AMES Mutagenicity comes from [PyTDC](https://pypi.org/project/pytdc/).
3) **QM9**: QM9 is originally from [MolecularNet](https://moleculenet.org/datasets-1), but we extract and process our data from (PyTorch Geometric datasets)[https://pytorch-geometric.readthedocs.io/en/2.6.1/generated/torch_geometric.datasets.QM9.html].
4) **Lipophilicity**: Lipophilicity comes from [MolecularNet](https://moleculenet.org/datasets-1) which we use through PyTorch Geometric to download and process the dataset.
5) **ESOL**: ESOL comes from [MolecularNet](https://moleculenet.org/datasets-1) which we use through PyTorch Geometric to download and process the dataset.

### Visualisations
To visualise the data distributions and other statistics of the datasets you can run (_Note you will need to have `molenv` active_):
```
python ./src/scripts/DataVis.py -d DATASET
```
Which will plot the following:
1) Edge distributions of the data splits (i.e., training, validation, and testing splits)
2) Node distributions of the data splits
3) The scaffold grequency hisotgram for the data splits
4) The target distributions for that dataset 

---
## Quick Start Training
For the training you will need to have the `molenv` environment active.
### Usage
```
python ./src/scripts/Training.py -d DATASET [DATASET(S) ...] [options]
```

--datasets, -d (required): One or more datasets to train on. Choices: ames zinc qm9 esol lipophilicity.
--models, -m (optional): One or more model names. If omitted, trains all models that support each dataset (as defined in models/ModelUtils.py: MODEL_CONFIGS).
--runs, -r (default: 3): Number of model seeds per split. Seeds used: 0..runs-1.
--splits, -s (default: 3): Number of dataset split seeds. Seeds used: 0..splits-1.

For example, you can run:
```
python ./src/scripts/Training.py --dataset zinc qm9 ames lipophilicity esol --runs 1 --splits 1 --epochs 10
```
This will run 10 epochs, 1 model seed, and 1 data split seed of every model on every dataset. 
*Warning this may take a while or may not be possible depending on your GPU (Please see hardware requirements bellow)*.

### What it's doing
- Builds dataset loaders per dataset/split.
- For classification, reports AUROC and fairness. For regression, reports MAE or RMSE and fairness.
- Fairness = worst-scaffold loss minus macro-average loss.
- On validation improvement, saves:
```
../models/trained_models/{DATASET}/{ModelClass}_{VALMETRIC:.4f}_split{S}_seed{R}.pth
```
- Old checkpoints are removed when increase in validation happens.


--- 
## Quick Start Statistical Tests
For the statistical tests you can keep using the `molenv` mamba env.
### Usage
To find out the amount of data splits and data seeds you require to ahieve your desired test power you can run the following script on your pilot observations:
```
python ./src/analysis/statistical/Kendall.py [options]
```
And
```
python ./src/analysis/statistical/McSimulation.py [options]
```
To properly use these scripts you will need your fairness observations, which the scripts will read and run the power estimations. If none are provided we sample observations from underlying observations.
Once you have trained all the models needed to achieve the desired statistical power you can run the Friedman test on all your observations via:
```
python ./src/analysis/statistical/Friedman.py [options]
```
To run the Wilcoxon Signed Ranked test after the Friedman (if it shows statistical significance) you can run:
```
python ./src/analysis/statistical/Wilcoxon.py [options]
```

Every script (except `McSimulation.py`) has the following arguments:
--data-dir (optional): Directory where you should store your observations of fairness value per-model, per-dataset.

### What it's doing
The `Kendall.py` script will: 
- Load the observations if provided or sample observations from our distributions if not.
- Use the observations to plot an analytical curve of the power approximations per dataset.
The `McSimulation.py` script will:
- Generate synthetic data samples according to the observed distributions of the data.
- Simulate running the statistical tests according to different criterion (e.g., varying number of training seeds, varying aggregation funcitons, etc) and calculating the power.
The `Friedman.py` script will:
- Load the observations if provided or sample observations from our distributions if not.
- Run the Friedman test on the observations.
The `Wilcoxon.py` script will:
- Load the observations if provided or sample observations from our distributions if not.
- Run the Wilcoxon test on all model pairs from the observations.


---
## Quick Start Regression Analysis
For the regression analysis we used a seperate environment you can setup in `./src/analysis/regression` by running:
```
mamba env create -f ./src/analysis/regression/environment.yml
```
Then you can run:
```
mamba activate mixed-models
```
### Usage
```
python ./src/analysis/regression/MixedModelsAnalysis.py [options]
```

--data-dir (optional): Directory where you should store your observations of fairness value per-model, per-dataset.
--plot (optional): creates the line plot showing expressiveness vs fairness for all datasets and the box and whisker plots per dataset
--full-sumary (optional): will print the fixed effect slope, confidence intervals, p-value, and the dataset specific slopes.

### What it's doing
- Gathers the fairness observations.
- If no training was conducted or `data-dir` is provided it will generate synthetic samples that come from our underlying observations (results will vary due to randomness).
- Will fit mixed model on the data.
- Create the plots if stated.
- Print result summary if stated.
- If neither `--plot` or `--full-sumary` are provided then you will simply get the default LMM regression result summary (this will always be printed).

---
## Hardware Requirements
For small datasets like ESOL and AMES the requirements is that you have at least 8GB of GPU memory if you are not running subgraph based models.
To run subgraph models on the datasets AMES, ESOL, and Lipophilicity you will need at the very least 24GB. 
For ZINC and QM9 you will need 48GB to run subgraph models. All other models can run on 24GB.

