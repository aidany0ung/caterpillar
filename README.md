# caterpillar: Predicting how molecules cross the blood-brain barrier

The models here predict `p_np` (1 if a molecule crosses the blood-brain barrier, 0 if not) from its SMILES string.

Case study: [Blood-Brain Barrier](https://aidanyoung.dev/projects/bbb)

## Repository layout

| Path | Contents |
| --- | --- |
| `model/dataloader.py` | `DataLoader` class used by most notebooks and by the EDA scripts |
| `model/*.ipynb` | Model and featurization notebooks |
| `preprocessing/scrape_pubchem.py` | Queries PubChem for molecular properties |
| `preprocessing/graph_dim_reduction.py` | Builds `data/test.csv` from `data/bppp_dummy.csv` |
| `preprocessing/Untitled.Rmd` | R code for filtering and balancing the data |
| `eda/` | Boxplots of mass and molecule size by `p_np` |
| `data/` | CSV datasets |

## Setup

The notebooks were saved with Python 3.9. There is no requirements file, so install the imported packages directly. Run these from the repository root:

```bash
python3.9 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scipy matplotlib scikit-learn rdkit "tensorflow==2.15.*" spektral networkx pysmiles requests jupyter
```

TensorFlow is held at 2.15 because `model/gcn.ipynb` fails on TensorFlow 2.20.

## Data

The processed datasets are committed, so you can run the notebooks and EDA scripts without preprocessing.

- `data/test.csv`: molecules with PubChem properties and computed features. Used by the EDA scripts and every notebook except `gcn.ipynb`.
- `data/split.csv`: `smile` and `p_np` only, separated by `;`. Used by `gcn.ipynb`.
- `data/bppp_dummy.csv`: input to `graph_dim_reduction.py`.

## Running the notebooks

```bash
jupyter notebook model/
```

Open a notebook and run all cells. The notebooks import `dataloader` and read `../data/`, so the kernel's working directory must be `model/` (the Jupyter default for notebooks in that folder).

To run one without the browser:

```bash
jupyter nbconvert --to notebook --execute model/baseline.ipynb
```

This writes the executed copy to `model/baseline.nbconvert.ipynb`.

| Notebook | Model |
| --- | --- |
| `baseline.ipynb` | Logistic regression on exact mass |
| `spectral.ipynb` | Dense network on Laplacian eigenvalues and eigenvectors |
| `ecfingerprint.ipynb` | Dense network on extended connectivity fingerprints |
| `featurization_chem_descriptors.ipynb` | Dense network on RDKit molecular descriptors |
| `autoencoder.ipynb` | Autoencoder on adjacency matrices, then a classifier on the encoded vectors |
| `gcn.ipynb` | Graph convolutional network built with Spektral (300 training epochs) |

## Running the EDA scripts

Run from the repository root. `PYTHONPATH=model` lets the scripts import `dataloader`.

```bash
PYTHONPATH=model python eda/mass_corr.py
PYTHONPATH=model python eda/size_corr.py
```

Each script opens a boxplot window.

## Preprocessing (optional)

`graph_dim_reduction.py` uses paths relative to `preprocessing/`:

```bash
cd preprocessing
python graph_dim_reduction.py
cd ..
```

This overwrites the committed `data/test.csv`.

`scrape_pubchem.py` reads and overwrites `data/bppp.csv`, which is not in the repository. It needs a comma-separated file with a `smile` column at that path, plus network access to PubChem.

`Untitled.Rmd` loads `dplyr` and `tidyverse`. It expects a data frame named `test` that it does not load itself, and writes `data/split.csv` relative to the R working directory. The committed `data/split.csv` means you do not need to run it for `gcn.ipynb`.

## Using the DataLoader

`model/dataloader.py` defines the `DataLoader` class, which loads the data for the model being trained. It takes these arguments:

- `filename`: path to a comma-separated file, read with `pandas.read_csv()`. It must have the columns `smile` (SMILES string) and `p_np` (1 or 0). **Required.**
- `fiftyfifty`: `True` or `False`. If `True`, the data is randomly subsampled so both `p_np` classes are the same size. **Defaults to `False`.**
- `modelType`: `"gnn"`, `"spectral"`, `"smile"` or `"baseline"`. Sets what `getData()` returns. **Defaults to `"gnn"`.**
- `addChemFeatures`: `True` or `False`. Only for `"spectral"`. If `True`, atom counts, bond count, exact mass and hydrogen bond donor and acceptor counts are added to each vector. The file must already contain those columns, as `data/test.csv` does. **Defaults to `False`.**
- `flatten`: `True` or `False`. Only for `"gnn"`. If `True`, adjacency matrices are flattened. **Defaults to `False`.**
- `pad`: `True` or `False`. Only for `"gnn"`. If `True`, adjacency matrices are padded to the same size. **Defaults to `True`.**
- `twoSTD`: `True` or `False`. Only for `"gnn"`. If `True`, keeps molecules with 3 to 45 atoms. **Defaults to `True`.**

`getData()` makes a random 80/20 train/test split. Its return value depends on `modelType`:

- `"gnn"`: `(x_train, y_train, x_test, y_test, longest_graph)`. The `x` values are lists of adjacency matrices as `numpy.ndarray`s and the `y` values are lists of `p_np`. `longest_graph` is the largest $n$ among the $n \times n$ matrices in the training set.
- `"spectral"`: `(x_train, y_train, x_test, y_test)`. Each element of `x` holds the Laplacian eigenvectors for the largest and smallest eigenvalues (45 slots each, entries truncated to integers) followed by those two eigenvalues. Its length is 92, or 106 with `addChemFeatures`. Molecules with more than 45 atoms are skipped.
- `"smile"`: `(x_train, y_train, x_test, y_test)`, where `x` is an array of SMILES strings with shape `(n, 1)`.
- `"baseline"`: `(x_train, y_train, x_test, y_test)`, where `x` is an array of exact masses with shape `(n, 1)`. The file must have an `ExactMass` column.
