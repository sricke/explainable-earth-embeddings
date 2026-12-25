# SAE

Code for training a BatchTopK sparse autoencoder (SAE) on location embeddings and analyzing what the learned features represent.
The code for the BatchTopK SAE is based on the https://github.com/ExplainableML/sae-for-vlm

## 1. Train an SAE

Run `main.py` to train a BatchTopK SAE on top of a frozen location encoder's embeddings.

```bash
python main.py
```

This will:
- load the location encoder (e.g. `satclip`)
- load the dataset (e.g. `urban_geoyfcc` or `S2100k`)
- train the SAE and log to wandb
- save checkpoints to `/home/results/sae_geo_embeddings/<dataset>/<encoder>/<trainer>/dict_size=...,k=.../<timestamp>/`

The dataset, location encoder, and SAE hyperparameters (`dict_size`, `k`, `steps`, `lr`, etc.) are set directly at the bottom of `main.py`, so edit them there before running. Specifically, in the `if __name__ == "__main__":` block:

- `location_encoder_name` (line 32) — which location encoder to use, e.g. `"satclip"`.
- `dataset_name` (line 39) — which dataset to train on, e.g. `"urban_geoyfcc"` or `"S2100k"`.
- the data path on line 40, `"/home/datasets/earth_embeddings/{}/".format(dataset_name)` — change `/home/datasets/earth_embeddings/` if your data lives somewhere else.
- `steps` (line 43) and the `trainer_cfg` dict (lines 44-54) — SAE hyperparameters like `dict_size`, `k`, `lr`.
- `save_dir` (line 59) — where checkpoints get saved. Change `/home/results/sae_geo_embeddings` if you want results written elsewhere.

## 2. Export sparse activations

Once you have a trained SAE checkpoint (`best_ae.pt`), use `monosemanticity_analysis.py` to run the SAE over a dataset and save the sparse activations + visual embeddings for each point:

```bash
python monosemanticity_analysis.py \
    --dataset s2-100k \
    --data-dir /home/datasets/earth_embeddings/s2-100k \
    --sae-path /home/results/sae_geo_embeddings/S2100k/satclip/BatchTopKTrainer/dict_size=1024,k=20/<timestamp>
```

This writes `xAI/sparse_activations.csv` and `xAI/visual_embeddings.pt` inside the SAE folder, and also runs the monosemanticity scoring (see below).

## 3. Monosemanticity analysis

`monosemanticity.py` computes, for each SAE neuron, how well its activations align with the visual embeddings (i.e. how "monosemantic" each neuron is). This runs automatically at the end of step 2 and saves the scores under `xAI/visual_monosemanticity/`.

To analyze existing exports across configuration folders and timestamped runs,
without regenerating activations, run:

```bash
python monosemanticity_analysis.py --runs-dir /path/to/BatchTopKTrainer
```

Each run must contain both `xAI/sparse_activations.csv` and
`xAI/visual_embeddings.pt`. Runs missing either file are skipped. Existing
monosemanticity results for processed runs are overwritten.

## 4. Visualize neurons

To save example satellite image crops for the most (or least) monosemantic neurons:

```bash
python visualize_monosemantic_neurons.py
```

Edit the paths at the bottom of the script before running:

- `base_dir` — should point to the `xAI/` folder produced in step 2 (the SAE run dir from step 1, plus `/xAI/`).
- `index_csv_path` — path to the dataset's `index.csv` (e.g. `/home/datasets/earth_embeddings/s2-100k/index.csv`).
- `largest=False` — set to `True` to visualize the most monosemantic neurons instead of the least.

To plot a joint map of where all neurons activate:

```bash
python plot_activation_maps.py --input-csv /path/to/sparse_activations.csv
```

The script automatically reads every `actN` column and plots one point per location,
with color and marker size representing the summed positive activation across neurons.

To visualize related locations, configure the paths at the bottom of
`related_locations.py` and run it. For each query location, it selects the
three most active neurons and saves up to three distinct images with the
strongest activation for each neuron. Filenames include their activation rank;
TIFF images are saved as both the original and an RGB PNG. The script also saves
one compact world map per query location. The map shows all three neurons as
colored pie slices on a 3-degree grid: each neuron's mean activation is
normalized by its 99th percentile across the original data, and pie size
represents the total normalized strength, scaled from the weakest to the
strongest displayed cell, with larger pies showing stronger activation. The outlined yellow star marks the query location. The map uses
Cartopy for coastlines; it may download the Natural Earth 110m coastline data
on first use. The legend lists neurons by decreasing activation at the query
location.

## 5. Summarize results

Aggregate completed runs for each dictionary size and sparsity level:

```bash
python results_summarizer.py /path/to/BatchTopKTrainer
```

The script writes `aggregated_metrics.csv` and `aggregated_metrics.tex` in the
specified directory. The LaTeX table shows mean and standard deviation across
timestamp runs for reconstruction MSE, R2, and the visual and geospatial
monosemanticity metrics; dead neurons are shown as the mean count. Values are
rounded to three decimal places, and unavailable values are shown as N/A.
Standard deviations use `--ddof 1` (sample standard deviation) by default;
use `--ddof 0` for population standard deviation. A single run has an
unavailable sample standard deviation.
