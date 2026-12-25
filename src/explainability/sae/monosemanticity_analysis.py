import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import csv
import os

import torch as t
from torch.utils.data import DataLoader
from torch.utils.data import ConcatDataset

from tqdm import tqdm
from huggingface_hub import hf_hub_download
from geoclip.model.image_encoder import ImageEncoder


from saes import BatchTopKSAE

from location_encoders.location_encoder import _load_model, get_visual_encoder, LOCATION_EMBEDDING_DIMENSIONS
from location_encoders.satclip.datamodules.s2geo_dataset import S2GeoDataModule
from eval_data.eval_dataset import GeoClipImageryDataset
from eval_data.eval_dataset import geo_clip_img_val_transform

from training import get_norm_factor
from monosemanticity import monosemanticity

device = "cuda" if t.cuda.is_available() else "cpu"

try:
    from geoclip import LocationEncoder, ImageEncoder
except ImportError as exc:
    raise ImportError(
        "Could not import LocationEncoder from geoclip. "
        "Install the geoclip package or activate the correct Python environment."
    ) from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export sparse SAE activations for a dataset."
    )

    parser.add_argument(
        "--dataset",
        help="The name of the dataset.",
    )

    parser.add_argument(
        "--data-dir",
        help="Root folder of the dataset containing index.csv and satellite imagery.",
    )
    parser.add_argument(
        "--location_encoder",
        help="The class of the location encoder (default: satclip).",
    )
    parser.add_argument(
        "--sae-path",
        help="Path to the pretrained SAE checkpoint file (.pt).",
    )
    parser.add_argument(
        "--runs-dir",
        type=Path,
        help="Directory containing configuration folders and their timestamped runs.",
    )
    parser.add_argument(
        "--use_full_dataset",
        action="store_true",
        help="Use the full dataset (train + val for s2-100k, full index for geoclip_imagery) instead of the evaluation subset.",
    )
    args = parser.parse_args()
    if args.runs_dir is not None:
        if (
            args.dataset is not None
            or args.data_dir is not None
            or args.sae_path is not None
            or args.location_encoder is not None
            or args.use_full_dataset
        ):
            parser.error("--runs-dir cannot be combined with export options")
        if not args.runs_dir.is_dir():
            parser.error(f"--runs-dir is not a directory: {args.runs_dir}")
    else:
        missing = [
            option for option, value in (
                ("--dataset", args.dataset),
                ("--data-dir", args.data_dir),
                ("--sae-path", args.sae_path),
            ) if value is None
        ]
        if missing:
            parser.error(f"the following arguments are required: {', '.join(missing)}")
        if args.location_encoder is None:
            args.location_encoder = "satclip"
    return args

def build_csv_header(dict_size):
    return ["filename","lon", "lat"] + [f"act{i+1}" for i in range(dict_size)]


def get_data_loader(dataset, data_dir, use_full_dataset=False):
    print(f"Loading {dataset} dataset from: {data_dir}")
    if dataset == "s2-100k":
        dataset = S2GeoDataModule(data_dir=data_dir, mode="both", batch_size=1024, crop_size=224)
        dataset.setup()
        if use_full_dataset:
            full_dataset = ConcatDataset([dataset.train_dataset, dataset.val_dataset])
            print(f"Full dataset size: {len(full_dataset)}")
            return DataLoader(full_dataset, batch_size=1024, shuffle=False, num_workers=6)
        else:
            return dataset.val_dataloader()
    elif dataset == "geoclip_imagery":
        dataset_filename = "yfcc_row_mapping.csv" if use_full_dataset else "sampled_index.csv"
        dataset = GeoClipImageryDataset(dataset_file=os.path.join(data_dir, dataset_filename), dataset_folder=data_dir, transform=geo_clip_img_val_transform())
        print(f"Dataset size: {len(dataset)}")
        return DataLoader(dataset, batch_size=400, shuffle=False, num_workers=6)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

def export_activations(dataset, data_dir, sae_path, location_encoder_name, use_full_dataset=False):
    sae_model_path = os.path.join(sae_path, "best_ae.pt")
    sparse_activations_output_path = os.path.join(sae_path, "xAI", "sparse_activations.csv")
    print(f"Output CSV will be saved to: {sparse_activations_output_path}")
    os.makedirs(os.path.dirname(sparse_activations_output_path), exist_ok=True)

    visual_embeddings_path = os.path.join(sae_path, "xAI", "visual_embeddings.pt")

    print(f"Using device: {device}")
    print(f"Loading pretrained SAE from: {sae_model_path}")
    autoencoder = BatchTopKSAE.from_pretrained(sae_model_path, device=device).double()
    autoencoder.eval()

    print("Initializing geo and image encoder...")
    location_encoder = _load_model(location_encoder_name, device=device)
    image_encoder = get_visual_encoder(dataset, device)

    data_loader = get_data_loader(dataset, data_dir, use_full_dataset=use_full_dataset)

    global_idx = 0

    header = build_csv_header(autoencoder.dict_size)
    with open(sparse_activations_output_path, "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(header)
        visual_embeddings = []
        for batch in tqdm(data_loader, desc="Encoding points", unit="batch"):
            points = batch["point"].to(device=device).double()
            filenames = batch["filename"] 
            image = batch["image"].to(device=device).float()
            with t.no_grad():
                if location_encoder_name in ["geoclip"]:
                    points = points[:, [1, 0]]
                location_embedding = location_encoder(points)
                sparse_activations = autoencoder.encode(location_embedding, use_threshold=True).cpu()

                if isinstance(image_encoder, ImageEncoder):
                    print("Extracting visual features using Geoclip image encoder...")
                    out = image_encoder.CLIP.get_image_features(pixel_values=image)
                    feats = out.pooler_output if hasattr(out, "pooler_output") else out
                    visual_features = image_encoder.mlp(feats).cpu()
                else:
                    visual_features = image_encoder(image).cpu() if image is not None else None 
                visual_embeddings.append(visual_features.detach().cpu())

            points_cpu = points.cpu().numpy()
            
            sparse_numpy = sparse_activations.numpy()

            for i, ((lon, lat), act_row) in enumerate(zip(points_cpu, sparse_numpy)):
                writer.writerow([filenames[i], lon, lat,  *act_row.tolist()])
            
        visual_embeddings = t.cat(visual_embeddings, dim=0)
        t.save(visual_embeddings, visual_embeddings_path)


    print(f"Saved sparse activations to: {sparse_activations_output_path}")
    print(f"Saved visual embeddings to: {visual_embeddings_path}")
    return sparse_activations_output_path, visual_embeddings_path

def run_monosemanticity_analysis(dataset, data_dir, sae_path, location_encoder_name, use_full_dataset=False):
    sparse_activations_path, visual_embeddings_path = export_activations(
        dataset=dataset,
        data_dir=data_dir,
        sae_path=sae_path,
        location_encoder_name=location_encoder_name,
        use_full_dataset=use_full_dataset)
    return monosemanticity(visual_embeddings_path, sparse_activations_path)


def analyze_existing_runs(runs_dir):
    for configuration_dir in sorted(runs_dir.iterdir()):
        if not configuration_dir.is_dir():
            continue
        # for run_dir in sorted(configuration_dir.iterdir()):
        #     if not run_dir.is_dir():
        #         continue
            # sparse_activations_path = run_dir / "xAI" / "sparse_activations.csv"
            # visual_embeddings_path = run_dir / "xAI" / "visual_embeddings.pt"
            # if sparse_activations_path.is_file() and visual_embeddings_path.is_file():
            #     print(f"Analyzing {run_dir}")
        dataset_name = "geoclip_imagery"
        sparse_activations_path, visual_embeddings_path = export_activations(
        dataset = dataset_name,
        data_dir="/home/datasets/earth_embeddings/{}/".format(dataset_name),
        sae_path=configuration_dir,
        location_encoder_name="satclip",
        use_full_dataset=False)
        monosemanticity(visual_embeddings_path, sparse_activations_path)


if __name__ == "__main__":
    args = parse_args()
    if args.runs_dir is not None:
        analyze_existing_runs(args.runs_dir)
    else:
        sparse_activations_path, visual_embeddings_path = export_activations(
            dataset = "geoclip_imagery",
            data_dir="/home/datasets/earth_embeddings/{}/".format("geoclip_imagery"),
            sae_path="/home/results/sae_geo_embeddings//S2100k/climplicit/BatchTopKTrainer/dict_size=1024,k=20/20260602_211743/",
            location_encoder_name="climplicit",
            use_full_dataset=False)
        monosemanticity(visual_embeddings_path, sparse_activations_path)
