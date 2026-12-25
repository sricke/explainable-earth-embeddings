import csv
import math
import os
import shutil
import sys
from pathlib import Path
from statistics import quantiles

import torch as t

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from location_encoders.location_encoder import _load_model
from saes import BatchTopKSAE

device = "cuda" if t.cuda.is_available() else "cpu"


def read_location_records(locations_file):
    with open(locations_file, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        if reader.fieldnames is None or not {"lat", "lon"}.issubset(reader.fieldnames):
            raise ValueError(f"{locations_file} must have lat and lon columns")

        records = list(reader)

    if not records:
        raise ValueError(f"{locations_file} contains no locations")
    return records


def encode_locations(locations_file, location_encoder, device, location_records=None):
    records = location_records or read_location_records(locations_file)
    coordinates = [
        [float(row["lon"]), float(row["lat"])]
        for row in records
    ]

    points = t.tensor(coordinates, dtype=t.float64, device=device)
    with t.no_grad():
        return location_encoder(points)


def find_top_neuron_locations(
    ae_activations, sparse_activations_path, original_locations
):
    activation_rows = (
        ae_activations.tolist()
        if hasattr(ae_activations, "tolist")
        else ae_activations
    )
    if len(activation_rows) != len(original_locations):
        raise ValueError(
            "The number of AE activations must match the number of original locations"
        )

    top_neurons_by_activation = []
    for activation_index, activation_row in enumerate(activation_rows, start=1):
        if len(activation_row) < 3:
            raise ValueError(
                f"Activation {activation_index} has fewer than three neurons"
            )
        top_neurons = sorted(
            enumerate(activation_row, start=1),
            key=lambda item: item[1],
            reverse=True,
        )[:3]
        top_neurons_by_activation.append(top_neurons)

    required_neurons = {
        neuron_index
        for top_neurons in top_neurons_by_activation
        for neuron_index, _ in top_neurons
    }
    strongest_locations = {neuron_index: [] for neuron_index in required_neurons}
    activation_points = {neuron_index: [] for neuron_index in required_neurons}

    with open(sparse_activations_path, newline="", encoding="utf-8") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"filename", "lon", "lat"} | {
            f"act{neuron_index}" for neuron_index in required_neurons
        }
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            missing_columns = required_columns - set(reader.fieldnames or [])
            raise ValueError(
                f"{sparse_activations_path} is missing columns: "
                f"{', '.join(sorted(missing_columns))}"
            )

        for row_number, row in enumerate(reader, start=2):
            for neuron_index in required_neurons:
                activation_column = f"act{neuron_index}"
                try:
                    value = float(row[activation_column])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid {activation_column} value on row {row_number} "
                        f"in {sparse_activations_path}"
                    ) from exc

                try:
                    longitude = float(row["lon"])
                    latitude = float(row["lat"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Invalid coordinates on row {row_number} "
                        f"in {sparse_activations_path}"
                    ) from exc

                activation_points[neuron_index].append(
                    {
                        "lon": longitude,
                        "lat": latitude,
                        "activation": value,
                    }
                )
                locations = strongest_locations[neuron_index]
                existing = next(
                    (
                        location
                        for location in locations
                        if location["filename"] == row["filename"]
                    ),
                    None,
                )
                if existing is None or value > existing["activation"]:
                    if existing is not None:
                        locations.remove(existing)
                    locations.append(
                        {
                            "filename": row["filename"],
                            "lon": row["lon"],
                            "lat": row["lat"],
                            "activation": value,
                        }
                    )
                    locations.sort(
                        key=lambda location: location["activation"], reverse=True
                    )
                    del locations[3:]

    if not any(strongest_locations.values()):
        raise ValueError(f"{sparse_activations_path} contains no locations")

    return [
        {
            "activation_index": activation_index,
            "original_location": original_locations[activation_index - 1],
            "top_neurons": [
                {
                    "neuron_index": neuron_index,
                    "activation": activation,
                    "strongest_location": strongest_locations[neuron_index][0],
                    "strongest_locations": strongest_locations[neuron_index],
                    "activation_points": activation_points[neuron_index],
                }
                for neuron_index, activation in top_neurons
            ],
        }
        for activation_index, top_neurons in enumerate(
            top_neurons_by_activation, start=1
        )
    ]


def save_rgb_tiff(image_path, output_path):
    if Path(image_path).suffix.lower() not in {".tif", ".tiff"}:
        raise ValueError(f"Expected a TIFF image, got {image_path}")

    import numpy as np
    import rasterio
    from PIL import Image

    with rasterio.open(image_path) as source:
        if source.count < 4:
            raise ValueError(
                f"{image_path} has {source.count} bands; RGB visualization "
                "requires bands 4, 3, and 2"
            )
        rgb = source.read([4, 3, 2]).astype(np.float32)

    p2, p98 = np.percentile(rgb, (2, 98))
    if p98 - p2 > 0:
        rgb_normalized = (rgb - p2) / (p98 - p2)
    else:
        rgb_normalized = rgb - p2

    rgb_8bit = (np.clip(rgb_normalized, 0, 1) * 255).astype(np.uint8)
    image_array = np.transpose(rgb_8bit, (1, 2, 0))
    Image.fromarray(image_array).save(output_path)


def save_related_location_visualizations(related_locations, output_dir):
    output_dir = Path(output_dir)
    saved_images = []

    for result in related_locations:
        original_location = result["original_location"]
        if "place" not in original_location or "id" not in original_location:
            raise ValueError("Original locations must have place and id columns")
        place = str(original_location["place"]).strip()
        location_id = str(original_location["id"]).strip()
        folder_name = f"{place}_{location_id}"
        if (
            not place
            or not location_id
            or folder_name in {".", ".."}
            or "/" in folder_name
            or "\\" in folder_name
        ):
            raise ValueError(
                f"Invalid place/id values for output folder: "
                f"{place!r}, {location_id!r}"
            )

        location_dir = output_dir / folder_name
        location_dir.mkdir(parents=True, exist_ok=True)

        for neuron in result["top_neurons"]:
            for rank, location in enumerate(neuron["strongest_locations"], start=1):
                image_path = Path(location["filename"])
                prefix = (
                    f"activation_{result['activation_index']}_"
                    f"act{neuron['neuron_index']}_rank{rank}"
                )
                image_basename = image_path.name
                suffix = image_path.suffix.lower()
                if suffix in {".jpg", ".jpeg", ".png"}:
                    saved_image_path = location_dir / f"{prefix}_{image_basename}"
                    shutil.copy2(image_path, saved_image_path)
                    saved_images.append(saved_image_path)
                    continue
                if suffix not in {".tif", ".tiff"}:
                    raise ValueError(f"Unsupported image format: {image_path}")

                original_image_path = location_dir / f"{prefix}_orig_{image_basename}"
                shutil.copy2(image_path, original_image_path)

                rgb_image_path = location_dir / f"{prefix}_{image_basename}.png"
                save_rgb_tiff(image_path, rgb_image_path)
                saved_images.append(rgb_image_path)

    return saved_images


def save_activation_world_map(result, output_dir):
    import cartopy.crs as ccrs
    import matplotlib.pyplot as plt
    from matplotlib.collections import PatchCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Wedge

    original_location = result["original_location"]
    place = str(original_location["place"]).strip()
    location_id = str(original_location["id"]).strip()
    try:
        query_longitude = float(original_location["lon"])
        query_latitude = float(original_location["lat"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            "Original locations must have valid lon and lat coordinates"
        ) from exc
    folder_name = f"{place}_{location_id}"
    if (
        not place
        or not location_id
        or folder_name in {".", ".."}
        or "/" in folder_name
        or "\\" in folder_name
    ):
        raise ValueError(
            f"Invalid place/id values for output folder: {place!r}, {location_id!r}"
        )

    location_dir = Path(output_dir) / folder_name
    location_dir.mkdir(parents=True, exist_ok=True)

    neuron_colors = ("#1f77b4", "#ff7f0e", "#2ca02c")
    neurons = result["top_neurons"]
    if not neurons or len(neurons) > len(neuron_colors):
        raise ValueError("A world map requires between one and three neurons")

    points = neurons[0]["activation_points"]
    coordinates = [(point["lon"], point["lat"]) for point in points]
    for neuron in neurons[1:]:
        neuron_coordinates = [
            (point["lon"], point["lat"]) for point in neuron["activation_points"]
        ]
        if neuron_coordinates != coordinates:
            raise ValueError(
                "Neuron activation points must have matching coordinates and order"
            )

    scales = []
    for neuron in neurons:
        values = [point["activation"] for point in neuron["activation_points"]]
        if len(values) > 1:
            percentile = quantiles(values, n=100, method="inclusive")[98]
        else:
            percentile = values[0] if values else 0
        scales.append(percentile if percentile > 0 else 1.0)

    grid = {}
    for point_index, (lon, lat) in enumerate(coordinates):
        grid_lon = min(math.floor(lon / 3), 59) * 3 + 1.5
        grid_lat = min(math.floor(lat / 3), 29) * 3 + 1.5
        count, totals = grid.setdefault(
            (grid_lon, grid_lat), [0, [0.0] * len(neurons)]
        )
        for index, neuron in enumerate(neurons):
            totals[index] += neuron["activation_points"][point_index]["activation"]
        grid[(grid_lon, grid_lat)][0] = count + 1

    grid_strengths = []
    for (lon, lat), (count, totals) in grid.items():
        strengths = [
            min(max(total / count / scale, 0), 1)
            for total, scale in zip(totals, scales)
        ]
        grid_strengths.append((lon, lat, strengths, sum(strengths)))
    grid_strengths = [item for item in grid_strengths if item[3] > 0.03]
    min_total = min((item[3] for item in grid_strengths), default=0.0)
    max_total = max((item[3] for item in grid_strengths), default=0.0)

    figure, axis = plt.subplots(
        figsize=(4.4, 3.4), subplot_kw={"projection": ccrs.PlateCarree()}
    )
    axis.set_xlim(-180, 180)
    axis.set_ylim(-90, 90)
    axis.set_aspect(1.75, adjustable="box")
    axis.coastlines(resolution="110m", color="#777777", linewidth=0.35, zorder=1)
    axis.set_xticks(range(-150, 151, 60))
    axis.set_yticks(range(-60, 61, 30))
    axis.tick_params(labelsize=6.5, length=2)
    axis.grid(True, linewidth=0.3, alpha=0.2)
    axis.set_xlabel("Longitude", fontsize=8)
    axis.set_ylabel("Latitude", fontsize=8)
    axis.scatter(
        [lon for lon, _ in coordinates],
        [lat for _, lat in coordinates],
        s=1,
        color="#d9d9d9",
        alpha=0.4,
        linewidths=0,
        rasterized=True,
    )

    slices = [[] for _ in neurons]
    for lon, lat, strengths, total in grid_strengths:
        # Min-max scaling spreads pie radii over the full range of strengths
        relative_strength = (
            (total - min_total) / (max_total - min_total)
            if max_total > min_total
            else 1.0
        )
        radius = 0.3 + 3.2 * relative_strength
        start_angle = 0.0
        for index, strength in enumerate(strengths):
            if strength:
                end_angle = start_angle + 360 * strength / total
                slices[index].append(
                    Wedge((lon, lat), radius, start_angle, end_angle)
                )
                start_angle = end_angle

    for color, neuron_slices in zip(neuron_colors, slices):
        if not neuron_slices:
            continue
        axis.add_collection(
            PatchCollection(
                neuron_slices,
                facecolor=color,
                edgecolor="none",
                alpha=0.88,
                zorder=3,
                rasterized=True,
            )
        )

    axis.scatter(
        [query_longitude],
        [query_latitude],
        s=70,
        marker="*",
        facecolors="none",
        edgecolors="gold",
        linewidths=0.8,
        zorder=10,
    )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=color,
            markeredgecolor="none",
            markersize=7,
            label=f"Neuron {neuron['neuron_index'] - 1}",
        )
        for neuron, color in sorted(
            zip(neurons, neuron_colors),
            key=lambda item: item[0]["activation"],
            reverse=True,
        )
    ]
    axis.legend(handles=legend_handles, loc="lower left", fontsize=8, framealpha=0.8)
    output_path = location_dir / f"activation_{result['activation_index']}_world_map.png"
    figure.savefig(output_path, dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(figure)
    return [output_path]


if __name__ == "__main__":

    sae_path = "/home/results/sae_geo_embeddings/UAR/satclip/BatchTopKTrainer/dict_size=256,k=20/20261207_232324/"

    #sae_path = "/home/results/sae_geo_embeddings/urban_geoyfcc/satclip/BatchTopKTrainer/dict_size=256,k=20/20261206_082838/"
    sae_model_path = os.path.join(sae_path, "best_ae.pt")
    sparse_activations_path = os.path.join(sae_path, "xAI/sparse_activations.csv")
    print(f"Using device: {device}")
    print(f"Loading pretrained SAE from: {sae_model_path}")
    autoencoder = BatchTopKSAE.from_pretrained(sae_model_path, device=device).double()
    autoencoder.eval()

    location_encoder = _load_model("satclip", device=device)

    locations_of_interest_file = "/home/datasets/earth_embeddings/UAR/satclip-clipsurgery-paper.csv"
    original_locations = read_location_records(locations_of_interest_file)
    location_embeddings = encode_locations(
        locations_of_interest_file,
        location_encoder,
        device,
        original_locations,
    )
    print(f"Encoded {len(location_embeddings)} locations")
    ae_activations = autoencoder.encode(location_embeddings, use_threshold=True).cpu()

    related_locations = find_top_neuron_locations(
        ae_activations, sparse_activations_path, original_locations
    )
    saved_images = save_related_location_visualizations(related_locations, sae_path)
    print(f"Saved {len(saved_images)} image files under {sae_path}")
    saved_maps = [
        map_path
        for result in related_locations
        for map_path in save_activation_world_map(result, sae_path)
    ]
    print(f"Saved {len(saved_maps)} activation maps under {sae_path}")

    for result in related_locations:
        original = result["original_location"]
        print(
            f"Original location {result['activation_index']}: {original} "
            "- top neurons:"
        )
        for neuron in result["top_neurons"]:
            for rank, location in enumerate(neuron["strongest_locations"], start=1):
                print(
                    f"  act{neuron['neuron_index']} "
                    f"(activation={neuron['activation']:.6g}), rank {rank} -> "
                    f"{location['filename']} "
                    f"(lon={location['lon']}, lat={location['lat']}, "
                    f"activation={location['activation']:.6g})"
                )
