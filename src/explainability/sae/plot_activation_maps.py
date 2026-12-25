#!/usr/bin/env python3
import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature

    HAS_CARTOPY = True
except ImportError:
    HAS_CARTOPY = False


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot a joint world map of activations across all neurons in a CSV file."
    )
    parser.add_argument(
        "--input-csv",
        "--input_csv",
        dest="input_csv",
        required=True,
        help="CSV file with columns lon, lat, and activation columns named act1, act2, ..., actN.",
    )
    return parser.parse_args()


def build_axes():
    if HAS_CARTOPY:
        fig = plt.figure(figsize=(12, 6))
        ax = fig.add_subplot(1, 1, 1, projection=ccrs.PlateCarree())
        ax.set_global()
        ax.coastlines(linewidth=0.8)
        ax.add_feature(cfeature.LAND, facecolor="#f0f0f0")
        ax.add_feature(cfeature.OCEAN, facecolor="#ffffff")
        ax.gridlines(
            draw_labels=True,
            linewidth=0.3,
            color="gray",
            alpha=0.5,
            linestyle="--",
        )
    else:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.set_xlim(-180, 180)
        ax.set_ylim(-90, 90)
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")
        ax.grid(True, linestyle="--", alpha=0.4)
    return fig, ax


def save_activation_map(input_csv):
    df = pd.read_csv(input_csv)
    if "lon" not in df.columns or "lat" not in df.columns:
        raise ValueError("Input CSV must contain 'lon' and 'lat' columns.")

    activation_columns = [
        column for column in df.columns if re.fullmatch(r"act\d+", str(column))
    ]
    if not activation_columns:
        raise ValueError("No activation columns named 'actN' found in the CSV.")

    activations = df[activation_columns].to_numpy(dtype=float)
    joint_activations = np.where(
        np.isfinite(activations) & (activations > 0), activations, 0
    ).sum(axis=1)
    lon = df["lon"].to_numpy(dtype=float)
    lat = df["lat"].to_numpy(dtype=float)
    valid_points = (
        (joint_activations > 0) & np.isfinite(lon) & np.isfinite(lat)
    )

    if not np.any(valid_points):
        raise ValueError("No positive activations with valid coordinates were found.")

    plot_values = joint_activations[valid_points]
    lon = lon[valid_points]
    lat = lat[valid_points]
    if plot_values.max() > plot_values.min():
        normalized_strength = (plot_values - plot_values.min()) / (
            plot_values.max() - plot_values.min()
        )
    else:
        normalized_strength = np.ones_like(plot_values)
    marker_sizes = 8.0 * (1.0 + 6.0 * normalized_strength)

    fig, ax = build_axes()
    scatter_kwargs = {
        "c": plot_values,
        "cmap": "plasma",
        "s": marker_sizes,
        "alpha": 0.7,
        "edgecolors": "none",
    }
    if HAS_CARTOPY:
        scatter_kwargs["transform"] = ccrs.PlateCarree()

    scatter = ax.scatter(lon, lat, **scatter_kwargs)
    ax.set_title(f"Joint activations across {len(activation_columns)} neurons")
    colorbar = fig.colorbar(
        scatter, ax=ax, orientation="vertical", fraction=0.036, pad=0.04
    )
    colorbar.set_label("Summed positive activation")

    output_dir = os.path.dirname(os.path.abspath(input_csv))
    outfile = os.path.join(output_dir, "joint_activation_map.png")
    fig.savefig(outfile, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(
        f"Saved {outfile} ({len(lon)} locations, "
        f"{len(activation_columns)} neurons)"
    )


if __name__ == "__main__":
    args = parse_args()
    save_activation_map(input_csv=args.input_csv)
