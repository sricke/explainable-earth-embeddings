"""Format eval_reconstruction.py JSON outputs into the paper's LaTeX table.

Expects one JSON file per (model, dataset) pair in --outputs_dir, named
"{model_key}__{dataset_key}.json" (the convention used by
scripts/run_eval_reconstruction.sh), e.g. "geoclip__dense_grid_val.json".
"""

import argparse
from pathlib import Path
import json

MODELS = [
    ("geoclip", "GeoCLIP"),
    ("geoclip_trained", "GeoCLIP-trained"),
    ("satclip", "SatCLIP"),
    ("climplicit", "Climplicit"),
    ("csp_fmow", "CSP-fMoW"),
]

# Models whose rows are emitted but commented out in the LaTeX
COMMENTED_OUT = {"csp_fmow"}

DATASETS = [
    ("dense_grid_val", "UAR"),
    ("geoyfcc_subset_val", "Human-Visited"),
]

SECTION_HEADER = r"""\multicolumn{{4}}{{c}}{{\textbf{{{name}}}}} \\
\midrule
\textbf{{Model}} &
\textbf{{MSE}} $\downarrow$ &
\textbf{{Cos. Sim.}} $\uparrow$ &
\textbf{{\# Concepts}} \\
\midrule"""


def load_report(outputs_dir, model_key, dataset_key, suffix):
    path = outputs_dir / f"{model_key}__{dataset_key}{suffix}.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing eval_reconstruction.py output: {path}")
    return json.loads(path.read_text())


def format_metric(mean, std, include_std, decimals=3):
    cell = f"{mean:.{decimals}f}"
    if include_std:
        cell += rf" $\pm$ {std:.{decimals}f}"
    return cell


def build_row(report, model_key, model_name, include_std):
    cells = [
        model_name,
        format_metric(report["mse_mean"], report["mse_std"], include_std),
        format_metric(
            report["cosine_sim_mean"], report["cosine_sim_std"], include_std
        ),
        format_metric(
            report["active_concepts_mean"],
            report["active_concepts_std"],
            include_std,
            decimals=1,
        ),
    ]
    prefix = "%" if model_key in COMMENTED_OUT else ""
    return prefix + " & ".join(cells) + r" \\"


def build_table(outputs_dir, suffix, include_std):
    sections = []
    for dataset_key, dataset_name in DATASETS:
        rows = [
            build_row(
                load_report(outputs_dir, model_key, dataset_key, suffix),
                model_key,
                model_name,
                include_std,
            )
            for model_key, model_name in MODELS
        ]
        sections.append(SECTION_HEADER.format(name=dataset_name) + "\n" + "\n".join(rows))
    return "\n".join(
        [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lccc}", r"\toprule"]
        + ["\n\\midrule\n".join(sections)]
        + [r"\bottomrule", r"\end{tabular}"]
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--outputs_dir",
        default=str(Path(__file__).parent / "outputs"),
        help="Directory containing eval_reconstruction.py JSON output files",
    )
    parser.add_argument(
        "--small_subset",
        action="store_true",
        help="Use the *_small_subset.json results instead of the full concept dictionary",
    )
    parser.add_argument(
        "--include_std",
        action="store_true",
        help="Append standard deviation (mean $\\pm$ std) to each metric",
    )
    parser.add_argument("--output", help="Optional path to write the LaTeX table to")
    args = parser.parse_args()

    suffix = "_small_subset" if args.small_subset else ""
    table = build_table(Path(args.outputs_dir), suffix, args.include_std)

    print(table)
    if args.output:
        Path(args.output).write_text(table + "\n")


if __name__ == "__main__":
    main()
