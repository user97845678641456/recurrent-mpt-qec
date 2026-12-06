"""Build publication figures from saved experiment data."""
import argparse
from pathlib import Path

import diagrams
import experiments
from hgp import hgp225_noise_sweep, hgp_noise_sweep
from confidence import confidence_retention
from tradeoff import decoder_tradeoff
from style import activate, save

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "results" / "figure_data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "report" / "figures" / "paper")
    args = parser.parse_args()
    activate()
    sweep = {code: experiments.sweep_rows(args.data_dir / "sweep", code)
             for code in experiments.CODES}
    comparison = experiments.read_json(args.data_dir / "bb144_100m_all_decoder_prefix.json")
    figures = {
        "architecture": diagrams.architecture,
        "dem_edges": diagrams.dem_edges,
        "syndrome_history": diagrams.syndrome_history,
        "logical_failure": lambda: experiments.noise_sweep(sweep, comparison),
        "ablation": lambda: experiments.ablation(args.data_dir),
        "validation_loss": lambda: experiments.validation_loss(args.data_dir),
    }
    hgp_data = args.data_dir / "hgp_noise_sweep.json"
    if hgp_data.is_file():
        figures["hgp_noise_sweep"] = lambda: hgp_noise_sweep(hgp_data)
    hgp225_data = args.data_dir / "hgp225_noise_sweep.json"
    if hgp225_data.is_file():
        figures["hgp225_noise_sweep"] = lambda: hgp225_noise_sweep(hgp225_data)
    confidence_data = args.data_dir / "bb_confidence_retention.json"
    if confidence_data.is_file():
        figures["bb_confidence_retention"] = lambda: confidence_retention(confidence_data)
    tradeoff_data = args.data_dir / "bb_hgp_decoder_tradeoff.json"
    if tradeoff_data.is_file():
        figures["bb_hgp_decoder_tradeoff"] = lambda: decoder_tradeoff(tradeoff_data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, draw in figures.items():
        save(draw(), args.output_dir, name)
        print(f"Generated {name} (PDF, SVG, PNG)")


if __name__ == "__main__":
    main()
