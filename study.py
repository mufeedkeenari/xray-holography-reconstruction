"""Reconstruct a measured sphere field and compare detector predictions."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from optics import (Field, conjugate_field, initialize, predict, reconstruct,
                    transfer_functions, window_for)

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "data" / "sphere-holograms.npz"
NAMES = ("linear", "projection", "nonlinear", "conjugate")


def withheld_blocks(shape, seed):
    """Select 30 nonoverlapping 12×12 blocks per plane within the central square."""
    rng = np.random.default_rng(seed)
    held = np.zeros(shape, dtype=bool)
    y0, x0 = [(length - 192) // 2 for length in shape[1:]]
    for plane in held:
        for index in rng.choice(16 * 16, size=30, replace=False):
            iy, ix = divmod(index, 16)
            y, x = y0 + 12 * iy, x0 + 12 * ix
            plane[y:y + 12, x:x + 12] = True
    return held


def calibrate_baseline(field, observed, mask, window, transfer):
    """Fit the same bounded detector gains to the baseline's available pixels."""
    unscaled = predict(field.transmission(), np.ones(len(transfer)), transfer)
    weight = mask * window
    gains = np.sum(weight * observed * unscaled, axis=(1, 2))
    gains /= np.sum(weight * unscaled**2, axis=(1, 2))
    gains = np.clip(gains, .88, 1.12)
    gains[0] = 1.
    return Field(field.phase, field.attenuation, gains)


def plot(path, observed, nonlinear_prediction, fitted, report, pitch):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.4), gridspec_kw={"width_ratios": [1, 1, 1.32]})
    fig.subplots_adjust(left=.065, right=.98, top=.86, bottom=.13, wspace=.40, hspace=.39)
    central = slice(72, -72)
    area = (central, central)
    extent = [0, 240 * pitch * 1e6, 0, 240 * pitch * 1e6]
    lo, hi = np.percentile(observed[-1][area], [2, 98])
    for ax, values, title in [(axes[0, 0], observed[-1], "Measured intensity · exposure 4"),
                              (axes[0, 1], nonlinear_prediction[-1], "Predicted intensity · exposure 4")]:
        ax.imshow(values[area], cmap="gray", extent=extent, vmin=lo, vmax=hi)
        ax.set_title(title)
    for ax, key, name in [(axes[1, 0], "linear", "Linear phase"),
                          (axes[1, 1], "nonlinear", "Nonlinear phase")]:
        phase = ax.imshow(fitted[key].phase[area], cmap="magma", extent=extent, vmin=-4, vmax=0)
        ax.set_title(name)
    for row in axes:
        for ax in row[:2]:
            ax.set_xticks([])
            ax.set_yticks([])
            ax.spines[["bottom", "left"]].set_visible(False)
    for ax, color in [(axes[0, 0], "white"), (axes[1, 0], "#302223")]:
        ax.plot([extent[1] * .07, extent[1] * .07 + 5], [extent[3] * .10] * 2,
                color=color, lw=2, solid_capstyle="butt")
        ax.text(extent[1] * .07, extent[3] * .14, "5 µm", color=color, fontsize=8)
    colorbar = fig.add_axes([.17, .074, .34, .014])
    fig.colorbar(phase, cax=colorbar, orientation="horizontal", label="Phase (rad)")

    ranks = np.arange(1, 5)
    chart = axes[0, 2]
    metrics = report["withheld_rmse"]
    colors = {"linear": "#9a6546", "projection": "#767d8d", "nonlinear": "#007278"}
    for name, label in [("linear", "Linear"), ("projection", "Alternating projections"),
                        ("nonlinear", "Nonlinear fit")]:
        chart.plot(ranks, metrics[name], marker="o", markersize=4.5, color=colors[name], label=label)
    chart.set(title="Error on masked detector blocks", ylabel="Normalized intensity RMSE",
              xlabel="Exposure", xticks=ranks, ylim=(0, None))
    chart.legend(frameon=False, fontsize=8)
    twin_chart = axes[1, 2]
    twin_chart.axvspan(.75, 1.25, color="#d7dee4", alpha=.7, linewidth=0)
    for name, label, color in [("nonlinear", "Nonlinear fit", colors["nonlinear"]),
                               ("conjugate", "Conjugate field", "#986347")]:
        twin_chart.plot(ranks, metrics[name], marker="o", markersize=4.5, color=color, label=label)
    twin_chart.set(title="A rival field agrees at exposure 1", ylabel="Normalized intensity RMSE",
                   xlabel="Exposure", xticks=ranks, ylim=(0, None))
    twin_chart.legend(frameon=False, fontsize=8)
    fig.suptitle("Phase retrieval from four near-field X-ray holograms", fontsize=16, weight="bold", y=.96)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def run(input_path, output, seed, maxiter):
    with np.load(input_path, allow_pickle=False) as source:
        measured = np.square(source["amplitude"]).astype(np.float32)
        fresnel = source["fresnel"]
        pitch = float(source["pixel_pitch_m"])
    if (measured.shape != (4, 384, 384) or fresnel.shape != (4,) or not np.isfinite(measured).all()
            or not np.isfinite(fresnel).all() or not (fresnel > 0).all() or not 0 < pitch < 1e-6):
        raise ValueError("Expected four calibrated exposures from the released crop.")
    mask = ~withheld_blocks(measured.shape, seed)
    training_intensity = np.where(mask, measured, np.float32(1))
    window = window_for(measured.shape[-2:])
    linear = initialize(training_intensity, mask, fresnel, window, steps=0)
    projection = initialize(training_intensity, mask, fresnel, window)
    nonlinear, status = reconstruct(training_intensity, mask, fresnel, window, projection, maxiter)
    transfer = transfer_functions(window.shape, fresnel)
    fields = {
        "linear": calibrate_baseline(linear, training_intensity, mask, window, transfer),
        "projection": calibrate_baseline(projection, training_intensity, mask, window, transfer),
        "nonlinear": nonlinear,
    }
    all_predictions = {name: predict(field.transmission(), field.gains, transfer)
                       for name, field in fields.items()}
    twin = conjugate_field(nonlinear.transmission(), transfer[0])
    all_predictions["conjugate"] = predict(twin, nonlinear.gains, transfer)
    scores = {}
    for name, stack in all_predictions.items():
        scores[name] = [float(np.sqrt(np.mean((p[~keep] - m[~keep])**2)))
                        for p, m, keep in zip(stack, measured, mask)]
    construction_error = float(np.max(np.abs(all_predictions["nonlinear"][0] -
                                             all_predictions["conjugate"][0])))
    report = {
        "fresnel_numbers": fresnel.tolist(), "effective_pixel_pitch_m": pitch,
        "withheld_pixels_per_exposure": list(map(int, (~mask).sum(axis=(1, 2)))),
        "mask_seed": seed, "withheld_rmse": scores, "optimizer": status,
        "construction_plane_max_intensity_difference": construction_error,
        "conjugate_peak_transmission_amplitude": float(np.abs(twin).max()),
        "nonlinear_gains": nonlinear.gains.tolist(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    with (output / "detector-errors.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["exposure", "fresnel_number", *NAMES])
        for i, number in enumerate(fresnel):
            writer.writerow([i + 1, number, *(scores[name][i] for name in NAMES)])
    np.savez_compressed(output / "reconstruction.npz", phase_rad=nonlinear.phase,
                        log_attenuation=nonlinear.attenuation, gains=nonlinear.gains,
                        fitted_intensity=all_predictions["nonlinear"], fit_mask=mask)
    plot(output / "phase-retrieval.png", measured, all_predictions["nonlinear"], fields, report, pitch)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATASET)
    parser.add_argument("--output", type=Path, default=Path("output"))
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--iterations", type=int, default=290)
    args = parser.parse_args()
    if args.seed < 0 or args.iterations <= 0:
        parser.error("The seed must be nonnegative and the iteration budget positive.")
    try:
        report = run(args.data, args.output, args.seed, args.iterations)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    for name, values in report["withheld_rmse"].items():
        print(f"{name}: mean masked-block RMSE {np.mean(values):.4f}")
    print(f"Results written to {args.output}")
