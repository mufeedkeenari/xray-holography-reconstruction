"""Extract the registered detector crop from the original HDF5 MATLAB file."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

SHA256 = "e14fbbf5130187cb1b25e4db282c720168028dde8700b621ae86c11787375fcc"
ROWS, COLUMNS = slice(892, 1276), slice(470, 854)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "data" / "sphere-holograms.npz"


def extract(source, output):
    import h5py

    with source.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != SHA256:
            raise ValueError("The input is not the versioned Zenodo MATLAB file.")
    with h5py.File(source) as deposit:
        amplitude = deposit["p/measurements"][:, ROWS, COLUMNS]
        fresnel = deposit["p/F"][:].ravel()
        pixel_pitch = float(deposit["geometry/dxeff"][0, 0])
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output, amplitude=amplitude, fresnel=fresnel,
                        pixel_pitch_m=pixel_pitch, origin_yx=[ROWS.start, COLUMNS.start])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original holographic_sphere_data_set.mat")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    extract(args.source, args.output)
