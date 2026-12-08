# Phase retrieval from near-field X-ray holograms

An in-line X-ray hologram records intensity at the detector. This study reconstructs the phase and attenuation of a field of 15 µm polystyrene spheres from four measured exposures at different propagation distances. It compares a linear reconstruction, alternating projections, and a nonlinear Fresnel fit, then uses a conjugate field to show what a single exposure leaves ambiguous.

![Measured and predicted detector fringes, linear and nonlinear phase maps, and masked-block prediction errors](docs/phase-retrieval.png)

## Results

The nonlinear reconstruction lowered the prediction error on the omitted detector blocks at all four distances. The values below are the mean of the four per-exposure RMSE values in normalized intensity.

| Reconstruction | Mean RMSE on omitted blocks |
| --- | ---: |
| Linear contrast transfer | 0.353 |
| Alternating projections | 0.105 |
| Nonlinear Fresnel fit | **0.086** |

The conjugate field's intensity agrees with the fitted field at the first detector to within `6.3 × 10⁻¹⁵`. At the fourth detector its omitted-block RMSE rises to **0.309**, compared with **0.118** for the fitted field. That comparison shows why the other distances help discriminate between the two fields.

## Run the reconstruction

From the repository root, use Python 3.11 or newer:

```sh
python -m pip install -r requirements.txt
python study.py
```

The included crop is extracted from the public measurements, so the reconstruction runs offline once the Python dependencies are installed. The output includes the recovered phase, log attenuation, fitted intensities, and detector mask in `output/reconstruction.npz`. The per-exposure errors, solver status, and figure are saved alongside it.

The original 170 MB MATLAB file is available from [Zenodo](https://zenodo.org/records/1254004). To regenerate the included crop, download that version and run:

```sh
python -m pip install h5py
python prepare_data.py /path/to/holographic_sphere_data_set.mat
```

## What is fitted

The object is represented by `exp(−attenuation + i·phase)`. A Fourier-domain Fresnel operator propagates this complex field to each detector plane. The squared magnitude gives the predicted intensity, with one gain multiplier per exposure. The first gain is fixed to one. The other gains can vary from 0.88 to 1.12 for all three methods.

The linear estimate uses a regularized contrast-transfer inversion. Alternating projections start from it and alternate between matching the available detector amplitudes and enforcing a passive object. The nonlinear fit then updates the phase, attenuation, and gains jointly. An analytic adjoint back-propagates the intensity residual to supply the gradient. The fit uses finite attenuation bounds and smoothness penalties. A boundary taper anchors the local vacuum reference and limits FFT wraparound.

## What is compared

- **Detector prediction.** The three methods see the same available pixels. Each plane reserves 30 nonoverlapping 12 × 12 blocks inside the central 192 × 192 pixels. The reconstruction and gain estimates omit those blocks. The reported errors are on the omitted pixels, which belong to the same exposures as the available pixels.
- **The single-plane ambiguity.** Propagate the fitted field to the first detector, conjugate the detector field, then back-propagate it. The resulting object field produces the same intensity at the first detector. Propagation to other distances generally breaks that equality. This construction illustrates the intensity ambiguity before object constraints are applied. The conjugate field need not satisfy passivity.

The comparison concerns one measured crop and one optical model. The nonlinear fit reaches its default 290-iteration budget and reports that status. With `--iterations 580`, its mean RMSE was 0.085 and the ordering of the three methods was unchanged. Detector prediction alone does not establish a unique object-plane phase map. The vacuum taper, fixed calibration, passivity and smoothness assumptions all help determine the reconstruction.

## Data and credit

The measured data are from Hagemann, Töpperwien, and Salditt, *Applied Physics Letters* **113**, 041109 (2018), acquired at GINIX/P10, PETRA III, DESY. The versioned dataset is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The compressed crop preserves the calibrated amplitudes in HDF5 rows `[892:1276]` and columns `[470:854]`, without changing any samples. It also preserves the deposited Fresnel numbers and effective pixel pitch of 189.5 nm. The study squares the calibrated amplitudes to obtain normalized intensities. [Original paper](https://doi.org/10.1063/1.5029927) · [Dataset v1](https://zenodo.org/records/1254004)

Related work by Huhn, Lohse, Lucht, and Salditt discusses nonlinear near-field phase retrieval and compares reconstructions of the same sphere data. The figure in this repository is generated from the deposited measurements and the local fit. [Optics Express paper](https://arxiv.org/abs/2205.01099)

## Software license

The repository owner's original software and documentation are licensed under the [PolyForm Noncommercial License 1.0.0](LICENSE). Use of that material outside the permitted purposes requires separate permission from the owner.

The cropped measurements and calibration information in `data/sphere-holograms.npz` retain the deposit's CC BY 4.0 license.
