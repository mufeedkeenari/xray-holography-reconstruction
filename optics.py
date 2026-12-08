"""Near-field Fresnel propagation and an analytic-adjoint phase fit."""

from dataclasses import dataclass

import numpy as np
from scipy import fft, ndimage, optimize


@dataclass(frozen=True)
class Field:
    phase: np.ndarray
    attenuation: np.ndarray
    gains: np.ndarray

    def transmission(self):
        return np.exp(-self.attenuation.astype(np.float64) + 1j * self.phase)


def transfer_functions(shape, fresnel, dtype=np.float64):
    fy = fft.fftfreq(shape[0]).astype(dtype)[:, None]
    fx = fft.fftfreq(shape[1]).astype(dtype)[None, :]
    return np.exp(-1j * np.pi * (fy**2 + fx**2) / np.asarray(fresnel, dtype=dtype)[:, None, None])


def propagate(wave, transfer):
    """Propagate the object field to the calibrated detector planes."""
    return fft.ifft2(transfer * fft.fft2(wave))


def predict(wave, gains, transfer):
    return gains[:, None, None] * abs(propagate(wave, transfer))**2


def conjugate_field(wave, transfer):
    """Construct the object field whose detector wave is conjugated at this plane."""
    detector = propagate(wave, transfer)
    return fft.ifft2(transfer.conj() * fft.fft2(detector.conj()))


def window_for(shape):
    def edge(length):
        border = np.minimum(np.arange(length), np.arange(length)[::-1])
        return np.sin(np.clip((border - 18) / 54, 0, 1) * np.pi / 2)**2
    return np.outer(edge(shape[0]), edge(shape[1])).astype(np.float32)


def initialize(observed, mask, fresnel, window, steps=115):
    """Linear weak-object estimate followed by optional alternating projections."""
    fy = fft.fftfreq(window.shape[0]).astype(np.float32)[:, None]
    fx = fft.fftfreq(window.shape[1]).astype(np.float32)[None, :]
    r2 = fy**2 + fx**2
    angle = -np.pi * r2 / fresnel.astype(np.float32)[:, None, None]
    transfer = np.exp(1j * angle)
    tapered = 1 + window * (observed - 1)
    angular = -2 * np.sin(angle) + 0.012 * np.cos(angle)
    numerator = (fft.fft2(tapered - 1) * angular).sum(axis=0)
    linear = fft.ifft2(numerator / ((angular**2).sum(axis=0) + .002 + 30 * (r2 / .06**2)**4)).real
    linear -= np.quantile(linear, .8)
    wave = np.exp((1j + .006) * np.minimum(linear, 0) * window)
    measured_modulus = np.sqrt(np.maximum(tapered, 0))
    for _ in range(steps):
        detector = propagate(wave, transfer)
        modulus_updated = measured_modulus * detector / np.maximum(abs(detector), 1e-6)
        back = fft.ifft2(transfer.conj() * fft.fft2(np.where(mask, modulus_updated, detector)))
        updated = back.mean(axis=0)
        wave = 1 + window * (updated / np.maximum(abs(updated), 1) - 1)
    phase = np.unwrap(np.unwrap(np.angle(wave), axis=0), axis=1)
    phase -= np.median(phase[window == 0])
    phase = ndimage.gaussian_filter(phase, .7)
    return Field(phase, -np.log(np.maximum(abs(wave), .6)), np.ones(len(fresnel)))


def objective(vector, measured, weight, window, transfer):
    """Return the regularized intensity cost and gradient for a fixed geometry."""
    phase, mu, gains = unpack(vector.astype(np.float32), window, len(transfer))
    wave = np.exp(-mu + 1j * phase)
    detector = propagate(wave, transfer)
    intensity = abs(detector)**2
    error = gains[:, None, None] * intensity - measured
    delta = weight * error
    adjoint = fft.ifft2(transfer.conj() * fft.fft2(
        gains[:, None, None] * delta * detector
    )).sum(axis=0)
    product = 2 * adjoint.conj() * wave
    dphase, dmu = -product.imag, -product.real + .07 * mu
    cost = .5 * np.sum(delta * error, dtype=np.float64) + .035 * np.sum(mu**2, dtype=np.float64)
    for field, gradient, strength in ((phase, dphase, .045), (mu, dmu, .16)):
        for axis in (0, 1):
            slope = field - np.roll(field, 1, axis)
            cost += .5 * strength * np.sum(slope**2, dtype=np.float64)
            gradient += strength * (slope - np.roll(slope, -1, axis))
    gain_gradient = .003 * np.sum(delta * intensity, axis=(1, 2))
    gradient = np.r_[(dphase * window).ravel(), (dmu * window).ravel(), gain_gradient]
    return cost, gradient.astype(np.float64)


def unpack(vector, window, planes):
    phase, mu = vector[:-planes].reshape(2, *window.shape) * window
    return phase, mu, 1 + .003 * vector[-planes:]


def reconstruct(measured, mask, fresnel, window, initial_field, maxiter=290):
    transfer = transfer_functions(window.shape, fresnel, np.float32)
    denom = np.maximum(window, .15)
    start = np.r_[(initial_field.phase / denom).ravel(),
                  (initial_field.attenuation / denom).ravel(), (initial_field.gains - 1) / .003]
    count = window.size
    gain_bound = np.r_[0., np.repeat(.12 / .003, len(fresnel) - 1)]
    lower = np.r_[np.full(count, -8.), np.zeros(count), -gain_bound]
    upper = np.r_[np.full(count, .75), np.full(count, .055), gain_bound]
    result = optimize.minimize(
        objective, np.clip(start, lower, upper),
        args=(measured, mask * window, window, transfer), jac=True, method="L-BFGS-B",
        bounds=optimize.Bounds(lower, upper),
        options={"maxiter": maxiter, "maxcor": 6, "ftol": 2e-8, "gtol": 3e-5},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError("The nonlinear update produced non-finite values.")
    state = Field(*unpack(result.x.astype(np.float32), window, len(fresnel)))
    return state, {"iterations": int(result.nit), "converged": bool(result.success),
                   "message": str(result.message)}
