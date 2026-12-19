"""Overview figure for the README: the original mistakes next to the correct processing.

    python examples/overview_figure.py

Writes docs/figures/overview.png. Everything is seeded and uses only radar_sim.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from radar_sim import array as ar
from radar_sim import radar_eq as rq
from radar_sim import stap as st
from radar_sim import tdoa as td
from radar_sim.cfar import ca_factor, cfar_1d
from radar_sim.rdmap import PulseDopplerConfig, Target, range_axis, range_doppler_map, simulate_pulse_doppler, velocity_axis
from radar_sim.waveforms import lfm_chirp, matched_filter_taps


def main() -> None:
    fc, fs, b, tp, prf, m = 10e9, 40e6, 20e6, 20e-6, 10e3, 128
    nfast = int(fs / prf)
    cfg = PulseDopplerConfig(fc, fs, prf, m, nfast)
    tx = lfm_chirp(b, tp, fs)
    truth = [Target(1500.0, 50.0), Target(2400.0, -30.0), Target(3200.0, 10.0, 0.5)]
    data = simulate_pulse_doppler(cfg, tx, truth, noise_sigma=2.0, rng=np.random.default_rng(7))
    ra, va = range_axis(nfast, fs), velocity_axis(m, prf, fc)
    good = np.abs(range_doppler_map(data, tx))
    old_comp = np.stack([np.correlate(r, matched_filter_taps(tx), mode="same") for r in data])
    old = np.abs(np.fft.fftshift(np.fft.fft(old_comp * np.hanning(m)[:, None], axis=0), axes=0))

    fig, ax = plt.subplots(2, 3, figsize=(16, 8.2))
    for a, (mat, title) in zip(ax[0, :2], ((good, "Range-Doppler map: correct processing"), (old, "the original matched-filter recipe"))):
        a.imshow(20 * np.log10(mat / mat.max()), aspect="auto", origin="lower", extent=(ra[0], ra[-1], va[0], va[-1]), vmin=-45, vmax=0, cmap="viridis")
        a.plot([t.range_m for t in truth], [t.velocity_mps for t in truth], "wo", mfc="none", ms=13)
        a.set(xlim=(0, 4000), xlabel="range (m)", ylabel="velocity (m/s)", title=title); a.grid(False)

    rng = np.random.default_rng(1)
    pfa, n_train = 1e-3, 3
    wrong_alpha = 10 ** ((-pfa ** (1 / (2 * n_train * 2))) - 1)
    noise = rng.exponential(1.0, 100_000)
    det, thr = cfar_1d(noise, n_train, 2, pfa)
    valid = ~np.isnan(thr)
    frac_right = det[valid].mean()
    frac_wrong = (noise[valid] > wrong_alpha * thr[valid] / ca_factor(2 * n_train, pfa)).mean()
    ax[0, 2].bar(["design", "correct CFAR", "original CFAR"], [pfa, frac_right, frac_wrong], color=["0.6", "C0", "C3"])
    ax[0, 2].set(yscale="log", ylabel="fraction of noise cells flagged", title="False alarms at a design Pfa of 1e-3")

    angles = np.linspace(-90, 90, 3601)
    r = ar.sample_covariance(ar.simulate_snapshots(8, 0.5, [10.0, 14.0], [100.0, 100.0], 1.0, 100, rng=rng))
    for name, spec in (("Bartlett", ar.bartlett_spectrum(r, 0.5, angles)), ("MVDR", ar.mvdr_spectrum(r, 0.5, angles)), ("MUSIC", ar.music_spectrum(r, 0.5, angles, 2))):
        ax[1, 0].plot(angles, 10 * np.log10(spec / spec.max()), label=name)
    ax[1, 0].set(xlim=(0, 25), ylim=(-50, 2), xlabel="angle (deg)", ylabel="dB", title="Two sources 4 deg apart (8 elements)"); ax[1, 0].legend(fontsize=8)

    r_c = st.clutter_covariance(8, 8, 1.0, 40.0)
    dop = np.linspace(-0.5, 0.5, 201)
    ax[1, 1].plot(dop, [st.sinr_loss_db(r_c, st.space_time_steering(8, 8, 0.0, d)) for d in dop], label="adaptive (STAP)")
    ax[1, 1].plot(dop, [10 * np.log10(st.sinr(v, r_c, v) / np.real(np.vdot(v, v))) for v in (st.space_time_steering(8, 8, 0.0, d) for d in dop)], label="non-adaptive")
    ax[1, 1].set(ylim=(-60, 3), xlabel="normalized Doppler", ylabel="SINR loss (dB)", title="Clutter notch (40 dB clutter)"); ax[1, 1].legend(fontsize=8)

    rx6 = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000], [500, -400], [500, 1400]], float)
    src = np.array([500.0, 300.0])
    d0 = td.range_differences(src, rx6)
    sig = np.array([1, 3, 10, 30, 100.0])
    rms, bound = [], []
    for s in sig:
        q = s**2 * np.eye(len(d0))
        e = [np.sum((td.tdoa_gauss_newton(rx6, d0 + s * rng.normal(size=d0.size), rx6.mean(axis=0), q) - src) ** 2) for _ in range(150)]
        rms.append(np.sqrt(np.mean(e))); bound.append(np.sqrt(np.trace(td.tdoa_crb(src, rx6, q))))
    ax[1, 2].loglog(sig, rms, "o-", label="maximum likelihood"); ax[1, 2].loglog(sig, bound, "k--", label="Cramer-Rao bound")
    ax[1, 2].set(xlabel="range-difference noise (m)", ylabel="RMS position error (m)", title="TDoA localization, 6 receivers"); ax[1, 2].legend(fontsize=8)

    fig.suptitle("radar-sim: the original notebooks' mistakes next to the tested replacements", fontsize=12)
    out = Path(__file__).resolve().parents[1] / "docs" / "figures" / "overview.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=105)
    print("wrote", out)


if __name__ == "__main__":
    main()
