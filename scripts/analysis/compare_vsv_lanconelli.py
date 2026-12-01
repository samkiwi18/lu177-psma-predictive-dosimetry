#!/usr/bin/env python3
import argparse
import itertools
import json
import pathlib

import numpy as np
import pandas as pd

MEV_TO_J = 1.602176634e-13
KERNELS = ("ion_water_split", "ion_soft", "matched_soft_split", "ion_soft_split")
SHELLS = (("0", 0.0, 0.0), ("4", 4.0, 4.0), ("5-7", 5.0, 7.0), ("8-12.5", 8.0, 12.5), (">12.5", 12.5 + 1e-9, np.inf))
OCTANT = 6
REFERENCE_FORMAT = """Reference file (not distributed; numerical values from the authors of Lanconelli et al. 2012,
Phys Med Biol 57:517, on request): Lu-177, 4 mm voxels, soft tissue. Tab-separated text, latin-1, two header
lines (title, then column names), then one row per voxel of one octant with columns i, j, k (voxel offsets
from the source voxel, 0..5) and S in mGy/(MBq s): 216 rows."""
RE_CM = 2.8179403262e-13
ME_MEV = 0.51099895
ELECTRONS_PER_G_WATER = 10 / 18.01528 * 6.02214076e23

NIST_WATER = np.array([
    [1.0e-3, 4.078e3, 4.065e3], [1.5e-3, 1.376e3, 1.372e3], [2.0e-3, 6.173e2, 6.152e2],
    [3.0e-3, 1.929e2, 1.917e2], [4.0e-3, 8.278e1, 8.191e1], [5.0e-3, 4.258e1, 4.188e1],
    [6.0e-3, 2.464e1, 2.405e1], [8.0e-3, 1.037e1, 9.915e0], [1.0e-2, 5.329e0, 4.944e0],
    [1.5e-2, 1.673e0, 1.374e0], [2.0e-2, 8.096e-1, 5.503e-1], [3.0e-2, 3.756e-1, 1.557e-1],
    [4.0e-2, 2.683e-1, 6.947e-2], [5.0e-2, 2.269e-1, 4.223e-2], [6.0e-2, 2.059e-1, 3.190e-2],
    [8.0e-2, 1.837e-1, 2.597e-2], [1.0e-1, 1.707e-1, 2.546e-2], [1.5e-1, 1.505e-1, 2.764e-2],
    [2.0e-1, 1.370e-1, 2.967e-2], [3.0e-1, 1.186e-1, 3.192e-2], [4.0e-1, 1.061e-1, 3.279e-2],
])


def kn_total(e):
    k = e / ME_MEV
    a = (1 + k) / k ** 2 * (2 * (1 + k) / (1 + 2 * k) - np.log(1 + 2 * k) / k)
    b = np.log(1 + 2 * k) / (2 * k) - (1 + 3 * k) / (1 + 2 * k) ** 2
    return 2 * np.pi * RE_CM ** 2 * (a + b) * ELECTRONS_PER_G_WATER


def kn_energy_transfer(e, n=4001):
    k = e[:, None] / ME_MEV
    c = np.linspace(-1, 1, n)[None, :]
    p = 1 / (1 + k * (1 - c))
    d = np.pi * RE_CM ** 2 * p ** 2 * (p + 1 / p - (1 - c ** 2))
    return np.trapezoid(d * (1 - p), c, axis=1) * ELECTRONS_PER_G_WATER


def photo_table():
    e, mu, mu_en = NIST_WATER.T
    tau = mu_en - kn_energy_transfer(e)
    fit = (e >= 1e-2) & (e <= 4e-2)
    slope, icpt = np.polyfit(np.log(e[fit]), np.log(tau[fit]), 1)
    tau = np.where(e <= 4e-2, tau, np.exp(icpt + slope * np.log(e)))
    return e, tau, mu, slope


def photon_lines():
    import opengate.sources.utility as rad
    es, ys = [], []
    for kind in ("gamma", "X"):
        s = rad.get_spectrum("Lu177", kind)
        es.append(np.asarray(s.energies))
        ys.append(np.asarray(s.weights))
    e, y = np.concatenate(es), np.concatenate(ys)
    keep = e >= 1e-3
    return e[keep], y[keep]


def photon_vsv(n_photons, voxel_mm, size, half_box_mm, seed, cut_mev=1e-3, batch=500_000):
    rng = np.random.default_rng(seed)
    e_tab, tau_tab, _, _ = photo_table()
    lines, yields = photon_lines()
    p_line = yields / yields.sum()

    def tau(e):
        return np.exp(np.interp(np.log(e), np.log(e_tab), np.log(tau_tab)))

    v = voxel_mm / 10
    half = size * v / 2
    edges = np.linspace(-half, half, size + 1)
    edep = np.zeros((size, size, size))
    box = half_box_mm / 10
    escaped = 0.0

    def score(pos, de):
        inside = np.all(np.abs(pos) < half, axis=1)
        if inside.any():
            h, _ = np.histogramdd(pos[inside], bins=(edges,) * 3, weights=de[inside])
            edep[...] += h

    done = 0
    while done < n_photons:
        m = min(batch, n_photons - done)
        done += m
        e = lines[rng.choice(len(lines), m, p=p_line)]
        pos = (rng.random((m, 3)) - 0.5) * v
        cz = 2 * rng.random(m) - 1
        ph = 2 * np.pi * rng.random(m)
        sz = np.sqrt(1 - cz ** 2)
        d = np.stack([sz * np.cos(ph), sz * np.sin(ph), cz], 1)
        while len(e):
            t, s = tau(e), kn_total(e)
            mu = t + s
            pos = pos + d * (-np.log(rng.random(len(e))) / mu)[:, None]
            out = np.any(np.abs(pos) > box, axis=1)
            escaped += e[out].sum()
            e, pos, d, t, mu = e[~out], pos[~out], d[~out], t[~out], mu[~out]
            photo = rng.random(len(e)) < t / mu
            score(pos[photo], e[photo])
            e, pos, d = e[~photo], pos[~photo], d[~photo]
            k = e / ME_MEV
            c = np.empty(len(e))
            todo = np.arange(len(e))
            while len(todo):
                cc = 2 * rng.random(len(todo)) - 1
                p = 1 / (1 + k[todo] * (1 - cc))
                acc = rng.random(len(todo)) * 2 < p ** 2 * (p + 1 / p - (1 - cc ** 2))
                c[todo[acc]] = cc[acc]
                todo = todo[~acc]
            e_new = e / (1 + k * (1 - c))
            score(pos, e - e_new)
            phi = 2 * np.pi * rng.random(len(e))
            d = rotate(d, c, phi)
            e = e_new
            low = e < cut_mev
            score(pos[low], e[low])
            e, pos, d = e[~low], pos[~low], d[~low]
    yield_total = yields.sum()
    edep_per_decay = edep / n_photons * yield_total
    mass_kg = (voxel_mm * 1e-3) ** 3 * 1000.0
    s_vsv = edep_per_decay * MEV_TO_J / mass_kg * 1e9
    return s_vsv, edep_per_decay, escaped / n_photons * yield_total


def rotate(d, c, phi):
    s = np.sqrt(np.clip(1 - c ** 2, 0, None))
    ux, uy, uz = d.T
    perp = np.sqrt(np.clip(1 - uz ** 2, 1e-12, None))
    nx = ux * c + s * (ux * uz * np.cos(phi) - uy * np.sin(phi)) / perp
    ny = uy * c + s * (uy * uz * np.cos(phi) + ux * np.sin(phi)) / perp
    nz = uz * c - s * np.cos(phi) * perp
    polar = perp < 1e-6
    nx = np.where(polar, s * np.cos(phi), nx)
    ny = np.where(polar, s * np.sin(phi), ny)
    nz = np.where(polar, np.sign(uz) * c, nz)
    out = np.stack([nx, ny, nz], 1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)



def read_reference(path):
    d = pd.read_csv(path, sep="\t", encoding="latin-1", skiprows=2, header=None, usecols=[0, 1, 2, 3],
                    names=["i", "j", "k", "S_ref"])
    d[["i", "j", "k"]] = d[["i", "j", "k"]].astype(int)
    full = {(i, j, k) for i in range(OCTANT) for j in range(OCTANT) for k in range(OCTANT)}
    if set(map(tuple, d[["i", "j", "k"]].values)) != full or len(d) != len(full):
        raise ValueError(f"{path}: expected one row for every i, j, k in 0..{OCTANT - 1}")
    return d


def orbit(i, j, k):
    """All voxels equivalent to (i, j, k) under sign changes and axis permutations."""
    out = set()
    for a, b, c in itertools.permutations((i, j, k)):
        for sa, sb, sc in itertools.product((1, -1), repeat=3):
            out.add((sa * a, sb * b, sc * c))
    return sorted(out)


def fold(kernel, rel_unc=None):
    """Octant of a cubic kernel centred on the source voxel: mean over the 8 sign images, then over the index
    permutations (every voxel of the orbit has the same weight), with the standard error of that mean."""
    c = kernel.shape[0] // 2
    s = np.zeros((OCTANT,) * 3)
    se = np.full((OCTANT,) * 3, np.nan)
    for i, j, k in itertools.product(range(OCTANT), repeat=3):
        idx = tuple(np.array(orbit(i, j, k)).T + c)
        vals = kernel[idx]
        s[i, j, k] = vals.mean()
        if rel_unc is not None:
            se[i, j, k] = np.sqrt(np.sum((vals * rel_unc[idx]) ** 2)) / len(vals)
    return s, se


def shell_of(r):
    for name, lo, hi in SHELLS:
        if lo <= r <= hi:
            return name
    raise ValueError(r)


def load_gate(folder):
    import SimpleITK as sitk
    folder = pathlib.Path(folder)
    k = np.load(folder / "vsv_lu177_mGy_per_MBq_s.npy")
    u = sitk.GetArrayFromImage(sitk.ReadImage(str(folder / "vsv_dose_uncertainty.mhd")))
    meta = json.loads((folder / "results.json").read_text())
    return k, u, meta


def main():
    p = argparse.ArgumentParser(
        description="Compare GATE Lu-177 4 mm voxel S-value kernels (21^3, folded onto one octant) with the numerical "
                    "values of Lanconelli et al. 2012. " + REFERENCE_FORMAT,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reference", help="path to the reference file (format above), e.g. 177Lu4mmsoft.txt")
    p.add_argument("--controls", default="output/vsv_lanconelli", help="folder holding one subfolder per GATE kernel")
    p.add_argument("--kernels", nargs="+", default=list(KERNELS), help="subfolders of --controls to compare")
    p.add_argument("--out", default="output/vsv")
    p.add_argument("--photon-mc", action="store_true",
                   help="also fold the independent NumPy photon-only kernel (cached in --controls/photon_mc.npz, else simulated)")
    p.add_argument("--photons", type=int, default=4_000_000)
    p.add_argument("--seed", type=int, default=20261117)
    args = p.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctrl = pathlib.Path(args.controls)
    voxel = 4.0

    ref = read_reference(args.reference)
    ref["n"] = ref["i"] ** 2 + ref["j"] ** 2 + ref["k"] ** 2
    ref["r_mm"] = voxel * np.sqrt(ref["n"])
    ref["shell"] = ref["r_mm"].map(shell_of)
    ref["unique"] = (ref["i"] >= ref["j"]) & (ref["j"] >= ref["k"])
    ii, jj, kk = ref["i"].values, ref["j"].values, ref["k"].values

    meta = {}
    for name in args.kernels:
        k, u, meta[name] = load_gate(ctrl / name)
        s, se = fold(k, u)
        ref[f"S_{name}"] = s[ii, jj, kk]
        ref[f"se_{name}"] = se[ii, jj, kk]
        ref[f"ratio_{name}"] = ref[f"S_{name}"] / ref["S_ref"]
    names = list(args.kernels)
    if args.photon_mc:
        cache = ctrl / "photon_mc.npz"
        if cache.exists():
            s_ph = np.load(cache)["s"]
        else:
            s_ph, _, escaped = photon_vsv(args.photons, voxel, 21, 150.0, args.seed)
            np.savez(cache, s=s_ph, escaped=escaped, photons=args.photons, seed=args.seed)
        ref["S_photon_mc"] = fold(s_ph)[0][ii, jj, kk]
        ref["ratio_photon_mc"] = ref["S_photon_mc"] / ref["S_ref"]
    ref.to_csv(out / "lanconelli_voxels.csv", index=False)

    u = ref[ref["unique"]]
    rows = []
    for name in names + (["photon_mc"] if args.photon_mc else []):
        for shell, _, _ in SHELLS:
            d = (u.loc[u["shell"] == shell, f"ratio_{name}"] - 1) * 100
            rows.append({"kernel": name, "shell_mm": shell, "voxels": len(d), "median_pct": d.median(),
                         "min_pct": d.min(), "max_pct": d.max()})
    shells = pd.DataFrame(rows)
    shells.to_csv(out / "lanconelli_shells.csv", index=False)

    y = {kind: float(np.sum(np.asarray(rad_spectrum(kind).energies) * np.asarray(rad_spectrum(kind).weights)))
         for kind in ("beta-", "auger", "IE", "gamma", "X")}
    summary = {
        "reference": str(args.reference),
        "statistics": "relative difference GATE/reference - 1 in %, over the unique voxels i >= j >= k of the octant",
        "emitted_keV_per_decay": {kk_: v * 1e3 for kk_, v in y.items()},
        "kernels": {name: {kk_: meta[name].get(kk_) for kk_ in ("material", "density_g_cm3", "source", "hit_type", "decays", "cut_mm")}
                    for name in names},
        "max_stat_rel_se_pct": {name: float(np.nanmax(u[f"se_{name}"] / u[f"S_{name}"]) * 100) for name in names},
        "shells": shells.to_dict(orient="records"),
    }
    (out / "lanconelli_summary.json").write_text(json.dumps(summary, indent=2))
    print(shells.to_string(index=False, float_format=lambda v: f"{v:+.1f}"))
    figure(ref, names, out / "lanconelli_comparison.png")


def rad_spectrum(kind):
    import opengate.sources.utility as rad
    return rad.get_spectrum("Lu177", kind)


LABELS = {
    "ion_water_split": "full decay, water",
    "ion_soft": "full decay, soft tissue 1.03, random scoring",
    "matched_soft_split": "beta + photons, soft tissue 1.04",
    "ion_soft_split": "full decay, soft tissue 1.04",
}
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")
MARKERS = ("o", "s", "D", "^", "v", "P")


def figure(ref, names, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = ref[ref["unique"]].sort_values("r_mm")
    fig, (a, b) = plt.subplots(2, 1, figsize=(7.5, 7.5), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    a.semilogy(u["r_mm"], u["S_ref"], "_", ms=14, mew=2, color="#222222", label="Lanconelli et al. 2012 (authors' values)", zorder=5)
    n = len(names)
    for m, name in enumerate(names):
        dx = (m - (n - 1) / 2) * 0.18
        kw = dict(color=COLORS[m], marker=MARKERS[m], ms=4.5, ls="none", mfc="none", mew=1.2, label=LABELS.get(name, name))
        a.semilogy(u["r_mm"] + dx, u[f"S_{name}"], **kw)
        b.plot(u["r_mm"] + dx, (u[f"ratio_{name}"] - 1) * 100, **kw)
    a.set_ylabel("S (mGy / (MBq s))")
    a.set_title("Lu-177 voxel S-values, 4 mm voxels (octant, unique voxels)")
    a.grid(alpha=0.25, which="major")
    a.legend(fontsize=8, frameon=False)
    r = u.groupby("shell", sort=False)["r_mm"].agg(["min", "max"])
    for lo, hi in zip(r["max"].values[:-1], r["min"].values[1:]):
        for ax in (a, b):
            ax.axvline((lo + hi) / 2, color="#bbbbbb", lw=0.6, ls=":")
    b.axhline(0, color="#222222", lw=0.8)
    b.axhspan(-5, 5, color="#000000", alpha=0.05, lw=0)
    lo, hi = -15, 25
    b.set_ylim(lo, hi)
    off = []
    for name in names:
        d = (u[f"ratio_{name}"] - 1) * 100
        out = d[(d < lo) | (d > hi)]
        if len(out):
            off.append(f"{LABELS.get(name, name)}: {len(out)} voxels off scale, {d.min():+.0f} to {d.max():+.0f}%")
    if off:
        b.text(0.99, 0.97, "\n".join(off), transform=b.transAxes, ha="right", va="top", fontsize=7, color="#555555")
    b.set_ylabel("GATE / reference - 1 (%)")
    b.set_xlabel("distance between voxel centres (mm)")
    b.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    main()
