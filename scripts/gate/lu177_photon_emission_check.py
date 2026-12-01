#!/usr/bin/env python3
"""Photons emitted per Lu-177 decay by the Geant4 radioactive decay (GATE ion source), counted on a sphere in vacuum,
against the ICRP-107 gamma and X lines used by the `photon` and `matched` sources of lu177_water_validation.py, line by
line. Same physics as the patient Monte Carlo (lu177_patient_mc.py): G4EmStandardPhysics_option4, decay enabled,
GATE default atomic de-excitation settings, which are read back from Geant4 after initialisation and printed with the
Geant4 and data versions. --arm and --fluo change one setting at a time, for diagnosis only."""
import argparse
import json
import os
import pathlib

import numpy as np
import opengate as gate
import opengate.sources.utility as rad
import opengate_core as g4
from opengate.utility import g4_units

KEV = 1e-3
LINES = (
    ("L X-rays, 7-12 keV", 7.0, 12.0),
    ("K X-rays, 54-65.5 keV", 54.0, 65.5),
    ("71.6 keV", 71.1, 72.1),
    ("112.9 keV", 112.4, 113.4),
    ("136.7 keV", 136.2, 137.2),
    ("208.4 keV", 207.9, 208.9),
    ("249.7 keV", 249.2, 250.2),
    ("321.3 keV", 320.8, 321.8),
)


def icrp_lines(cut_mev=1e-3):
    e, w = [], []
    for kind in ("gamma", "X"):
        sp = rad.get_spectrum("Lu177", kind)
        e += list(sp.energies)
        w += list(sp.weights)
    e, w = np.asarray(e), np.asarray(w)
    keep = e >= cut_mev
    return e[keep], w[keep]


def table(e_g4, n, e_ref, w_ref):
    rows = []
    used_g4 = np.zeros(e_g4.size, bool)
    used_ref = np.zeros(e_ref.size, bool)
    for name, lo, hi in LINES:
        g = (e_g4 >= lo * KEV) & (e_g4 < hi * KEV)
        r = (e_ref >= lo * KEV) & (e_ref < hi * KEV)
        used_g4 |= g
        used_ref |= r
        rows.append(row(name, e_g4[g], n, e_ref[r], w_ref[r]))
    rows.append(row("other lines", e_g4[~used_g4], n, e_ref[~used_ref], w_ref[~used_ref]))
    rows.append(row("all >= 1 keV", e_g4, n, e_ref, w_ref))
    return rows


def row(name, e, n, e_ref, w_ref):
    y, ye = e.size / n, e.sum() / n * 1e3
    yr, yre = w_ref.sum(), (e_ref * w_ref).sum() * 1e3
    return {"line": name, "g4_per_decay": y, "g4_per_decay_se": np.sqrt(e.size) / n, "g4_keV_per_decay": ye,
            "icrp107_per_decay": yr, "icrp107_keV_per_decay": yre,
            "ratio": y / yr if yr > 0 else np.nan, "energy_ratio": ye / yre if yre > 0 else np.nan}


def settings():
    p = g4.G4EmParameters.Instance()
    return {"geant4": g4.GateInfo.get_G4Version().replace("$Name: ", "").replace("$", "").strip(),
            "opengate": gate.__version__ if hasattr(gate, "__version__") else None,
            "G4RADIOACTIVEDATA": pathlib.Path(os.environ.get("G4RADIOACTIVEDATA", "")).name,
            "G4LEVELGAMMADATA (PhotonEvaporation)": pathlib.Path(os.environ.get("G4LEVELGAMMADATA", "")).name,
            "G4LEDATA": pathlib.Path(os.environ.get("G4LEDATA", "")).name,
            "fluo": bool(p.Fluo()), "auger": bool(p.Auger()), "auger_cascade": bool(p.AugerCascade()),
            "pixe": bool(p.Pixe()), "deexcitation_ignore_cut": bool(p.DeexcitationIgnoreCut())}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=400_000)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--arm", choices=["default", "on", "off"], default="default",
                   help="atomic relaxation of the radioactive decay (/process/had/rdm/applyARM); default = as in the patient Monte Carlo")
    p.add_argument("--fluo", choices=["default", "on", "off"], default="default", help="EM fluorescence (G4EmParameters)")
    p.add_argument("--output", default="output/vsv_lanconelli/photon_emission_check")
    args = p.parse_args()
    out = pathlib.Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    mm, m = g4_units.mm, g4_units.m
    sim = gate.Simulation()
    sim.g4_verbose = False
    sim.progress_bar = False
    sim.number_of_threads = 1
    sim.random_seed = args.seed
    sim.output_dir = out
    sim.world.size = [1 * m] * 3
    sim.world.material = "G4_Galactic"
    sim.physics_manager.physics_list_name = "G4EmStandardPhysics_option4"
    sim.physics_manager.enable_decay = True
    sim.physics_manager.set_production_cut("world", "all", 1 * mm)
    if args.fluo != "default":
        sim.physics_manager.em_parameters.fluo = args.fluo == "on"
    if args.arm != "default":
        sim.g4_commands_after_init.append(f"/process/had/rdm/applyARM {'true' if args.arm == 'on' else 'false'}")
    det = sim.add_volume("Sphere", "det")
    det.rmin, det.rmax = 100 * mm, 101 * mm
    det.material = "G4_Galactic"
    src = sim.add_source("GenericSource", "lu177")
    src.particle = "ion"
    src.ion.Z, src.ion.A = 71, 177
    src.energy.mono = 0
    src.position.type = "point"
    src.direction.type = "iso"
    src.n = args.n
    ps = sim.add_actor("PhaseSpaceActor", "ps")
    ps.attached_to = det.name
    ps.attributes = ["KineticEnergy", "ParticleName"]
    ps.output_filename = "ps.root"
    sim.run()
    used = settings()
    used["arm"] = "Geant4 default (applyARM true; not readable through the bindings)" if args.arm == "default" else args.arm

    import uproot
    t = uproot.open(str(out / "ps.root"))["ps"].arrays(library="np")
    e = t["KineticEnergy"][t["ParticleName"] == "gamma"]
    e = e[e >= 1e-3]
    e_ref, w_ref = icrp_lines()
    rows = table(e, args.n, e_ref, w_ref)
    tag = "" if args.arm == args.fluo == "default" else f"_arm-{args.arm}_fluo-{args.fluo}"
    result = {"decays": args.n, "seed": args.seed, "settings": used, "lines": rows}
    (out / f"summary{tag}.json").write_text(json.dumps(result, indent=2))
    text = [f"decays {args.n}, seed {args.seed}"] + [f"{k}: {v}" for k, v in used.items()]
    text.append("line | Geant4 per decay (se) | ICRP-107 per decay | ratio | Geant4 keV/decay | ICRP-107 keV/decay | energy ratio")
    text += [f"{r['line']} | {r['g4_per_decay']:.5f} ({r['g4_per_decay_se']:.5f}) | {r['icrp107_per_decay']:.5f} | {r['ratio']:.3f} | "
             f"{r['g4_keV_per_decay']:.3f} | {r['icrp107_keV_per_decay']:.3f} | {r['energy_ratio']:.3f}" for r in rows]
    (out / f"summary{tag}.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text))


if __name__ == "__main__":
    main()
