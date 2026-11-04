# This Source Code Form is subject to the terms of the Mozilla Public
# License, v. 2.0. If a copy of the MPL was not distributed with this
# file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""
gene_fixture.py — synthetic regular-GENE runs (flux tube and x-global).

No x-global run with output exists in the repo, so every x-global code path was
verified by reading it rather than running it. Two of the bugs fixed in
`shearingrate` — the ExB sign and the whole-array Jacobian normalisation — were
hidden precisely because the x-global unit fixtures used a uniform Jacobian and
``C_xy = 1``. This builds real run directories instead.

Only what a given diagnostic needs is written, so the builders are additive:
:func:`make_xglobal_run` lays down the parameter file, and helpers add the
output files on top.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import numpy as np

#: GENE's own source-moment datasets: `diag_df.F90` src_label x mom_label.
#: Nine, where GENE-3D writes six — regular GENE adds `f0_term`.
SRCMOM_LABELS = [f"{a}_{b}" for a in ("ck_heat", "ck_part", "f0_term")
                 for b in ("M00", "M10", "M22")]

#: GENE's velocity-space datasets (`diag_vsp.F90` vsp_label). GENE-3D writes the
#: same five with `Q_ese`/`Q_eme` in place of `Q_es`/`Q_em`.
VSP_LABELS = ["G_es", "G_em", "Q_es", "Q_em", "<f_>"]


def make_xglobal_run(tmp_path, ext=".dat", nx0=12, nky0=4, nz0=8,
                     species=("ions", "electrons"), x0=0.5, lx=40.0,
                     field_times=None, field_omega=None, field_ky=1):
    """
    Write an x-global run directory and return its folder.

    ``x_local=F`` with ``y_local=T`` is what makes `Params.geometry_kind()`
    report ``x_global``; the velocity-grid keys are needed because
    `Coordinates` builds the ``v_par``/``mu`` grids unconditionally.

    *field_times* adds a `field<ext>.h5` (see :func:`write_field_h5`), which
    nothing in the repo wrote before: every spectral-run field diagnostic was
    checked by reading code instead, and that is how `Frequency` came to refuse
    this geometry outright and `Profiles` to hand h5py a complex array.
    """
    folder = Path(tmp_path)
    folder.mkdir(parents=True, exist_ok=True)
    spec_blocks = "\n".join(textwrap.dedent(f"""\
        &species
         name = '{name}'
         omt = 6.0
         omn = 2.0
         mass = {1.0 if i == 0 else 0.00027}
         charge = {1 if i == 0 else -1}
         temp = 1.0
         dens = 1.0
        /
        """) for i, name in enumerate(species))

    (folder / f"parameters{ext}").write_text(textwrap.dedent(f"""\
        &parallelization
         n_procs_s = 1
        /
        &box
         n_spec = {len(species)}
         nx0 = {nx0}
         nky0 = {nky0}
         nz0 = {nz0}
         nv0 = 8
         nw0 = 4
         lx = {lx}
         lv = 3.0
         lw = 9.0
         kymin = 0.05
         x0 = {x0}
        /
        &in_out
         diagdir = './'
         write_h5 = T
        /
        &general
         x_local = F
         y_local = T
         nonlinear = T
        /
        &geometry
         magn_geometry = 'circular'
         trpeps = 0.18
         major_R = 3.0
         minor_r = 1.0
         q0 = 1.4
         shat = 0.8
         rhostar = 0.002
         n_pol = 1
         edge_opt = 0
        /
        &units
         Tref = 1.0
         nref = 1.0
         Bref = 2.0
         mref = 2.0
         Lref = 3.0
        /
        &info
         nrgcols = 10
        /
        """) + spec_blocks)
    write_nrg(folder, ext=ext, species=species)
    write_global_geometry(folder, ext=ext, nx0=nx0, nz0=nz0, x0=x0, lx=lx)
    if field_times is not None:
        write_field_h5(folder, ext=ext, nx0=nx0, nky0=nky0, nz0=nz0,
                       times=field_times, omega=field_omega, ky=field_ky)
    return folder


def write_global_geometry(folder, geom_name="circular", ext=".dat",
                          nx0=12, nz0=8, x0=0.5, lx=40.0, rhostar=0.002):
    """
    Write a global (``x_local = F``) geometry file in GENE's ASCII layout.

    A namelist header closed by ``/``, then named ``nx0 * nz0`` blocks in
    Fortran order -- what :func:`genetools.io.geometry._read_global` parses.

    The arrays are smooth and **radially varying**, with a Jacobian that
    changes across the box. A uniform Jacobian with ``C_xy = 1`` is what the
    x-global *unit* fixtures used, and it is exactly what hid the two
    `shearingrate` bugs: every flux-surface weight is then the same number and
    a wrong normalisation cannot show.
    """
    import numpy as np

    x_o_a = np.linspace(x0 - lx * rhostar / 2, x0 + lx * rhostar / 2, nx0)
    z = np.linspace(-np.pi, np.pi, nz0, endpoint=False)
    X, Z = np.meshgrid(x_o_a, z, indexing="ij")          # (nx0, nz0)

    eps = 0.18 * X / x0
    Bfield = 1.0 / (1.0 + eps * np.cos(Z))
    jacobian = (1.0 + 0.3 * X) * (1.0 + 0.2 * np.cos(Z))
    gxx = 1.0 + 0.1 * X + 0.0 * Z
    gyy = (1.0 + 0.4 * X) * (1.0 + 0.1 * np.sin(Z))
    gxy = 0.05 * np.sin(Z) + 0.0 * X
    gxz = 0.01 * np.cos(Z) + 0.0 * X
    gyz = 0.02 * np.sin(Z) + 0.0 * X
    gzz = 1.0 + 0.0 * X + 0.0 * Z
    dBdx = np.gradient(Bfield, x_o_a, axis=0)
    dBdz = np.gradient(Bfield, z, axis=1)
    dBdy = np.zeros_like(Bfield)
    geo_R = 3.0 + eps * np.cos(Z)
    geo_Z = eps * np.sin(Z)
    C_xy = np.sqrt(Bfield ** 2 / (gxx * gyy - gxy ** 2))

    arrays = [("gxx", gxx), ("gxy", gxy), ("gxz", gxz), ("gyy", gyy),
              ("gyz", gyz), ("gzz", gzz), ("Bfield", Bfield),
              ("dBdx", dBdx), ("dBdy", dBdy), ("dBdz", dBdz),
              ("jacobian", jacobian), ("geo_R", geo_R), ("geo_Z", geo_Z),
              ("C_xy", C_xy)]

    out = [f"&parameters", f"gridpoints = {nz0}", f"q0 = 1.4", f"shat = 0.8",
           f"Cy = 0.35", "/"]
    for name, arr in arrays:
        out.append(name)
        flat = np.asarray(arr, dtype=float).reshape(-1, order="F")
        out.extend("".join(f"{v:20.12E}" for v in flat[i:i + 4])
                   for i in range(0, flat.size, 4))
    path = folder / f"{geom_name}{ext}"
    path.write_text("\n".join(out) + "\n")
    return path


def write_field_h5(folder, ext=".dat", nx0=12, nky0=4, nz0=8,
                   times=(0.0, 1.0, 2.0), omega=None, ky=1, n_fields=1):
    """
    Write a GENE ``field<ext>.h5`` as *futils* lays it out.

    ``/field/time`` plus ``/field/phi/%010d``, each snapshot stored
    ``(nz0, nky0, nx0)`` -- the reverse of the Fortran ``(nx0, nky0, nz0)``
    that `H5Reader` transposes back -- and complex, which is what regular GENE
    writes and GENE-3D does not. **No fixture wrote one before this**, so every
    diagnostic that reads a field on a spectral run was verified by reading
    code; `Frequency` and `Profiles` both shipped broken on x_global because of
    it.

    With *omega* given, mode *ky* carries ``exp(-i omega t)`` at unit
    amplitude and every other ky is small noise, so a frequency diagnostic has
    a known answer to find. The sign is the physical convention: a wave
    ``exp(i(k.x - omega t))`` at positive *omega*. Note what the package's own
    convention then puts on the axis -- see `test_omega_convention.py`.
    """
    import numpy as np
    import h5py

    times = np.asarray(times, dtype=float)
    rng = np.random.default_rng(3)
    path = folder / f"field{ext}.h5"
    with h5py.File(path, "w") as f:
        grp = f.create_group("field")
        grp.create_dataset("time", data=times)
        for ifield in range(n_fields):
            name = ["phi", "A_par", "B_par"][ifield]
            sub = grp.create_group(name)
            for it, t in enumerate(times):
                arr = (0.01 * (rng.standard_normal((nx0, nky0, nz0))
                               + 1j * rng.standard_normal((nx0, nky0, nz0))))
                if omega is not None and ky < nky0:
                    arr[:, ky, :] += np.exp(-1j * float(omega) * float(t))
                # Fortran (nx, nky, nz) -> HDF5 (nz, nky, nx).
                sub.create_dataset(f"{it:010d}",
                                   data=arr.transpose(2, 1, 0).astype(
                                       np.complex64))
    return path


def write_nrg(folder, ext=".dat", species=("ions", "electrons"),
              times=(0.0, 1.0, 10.0), n_cols=10, seed=11):
    """
    Write a GENE ``nrg<ext>`` file: a time line, then one row per species.

    The time axis is **uneven on purpose** -- GENE's dt is adaptive and ``nrg``
    is written every ``istep_nrg`` *steps*, so a trapezoidal time average and a
    plain mean differ here, which is the point. ``n_cols`` is 10 for GENE and 8
    for GENE-3D; it must match ``nrgcols`` in the parameter file.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    lines = []
    for t in times:
        lines.append(f"{t:13.6f}")
        for _ in species:
            lines.append("".join(f"{v:16.8e}" for v in rng.random(n_cols)))
    (folder / f"nrg{ext}").write_text("\n".join(lines) + "\n")
    return folder / f"nrg{ext}"


def write_srcmom(folder, ext=".dat", nx0=12, n_times=4,
                 species=("ions", "electrons"), labels=None, seed=0):
    """
    Write GENE-style ``srcmom_<species><ext>.h5`` files.

    Layout from `diag_df.F90`: one group per ``<src>_<mom>`` pair holding
    ``%010d`` snapshot datasets of shape ``(nx0,)``, beside an extendible
    ``time`` dataset — the same futils shape `H5Reader` already reads for
    GENE-3D, so the reader needs no new branch.
    """
    import h5py
    labels = list(labels or SRCMOM_LABELS)
    rng = np.random.default_rng(seed)
    times = np.arange(n_times, dtype=float) * 5.0
    truth = {}
    for name in species:
        path = Path(folder) / f"srcmom_{name}{ext}.h5"
        with h5py.File(path, "w") as f:
            grp = f.create_group(f"srcmom_{name}")
            grp.create_dataset("time", data=times, maxshape=(None,))
            per = {}
            for label in labels:
                sub = grp.create_group(label)
                arrs = rng.normal(size=(n_times, nx0))
                for it in range(n_times):
                    sub.create_dataset(f"{it:010d}", data=arrs[it])
                per[label] = arrs
            truth[name] = per
    return times, truth


def make_fluxtube_run(tmp_path, ext=".dat", nz0=16, nv0=8, nw0=4,
                      species=("ions", "electrons")):
    """
    Write a flux-tube run with a real ``tracer_efit`` geometry file.

    `MINIMAL_PARAMS` carries no ``&geometry`` namelist, so it can only be used
    to check that something refuses — loading a geometry from it raises. This
    writes the synthetic geometry the io tests use, so 1-D coefficient paths are
    genuinely exercised.
    """
    folder = Path(tmp_path)
    folder.mkdir(parents=True, exist_ok=True)
    spec_blocks = "\n".join(textwrap.dedent(f"""\
        &species
         name = '{name}'
         omt = 6.0
         omn = 2.0
         mass = {1.0 if i == 0 else 0.00027}
         charge = {1 if i == 0 else -1}
         temp = 1.0
         dens = 1.0
        /
        """) for i, name in enumerate(species))

    (folder / f"parameters{ext}").write_text(textwrap.dedent(f"""\
        &box
         n_spec = {len(species)}
         nx0 = 4
         nky0 = 2
         nz0 = {nz0}
         nv0 = {nv0}
         nw0 = {nw0}
         lx = 1.0
         lv = 3.0
         lw = 9.0
         kymin = 0.1
        /
        &in_out
         diagdir = './'
         write_h5 = T
        /
        &general
         x_local = T
         y_local = T
        /
        &geometry
         magn_geometry = 'tracer_efit'
         n_pol = 1
         edge_opt = 0
        /
        &units
         Lref = 1.0
         Tref = 1.0
         nref = 1.0
         mref = 2.0
         Bref = 2.0
        /
        &info
         nrgcols = 10
        /
        """) + spec_blocks)
    write_nrg(folder, ext=ext, species=species)

    rng = np.random.default_rng(0)
    # Columns: gxx gxy gxz gyy gyz gzz B dBdx dBdy dBdz J R Phi Z dxdR dxdZ.
    # All positive so the metric operations stay well-defined.
    data = rng.uniform(0.5, 1.5, size=(nz0, 16))
    rows = "\n".join("  ".join(f"{v:.8e}" for v in row) for row in data)
    (folder / f"tracer_efit{ext}").write_text(
        "&tracer_efit\n q0=1.4\n shat=0.8\n trpeps=0.18\n"
        " cxy=0.5\n cy=1.0\n/\n" + rows + "\n")
    return folder


def write_vsp(folder, ext="", nz0=16, nv0=8, nw0=4, n_spec=2, n_times=3,
              labels=None, seed=1):
    """
    Write a GENE-style ``vsp<ext>.h5``.

    From `diag_vsp.F90`: one group per label under ``/vsp``, holding ``%010d``
    snapshots of the Fortran array ``(nz0, nv0, nw0, n_spec)``. futils stores it
    reversed, which is what `H5Reader` undoes — so the fixture writes the
    reversed shape, exactly as the code would.
    """
    import h5py
    labels = list(labels or VSP_LABELS)
    rng = np.random.default_rng(seed)
    times = np.arange(n_times, dtype=float) * 2.5
    truth = {}
    with h5py.File(Path(folder) / f"vsp{ext}.h5", "w") as f:
        grp = f.create_group("vsp")
        grp.create_dataset("time", data=times, maxshape=(None,))
        for label in labels:
            sub = grp.create_group(label)
            arrs = rng.normal(size=(n_times, nz0, nv0, nw0, n_spec))
            for it in range(n_times):
                # Reverse every axis: putarr hands HDF5 a Fortran-ordered array.
                sub.create_dataset(f"{it:010d}", data=arrs[it].T)
            truth[label] = arrs
    return times, truth
