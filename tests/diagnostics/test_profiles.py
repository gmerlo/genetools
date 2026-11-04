"""Tests for genetools.diagnostics.profiles."""

import numpy as np
import pytest

from genetools.diagnostics.profiles import (
    _finite_diff,
    _compute_fsa_profiles,
    _rescaling,
    Profiles,
)


# ---------------------------------------------------------------------------
# _finite_diff
# ---------------------------------------------------------------------------

class TestFiniteDiff:
    """_finite_diff(f) — 2nd-order central FD with 1st-order boundaries."""

    def test_length_1_returns_zero(self):
        f = np.array([42.0])
        d = _finite_diff(f)
        assert d.shape == (1,)
        assert d[0] == pytest.approx(0.0)

    def test_length_2_both_equal_forward_diff(self):
        f = np.array([1.0, 5.0])
        d = _finite_diff(f)
        assert d.shape == (2,)
        expected = 5.0 - 1.0
        np.testing.assert_allclose(d, [expected, expected], rtol=1e-12)

    def test_length_2_first_order_boundary(self):
        """1st-order boundary: d[0] = f[1]-f[0], d[-1] = f[-1]-f[-2]."""
        f = np.array([3.0, 7.0])
        d = _finite_diff(f)
        assert d[0]  == pytest.approx(f[1] - f[0])
        assert d[-1] == pytest.approx(f[-1] - f[-2])

    def test_constant_function_zero_derivative(self):
        f = np.full(8, 2.5)
        d = _finite_diff(f)
        np.testing.assert_allclose(d, 0.0, atol=1e-14)

    def test_linear_function_interior_exact(self):
        """Central differences exact for linear f at interior points."""
        n = 11
        f = np.linspace(0.0, 10.0, n)   # step h=1.0
        d = _finite_diff(f)
        h = f[1] - f[0]
        # Interior: (f[i+1]-f[i-1])/2 / h should equal slope/h * h = slope
        np.testing.assert_allclose(d[1:-1] / h, 1.0, rtol=1e-10)

    def test_boundary_is_first_order(self):
        """Boundary uses simple forward/backward (1st-order) differences."""
        f = np.array([1.0, 4.0, 9.0, 16.0, 25.0])   # f = (i+1)^2
        d = _finite_diff(f)
        assert d[0]  == pytest.approx(f[1] - f[0])
        assert d[-1] == pytest.approx(f[-1] - f[-2])

    def test_interior_central_difference(self):
        """Interior: (f[i+1] - f[i-1]) / 2."""
        f = np.array([0.0, 1.0, 4.0, 9.0, 16.0])
        d = _finite_diff(f)
        for i in range(1, len(f) - 1):
            expected = (f[i + 1] - f[i - 1]) * 0.5
            assert d[i] == pytest.approx(expected, rel=1e-12)

    def test_same_shape_as_input(self):
        f = np.arange(15, dtype=float)
        d = _finite_diff(f)
        assert d.shape == f.shape

    def test_dtype_preserved(self):
        f = np.linspace(0, 1, 5, dtype=np.float32)
        d = _finite_diff(f)
        assert d.dtype == f.dtype

    def test_length_5(self):
        """Explicit check for all five entries of a length-5 array."""
        f = np.array([1.0, 3.0, 6.0, 10.0, 15.0])
        d = _finite_diff(f)
        assert d[0]  == pytest.approx(f[1] - f[0])         # 1st-order forward
        assert d[1]  == pytest.approx((f[2] - f[0]) * 0.5) # central
        assert d[2]  == pytest.approx((f[3] - f[1]) * 0.5) # central
        assert d[3]  == pytest.approx((f[4] - f[2]) * 0.5) # central
        assert d[-1] == pytest.approx(f[-1] - f[-2])       # 1st-order backward


# ---------------------------------------------------------------------------
# _compute_fsa_profiles
# ---------------------------------------------------------------------------

def _make_uniform_moments(nx, nky, nz, values=None):
    """
    Create 6 moment arrays (dens, T_par, T_perp, q_par, q_perp, u_par),
    each with shape (nx, nky, nz). values is a list of 6 floats.
    """
    if values is None:
        values = [1.0, 1.0, 1.0, 0.0, 0.0, 0.5]
    moments = []
    for v in values:
        arr = np.full((nx, nky, nz), v, dtype=complex)
        moments.append(arr)
    return moments


class TestComputeFsaProfiles:
    """_compute_fsa_profiles(moments, x_local, J_norm, nx)"""

    def test_returns_three_arrays(self):
        nx, nky, nz = 8, 3, 16
        moments = _make_uniform_moments(nx, nky, nz)
        J_norm = np.ones((1, nz)) / nz
        T_fsa, n_fsa, u_fsa = _compute_fsa_profiles(moments, x_local=False,
                                                     J_norm=J_norm, nx=nx)
        assert T_fsa.shape == (nx,)
        assert n_fsa.shape == (nx,)
        assert u_fsa.shape == (nx,)

    def test_uniform_global_temperature(self):
        """Uniform T_par=1, T_perp=1 → T = 1/3+2/3=1, FSA should be 1."""
        nx, nky, nz = 4, 2, 8
        T_par_val  = 1.0
        T_perp_val = 1.0
        expected_T = (1.0/3.0) * T_par_val + (2.0/3.0) * T_perp_val  # = 1.0
        moments = _make_uniform_moments(nx, nky, nz,
                                        values=[1.0, T_par_val, T_perp_val,
                                                0.0, 0.0, 0.0])
        J_norm = np.ones((1, nz)) / nz    # uniform, sums to 1
        T_fsa, _, _ = _compute_fsa_profiles(moments, x_local=False,
                                             J_norm=J_norm, nx=nx)
        np.testing.assert_allclose(T_fsa, expected_T, rtol=1e-10)

    def test_uniform_global_density(self):
        nx, nky, nz = 4, 2, 8
        dens_val = 2.5
        moments = _make_uniform_moments(nx, nky, nz,
                                        values=[dens_val, 0.0, 0.0,
                                                0.0, 0.0, 0.0])
        J_norm = np.ones((1, nz)) / nz
        _, n_fsa, _ = _compute_fsa_profiles(moments, x_local=False,
                                            J_norm=J_norm, nx=nx)
        np.testing.assert_allclose(n_fsa, dens_val, rtol=1e-10)

    def test_temperature_combines_par_and_perp(self):
        """T = (1/3)*T_par + (2/3)*T_perp — coefficient test."""
        nx, nky, nz = 4, 2, 8
        T_par_val  = 3.0
        T_perp_val = 6.0
        expected_T = (1.0/3.0) * T_par_val + (2.0/3.0) * T_perp_val   # = 5.0
        moments = _make_uniform_moments(nx, nky, nz,
                                        values=[0.0, T_par_val, T_perp_val,
                                                0.0, 0.0, 0.0])
        J_norm = np.ones((1, nz)) / nz
        T_fsa, _, _ = _compute_fsa_profiles(moments, x_local=False,
                                            J_norm=J_norm, nx=nx)
        np.testing.assert_allclose(T_fsa, expected_T, rtol=1e-10)

    def test_ky0_extracted_not_ky1(self):
        """FSA should use ky=0 slice, not ky=1."""
        nx, nky, nz = 4, 3, 8
        moments = []
        for _ in range(6):
            arr = np.zeros((nx, nky, nz), dtype=complex)
            arr[:, 0, :] = 1.0    # ky=0 = 1
            arr[:, 1, :] = 99.0   # ky=1 should be ignored
            moments.append(arr)
        J_norm = np.ones((1, nz)) / nz
        T_fsa, n_fsa, _ = _compute_fsa_profiles(moments, x_local=False,
                                                 J_norm=J_norm, nx=nx)
        # If FSA uses ky=0 correctly, T = 1/3+2/3 = 1 and n = 1 (not 99)
        np.testing.assert_allclose(n_fsa, 1.0, rtol=1e-10)

    def test_local_geometry_returns_correct_shape(self):
        """x_local=True: IFFT is applied; output should still be (nx,)."""
        nx, nky, nz = 8, 3, 16
        moments = _make_uniform_moments(nx, nky, nz)
        # Local: J_norm has shape (1, nz)
        J_norm = np.ones((1, nz)) / nz
        T_fsa, n_fsa, u_fsa = _compute_fsa_profiles(moments, x_local=True,
                                                     J_norm=J_norm, nx=nx)
        assert T_fsa.shape == (nx,)
        assert n_fsa.shape == (nx,)
        assert u_fsa.shape == (nx,)

    def test_jacobian_weighting(self):
        """FSA is weighted by J_norm — concentrate weight at iz=0 to test."""
        nx, nky, nz = 4, 2, 8
        # Moments: ky=0 real part varies with z
        moments = []
        for _ in range(6):
            arr = np.zeros((nx, nky, nz), dtype=complex)
            arr[:, 0, :] = np.arange(nz, dtype=float)   # z-varying
            moments.append(arr)
        # J_norm puts all weight on iz=0
        J_norm = np.zeros((1, nz))
        J_norm[0, 0] = 1.0
        T_fsa, _, _ = _compute_fsa_profiles(moments, x_local=False,
                                            J_norm=J_norm, nx=nx)
        # T = (1/3+2/3)*0 = 0 (value at z=0 is 0)
        np.testing.assert_allclose(T_fsa, 0.0, atol=1e-14)


# ---------------------------------------------------------------------------
# Profiles.build_background — local geometry
# ---------------------------------------------------------------------------

class TestProfilesBuildBackgroundLocal:
    """Profiles.build_background for x_local=True."""

    def _make_params_local(self, omt=2.0, omn=1.5):
        return {
            "general": {"x_local": True},
            "species": [{"name": "ions", "omt": omt, "omn": omn}],
            "geometry": {"rhostar": 1.0 / 500, "minor_r": 1.0},
            "units": {},
        }

    def _make_coords(self, nx=20):
        return {"x": np.linspace(-5.0, 5.0, nx)}

    def test_returns_background_for_species(self):
        params = self._make_params_local()
        coords = self._make_coords()
        bg = Profiles.build_background(params, coords)
        assert "ions" in bg

    def test_background_keys(self):
        params = self._make_params_local()
        coords = self._make_coords()
        bg = Profiles.build_background(params, coords)
        assert set(bg["ions"].keys()) == {
            "T_back", "n_back", "u_back", "omt_back", "omn_back"
        }

    def test_background_shape(self):
        nx = 20
        params = self._make_params_local()
        coords = self._make_coords(nx=nx)
        bg = Profiles.build_background(params, coords)
        for key in ("T_back", "n_back", "u_back", "omt_back", "omn_back"):
            assert bg["ions"][key].shape == (nx,), \
                f"{key} has wrong shape"

    def test_T_back_at_x0_is_one(self):
        """At x=0, T_back = 1 - 0*omt*... = 1."""
        nx = 21  # odd so x=0 is at index nx//2
        params = self._make_params_local(omt=3.0)
        coords = {"x": np.linspace(-5.0, 5.0, nx)}
        bg = Profiles.build_background(params, coords)
        mid = nx // 2
        assert bg["ions"]["T_back"][mid] == pytest.approx(1.0, rel=1e-9)

    def test_u_back_is_zero(self):
        params = self._make_params_local()
        coords = self._make_coords()
        bg = Profiles.build_background(params, coords)
        np.testing.assert_array_equal(bg["ions"]["u_back"],
                                      np.zeros_like(bg["ions"]["u_back"]))

    def test_omt_back_is_constant(self):
        omt = 2.7
        params = self._make_params_local(omt=omt)
        coords = self._make_coords()
        bg = Profiles.build_background(params, coords)
        np.testing.assert_allclose(bg["ions"]["omt_back"], omt, rtol=1e-12)

    def test_global_requires_equilibrium_profiles(self):
        """Global geometry without equilibrium_profiles raises ValueError."""
        params = {
            "general": {"x_local": False},
            "species": [{"name": "ions", "temp": 1.0, "dens": 1.0}],
            "geometry": {},
            "units": {},
        }
        coords = {"x": np.linspace(0, 1, 10)}
        with pytest.raises(ValueError, match="Equilibrium profiles"):
            Profiles.build_background(params, coords)


# ---------------------------------------------------------------------------
# The ky = 0 profile is real
# ---------------------------------------------------------------------------

def _spectral_moments(nx, nky, nz, x_local, seed=0):
    """
    Six moments as a spectral run stores them: complex ``(nx, nky, nz)``.

    The ``ky = 0`` plane is what the real part is taken of, and what makes it
    real differs between the two geometries -- which is the whole reason this
    helper takes *x_local*:

    * ``x_local``: axis 0 is **kx**, so the plane is the kx transform of a real
      field and is Hermitian in kx. It becomes real only after the inverse
      transform this function performs.
    * ``x_global``: axis 0 is already **x**, so the plane *is* the y average of
      a real field and is real as stored.

    A plane that is Hermitian in kx is not real, so using the local form for
    the global case asserts against noise rather than against the profile.
    Every other ky is arbitrary; nothing reads it.
    """
    rng = np.random.default_rng(seed)
    moments = []
    for _ in range(6):
        arr = (rng.standard_normal((nx, nky, nz))
               + 1j * rng.standard_normal((nx, nky, nz))).astype(np.complex64)
        real_x = rng.standard_normal((nx, nz))
        arr[:, 0, :] = (np.fft.fft(real_x, axis=0) if x_local
                        else real_x).astype(np.complex64)
        moments.append(arr)
    return moments


class TestProfilesAreReal:
    """
    `_compute_fsa_profiles` must return real profiles for every geometry.

    GENE stores ``ky >= 0`` because the real-space field is real, so the
    ``ky = 0`` coefficient is that field's y average and is real up to
    round-off. The flux tube took the real part on the way out of its inverse
    transform; x_global took it nowhere, and carried complex arrays all the
    way into the HDF5 cache.
    """

    NX, NKY, NZ = 6, 3, 4

    def _J_norm(self, x_local):
        return (np.ones((1, self.NZ)) / self.NZ if x_local
                else np.ones((self.NX, self.NZ)) / self.NZ)

    @pytest.mark.parametrize("x_local", [True, False])
    def test_the_profiles_are_real(self, x_local):
        moments = _spectral_moments(self.NX, self.NKY, self.NZ, x_local)
        out = _compute_fsa_profiles(moments, x_local=x_local,
                                    J_norm=self._J_norm(x_local), nx=self.NX)
        for arr in out:
            assert not np.iscomplexobj(arr)
            assert arr.dtype == np.float64

    def test_the_value_is_the_real_part(self):
        """Taking the real part must not change the number it stood for."""
        moments = _spectral_moments(self.NX, self.NKY, self.NZ, x_local=False)
        J_norm = self._J_norm(False)
        T, _, _ = _compute_fsa_profiles(moments, x_local=False,
                                        J_norm=J_norm, nx=self.NX)
        T_ky0 = moments[1][:, 0, :]
        T_perp = moments[2][:, 0, :]
        expected = np.sum(((1.0 / 3.0) * T_ky0 + (2.0 / 3.0) * T_perp)
                          * J_norm, axis=1)
        np.testing.assert_allclose(T, expected.real, rtol=1e-6)
        assert np.max(np.abs(expected.imag)) < 1e-4 * np.max(np.abs(T))

    def test_a_non_real_ky0_plane_warns(self):
        """
        The imaginary part is checked, not dropped.

        If ky=0 is not the transform of a real field, the assumption behind
        taking the real part is wrong and the profile is not trustworthy --
        which is worth a warning rather than a silently halved number.
        """
        rng = np.random.default_rng(1)
        moments = [(rng.standard_normal((self.NX, self.NKY, self.NZ))
                    + 1j * rng.standard_normal((self.NX, self.NKY, self.NZ)))
                   .astype(np.complex64) for _ in range(6)]
        with pytest.warns(RuntimeWarning, match="imaginary part"):
            _compute_fsa_profiles(moments, x_local=False,
                                  J_norm=self._J_norm(False), nx=self.NX)

    def test_a_genuine_ky0_plane_is_silent(self, recwarn):
        _compute_fsa_profiles(
            _spectral_moments(self.NX, self.NKY, self.NZ, x_local=False),
            x_local=False, J_norm=self._J_norm(False), nx=self.NX)
        assert not [w for w in recwarn if "imaginary part" in str(w.message)]


class TestCacheAcceptsTheProfiles:
    """
    The round trip that actually broke: cache dataset <- computed profile.

    `_append_to_open_file` writes into a float64 dataset. Handed a complex
    array h5py raises ``Cannot return member number (operation not supported
    for type class)`` from inside its type machinery -- a message that names
    neither the quantity, the dtype, nor the diagnostic. Nothing caught it
    because no fixture writes an x-global run with moment output.
    """

    NX, NKY, NZ = 6, 3, 4

    def _write(self, tmp_path, profiles):
        import h5py
        path = tmp_path / "profiles.h5"
        with h5py.File(path, "a") as hf:
            Profiles._init_h5(hf, ["ions"], self.NX)
            Profiles._append_to_open_file(
                hf, ["ions"], {"ions": profiles}, 1.0)
            return {k: hf[f"ions/{k}"][:, 0] for k in ("T", "n", "u")}

    def test_an_x_global_profile_round_trips(self, tmp_path):
        moments = _spectral_moments(self.NX, self.NKY, self.NZ, x_local=False)
        T, n, u = _compute_fsa_profiles(
            moments, x_local=False,
            J_norm=np.ones((self.NX, self.NZ)) / self.NZ, nx=self.NX)
        got = self._write(tmp_path, {"T": T, "n": n, "u": u})
        np.testing.assert_allclose(got["T"], T)
        np.testing.assert_allclose(got["n"], n)
        np.testing.assert_allclose(got["u"], u)

    def test_a_complex_profile_would_not(self, tmp_path):
        """Guards the guard: states what the cache does with a complex array."""
        bad = np.ones(self.NX, dtype=complex)
        with pytest.raises(Exception):
            self._write(tmp_path, {"T": bad, "n": bad, "u": bad})


# ---------------------------------------------------------------------------
# The radial axis of a global run, and the rescaling factor
# ---------------------------------------------------------------------------

class TestRescaling:
    """
    `_rescaling` is `profile.pro:32` -- ``rsc = par.rhostar * par.minor_r``.

    The product is ``rho_ref / L_ref``: GENE's ``rhostar`` is ``rho_ref / a``
    and ``minor_r`` is ``a / L_ref``.
    """

    def test_the_namelist_value_wins(self):
        params = {"geometry": {"rhostar": 0.002, "minor_r": 0.3},
                  "units": {"rho_starref": 0.01}}
        assert _rescaling(params) == (0.002, 0.3)

    def test_the_fallback_converts_to_genes_definition(self):
        """
        ``rho_starref`` is rho_ref/L_ref; GENE's rhostar is rho_ref/a. Using
        the first as the second made ``rhostar*minor_r`` short by ``minor_r``
        and shrank the perturbation silently.
        """
        params = {"geometry": {"minor_r": 0.25},
                  "units": {"rho_starref": 0.004}}
        with pytest.warns(RuntimeWarning, match="no rhostar"):
            rhostar, minor_r = _rescaling(params)
        assert rhostar == pytest.approx(0.016)
        assert rhostar * minor_r == pytest.approx(0.004)   # rho_ref / L_ref

    def test_nothing_to_derive_from_raises(self):
        with pytest.raises(ValueError, match="no rhostar"):
            _rescaling({"geometry": {}, "units": {}})

    def test_a_zero_rescaling_warns(self):
        """`profile.pro:38` prints the same warning."""
        with pytest.warns(RuntimeWarning, match="rescaled to nothing"):
            _rescaling({"geometry": {"rhostar": 0.0, "minor_r": 1.0}})


class TestGlobalRadialAxis:
    """
    A global profile lives on x/a, as `profile.pro:31` builds it::

        xaxis = par.x0 + (-series.lx/2. + xind*series.dx) * par.rhostar

    ``coords["x"]`` is the same grid in rho_ref -- 230..270 where x/a is
    0.46..0.54 -- so using it drew every global profile on an axis 1/rhostar
    too wide under an ``x/a`` label, and made the gradient spacing that much
    too large: every computed gradient came out a factor ``rhostar`` (500 on a
    typical run) below the background gradients it is plotted against.
    """

    RHOSTAR, MINOR_R, NX = 0.002, 1.0, 9

    def _coords(self):
        x_o_a = np.linspace(0.46, 0.54, self.NX)
        return {"x_o_a": x_o_a, "x": x_o_a / self.RHOSTAR}

    def _params(self):
        return {"general": {"x_local": False},
                "species": [{"name": "ions", "temp": 1.0, "dens": 1.0}],
                "geometry": {"rhostar": self.RHOSTAR, "minor_r": self.MINOR_R},
                "units": {"Tref": 1.0, "nref": 1.0}}

    def _raw(self, profile):
        return {"time": np.array([0.0]),
                "ions_T": profile[np.newaxis, :],
                "ions_n": profile[np.newaxis, :],
                "ions_u": np.zeros((1, self.NX))}

    def _eq(self, x_o_a):
        one = np.ones_like(x_o_a)
        return {"ions": {"T": one.copy(), "n": one.copy(),
                         "omt": one * 6.0, "omn": one * 2.0}}

    def test_the_gradient_is_taken_on_x_over_a(self):
        """
        An exponential background with a known scale length must give it back.

        ``T = exp(-k x/a)`` has ``-d ln T / d(x/a) = k``; divided by minor_r
        that is what `_compute_gradient` must return.
        """
        coords = self._coords()
        x_o_a = coords["x_o_a"]
        k = 6.0
        eq = self._eq(x_o_a)
        eq["ions"]["T"] = np.exp(-k * x_o_a)
        eq["ions"]["n"] = np.exp(-k * x_o_a)
        raw = self._raw(np.zeros(self.NX))       # no fluctuation: background only
        Profiles(None)._augment_with_totals(raw, coords, self._params(), eq)
        interior = slice(1, -1)                  # central differences only
        np.testing.assert_allclose(raw["ions_omt"][0][interior],
                                   k / self.MINOR_R, rtol=2e-3)

    def test_using_the_rho_ref_axis_would_be_rhostar_times_too_small(self):
        """Guards the guard: states the size of the bug that was there."""
        coords = self._coords()
        x_o_a = coords["x_o_a"]
        k, eq = 6.0, self._eq(x_o_a)
        eq["ions"]["T"] = eq["ions"]["n"] = np.exp(-k * x_o_a)
        raw = self._raw(np.zeros(self.NX))
        Profiles(None)._augment_with_totals(raw, coords, self._params(), eq)
        good = float(np.mean(raw["ions_omt"][0][1:-1]))

        wrong_coords = {"x_o_a": coords["x"], "x": coords["x"]}
        raw2 = self._raw(np.zeros(self.NX))
        Profiles(None)._augment_with_totals(raw2, wrong_coords,
                                            self._params(), eq)
        wrong = float(np.mean(raw2["ions_omt"][0][1:-1]))
        assert wrong / good == pytest.approx(self.RHOSTAR, rel=1e-6)

    def test_a_missing_x_over_a_raises(self):
        coords = {"x": self._coords()["x"]}
        raw = self._raw(np.zeros(self.NX))
        with pytest.raises(ValueError, match="x/a is missing"):
            Profiles(None)._augment_with_totals(
                raw, coords, self._params(), self._eq(self._coords()["x_o_a"]))
