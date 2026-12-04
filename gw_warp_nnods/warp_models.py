from __future__ import annotations
import numpy as np

from .coordinates import normalise_sun_position
UPPAL_FLARE_PIVOT_KPC = 8.34

# All warp functions take R_kpc, phi_rad and return Z_warp in kpc.
# phi convention: Galactocentric azimuth in radians used by the pipeline.


def uppal2024_old_rc(R_kpc, phi_rad, Cw_kpc=0.090, beta=1.40, Rw_kpc=7.358, phi_w_deg=-2.03):
    R=np.asarray(R_kpc, dtype=float); phi=np.asarray(phi_rad, dtype=float)
    amp=np.zeros_like(R)
    m=R>Rw_kpc
    amp[m]=Cw_kpc*(R[m]-Rw_kpc)**beta
    return amp*np.sin(phi-np.deg2rad(phi_w_deg))


def uppal2024_flare_polynomial(R_kpc):
    R=np.asarray(R_kpc, dtype=float)
    # Keep the reference radius of the fitted empirical polynomial; it is not
    # the Galactocentric Cartesian position adopted for the Sun.
    x=R-UPPAL_FLARE_PIVOT_KPC
    h=0.358*(1+0.060*x-0.021*x**2+0.017*x**3)
    return np.clip(h, 0.08, 3.0)


def uppal2024_flare_shape(R_kpc, reference_radius_kpc=UPPAL_FLARE_PIVOT_KPC):
    """Dimensionless Uppal flare shape normalized at one reference radius.

    The matched H0--H3 factorial comparison uses a common physical scale-height
    nuisance parameter, ``h_ref``.  Normalizing the polynomial is essential:
    otherwise the constant-height and polynomial-flare hypotheses assign
    different meanings (and different prior volumes) to their shared thickness
    parameter, so their Bayes-factor contrasts do not isolate flare structure.
    """
    reference = float(uppal2024_flare_polynomial(np.asarray([reference_radius_kpc]))[0])
    return uppal2024_flare_polynomial(R_kpc) / reference


def lopez_corredoira2002_old_stellar(R_kpc, phi_rad, phi_w_deg=-5.0):
    """Lopez-Corredoira et al. old-stellar warp template.

    The historical expression is often quoted as z_w(pc)=1.2e-3 R_kpc^5.25 sin(phi+5deg).
    It returns pc if used directly. The pipeline works in kpc, so we divide by 1000 here.
    This fixes the common plotting bug where the A(R) y-axis is too large by 10^3.
    """
    R=np.asarray(R_kpc, dtype=float); phi=np.asarray(phi_rad, dtype=float)
    z_pc=1.2e-3*np.maximum(R,0)**5.25*np.sin(phi-np.deg2rad(phi_w_deg))
    return z_pc/1000.0


def chen2019_cepheid(R_kpc, phi_rad, gamma=0.18, alpha=1.2, Rw_kpc=8.4, phi_w_deg=17.5):
    R=np.asarray(R_kpc, dtype=float); phi=np.asarray(phi_rad, dtype=float)
    amp=np.zeros_like(R); m=R>Rw_kpc
    amp[m]=gamma*(R[m]-Rw_kpc)**alpha
    return amp*np.sin(phi-np.deg2rad(phi_w_deg))


def zhou2025_cepheid_time_dependent(R_kpc, phi_rad, t_gyr=0.0,
                                    A0=0.00019, beta=3.08,
                                    lon_slope_deg_per_kpc=3.87,
                                    lon_intercept_deg=-41.79,
                                    omega_kmskpc=4.86):
    """Cepheid time-dependent twisted-LON template.

    A0 and beta follow the published kpc-scale formula. omega is converted using
    1 km/s/kpc = 1.022712165 rad/Gyr. Check sign convention before final publication.
    """
    R=np.asarray(R_kpc, dtype=float); phi=np.asarray(phi_rad, dtype=float)
    km_s_kpc_to_rad_gyr=1.022712165
    phi_lon=np.deg2rad(lon_slope_deg_per_kpc*R + lon_intercept_deg) + omega_kmskpc*km_s_kpc_to_rad_gyr*t_gyr
    return A0*np.maximum(R,0)**beta*np.sin(phi-phi_lon)


def dehnen2023_twisted_cepheid(R_kpc, phi_rad, R0=11.0, incl_slope_deg_per_kpc=1.0,
                               lon0_deg=-15.0, lon_slope_deg_per_kpc=14.0):
    """Tilted-ring, twisted-LON Cepheid-style template.

    For R>R0, inclination grows approximately linearly and the line of nodes twists.
    Z=R tan(i) sin(phi-phi_lon). This is a flexible template, not a direct re-fit.
    """
    R=np.asarray(R_kpc, dtype=float); phi=np.asarray(phi_rad, dtype=float)
    inc=np.zeros_like(R); m=R>R0
    inc[m]=np.deg2rad(incl_slope_deg_per_kpc*(R[m]-R0))
    phi_lon=np.deg2rad(lon0_deg + lon_slope_deg_per_kpc*np.maximum(R-R0,0))
    return R*np.tan(inc)*np.sin(phi-phi_lon)


def hi_fourier_m12(R_kpc, phi_rad, Rw_kpc=8.4, A1_12=0.45, A2_12=0.18,
                   beta1=1.4, beta2=1.2, phi1_deg=-2.0, phi2_deg=45.0):
    """Phenomenological HI-like Fourier warp with m=1 and m=2 components."""
    R=np.asarray(R_kpc, dtype=float); phi=np.asarray(phi_rad, dtype=float)
    x=np.maximum(R-Rw_kpc,0)/max(12.0-Rw_kpc,1e-6)
    A1=A1_12*x**beta1
    A2=A2_12*x**beta2
    return A1*np.sin(phi-np.deg2rad(phi1_deg)) + A2*np.sin(2*(phi-np.deg2rad(phi2_deg)))


WARP_REGISTRY={
    'uppal2024_old_rc': uppal2024_old_rc,
    'lopez_corredoira2002_old_stellar': lopez_corredoira2002_old_stellar,
    'chen2019_cepheid': chen2019_cepheid,
    'zhou2025_cepheid_time_dependent': zhou2025_cepheid_time_dependent,
    'dehnen2023_twisted_cepheid': dehnen2023_twisted_cepheid,
    'hi_fourier_m12': hi_fourier_m12,
}

FLARE_REGISTRY={
    'uppal2024_polynomial': uppal2024_flare_polynomial,
}


def expected_peak_node_longitudes(model_name='uppal2024_old_rc', R_grid=None, sun_position_kpc=None):
    """Approximate expected sky longitudes of warp extrema and nodes.

    We find extrema of the model in phi at representative outer radii and project to heliocentric Galactic longitude.
    Returns a dict with peak_l_deg, trough_l_deg, node_l_deg.
    """
    if R_grid is None: R_grid=np.array([10.,12.,14.,16.])
    sun_x, sun_y, _ = normalise_sun_position(sun_position_kpc)
    phis=np.linspace(0,2*np.pi,1440,endpoint=False)
    func=WARP_REGISTRY.get(model_name, uppal2024_old_rc)
    peak=[]; trough=[]; nodes=[]
    for R in R_grid:
        z=func(np.full_like(phis,R), phis)
        for phi in [phis[np.nanargmax(z)], phis[np.nanargmin(z)]]:
            x=R*np.cos(phi); y=R*np.sin(phi)
            l=np.degrees(np.arctan2(y-sun_y, x-sun_x))%360
            (peak if z[np.argmin(np.abs(phis-phi))]>0 else trough).append(l)
        # nodes: find closest to zero near sign changes
        s=np.signbit(z)
        idx=np.where(s[:-1]!=s[1:])[0]
        for ii in idx[:2]:
            phi=phis[ii]
            x=R*np.cos(phi); y=R*np.sin(phi)
            nodes.append(np.degrees(np.arctan2(y-sun_y, x-sun_x))%360)
    def circmean(deg):
        if len(deg)==0: return []
        arr=np.radians(deg)
        return [float(np.degrees(np.angle(np.mean(np.exp(1j*arr))))%360)]
    return {'peak_l_deg': circmean(peak), 'trough_l_deg': circmean(trough), 'node_l_deg': sorted([float(x) for x in nodes])[:4]}
