from __future__ import annotations
import numpy as np

R_EQ_TO_GAL=np.array([[-0.0548755604,-0.8734370902,-0.4838350155],
                      [ 0.4941094279,-0.4448296300, 0.7469822445],
                      [-0.8676661490,-0.1980763734, 0.4559837762]])
R_GAL_TO_EQ=R_EQ_TO_GAL.T
EPS_J2000=np.deg2rad(23.439291111)

DEFAULT_SUN_POSITION_KPC = np.array([-8.178, 0.0, 0.025], dtype=float)


def normalise_sun_position(sun_position_kpc=None):
    """Return a validated Galactocentric Cartesian Sun position.

    Configurations must provide all three Cartesian coordinates explicitly.
    """
    if sun_position_kpc is None:
        return DEFAULT_SUN_POSITION_KPC.copy()
    arr = np.asarray(sun_position_kpc, dtype=float)
    if arr.ndim == 0:
        raise ValueError("sun_position_kpc must be a three-component Cartesian vector, not a scalar radius.")
    arr = np.ravel(arr)
    if arr.size != 3 or not np.all(np.isfinite(arr)):
        raise ValueError("sun_position_kpc must contain three finite Cartesian coordinates.")
    return arr.astype(float, copy=True)


def sun_position_from_config(cfg):
    sm = (cfg or {}).get("spatial_model", {}) or {}
    if "sun_position_kpc" in sm:
        return normalise_sun_position(sm["sun_position_kpc"])
    return DEFAULT_SUN_POSITION_KPC.copy()


def cart_to_cyl(X,Y,Z):
    R=np.sqrt(X*X+Y*Y); phi=np.mod(np.arctan2(Y,X),2*np.pi); return R,phi,Z


def cyl_to_cart(R,phi,Z):
    return R*np.cos(phi), R*np.sin(phi), Z


def galactocentric_to_heliocentric(X,Y,Z,sun_position_kpc=None):
    xs, ys, zs = normalise_sun_position(sun_position_kpc)
    dx=np.asarray(X)-xs; dy=np.asarray(Y)-ys; dz=np.asarray(Z)-zs
    D=np.sqrt(dx*dx+dy*dy+dz*dz)
    l=np.mod(np.arctan2(dy,dx),2*np.pi)
    b=np.arcsin(np.clip(dz/np.maximum(D,1e-30),-1,1))
    return D,l,b


def heliocentric_galactic_to_galactocentric(D,l,b,sun_position_kpc=None):
    xs, ys, zs = normalise_sun_position(sun_position_kpc)
    D=np.asarray(D); l=np.asarray(l); b=np.asarray(b)
    dx=D*np.cos(b)*np.cos(l); dy=D*np.cos(b)*np.sin(l); dz=D*np.sin(b)
    X=xs+dx; Y=ys+dy; Z=zs+dz
    R,phi,Z=cart_to_cyl(X,Y,Z)
    return R,phi,Z,X,Y


def _scalar_if_scalar(x, scalar_input):
    x=np.asarray(x)
    return float(np.ravel(x)[0]) if scalar_input else x


def galactic_to_ecliptic(l,b):
    scalar=np.ndim(l)==0 and np.ndim(b)==0
    l=np.asarray(l,dtype=float); b=np.asarray(b,dtype=float)
    cg=np.cos(b); vec_gal=np.stack([cg*np.cos(l), cg*np.sin(l), np.sin(b)],axis=0)
    vec_eq=R_GAL_TO_EQ @ vec_gal.reshape(3,-1)
    xeq,yeq,zeq=vec_eq
    xecl=xeq
    yecl=np.cos(EPS_J2000)*yeq + np.sin(EPS_J2000)*zeq
    zecl=-np.sin(EPS_J2000)*yeq + np.cos(EPS_J2000)*zeq
    theta=np.arccos(np.clip(zecl,-1,1)).reshape(np.shape(l))
    phi=np.mod(np.arctan2(yecl,xecl),2*np.pi).reshape(np.shape(l))
    return _scalar_if_scalar(theta,scalar), _scalar_if_scalar(phi,scalar)


def ecliptic_to_galactic(theta,phi):
    scalar=np.ndim(theta)==0 and np.ndim(phi)==0
    theta=np.asarray(theta,dtype=float); phi=np.asarray(phi,dtype=float)
    xecl=np.sin(theta)*np.cos(phi); yecl=np.sin(theta)*np.sin(phi); zecl=np.cos(theta)
    xeq=xecl
    yeq=np.cos(EPS_J2000)*yecl - np.sin(EPS_J2000)*zecl
    zeq=np.sin(EPS_J2000)*yecl + np.cos(EPS_J2000)*zecl
    vec_eq=np.stack([xeq,yeq,zeq],axis=0)
    vec_gal=R_EQ_TO_GAL @ vec_eq.reshape(3,-1)
    xg,yg,zg=vec_gal
    l=np.mod(np.arctan2(yg,xg),2*np.pi).reshape(np.shape(theta))
    b=np.arcsin(np.clip(zg,-1,1)).reshape(np.shape(theta))
    return _scalar_if_scalar(l,scalar), _scalar_if_scalar(b,scalar)


def heliocentric_ecliptic_to_galactocentric(D,theta,phi_ecl,sun_position_kpc=None):
    l,b=ecliptic_to_galactic(theta,phi_ecl)
    return heliocentric_galactic_to_galactocentric(D,l,b,sun_position_kpc)


def jacobian_galcoords_wrt_obs(distance_kpc,theta,phi_ecl,sun_position_kpc=None,eps=(1e-5,1e-5,1e-5)):
    sun_position_kpc = normalise_sun_position(sun_position_kpc)
    base=np.array([np.log(distance_kpc),theta,phi_ecl],dtype=float)
    def fun(p):
        R,phig,Z,X,Y=heliocentric_ecliptic_to_galactocentric(float(np.exp(p[0])),float(p[1]),float(p[2]),sun_position_kpc)
        return np.array([np.ravel(R)[0],np.ravel(phig)[0],np.ravel(Z)[0],np.ravel(X)[0],np.ravel(Y)[0]],dtype=float)
    J=np.zeros((5,3))
    for j,h in enumerate(eps):
        dp=np.zeros(3); dp[j]=h
        fp=fun(base+dp); fm=fun(base-dp)
        d=fp-fm
        # Galactocentric azimuth is periodic regardless of which observed
        # coordinate was perturbed.  Without this wrap, sources near the
        # 0/2pi branch acquire a spurious ~2pi/(2h) derivative.
        d[1]=np.angle(np.exp(1j*fp[1])/np.exp(1j*fm[1]))
        J[:,j]=d/(2*h)
    return J
