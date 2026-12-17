"""Three-dimensional Boussinesq reference for a finite-span laboratory line plume."""
from dataclasses import dataclass

import numpy as np
from scipy.fft import dct, dst, idct, idst


@dataclass(frozen=True)
class VolumePlumeResult:
    x_m: np.ndarray
    y_m: np.ndarray
    z_m: np.ndarray
    mean_u_m_s: np.ndarray
    mean_v_m_s: np.ndarray
    mean_w_m_s: np.ndarray
    mean_buoyancy_m_s2: np.ndarray
    variance_w_m2_s2: np.ndarray
    covariance_uw_m2_s2: np.ndarray
    budget_buoyancy: tuple
    max_divergence_s: float
    steps: int
    max_eddy_viscosity_m2_s: float


def _cut(a, axis, start, stop=None):
    sections = [slice(None)]*a.ndim
    sections[axis] = slice(start, stop)
    return a[tuple(sections)]


def _pad_faces(a, axis, no_slip_low=False, no_slip_high=False):
    low, high = _cut(a,axis,0,1), _cut(a,axis,-1)
    return np.concatenate((-low if no_slip_low else low, a, -high if no_slip_high else high),axis=axis)


def _average(a, axis):
    return .5*(_cut(a,axis,0,-1)+_cut(a,axis,1))


def volume_pressure_projection(shape, width, *, wall):
    """MAC projection, using the eigenmodes for each physical boundary."""
    nz, ny, nx = shape
    modes = (np.arange(nz)+.5, np.arange(ny), np.arange(nx)+(.5 if wall else 1.))
    eigen = tuple(4.*np.sin(np.pi*k/(2.*n))**2/width**2 for k,n in zip(modes,shape,strict=True))
    denominator = eigen[0][:,None,None]+eigen[1][None,:,None]+eigen[2][None,None,:]
    xtransform, xinverse, xtype = (dct,idct,4) if wall else (dst,idst,2)

    def project(velocities):
        w,v,u = velocities
        divergence = (np.diff(w,axis=0)+np.diff(v,axis=1)+np.diff(u,axis=2))/width
        rhs = xtransform(dct(dct(-divergence,type=4,axis=0,norm="ortho"),
                             type=2,axis=1,norm="ortho"),type=xtype,axis=2,norm="ortho")
        psi = idct(idct(xinverse(rhs/denominator,type=xtype,axis=2,norm="ortho"),
                        type=2,axis=1,norm="ortho"),type=4,axis=0,norm="ortho")
        w[1:-1] -= np.diff(psi,axis=0)/width
        v[:,1:-1] -= np.diff(psi,axis=1)/width
        u[:,:,1:-1] -= np.diff(psi,axis=2)/width
        w[-1] += 2.*psi[-1]/width
        u[:,:,-1] += 2.*psi[:,:,-1]/width
        if not wall:
            u[:,:,0] -= 2.*psi[:,:,0]/width
        residual = (np.diff(w,axis=0)+np.diff(v,axis=1)+np.diff(u,axis=2))/width
        return float(abs(residual).max())

    return project


def _damp_wall_viscosity(viscosity, velocities, dx, low, high, molecular_nu):
    """Apply a first-off-wall Van Driest factor using resolved wall shear."""
    factor = np.ones_like(viscosity)
    for axis in range(3):
        for solid, start, stop in ((low[axis], 0, 1), (high[axis], -1, None)):
            if not solid:
                continue
            tangential = sum(_average(_cut(field, axis, start, stop), component)**2
                             for component, field in enumerate(velocities) if component != axis)
            speed = np.sqrt(tangential)
            friction = np.sqrt(molecular_nu * 2. * speed / dx)
            damp = -np.expm1(-.5 * dx * friction / (26. * molecular_nu))
            layer = _cut(factor, axis, start, stop)
            np.minimum(layer, damp*damp, out=layer)
    return viscosity * factor


def _eddy_stress(velocities, dx, cs, low, high, wall_damping=False):
    """Return eddy viscosity and the full symmetric stress divergence."""
    normal = [np.diff(v,axis=i)/dx for i,v in enumerate(velocities)]
    norm = 2.*sum(g*g for g in normal)
    shear = {}
    for i,j in ((0,1),(0,2),(1,2)):
        sij = .5*(np.diff(_pad_faces(velocities[i],j,low[j],high[j]),axis=j)
                  +np.diff(_pad_faces(velocities[j],i,low[i],high[i]),axis=i))/dx
        shear[i,j] = sij
        norm += 4.*_average(_average(sij*sij,i),j)
    viscosity = (cs*dx)**2*np.sqrt(norm)
    if wall_damping:
        viscosity = _damp_wall_viscosity(viscosity, velocities, dx, low, high, 1e-6)
    terms = [2.*np.diff(viscosity*g,axis=i)/dx for i,g in enumerate(normal)]
    for (i,j),sij in shear.items():
        at_edge = _average(_pad_faces(_average(_pad_faces(viscosity,i),i),j),j)
        stress = 2.*at_edge*sij
        terms[i] += np.diff(_cut(stress,i,1,-1),axis=j)/dx
        terms[j] += np.diff(_cut(stress,j,1,-1),axis=i)/dx
    return viscosity, terms


def _provisional_velocity(velocities,b,dt,dx,nu,extra,low,high,inlet_acceleration,wall,reconstruct):
    additions=[]
    for i, field in enumerate(velocities):
        core = _cut(field,i,1,-1)
        acceleration=np.zeros_like(core)
        for j, other in enumerate(velocities):
            if i==j:
                lower,upper=_cut(field,j,0,-2),_cut(field,j,2)
                advect=core
            else:
                padded=_pad_faces(core,j,low[j],high[j])
                lower,upper=_cut(padded,j,0,-2),_cut(padded,j,2)
                advect=_average(_average(other,j),i)
            backward, forward = core-lower, upper-core
            if reconstruct:
                # Minmod reconstruction changes momentum transport only.
                # Boundary-face slopes remain zero.
                slope = np.where(backward*forward>0.,
                                 np.sign(backward)*np.minimum(abs(backward),abs(forward)),0.)
                padding = [(1,1) if axis==j else (0,0) for axis in range(3)]
                sl = np.pad(slope,padding)
                backward += .5*(slope-_cut(sl,j,0,-2))
                forward += .5*(slope-_cut(sl,j,2))
            acceleration -= (np.maximum(advect,0.)*backward+np.minimum(advect,0.)*forward)/dx
            acceleration += nu*(lower+upper-2.*core)/dx**2
        if extra is not None:
            acceleration += extra[i]
        if i==0:
            acceleration += _average(b,0)
            acceleration[0] += inlet_acceleration
        additions.append(acceleration)
    for i, (field, acceleration) in enumerate(zip(velocities,additions,strict=True)):
        _cut(field,i,1,-1)[...] += dt*acceleration
    w,_,u=velocities
    w[-1]=w[-2]
    u[:,:,-1]=u[:,:,-2]
    if not wall:
        u[:,:,0]=u[:,:,1]


def _advance_scalar(b, velocities, inlet_b, dx, dt, diffusivity, eddy):
    divergence=np.zeros_like(b)
    incoming=outgoing=0.
    for i,speed in enumerate(velocities):
        padded=np.pad(b,[(1,1) if k==i else (0,0) for k in range(3)])
        if i==0:
            padded[0]=inlet_b
        flux=np.where(speed>=0.,_cut(padded,i,0,-1),_cut(padded,i,1))*speed
        coefficient=diffusivity if eddy is None else diffusivity+_average(eddy,i)/.7
        _cut(flux,i,1,-1)[...] -= coefficient*np.diff(b,axis=i)/dx
        divergence+=np.diff(flux,axis=i)/dx
        left,right=float(_cut(flux,i,0,1).sum()),float(_cut(flux,i,-1).sum())
        if i==0:
            incoming+=left
        else:
            outgoing-=left
        outgoing+=right
    return b-dt*divergence,incoming*dt*dx**2,outgoing*dt*dx**2


def run_volume_line_plume(*, width, domain_x_m, domain_y_m, domain_z_m, source_width_m,
                          volume_flux_m2_s, source_buoyancy_m_s2, wall, span_no_slip,
                          duration_s, average_start_s, smagorinsky=0.,
                          preserve_inlet_momentum=False, wall_damping=False,
                          inlet_disturbance_fraction=0., reconstruct_momentum=False, progress=None):
    """Advance the three native momentum components and a conserved buoyancy scalar."""
    sizes=np.asarray((domain_z_m,domain_y_m,domain_x_m))
    dimensions=(width,*sizes,source_width_m,duration_s)
    other=(volume_flux_m2_s,source_buoyancy_m_s2,average_start_s,smagorinsky,inlet_disturbance_fraction)
    if (not np.isfinite((*dimensions,*other)).all() or min(dimensions)<=0. or min(other)<0.
            or average_start_s>=duration_s or source_width_m>domain_x_m or inlet_disturbance_fraction>=1.):
        raise ValueError("Invalid line plume setup")
    shape=tuple(np.rint(sizes/width).astype(int))
    if min(shape)<2 or not np.allclose(np.asarray(shape)*width,sizes,rtol=0.,atol=1e-10):
        raise ValueError("The domain must consist of whole cells")
    coordinates=tuple((np.arange(n)+.5)*width for n in shape)
    velocities=tuple(np.zeros(tuple(n+int(i==j) for j,n in enumerate(shape))) for i in range(3))
    edges=np.arange(shape[2]+1)*width
    left=0. if wall else (domain_x_m-source_width_m)/2.
    aperture=np.maximum(0.,np.minimum(edges[1:],left+source_width_m)-np.maximum(edges[:-1],left))
    inlet_speed=volume_flux_m2_s/source_width_m
    inlet=inlet_speed*aperture/width
    velocities[0][0]=inlet
    acceleration=(inlet*(inlet_speed-inlet)/width if preserve_inlet_momentum else np.zeros_like(inlet))
    wave = np.sin(2.*np.pi*coordinates[1]/domain_y_m)
    wave -= wave.mean()
    low=(True,span_no_slip,wall)
    high=(False,span_no_slip,False)
    project=volume_pressure_projection(shape,width,wall=wall)
    residual=project(velocities)
    b=np.zeros(shape)
    accumulators=[np.zeros(shape) for _ in range(6)]
    elapsed=injected=exited=peak_eddy=0.
    steps=0
    next_report=10.
    while elapsed<duration_s:
        eddy,stress=_eddy_stress(velocities,width,smagorinsky,low,high,wall_damping) if smagorinsky else (None,None)
        eddy_max=float(eddy.max()) if eddy is not None else 0.
        peak_eddy=max(peak_eddy,eddy_max)
        rate=sum(float(abs(u).max()) for u in velocities)/width + 6.*(1e-6+eddy_max/.7)/width**2
        end=min(duration_s,elapsed+(min(.025,.4/rate) if rate else .025))
        dt=end-elapsed
        _provisional_velocity(velocities,b,dt,width,1e-6,stress,low,high,acceleration,wall,reconstruct_momentum)
        if inlet_disturbance_fraction and inlet_speed:
            weights = 1.+inlet_disturbance_fraction*wave*np.sin(2.*np.pi*inlet_speed*end/domain_y_m)
            velocities[0][0] = weights[:,None]*inlet
            if preserve_inlet_momentum:
                acceleration = weights[:,None]**2*(inlet*(inlet_speed-inlet)/width)
        residual=max(project(velocities),residual)
        b,entered,lost=_advance_scalar(b,velocities,source_buoyancy_m_s2,width,dt,1.e-9,eddy)
        if not np.isfinite(b).all() or b.min()<-1e-10:
            raise RuntimeError("Unstable buoyancy step")
        injected+=entered
        exited+=lost
        weight=end-max(average_start_s,elapsed)
        if weight>0.:
            w,v,u=tuple(_average(field,i) for i,field in enumerate(velocities))
            for mean,instant in zip(accumulators,(u,v,w,b,w*w,u*w),strict=True):
                mean+=weight*instant
        elapsed=end
        steps+=1
        if progress is not None and elapsed>=next_report:
            progress(elapsed,steps)
            next_report+=10.
    u,v,w,mean_b,w2,uw=[total/(duration_s-average_start_s) for total in accumulators]
    z,y,x=coordinates
    return VolumePlumeResult(x,y,z,u,v,w,mean_b,np.maximum(w2-w*w,0.),uw-u*w,
                             (injected,exited,float(b.sum()*width**3)),residual,steps,peak_eddy)

