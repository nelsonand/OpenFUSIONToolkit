#------------------------------------------------------------------------------
# Flexible Unstructured Simulation Infrastructure with Open Numerics (Open FUSION Toolkit)
#
# SPDX-License-Identifier: LGPL-3.0-only
#------------------------------------------------------------------------------
# TokaMaker tests: multistep() solves several equilibria as solve() does one, its sessions end when the inputs their
# solvers were set up from change, and the model can be reset during a session
import pytest
import numpy as np
from tokamaker_testing import mp_run, create_ITER_mesh, setup_ITER_gs, set_ITER_constraints, ITER_isoflux_pts, ITER_x_point
from OpenFUSIONToolkit import OFT_env
from OpenFUSIONToolkit.TokaMaker import TokaMaker
from OpenFUSIONToolkit.TokaMaker.meshing import load_gs_mesh
from OpenFUSIONToolkit.TokaMaker.util import create_power_flux_fun
from OpenFUSIONToolkit._interface import oftpy_dump_cov

# Steps per session: the ITER case does not converge in this many steps from init_psi()
MAXITS = 3


def init_ITER_psi(mygs):
    mygs.init_psi(6.3,0.5,2.0,1.4,0.0)


def run_steps(mygs,nsteps):
    '''Call `multistep()` `nsteps` times, returning the error message of each call (`None` if no error)'''
    errors = []
    for _ in range(nsteps):
        try:
            mygs.multistep()
            errors.append(None)
        except ValueError as e:
            errors.append(str(e))
    return errors


def run_session_case(mp_q):
    create_ITER_mesh(1.0)
    mygs = setup_ITER_gs(OFT_env(nthreads=-1),2,maxits=MAXITS)
    set_ITER_constraints(mygs)
    results = {}
    # Each new session starts its step count again, so MAXITS more steps are allowed
    init_ITER_psi(mygs)
    run_steps(mygs,MAXITS-1)
    init_ITER_psi(mygs)
    results['init_psi'] = run_steps(mygs,MAXITS)
    init_ITER_psi(mygs)
    run_steps(mygs,MAXITS-1)
    mygs.replace_eq(source_eq=mygs.copy_eq())
    results['replace_eq'] = run_steps(mygs,MAXITS)
    # The solver allocates its time-dependent terms at setup
    init_ITER_psi(mygs)
    run_steps(mygs,1)
    mygs.set_psi_dt(mygs.get_psi(False),1.E-3)
    results['set_psi_dt'] = run_steps(mygs,1)
    mygs.set_psi_dt(mygs.get_psi(False),-1.0)
    # The solvers refer to the equilibria that reset() frees
    init_ITER_psi(mygs)
    run_steps(mygs,1)
    mygs.reset()
    results['reset'] = True
    mp_q.put(results)
    oftpy_dump_cov()


@pytest.mark.coverage
def test_multistep_sessions():
    '''A new session starts when an equilibrium is initialized or replaced or the time step changes, and reset()
    works during a session'''
    results = mp_run(run_session_case,(),timeout=180)
    assert results is not None, "FAILED: process died!"
    for name in ('init_psi','replace_eq','set_psi_dt'):
        assert results[name] == [None]*len(results[name]), name
    assert results['reset']


def run_before_setup_case(mp_q):
    create_ITER_mesh(1.0)
    mygs = TokaMaker(OFT_env(nthreads=-1))
    mesh_pts,mesh_lc,mesh_reg,coil_dict,cond_dict = load_gs_mesh('ITER_mesh.h5')
    mygs.setup_mesh(mesh_pts,mesh_lc,mesh_reg)
    mygs.setup_regions(cond_dict=cond_dict,coil_dict=coil_dict)
    errors = {}
    for name, call in (('solve',mygs.solve),('multistep',mygs.multistep)):
        try:
            call()
            errors[name] = None
        except ValueError as e:
            errors[name] = str(e)
    mp_q.put(errors)
    oftpy_dump_cov()


@pytest.mark.coverage
def test_solve_before_setup():
    '''Solving before the solver is set up raises an error'''
    errors = mp_run(run_before_setup_case,(),timeout=120)
    assert errors is not None, "FAILED: process died!"
    for name, error in errors.items():
        assert (error is not None) and ('Equilibrium object not allocated' in error), name


def set_eq_constraints(mygs,Ip_target,grad_wt_lim,eq_idx):
    '''Profiles, targets and shape constraints of `solve_ITER_eq` and `set_ITER_constraints` for one equilibrium'''
    mygs.set_profiles(ffp_prof=create_power_flux_fun(40,1.5,2.0),pp_prof=create_power_flux_fun(40,4.0,1.0),eq_idx=eq_idx)
    mygs.set_targets(Ip=Ip_target,pax=6.2E5,eq_idx=eq_idx)
    mygs.set_isoflux_constraints(np.vstack((ITER_isoflux_pts,ITER_x_point)),grad_wt_lim=grad_wt_lim,eq_idx=eq_idx)
    mygs.set_saddle_constraints(ITER_x_point,eq_idx=eq_idx)
    reg_terms = [mygs.coil_reg_term({name: 1.0},target=0.0,weight=(2.E-2 if name.startswith('CS1') else 1.E-2))
                 for name in mygs.coil_sets]
    reg_terms.append(mygs.coil_reg_term({'#VSC': 1.0},target=0.0,weight=1.E2))
    mygs.set_coil_reg(reg_terms=reg_terms,eq_idx=eq_idx)


def eq_state(mygs,eq_idx):
    '''Normalized flux, O-point and coil currents of one equilibrium'''
    coils, _ = mygs.get_coil_currents(eq_idx=eq_idx)
    return {
        'psi': mygs.get_psi(eq_idx=eq_idx),
        'o_point': mygs.copy_eq(eq_idx=eq_idx).o_point,
        'coils': np.array([coils[name] for name in sorted(coils)]),
    }


def get_error_type(fun):
    try:
        fun()
    except Exception as e:
        return type(e).__name__
    return None


def run_multi_eq_case(mp_q):
    create_ITER_mesh(1.0)
    myOFT = OFT_env(nthreads=-1)
    mygs = TokaMaker(myOFT,n_eq=2)
    mesh_pts,mesh_lc,mesh_reg,coil_dict,cond_dict = load_gs_mesh('ITER_mesh.h5')
    mygs.setup_model(mesh_pts,mesh_lc,reg=mesh_reg,cond_dict=cond_dict,coil_dict=coil_dict,order=2,F0=5.3*6.2)
    mygs.set_coil_vsc({'VS': 1.0})
    mygs.set_coil_bounds({key: [-50.E6, 50.E6] for key in mygs.coil_sets})
    # Different current targets, and an isoflux weight limit that applies to one equilibrium only
    cases = ((15.6E6,10.0),(12.0E6,-1.0))
    # Reference: each case solved alone in the first equilibrium
    reference = []
    for Ip_target, grad_wt_lim in cases:
        set_eq_constraints(mygs,Ip_target,grad_wt_lim,0)
        init_ITER_psi(mygs)
        mygs.solve()
        reference.append(eq_state(mygs,0))
    # Both cases solved together
    for eq_idx, (Ip_target, grad_wt_lim) in enumerate(cases):
        set_eq_constraints(mygs,Ip_target,grad_wt_lim,eq_idx)
        mygs.init_psi(6.3,0.5,2.0,1.4,0.0,eq_idx=eq_idx)
    nsteps = 0
    converged = False
    while (not converged) and (nsteps < mygs.settings.maxits):
        converged = mygs.multistep()
        nsteps += 1
    multi = [eq_state(mygs,eq_idx) for eq_idx in range(2)]
    errors = {
        'set_targets_negative': get_error_type(lambda: mygs.set_targets(Ip=1.E6,eq_idx=-1)),
        'init_psi_too_large': get_error_type(lambda: mygs.init_psi(6.3,0.5,2.0,1.4,0.0,eq_idx=2)),
        'set_coil_currents_too_large': get_error_type(lambda: mygs.set_coil_currents({},eq_idx=2)),
        'n_eq_zero': get_error_type(lambda: TokaMaker(myOFT,n_eq=0)),
    }
    mp_q.put({'converged': converged, 'nsteps': nsteps, 'reference': reference, 'multi': multi, 'errors': errors})
    oftpy_dump_cov()


@pytest.mark.coverage
def test_multistep_multiple_equilibria():
    '''Two equilibria with different targets and constraints solved by multistep() match each solved alone by
    solve(), and an out-of-range eq_idx or n_eq raises an error'''
    results = mp_run(run_multi_eq_case,(),timeout=300)
    assert results is not None, "FAILED: process died!"
    assert results['converged'], results['nsteps']
    # An equilibrium that converges before the other takes extra steps, so the match is to about the solver tolerance
    for eq_idx, (multi, reference) in enumerate(zip(results['multi'],results['reference'])):
        assert np.allclose(multi['psi'],reference['psi'],rtol=0.0,atol=1.E-5), eq_idx
        assert np.allclose(multi['o_point'],reference['o_point'],rtol=0.0,atol=1.E-5), eq_idx
        assert np.allclose(multi['coils'],reference['coils'],rtol=0.0,atol=1.E-5*np.abs(reference['coils']).max()), eq_idx
    # The cases differ, so matching the reference is not trivial
    assert not np.allclose(results['reference'][0]['coils'],results['reference'][1]['coils'],rtol=1.E-2)
    expected = {'set_targets_negative': 'IndexError', 'init_psi_too_large': 'IndexError',
                'set_coil_currents_too_large': 'IndexError', 'n_eq_zero': 'ValueError'}
    assert results['errors'] == expected
