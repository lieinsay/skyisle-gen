"""源曲面的接边、有限覆土、源站位和水位切面的几何回归。"""
import numpy as np
import pytest
from skyisle_gen import _core


def bed(height,cover):
    shape=(8,8)
    initial=dict(height=np.full(shape,100.),island_id=np.zeros(shape,dtype=np.int16),
                 strat_top=np.full(shape,200.),skel_top=np.zeros(shape),loose0_m=np.ones(shape),
                 runoff_mm=np.full(shape,400.),rain_mm=np.full(shape,1000.),pet_mm=np.full(shape,500.),bfi=np.full(shape,.3))
    layer=dict(t_cap=0.,t_sed=0.,t_gab=1000.,bed_lime=100.,bed_marl=100.,bed_phase=0.,scale=1.,exhume=0.)
    m=_core.local_mesh_create(initial,dict(levels=np.full((7,7),2,dtype=np.uint8)),layer,0,2,dict(res_m=10.,x0_km=0.,y0_km=0.))
    s=m.state();n=s['nodes'];x,z=n[:,0],n[:,1]
    n[:,3]=cover(x,z);n[:,2]=height(x,z)-n[:,3]
    return _core.local_mesh_restore(s)


def test_plane_and_exposed_rock_crease_are_exact():
    for height,cover in [(lambda x,z:110.+.1*x-.2*z,lambda x,z:np.ones_like(x)),
                         (lambda x,z:110.+np.abs(x-35.)+.07*z,lambda x,z:np.zeros_like(x))]:
        m=bed(height,cover);study=_core.TerrainStudy(m)
        q=study.map([0.,0.,80.,80.],False,110.)
        assert q['max_change']<1e-10
        np.testing.assert_allclose(q['reference_slice'],q['trial_slice'],atol=1e-9)
        samples=study.points([[27.1,36.4],[42.,38.],[-100.,-100.]])
        assert samples[-1,0]==-1
        np.testing.assert_allclose(samples[:2,1],samples[:2,2],atol=1e-10)


def test_conservative_patch_agrees_with_probe_shares_edges_and_preserves_grade():
    m=bed(lambda x,z:100.+.002*x*x+.08*z+.3*np.sin(z/7),lambda x,z:.08+.5*np.sin(x/6)**2)
    study=_core.TerrainStudy(m)
    q=study.map([0.,0.,80.,80.],False,104.)
    v=q['vertices'].astype(float);t=q['triangles']
    assert q['max_change']>.001 and q['max_volume_error']<1e-9
    assert np.min(v[:,2]+v[:,3]-v[:,4])>=-1e-5
    source=m.view_mesh()['xyz']
    np.testing.assert_allclose(study.points(source[:,[0,2]].tolist())[:,2],source[:,1],atol=1e-10,rtol=0.)
    # Shared XY must agree independently of which parent emitted the sample.
    order=np.lexsort((v[:,1],v[:,0]))
    equal=np.all(np.diff(v[order,:2],axis=0)==0,axis=1)
    assert np.max(np.abs(np.diff(v[order,3])[equal]))<1e-7
    delta1=v[t[:,1]]-v[t[:,0]];delta2=v[t[:,2]]-v[t[:,0]]
    matrices=np.stack((delta1[:,:2],delta2[:,:2]),axis=1)
    rises=np.stack((delta1[:,2:4],delta2[:,2:4]),axis=1)
    gradients=np.linalg.solve(matrices,rises)
    before=gradients[:,:,0]; after=before+gradients[:,:,1]
    assert np.all(np.sum(before*after,axis=1)>=-1e-6)
    native=v.reshape(-1,28,v.shape[1])
    idx=lambda i,j:j*7-j*(j-1)//2+i
    for chain in ([idx(i,0) for i in range(7)], [idx(0,i) for i in range(7)], [idx(6-i,i) for i in range(7)]):
        grade=np.diff(native[:,chain,2],axis=1);changed=grade+np.diff(native[:,chain,3],axis=1)
        assert np.all(np.sign(grade[np.abs(grade)>1e-5])*changed[np.abs(grade)>1e-5]>=-1e-5)
    o=study.center;cent=v[t[::113]].mean(axis=1)
    probes=study.points((cent[:,:2]+[o[0],o[2]]).tolist())
    np.testing.assert_allclose(probes[:,8],cent[:,3],atol=1e-7)
    np.testing.assert_allclose(probes[:,2],o[1]+cent[:,2]+cent[:,3],atol=2e-6,rtol=0.)
    assert study.map([-100.,-100.,-80.,-80.],False,0.)['parents']==0


def test_registered_profiles_bind_to_real_edges_and_cannot_spend_bedrock():
    m=bed(lambda x,z:100.+.08*x+.01*z,lambda x,z:np.zeros_like(x))
    u,v=m.state()['edges'][0].tolist()
    trial=_core.TerrainStudy(m,[[u,v]],[[100.,130.,101.,3.]])
    assert list(trial.observation_counts)==[1,0,0]
    assert trial.map([0.,0.,80.,80.],False,105.)['max_change']==0.
    with pytest.raises(ValueError):
        _core.TerrainStudy(m,[[u,v],[v,u]],[[100.,102.,103.,2.]]*2)
    with pytest.raises(ValueError):
        _core.TerrainStudy(m,[[u,v]],[[100.,np.nan,103.,2.]])


def test_independent_midpoint_changes_soft_geometry_and_stays_shared():
    m=bed(lambda x,z:100.+.18*x+.09*z,lambda x,z:np.full_like(x,2.))
    state=m.state();xy=state['nodes'][:,:2];edges=state['edges']
    edge=edges[np.argmin(np.linalg.norm(xy[edges].mean(axis=1)-[36.,37.],axis=1))]
    base=state['nodes'][edge,2:4].sum(axis=1)
    measured=np.mean(base)+.002
    trial=_core.TerrainStudy(m,[edge.tolist()],[[base[0],measured,base[1],2.]])
    mid=xy[edge].mean(axis=0)
    q=trial.points([mid.tolist()])[0]
    assert q[2]==pytest.approx(measured,abs=1e-9)
    assert list(trial.observation_counts)==[1,1,1]
    # A registered bend on a planar slope cannot establish a bend on its
    # other edges. Their endpoint slopes must be independent of this survey.
    adjacent=edges[np.isin(edges,edge).sum(axis=1)==1]
    other=trial.points(xy[adjacent].mean(axis=1).tolist())
    np.testing.assert_allclose(other[:,8],0.,atol=1e-10)
    out=trial.map([30.,30.,43.,43.],False,108.)
    assert out['max_volume_error']<1e-10 and out['max_change']>=.0019


def test_unlocated_soil_outcrop_contact_keeps_its_source_profile():
    m=bed(lambda x,z:100.+.004*x*x+.11*z, lambda x,z:np.where(x<35.,0.,3.))
    state=m.state();nodes=state['nodes'];edges=state['edges']
    mixed=(nodes[edges[:,0],3]>0)!=(nodes[edges[:,1],3]>0)
    contact=nodes[edges[mixed],:2]
    assert len(contact)>0
    along=np.linspace(0.,1.,7)[None,:,None]
    coords=contact[:,0,None,:]+along*(contact[:,1,None,:]-contact[:,0,None,:])
    study=_core.TerrainStudy(m)
    np.testing.assert_allclose(study.points(coords.reshape(-1,2).tolist())[:,8],0.,atol=1e-10)
    assert study.map([40.,20.,55.,40.],False,110.)['max_change']>.001


def test_agreeing_parallel_profiles_support_a_bracketed_missing_bend():
    m=bed(lambda x,z:100.+.002*x*x+.25*x+.15*z,lambda x,z:np.full_like(x,5.))
    state=m.state();nodes=state['nodes'];edges=state['edges']
    xy=nodes[edges,:2];mid=xy.mean(axis=1)
    horizontal=np.isclose(xy[:,0,1],xy[:,1,1])
    target=np.flatnonzero(horizontal)[np.argmin(np.linalg.norm(mid[horizontal]-[35.,35.],axis=1))]
    row=np.flatnonzero(horizontal&np.isclose(mid[:,1],mid[target,1]))
    row=row[np.argsort(mid[row,0])]
    k=row.tolist().index(target)
    witnesses=row[[k-1,k+1]]
    before=_core.TerrainStudy(m).points([mid[target].tolist()])[0,8]
    observed=2*before
    end=nodes[edges[witnesses],2:4].sum(axis=2)
    profiles=np.column_stack((end[:,0],end.mean(axis=1)+observed,end[:,1],[5.,5.]))
    model=_core.TerrainStudy(m,edges[witnesses].tolist(),profiles.tolist())
    after=model.points([mid[target].tolist()])[0,8]
    assert before<-.001 and abs(after-observed)<abs(before-observed)
    assert model.observation_counts[0]==2


def test_bowl_keeps_its_spill_and_zero_head_is_dry():
    m=bed(lambda x,z:100.+.004*((x-40)**2+(z-40)**2),lambda x,z:np.ones_like(x))
    s=_core.TerrainStudy(m);spill=s.outlet(40.,40.,100.)
    np.testing.assert_allclose(spill,[104.9,104.9,4.9,4.9],atol=1e-9,rtol=0.)
    flat=_core.TerrainStudy(bed(lambda x,z:np.full_like(x,1124.9499768318951),lambda x,z:np.ones_like(x)))
    slab=flat.map([20.,20.,45.,45.],False,1124.9499768318951)
    assert not np.any(slab['vertices'][:,6]) and slab['trial_slice']==[0.,0.]
