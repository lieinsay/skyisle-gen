"""Appearance and volume of runoff at the native publishing boundary."""
import numpy as np
import pytest
from test_local_watershed import fixture


def test_geological_ground_shading_uses_the_same_bed_on_both_sides_of_a_waterline():
    mesh=fixture(2);s=mesh.state();n=s['nodes'];label=.25*n[:,3]
    appearance=mesh.terrain_appearance(label,.6)
    normal=np.array([-.03,1.,.02]);normal/=np.linalg.norm(normal)
    np.testing.assert_allclose(appearance[:,:3],np.broadcast_to(normal,appearance[:,:3].shape),atol=2e-6)
    bare=np.exp(-n[:,3]/.6)
    np.testing.assert_allclose(appearance[:,3],bare,atol=2e-7)
    np.testing.assert_allclose(appearance[:,4],.25*(1.-bare),atol=2e-7)
    with pytest.raises(ValueError):mesh.terrain_appearance(n[:,3]+2.,.6)


def test_flow_direction_is_recovered_from_observed_face_flux_on_a_flat_floodplain():
    mesh = fixture(2,height=np.full((7,7),100.))
    state=mesh.state()
    xy=state['nodes'][:,:2]
    a,b,u,v=state['faces'].T
    edge=xy[v]-xy[u]
    width=np.linalg.norm(edge,axis=1)
    normal=np.column_stack((edge[:,1],-edge[:,0]))/width[:,None]
    mid=(xy[u]+xy[v])*.5
    normal*=np.where(((mid-state['cell_metrics'][a,:2])*normal).sum(1)>0,1.,-1.)[:,None]
    velocity=np.array([.35,-.12]);depth=.15
    heads=mesh.dry_levels()+depth
    inventory=state['cell_metrics'][:,2]*depth
    flow=width*depth*(normal@velocity)
    result=mesh.surface_current(heads,inventory,flow)
    assert np.all(result[:,2]==1)
    np.testing.assert_allclose(result[:,:2],np.broadcast_to(velocity,result[:,:2].shape),atol=1e-10)
    stopped=mesh.surface_current(heads,inventory,flow*0.)
    np.testing.assert_array_equal(stopped[:,:2],np.zeros_like(stopped[:,:2]))
    assert np.all(stopped[:,2]==1)
    np.testing.assert_array_equal(mesh.surface_current(mesh.dry_levels(),inventory*0.,flow*0.),np.zeros_like(result))
    with pytest.raises(ValueError):
        mesh.surface_current(heads,inventory,flow[:-1])


def stored(state, heads):
    tri = state['triangles']; ids = tri[:, :3]; owner = tri[:, 3]
    z = state['nodes'][:, 2:4].sum(axis=1)
    depth = heads[:, None] - z[ids] if heads.ndim == 1 else heads - z[ids]
    a, b, c = np.sort(depth, axis=1).T
    v = np.maximum(0., (a+b+c)/3.)
    one = (c>0)&(b<=0); two = (a<0)&(b>0)
    v[one] = c[one]/3 * (c[one]/(c[one]-a[one])) * (c[one]/(c[one]-b[one]))
    u = b[two]/(b[two]-a[two]); t = c[two]/(c[two]-a[two])
    v[two] = (t*(b[two]+c[two])+(1-t)*u*b[two])/3
    return np.bincount(owner, weights=state['triangle_area']*v, minlength=len(state['cell_metrics']))


def test_flowing_film_on_a_plane_reaches_both_ends_of_its_flow_path():
    mesh = fixture(2); s = mesh.state(); faces = s['faces']; tri = s['triangles']; owner = tri[:,3]
    xy = s['nodes'][:,:2]; ground = s['nodes'][:,2:4].sum(axis=1); area = s['cell_metrics'][:,2]
    # Uniform thin sheet on an actual sloping PL bed. Its cell-average depths
    # are exact, but the flat storage-equivalent levels only wet the low corners.
    thickness = .003; volume = area*thickness
    lo = mesh.dry_levels(); hi = np.full(len(lo),ground.max()+1.)
    for _ in range(55):
        h = (lo+hi)*.5;below = stored(s,h[owner]) < volume
        lo = np.where(below,h,lo);hi = np.where(below,hi,h)
    stage=(lo+hi)*.5
    a,b,u,v=faces.T;edge=xy[v]-xy[u];normal=np.c_[edge[:,1],-edge[:,0]]
    center=s['cell_metrics'][:,:2];other=np.where((b>=0)[:,None],center[np.maximum(0,b)],(xy[u]+xy[v])/2)
    normal*=np.sign(((other-center[a])*normal).sum(axis=1))[:,None]
    flux=thickness*(normal@np.array([-.3,.2]))
    geom=mesh.flow_surface_geometry(stage,volume,flux)[:,2:].reshape(-1,3,4)
    interior=((center[owner]>150)&(center[owner]<550)).all(axis=1)
    np.testing.assert_allclose(geom[interior,:,3]-geom[interior,:,2],thickness,rtol=0,atol=1e-9)
    np.testing.assert_allclose(stored(s,geom[:,:,3]),volume,rtol=1e-9,atol=1e-8)
    assert (mesh.geometry(stage)[:,2:].reshape(-1,3,4)[interior,:,3]-geom[interior,:,2]).min() < 0

    # At small measured discharges the same plane can actually carry the film.
    # When the edges carry more, the same water needs a deeper, narrower section.
    weak=mesh.flow_surface_geometry(stage,volume,flux*.001,.035)[:,2:].reshape(-1,3,4)
    np.testing.assert_allclose(weak[interior,:,3]-weak[interior,:,2],thickness,rtol=0,atol=1e-9)
    constrained=mesh.flow_surface_geometry(stage,volume,flux,.035)[:,2:].reshape(-1,3,4)
    np.testing.assert_allclose(stored(s,constrained[:,:,3]),volume,rtol=1e-8,atol=1e-7)
    assert np.any(np.min(constrained[interior,:,3]-constrained[interior,:,2],axis=1)<0)


def test_bed_channel_survey_needs_a_trough_and_keeps_the_descending_valley():
    from skyisle_gen import _core
    m=fixture(2); state=m.state(); nodes=state["nodes"]
    x,z=nodes[:,:2].T
    cfg=_core.make_config(dict(num={"local.facet_flow":1.,"watershed.direct_formation":2.,
                                    "hydro.stream_min_km2":0.,"surface.lake_tol_m":.001},vec={},str={}))
    nodes[:,2]=150.-.031*x-.019*z; nodes[:,3]=0.
    plane=_core.local_mesh_restore(state)
    assert len(plane.water_view_surface(cfg,None,None,None)["channels"])==0
    nodes[:,2]=150.-.031*x+.15*np.abs(z-350.)
    valley=_core.local_mesh_restore(state)
    links=valley.water_view_surface(cfg,None,None,None)["channels"]
    assert len(links)>2 and len(np.unique(links[:,0]))==len(links)
    assert np.all(nodes[links[:,0],2]>nodes[links[:,1],2])
    assert np.any((z[links[:,0]]==350.)&(z[links[:,1]]==350.))


def test_standing_water_dry_banks_and_no_flow_keep_the_original_surface():
    mesh=fixture(2);s=mesh.state();h=np.maximum(mesh.dry_levels(),102.)
    volume=stored(s,h[s['triangles'][:,3]]);q=np.zeros(len(s['faces']))
    np.testing.assert_array_equal(mesh.flow_surface_geometry(h,volume,q),mesh.geometry(h))
    with pytest.raises(ValueError):mesh.flow_surface_geometry(h,volume[:-1],q)
    with pytest.raises(ValueError,match='empty storage'):
        mesh.flow_surface_geometry(np.full_like(h,1000.),np.zeros_like(volume),q)


@pytest.mark.parametrize("refinement", [2, 4])
def test_running_water_on_a_banked_reach_keeps_its_cross_section(refinement):
    row, col = np.indices((7, 7))
    mesh = fixture(refinement, 120. - 2.*row + 8.*abs(col-3),
                   levels=np.full((6, 6), refinement, dtype=np.uint8))
    state = mesh.state()
    tri = state['triangles']
    nodes = state['nodes']
    xy = nodes[:, :2]
    bed = nodes[:, 2:4].sum(axis=1)
    axis = xy[:, 0] == 350.
    # Analytic V-valley at two resolutions, 6 cm of running water on its axis.
    along = bed[axis][0] - .02*(xy[:, 1]-xy[axis, 1][0]) + .06
    volume = stored(state, along[tri[:, :3]])
    lo = mesh.dry_levels()
    hi = np.full(len(lo), bed.max()+1.)
    for _ in range(55):
        level = .5*(lo+hi)
        below = stored(state, level[tri[:, 3]]) < volume
        lo = np.where(below, level, lo)
        hi = np.where(below, hi, level)
    heads = np.where(volume>0, .5*(lo+hi), mesh.dry_levels())
    owner, _, u, v = state['faces'].T
    d0, d1 = along[u]-bed[u], along[v]-bed[v]
    low, high = np.minimum(d0, d1), np.maximum(d0, d1)
    section = np.maximum(0., .5*(low+high))
    partial = (low<0) & (high>0)
    section[partial] = .5*high[partial]**2/(high[partial]-low[partial])
    edge = xy[v]-xy[u]
    normal = np.column_stack((edge[:,1], -edge[:,0]))
    outward = (xy[u]+xy[v])*.5-state['cell_metrics'][owner,:2]
    discharge = .3*section*normal[:,1]*np.sign((normal*outward).sum(axis=1))
    geom = mesh.flow_surface_geometry(heads, volume, discharge)[:,2:].reshape(-1,3,4)
    middle = (xy[tri[:,0],1]>200.) & (xy[tri[:,0],1]<500.) & (volume[tri[:,3]]>0)
    observed = geom[:,:,3]-geom[:,:,2]
    np.testing.assert_allclose(stored(state,geom[:,:,3]),volume,atol=1e-8)
    on_axis = middle[:,None] & axis[tri[:,:3]]
    assert on_axis.any()
    np.testing.assert_allclose(observed[on_axis],.06,atol=1e-8)
    assert np.all(observed[middle[:,None] & ~axis[tri[:,:3]]] < 0)


def test_deep_throughflow_preserves_its_supported_pool_level():
    mesh=fixture(2);s=mesh.state();tri=s['triangles'];a,b=s['faces'][:,:2].T
    head=140.+s['cell_metrics'][:,0]*1e-6
    volume=stored(s,head[tri[:,3]])
    q=np.where(b>=0,head[a]-head[np.maximum(b,0)],0.)
    assert np.any(q!=0.)
    np.testing.assert_array_equal(mesh.flow_surface_geometry(head,volume,q),mesh.geometry(head))


def test_main_inflow_can_cross_a_lip_into_a_deeper_slow_reach():
    from test_local_watershed import _core
    state = fixture(1, np.full((7,7),100.)).state()
    nodes = state['nodes']
    x, z = nodes[:,:2].T
    bed = np.interp(z,[50,150,250,300,350,400,450,550,650],
                      [.34,.21,.13,.052,0.,-.082,-.085,-.11,-.16])
    nodes[:,2] = 100.+bed+.001*abs(x-250)*np.clip((350-z)/100,0,1)
    nodes[:,3] = 0.
    mesh = _core.local_mesh_restore(state)
    t = state['triangles']
    head = 100.+np.interp(state['cell_metrics'][:,1],[100,200,300,400,500,600],
                          [.35,.21,.058,-.009,-.033,-.085])
    volume = stored(state,head[t[:,3]])
    a,b,u,v = state['faces'].T
    inside = np.flatnonzero(b>=0)
    low = np.zeros(len(inside))
    q = np.zeros(len(a))
    q[inside] = mesh.face_discharges(inside,head[a[inside]],low,head[b[inside]],low,.04)
    # The receiver is 9 mm below the lip, with 24 mm of downstream head
    # loss but more stored depth than that. Both sides can sustain a section.
    edge, = np.flatnonzero((x[u]==250)&(x[v]==350)&(z[u]==350)&(z[v]==350))
    assert q[edge]>0 and volume[b[edge]]/state['cell_metrics'][b[edge],2]>.024
    surface = mesh.flow_surface_geometry(head,volume,q)[:,2:].reshape(-1,3,4)
    shared = np.flatnonzero((t[:,:3]==u[edge]).any(1)&(t[:,:3]==v[edge]).any(1))
    assert len(shared)==2
    for ti in shared:
        at = np.isin(t[ti,:3],[u[edge],v[edge]])
        np.testing.assert_allclose(surface[ti,at,3]-surface[ti,at,2],.015,atol=1e-9)
    np.testing.assert_allclose(stored(state,surface[:,:,3]),volume,atol=1e-8)


def test_slow_lake_margin_stays_level_when_a_higher_trickle_enters_it():
    _, col = np.indices((7, 7))
    mesh = fixture(2, 100. + 4. * col, levels=np.full((6, 6), 2, dtype=np.uint8))
    state = mesh.state()
    triangle = state['triangles']
    center = state['cell_metrics'][:, :2]
    a, b, u, v = state['faces'].T
    lake = 111. + center[:, 0] * 1e-9
    head = np.maximum(lake, mesh.dry_levels() + .01)
    volume = stored(state, head[triangle[:, 3]])
    q = np.zeros(len(a))
    inside = b >= 0
    q[inside] = np.sign(head[a[inside]] - head[b[inside]]) * .001
    z = state['nodes'][:, 2:4].sum(axis=1)
    owner = triangle[:, 3]
    # Pool controls on the sloping shore have both submerged and exposed bed.
    shore = ((head == lake) & (center[:, 0] > 300.) & (center[:, 0] < 350.) &
             (center[:, 1] > 120.) & (center[:, 1] < 550.))
    assert shore.any() and np.any(z[triangle[shore[owner], :3]] > head[owner[shore[owner]], None])
    feeding = inside & (shore[a] | shore[b.clip(min=0)]) & (abs(head[a]-head[b.clip(min=0)]) > .5)
    assert np.any(feeding & (q != 0))
    geom = mesh.flow_surface_geometry(head, volume, q)
    np.testing.assert_array_equal(geom[shore[owner]], mesh.geometry(head)[shore[owner]])


def test_a_straight_rock_crest_is_lit_uniformly_along_its_length():
    _, col = np.indices((7, 7))
    mesh = fixture(2, 180. - abs(col - 3.) * 40., levels=np.full((6, 6), 2, dtype=np.uint8))
    state = mesh.state()
    nodes = state['nodes']
    normals = mesh.terrain_appearance(np.zeros(len(nodes)), .6)[:, :3]
    def at(x, z):
        ids = np.flatnonzero((nodes[:, 0] == x) & (nodes[:, 1] == z))
        assert len(ids) == 1
        return normals[ids[0]]
    # Same cross-slope station on the side of a fan and at its centre.
    on_edge = at(350., 300.) + at(400., 300.)
    on_edge /= np.linalg.norm(on_edge)
    np.testing.assert_allclose(at(375., 325.), on_edge, atol=1e-6)


def test_reconstruction_at_multiple_outlets_cannot_tear_a_submerged_common_edge():
    row, col = np.indices((7, 7))
    mesh = fixture(2, 100.+4.*col+1.5*row, levels=np.full((6, 6), 2, dtype=np.uint8))
    state = mesh.state()
    t = state['triangles']; center=state['cell_metrics'][:, :2]
    a, b = state['faces'][:, :2].T
    head = np.maximum(mesh.dry_levels()+.02, 111.+np.minimum(0.,center[:,1]-350.)*.03+center[:,0]*1e-8)
    volume = stored(state,head[t[:,3]])
    edges = np.flatnonzero(b>=0);flux=np.zeros(len(a));low=np.zeros(len(edges))
    flux[edges]=mesh.face_discharges(edges,head[a[edges]],low,head[b[edges]],low,.04)
    output=mesh.flow_surface_geometry(head,volume,flux)[:,2:].reshape(-1,3,4)
    pairs={}
    for i,(v0,v1,v2,owner) in enumerate(t):
        for p,q,u,v in [(0,1,v0,v1),(1,2,v1,v2),(2,0,v2,v0)]:
            pairs.setdefault(tuple(sorted((u,v))),[]).append((owner,output[i,[p,q],3].mean()))
    bed=state['nodes'][:,2:4].sum(1);tested=0
    for (u,v),pair in pairs.items():
        if len(pair)!=2:continue
        (i,stage_i),(j,stage_j)=pair
        difference=abs(head[i]-head[j])
        if min(head[i],head[j])-.5*(bed[u]+bed[v])<=difference:continue
        tested+=1
        assert abs(stage_i-stage_j)<=difference+1e-8
    assert tested>0
    np.testing.assert_allclose(stored(state,output[:,:,3]),volume,atol=1e-8)


def test_dry_divide_between_flowing_slopes_stays_dry_and_each_cell_keeps_its_water():
    row,col=np.indices((7,7));mesh=fixture(2,100.+np.minimum(col,6-col)*5.+.01*row)
    s=mesh.state();n=s['nodes'];xy=n[:,:2];z=n[:,2:4].sum(axis=1);tri=s['triangles'];owner=tri[:,3]
    a,b,u,v=s['faces'].T;center=s['cell_metrics'][:,:2];area=s['cell_metrics'][:,2]
    volume=area*.002;lo=mesh.dry_levels();hi=np.full_like(lo,z.max()+1.)
    for _ in range(56):
        h=(lo+hi)/2;below=stored(s,h[owner])<volume
        lo=np.where(below,h,lo);hi=np.where(below,hi,h)
    head=(lo+hi)/2;inside=b>=0;crest_x=350.
    q=np.zeros(len(u));q[inside]=np.sign((center[b[inside],0]-center[a[inside],0])*(center[a[inside],0]-crest_x))*.001
    dividing=(xy[u,0]==crest_x)&(xy[v,0]==crest_x);q[dividing]=0.
    assert dividing.any() and np.any(q!=0)
    faces=mesh.flow_surface_geometry(head,volume,q);geom=faces[:,2:].reshape(-1,3,4)
    vertices=tri[:,:3];at_divide=np.isin(vertices,np.unique(np.r_[u[dividing],v[dividing]]))
    assert np.all((geom[:,:,3]-geom[:,:,2])[at_divide]<1e-8)
    assert np.any(faces[:,1]==3)
    np.testing.assert_allclose(stored(s,geom[:,:,3]),volume,rtol=1e-9,atol=1e-8)
