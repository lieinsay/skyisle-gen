"""曲线进入真正的岩土与水量网格，检验土量、完整源边、硬控制与跨日裁水的前提。"""
import numpy as np
import pytest

from skyisle_gen import _core
from test_terrain_study import bed


def pilot(mesh,level):
    topo=mesh.view_mesh()
    triangles=topo["triangles"][:,:3]
    return (np.ascontiguousarray(level-topo["xyz"][triangles,1]),np.ones(len(triangles),dtype="i4"),
            np.full(len(triangles),-1,dtype="i4"),np.empty(0),np.empty((0,2),dtype="i4"))


def test_planar_bank_is_straight_and_a_foreign_bed_cannot_use_its_plan():
    flat=bed(lambda x,z:100.+.12*z,lambda x,z:np.ones_like(x)).hydraulic_mesh([])
    p=_core.bank_curve_plan(flat,*pilot(flat,104.37),[[11.,11.,69.,69.]],.003,[])
    assert len(p.controls)==0
    actual=p.realize(flat,4)
    np.testing.assert_array_equal(actual["mesh"].view_mesh()["xyz"],flat.view_mesh()["xyz"])
    foreign=bed(lambda x,z:101.+.12*z,lambda x,z:np.ones_like(x)).hydraulic_mesh([])
    with pytest.raises(ValueError):p.realize(foreign,4)


def test_observed_smooth_rock_and_unconfirmed_hard_corner():
    form=bed(lambda x,z:100.+.0007*x*x+.08*z,lambda x,z:np.zeros_like(x)).hydraulic_mesh([])
    n=len(form.view_mesh()["xyz"]);whole=np.ones(n,dtype="u1");clear=np.zeros(n,dtype="u1")
    checked=_core.bank_rock_profiles(form,whole,clear)
    assert len(checked) and np.all(checked[:,3]<checked[:,4])
    plain=bed(lambda x,z:100.+.08*z,lambda x,z:np.zeros_like(x)).hydraulic_mesh([])
    assert not len(_core.bank_rock_profiles(plain,whole,clear))
    shape=bed(lambda x,z:100.+.15*np.abs(x-35.)+.08*z,lambda x,z:np.zeros_like(x)).hydraulic_mesh([])
    unsupported=_core.bank_rock_profiles(shape,whole,clear);nodes=shape.view_mesh()["xyz"]
    if len(unsupported):
        ids=unsupported[:,:2].astype(int)
        assert not np.any((nodes[ids,0].min(1)<35.)&(nodes[ids,0].max(1)>35.))


def test_curve_control_sits_on_bed_and_closes_sediment_budget():
    mesh=bed(lambda x,z:100.+.12*z+.24*np.sin(x/6),lambda x,z:np.ones_like(x)*1.5).hydraulic_mesh([])
    plan=_core.bank_curve_plan(mesh,*pilot(mesh,104.),[[11.,11.,69.,69.]],.001,[])
    changed=plan.realize(mesh,8);assert changed["active_bends"]>0
    assert abs(changed["cut_m3"]-changed["fill_m3"])<1e-8 and changed["max_patch_residual_m3"]<1e-8
    state=changed["mesh"].state();xyz=changed["mesh"].view_mesh()["xyz"]
    assert np.all(state["nodes"][:,3]>=0.)
    lookup={tuple(np.round(p[[0,2]],7)):p[1] for p in xyz}
    for curve,volume in zip(plan.controls,changed["transferred"],strict=True):
        if volume<=0.:continue
        mid=(curve[2:4]+2.*curve[4:6]+curve[6:8])*.25
        assert abs(lookup[tuple(np.round(mid,7))]-104.)<1e-7


def test_whole_bank_sections_use_a_new_hydraulic_mesh_without_changing_area():
    mesh=bed(lambda x,z:100.+.16*(z-40.)+.4*np.sin(x/4.),lambda x,z:np.ones_like(x)*1.2).hydraulic_mesh([])
    plan=_core.bank_curve_plan(mesh,*pilot(mesh,100.),[[10.,15.,70.,65.]],.003,[])
    plan.register_ribbons(mesh,[[40.,40.,1.,0.,25.,8.,6.,10.,0.,-1.,100.,1.]])
    assert len(plan.ribbons)==1 and len(plan.ribbons[0]["stations"])>=5
    result=plan.realize(mesh,6);budget=result["ribbon_budgets"][0]
    assert budget["rock_cut_m3"]>0 and abs(budget["rock_cut_m3"]-budget["rock_fill_m3"])<1e-7
    fine=result["mesh"];flow=plan.hydraulic_mesh(fine,6,[])
    np.testing.assert_array_equal(flow.view_mesh()["xyz"],fine.view_mesh()["xyz"])
    assert abs(flow.state()["cell_metrics"][:,2].sum()-mesh.state()["cell_metrics"][:,2].sum())<1e-7
    assert np.isfinite(flow.state()["face_metrics"]).all() and np.all(flow.state()["face_metrics"]>0.)
