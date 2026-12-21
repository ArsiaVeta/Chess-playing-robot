"""Reinforced SCARA second link. Input is rpd123/SCARA Pybot stlfiles/hubandshank2.stl."""
import sys
from pathlib import Path
import manifold3d as m
import trimesh
import numpy as np

M,C=m.Manifold,m.CrossSection
out=Path(__file__).parent
src=Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/'Downloads/SCARA-main/Pybot stlfiles/hubandshank2.stl'
a=trimesh.load_mesh(src)
orig=M(m.Mesh(np.ascontiguousarray(a.vertices,'f'),np.ascontiguousarray(a.faces,'uint32')))
tip,arm,cap=sorted(orig.decompose(), key=lambda o:o.bounding_box()[0])
assert abs(orig.volume()-64117.43)<1
def box(x,y,z,X,Y,Z):
    return M.cube((X-x,Y-y,Z-z)).translate((x,y,z))
def sector(z,h,r,stop):
    drum=M.cylinder(h,r,quality=240).translate((76.5,-.025,z))
    return drum ^ box(54,-17,z-1,stop,17,z+h+1)
# Keep the rear screw recesses on the pulley side. Do not extend into tooth band.
upper=cap+sector(16.32,7.98,20.575,70)+sector(31.32,7.96,19.55,63)
# Flared web with a 10 mm foot. Web merges directly into the hub below the teeth.
def web(end,base):
    profile=C([[(-74,base),(end,base),(end,22),
                 (50,22),(-70,7.2),(-74,6.6)]])
    side=profile.extrude(12).rotate((90,0,0)).translate((0,6,0))
    section=C([[(-5,base),(5,base),(5,6.2),(2,9.2),(2,23),
                (-2,23),(-2,9.2),(-5,6.2)]])
    return side ^ section.extrude(140).rotate((90,0,90)).translate((-76,0,0))
# The gripper tab in the source is separated by 0.003 mm.
lower=arm+tip+box(-81,-9.95,.01,-80,9.95,4.99)+sector(0,16,20.575,70)+web(60,4)
# Preserve pulley height. Bridge the missing layer with an annulus around the bore.
ring=(C.circle(20.575,quality=240)-C.circle(1.46,quality=96)).extrude(.92).translate((76.5,-.025,15.7))
solid=lower+ring+upper
def save(name,o):
    assert o.status()==m.Error.NoError and len(o.decompose())==1
    mesh=o.to_mesh()
    t=trimesh.Trimesh(mesh.vert_properties[:,:3],mesh.tri_verts)
    t.apply_translation([0,0,-t.bounds[0,2]])
    path=out/(name+'.stl')
    t.export(path)
    check=trimesh.load_mesh(path)
    print(name,check.extents.round(3),round(check.volume,2),check.is_volume,check.euler_number)
    assert check.is_volume and abs(check.volume-o.volume())<.05
if __name__=='__main__':
    name='hubandshank2-reinforced'
    save(name,solid)
    a=trimesh.load_mesh(out/(name+'.stl'))
    printed=M(m.Mesh(np.ascontiguousarray(a.vertices,'f'),np.ascontiguousarray(a.faces,'uint32')))
    assert printed.status()==m.Error.NoError and len(printed.decompose())==1
    assert a.euler_number== -4  # Three through openings at gripper, blind axial bore
    for z in np.arange(15.65,16.7,.01):
        section=printed.slice(z)
        assert len(section.to_polygons())==2 and section.area()>1315
    for region in [box(53,-24,24.31,100,24,31.308),box(-96,-25,-1,-81.5,25,12)]:
        assert ((solid-orig)^region).volume()<1e-5
        assert ((orig-solid)^region).volume()<1e-5
    assert ((solid-orig) ^ M.cylinder(45,1.45,quality=96).translate((76.5,-.025,5.1))).volume()<1e-5
    assert (printed ^ M.cylinder(45,1.3,quality=96).translate((76.5,-.025,5.1))).volume()<1e-5
    print('Single body, solid joint and clear axial channel verified')
