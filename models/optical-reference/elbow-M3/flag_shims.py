"""Optional elbow flag spacers, in mm. Keep the existing M3 clearance."""
from build import pin, export, out, read, trimesh

def ring(h):
    return pin(0,0,8.8,0,h) - pin(0,0,1.65,-1,h+2)

if __name__ == "__main__":
    parts = []
    for i,h in enumerate((0.6,1,2,4,7)):
        mesh = export(ring(h),out/f"flag-{h}mm.stl")
        assert abs(mesh.extents[2]-h)<1e-5
        if h < 7:
            parts.append(mesh.apply_translation([21*i,0,0]))
    kit = out/"flag-shims.stl"
    trimesh.util.concatenate(parts).export(kit)
    assert len(read(kit).decompose())==4 and trimesh.load_mesh(kit).is_volume
