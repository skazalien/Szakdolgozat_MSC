import bpy
import bmesh
from mathutils import Vector

def is_perfect_rectangle(face, tolerance=0.01):
    if len(face.verts) != 4: return False
    for i in range(4):
        v1 = face.verts[i].co
        v2 = face.verts[(i+1)%4].co
        v3 = face.verts[(i+2)%4].co
        vec1 = (v1 - v2).normalized()
        vec2 = (v3 - v2).normalized()
        if abs(vec1.dot(vec2)) > tolerance: return False
    return True

def rebuild_skewed_face(bm, face, unit_size):
    # 1. Orientation Check
    verts = [v.co for v in face.verts]
    x_range = max(v.x for v in verts) - min(v.x for v in verts)
    y_range = max(v.y for v in verts) - min(v.y for v in verts)
    z_range = max(v.z for v in verts) - min(v.z for v in verts)
    
    tolerance = 0.05
    is_floor = z_range < tolerance
    is_side_wall = x_range < tolerance

    # 2. Anchor Edge Search
    count = len(verts)
    best_edge_verts = []
    best_score = -999
    face_center = face.calc_center_median()
    
    for i in range(count):
        v1 = verts[i]
        v2 = verts[(i+1)%count]
        vec = v2 - v1
        length = vec.length
        
        norm_vec = vec.normalized()
        alignment_x = abs(norm_vec.dot(Vector((1,0,0))))
        alignment_y = abs(norm_vec.dot(Vector((0,1,0))))
        alignment_z = abs(norm_vec.dot(Vector((0,0,1))))
        alignment_score = max(alignment_x, alignment_y, alignment_z)
        
        remainder = abs(length % unit_size)
        grid_fit = 1.0 - min(remainder, abs(unit_size - remainder)) / unit_size
        
        total_score = (alignment_score * 10) + (grid_fit * 5)
        if total_score > best_score:
            best_score = total_score
            best_edge_verts = [v1, v2]

    if not best_edge_verts or best_score < 5: 
        raise ValueError("Geometry too messy")

    # 3. Extrusion Direction
    anchor_v1, anchor_v2 = best_edge_verts[0], best_edge_verts[1]
    anchor_vec = anchor_v2 - anchor_v1
    anchor_mid = (anchor_v1 + anchor_v2) / 2
    
    allowed_dirs = []
    if is_floor:
        allowed_dirs = [Vector((1,0,0)), Vector((-1,0,0)), Vector((0,1,0)), Vector((0,-1,0))]
    elif is_side_wall:
        allowed_dirs = [Vector((0,1,0)), Vector((0,-1,0)), Vector((0,0,1)), Vector((0,0,-1))]
    else: 
        allowed_dirs = [Vector((1,0,0)), Vector((-1,0,0)), Vector((0,0,1)), Vector((0,0,-1))]

    best_dir = Vector((0,0,0))
    max_dot = -999
    inward_vec = (face_center - anchor_mid).normalized()
    
    for d in allowed_dirs:
        if abs(d.dot(anchor_vec.normalized())) > 0.01: continue
        dot = d.dot(inward_vec)
        if dot > max_dot:
            max_dot = dot
            best_dir = d

    if max_dot == -999: raise ValueError("No valid direction")

    # 4. Reconstruct
    extrusion_vec = best_dir * unit_size
    new_v3 = anchor_v2 + extrusion_vec
    new_v4 = anchor_v1 + extrusion_vec
    new_coords = [anchor_v1, anchor_v2, new_v3, new_v4]
    
    new_verts = [bm.verts.new(co) for co in new_coords]
    new_face = bm.faces.new(new_verts)
    new_face.select = True
    bmesh.ops.delete(bm, geom=[face], context='FACES')
    return new_face

def cleanup_loose_geometry(bm):
    loose_edges = [e for e in bm.edges if not e.link_faces]
    if loose_edges:
        bmesh.ops.delete(bm, geom=loose_edges, context='EDGES')
    loose_verts = [v for v in bm.verts if not v.link_edges]
    if loose_verts:
        bmesh.ops.delete(bm, geom=loose_verts, context='VERTS')
    return len(loose_edges)

def delete_non_axial_edges(bm, tolerance=0.01):
    """
    STRICT ENFORCEMENT: Scans ALL edges in the mesh.
    If an edge is not perfectly aligned to X, Y, or Z, DELETE IT.
    """
    edges_to_delete = []
    
    # Check EVERY edge in the mesh, not just selection
    for e in bm.edges:
        vec = (e.verts[1].co - e.verts[0].co).normalized()
        
        is_x = abs(vec.dot(Vector((1,0,0)))) > 1.0 - tolerance
        is_y = abs(vec.dot(Vector((0,1,0)))) > 1.0 - tolerance
        is_z = abs(vec.dot(Vector((0,0,1)))) > 1.0 - tolerance
        
        # If it is diagonal (not aligned to any axis), mark for DEATH
        if not (is_x or is_y or is_z):
            edges_to_delete.append(e)
            
    if edges_to_delete:
        bmesh.ops.delete(bm, geom=edges_to_delete, context='EDGES')
        return len(edges_to_delete)
    return 0

def regrid_minecraft_mesh():
    obj = bpy.context.edit_object
    me = obj.data
    bm = bmesh.from_edit_mesh(me)

    # 1. SETUP
    active_face = bm.faces.active
    if not active_face:
        print("Error: Select a 1x1 reference face first.")
        return

    ref_edges = [e.calc_length() for e in active_face.edges]
    unit_size = sum(ref_edges) / len(ref_edges)
    tolerance = 0.01

    # 2. FILTER FACES
    faces_to_check = []
    for f in bm.faces:
        f.select = False 
        f_edges = [e.calc_length() for e in f.edges]
        if not f_edges: continue 
        f_avg = sum(f_edges) / len(f_edges)
        
        if len(f.verts) == 4 and abs(f_avg - unit_size) < tolerance and is_perfect_rectangle(f):
            f.hide = True
        else:
            f.hide = False
            f.select = True
            faces_to_check.append(f)

    if not faces_to_check: return

    # 3. RECONSTRUCT OR DELETE
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001) 
    faces_to_process = []
    faces_to_delete = []

    for f in faces_to_check:
        if not f.is_valid: continue 
        
        if len(f.verts) != 4 or not is_perfect_rectangle(f):
            try:
                new_f = rebuild_skewed_face(bm, f, unit_size)
                faces_to_process.append(new_f)
            except ValueError:
                faces_to_delete.append(f)
            except Exception:
                faces_to_delete.append(f)
        else:
            faces_to_process.append(f)

    if faces_to_delete:
        bmesh.ops.delete(bm, geom=faces_to_delete, context='FACES')

    bmesh.update_edit_mesh(me)
    faces_to_process = [f for f in bm.faces if f.select and not f.hide]

    # 4. GRID CUTTER
    edges_to_cut = {}
    candidates = set(e for f in faces_to_process for e in f.edges)
    for e in candidates:
        length = e.calc_length()
        if length > (unit_size * 1.5):
            segments = round(length / unit_size)
            cuts = segments - 1
            if cuts > 0:
                if cuts not in edges_to_cut: edges_to_cut[cuts] = []
                edges_to_cut[cuts].append(e)

    for cuts, edges in edges_to_cut.items():
        valid = [e for e in edges if e.is_valid]
        if valid:
            bmesh.ops.subdivide_edges(bm, edges=valid, cuts=cuts, use_grid_fill=True)

    # 5. REMOVE LOOSE GEOMETRY (First Pass)
    bmesh.update_edit_mesh(me)
    cleanup_loose_geometry(bm)

    # 6. DELETE NON-AXIAL EDGES (The Request)
    # This scans EVERYTHING and kills diagonals
    bmesh.update_edit_mesh(me)
    deleted_diagonals = delete_non_axial_edges(bm)
    
    # 7. FINAL CLEANUP (Second Pass)
    # Deleting diagonals might have left new loose vertices, so we clean again
    bmesh.update_edit_mesh(me)
    cleanup_loose_geometry(bm)
    
    # 8. UPDATE
    bmesh.update_edit_mesh(me)
    bpy.ops.mesh.quads_convert_to_tris(quad_method='BEAUTY', ngon_method='BEAUTY')
    bpy.ops.mesh.tris_convert_to_quads(face_threshold=3.14, shape_threshold=3.14)

    print(f"Complete. Deleted {deleted_diagonals} non-axial edges.")

regrid_minecraft_mesh()