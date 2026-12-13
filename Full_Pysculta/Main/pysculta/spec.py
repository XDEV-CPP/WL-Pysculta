"""Compiled language reference printed by `pysculta spec` and MCP tool descriptions."""

from __future__ import annotations

SPEC_PIPE = """Pysculta-Pipe (v0.4.6-py)
Coordinate system: right-handed Z-up. Numbers are model units (default metre).
Statements: name = expr | op | op   (a '|' at line start continues the statement)
Macros: def name(p1, p2=default) = expr
Comprehensions: [expr for i in range(n)]   range(stop) / range(start, stop[, step])
Scalars persist across eval calls; '_' names stay local and never enter scene.parts.
Del: del("name"). Queries: section(part, z), clearance(a, b), features(part), units("mm").
Math: + - * / % sqrt sin cos tan asin acos atan atan2 abs pi deg rad floor ceil round
      min max clamp pow rand(i, seed=0)
Primitives (kwargs: at=(x,y,z) | at=[(x,y,z),...], z0=Z, rot=(rx,ry,rz)):
  box(sx, sy, sz)                cyl(r, h, segs=32, axis=x|y|z)
  cone(r0, r1, h, segs=32)       sphere(r, segs=32, rings=)
  torus(R, r, segs=32, rings=)   pipe(ro, ri, h, segs=32)
  gear(teeth, module=1.0, h=1.0, pressure_angle=20, bore=0)
  extrude2d([(x,y),...], z0, z1, holes=)      revolve([(r,z),...], segs=32)
  loft([(z, [(x,y),...]),...], segs=24)       thread(r0, r1, pitch, turns, segs=20)
  arc_tube(center=(x,y,z), rx=, rz=, start=-90, end=90, r=0.08)
  tube([(x,y,z),...], r=0.08)    sweep(profile2d, path3d, scale_end=1, twist=0)
  text3d("TEXT", height=0.5, depth=0.1)        load("part.glb|obj|stl")
Booleans: add(b, at=)  cut(b, at=)  intersect(b)  union([a, b, c])   (at=[...] = batch)
Features:
  bevel(edges, w, segs=1)   edges: vertical|horizontal|top_rim|bottom_rim|outer_rim|sharp|sharp:<deg>|boundary|all
  shell(t, open_top=true)   solidify(t, offset=-1.0, open_top=false)
  subsurf(levels=1, crease=false)    extrude(faces, d)   inset(faces, amt, depth=0)
  faces: top|bottom|front|back|left|right|sides|all
  mirror(x|y|z)   pattern_linear(n, step=(dx,dy,dz)) / array(n, step=)
  pattern_radial(n, r=, axis=z) / radial(n, r=, axis=z)   decimate(ratio=0.5)
  remesh(voxel_size=)   bisect(normal=(0,0,1), offset=0)
  deform("bend"|"twist"|"taper", axis=, angle=, factor=, subdivs=0)
    subdivs=0 deforms the mesh as-is; raise it (1-3) or a large angle collapses the silhouette.
Edit mode:
  loop_cut(edges, cuts=1, factor=0.5)   edges: selector | index | (a, b).  Adds parallel
    loops across the quad ring; every affected face is split so the mesh stays watertight.
  bridge(other)            join two parts and stitch their nearest boundary loops
  bridge(loop=0, loop2=1)  stitch two boundary loops of one part
  close_holes()            cap every open boundary loop with an n-gon
  delete_faces(faces, keep_verts=false)   erase faces, drop orphan verts unless kept
  slide(faces=top, factor=0.5, axis=)     slide vertices along their averaged edge
  proportional(center, delta, radius, falloff="smooth")   falloff: smooth|linear|sharp|constant|sphere
  join(other)              concatenate two parts (material slots are merged)
  explode("prefix")        split into connected components as separate scene parts
  edge_split(angle=30)     break vertex sharing across hard edges (shading only)
  triangulate(method="fan")   method: fan|ear
  screw(profile2d, axis=z, turns=1, height=0, segs=32, cap=true)   lathe or helix
Transforms: move(x,y,z)  rot(rx,ry,rz)  scale(sx,sy,sz)  align_z0(z)
  align(x|y|z, min|center|max, val)   on(base, gap=0)   pivot("origin"|"center"|"base"|(x,y,z))
UV and vertex data:
  unwrap("lscm"|"smart"|"cube"|"cyl"|"sphere"|"planar"|"cyl-x"|"planar-y", name="UVMap",
         angle=66, pack=true)      LSCM falls back to smart when the chart is closed
  pack_uv(name="UVMap", margin=0.01)      arrange islands into the 0..1 atlas
  uv_info(part)            query: corner count, islands, UV vs 3D area, range
  vcolor(color|(r,g,b[,a]), name="Col", faces=)   per-vertex colour layer
  skin(bone, weight=1, radius=)   assign skin weights (radius = falloff from the base)
Rigging and animation:
  rig("arm", points=[...])            chain of bones through a polyline
  rig("arm", bones=[(name, head, tail[, parent]), ...])   explicit hierarchy
  pose("arm", "bone2", rotate="x", angle=90)   local pose rotation (also translate=, scale=)
  part | bind("arm", method="lbs"|"dqs", falloff=2)   auto-weight and deform
  auto_weights("arm")      build the weight layer without deforming
  rig_info("arm")          query: bone count, roots, total length, posed bones
  key("arm", "bone2", frame=0, rotate="x", angle=0)   insert a keyframe
  at(30)                   evaluate every keyed rig at that frame
  shape_key("tall", other)  store a target shape; morph("tall", 0.5) blends to it
  shapes(part)             query: shape keys and their weights
Materials: mat("name", color=(r,g,b[,a]), metallic=0, roughness=0.5, alpha=1,
              emissive=(r,g,b), emissive_strength=1, transmission=0, ior=1.5, faces=)
           color(r, g, b[, a])
Smoothing: smooth(angle=35) | flat()    State: checkpoint(tag) rollback(tag) undo()
Hand-off: call the export_glb tool with dir=<absolute folder> to get the
finished .glb there (name/format/overwrite/move_from optional).
Invariants reported per part: WT (watertight), NM (non-manifold edges), V, F, g (genus),
  vol, bbox, size. Strict mode rolls back any part that is not WT=ok / NM=0.
"""

TOPICS = {
    "deform": """deform topic
solidify(t, offset=-1.0, open_top=false)   shell with an explicit offset direction
deform("bend", axis=z, angle=90)           bend around the axis by an angle
deform("twist", axis=z, angle=180)         twist along the axis
deform("taper", axis=z, factor=-0.5)       scale the cross-section along the axis
deform("curve", path=[(x,y,z),...])        offset each slice along a 3D path
deform("lattice", corners=[8 points])      trilinear free-form lattice (bit order x,y,z)

All four slice-based deformers accept subdivs=N (default 0) and split every face
into quads N times before deforming.  A 6-face box twisted by 90 degrees keeps only
a third of its volume because the box has no vertices along the twist direction;
subdivs=2 brings the volume back to ~97% of the original and rounds the sides.
Use subdivs=0 only for gentle angles or when the input is already dense.
""",
    "curves": """curves topic
bezier([(x,y,z),...], segs=24)             sample a Bezier path
nurbs([(x,y,z),...], degree=3, segs=32, weights=)   sample a NURBS path
sweep(profile2d, path3d, scale_end=1, twist=0, closed=false)  rail sweep
tube(path3d, r=0.08)                       circular tube along a path
extrude2d(outer, z0, z1, holes=[...])      extrude a 2D loop with holes
""",
    "uv": """uv topic
smooth(angle=35)     angle-weighted smooth normals for .glb export
flat()               flat face normals
unwrap()             accepted for parity; GLB export writes flat/smooth normals only
decimate(ratio=0.5)  vertex-clustering LOD reduction that keeps the mesh closed
""",
    "normals": """normals topic
Parts are flat-shaded unless smooth(angle) is applied. .glb export writes NORMAL data
for both modes; .step and .3mf are geometry-only.
""",
    "remesh": """remesh topic
remesh(voxel_size=0)         0 picks diag/28; clustering remesh that stays watertight
bisect(normal=(0,0,1), offset=0, clear_inner=false)   cut with a plane
load("part.glb|obj|stl", yup=)                       import geometry
""",
    "scene": """scene topic
Multi-part scenes: every non-underscore assignment becomes a named part.
--scene / scene: true exports all parts together (.glb nodes, multi-object .obj,
multi-solid .step, combined .stl, full-scene .png/.svg).
'_'-prefixed locals and del("name") keep helper geometry out of the scene.
""",
}

GBNF = r"""# Pysculta-Pipe GBNF (llama.cpp / XGrammar)
root       ::= ws-nl (stmt (nl stmt)*)? ws-nl
stmt       ::= def-stmt | ident ws "=" ws expr | expr
def-stmt   ::= "def" [ \t]+ ident ws "(" ws-nl param-list? ws-nl ")" ws "=" ws expr
param-list ::= param (ws-nl "," ws-nl param)* (ws-nl ",")?
param      ::= ident (ws "=" ws expr)?
expr       ::= add-expr (ws-nl "|" ws pipe-call)*
pipe-call  ::= ident "(" ws-nl arg-list? ws-nl ")"
add-expr   ::= mul-expr (ws ("+" | "-") ws mul-expr)*
mul-expr   ::= unary-expr (ws ("*" | "/" | "%") ws unary-expr)*
unary-expr ::= ("+" | "-") ws unary-expr | atom
atom       ::= call | tuple-or-paren | list-lit | number | string | ident
call       ::= ident "(" ws-nl arg-list? ws-nl ")"
arg-list   ::= arg (ws-nl "," ws-nl arg)* (ws-nl ",")?
arg        ::= (ident ws "=" ws)? expr
tuple-or-paren ::= "(" ws-nl (expr (ws-nl "," ws-nl expr)* (ws-nl ",")?)? ws-nl ")"
list-lit   ::= "[" ws-nl (list-comp | expr (ws-nl "," ws-nl expr)* (ws-nl ",")?)? ws-nl "]"
list-comp  ::= expr [ \t\r\n]+ "for" [ \t\r\n]+ ident [ \t\r\n]+ "in" [ \t\r\n]+ "range" "(" ws-nl range-args ws-nl ")"
range-args ::= expr (ws-nl "," ws-nl expr (ws-nl "," ws-nl expr)?)?
ident      ::= [a-zA-Z_] [a-zA-Z0-9_]*
number     ::= ([0-9]+ ("." [0-9]*)? | "." [0-9]+) ([eE] [+-]? [0-9]+)?
string     ::= "\"" [^"\\\n]* "\"" | "'" [^'\\\n]* "'"
nl         ::= ([ \t]* ("#" [^\n]*)? ("\r"? "\n" | ";"))+ [ \t]*
ws-nl      ::= ([ \t\r\n] | "#" [^\n]* "\n")*
ws         ::= [ \t]*
"""

DIALECTS = ("pipe", "pysculta-pipe", "a", "default")


def get_spec(dialect: str = "pipe", gbnf: bool = False) -> str:
    if gbnf:
        return GBNF
    if dialect not in DIALECTS:
        return ("Pysculta-DSL (compact) dialect is not implemented in pysculta-py.\n"
                "Use the default Pysculta-Pipe dialect: name = prim | op | op\n")
    return SPEC_PIPE


def get_spec_topic(topic: str) -> str:
    key = str(topic).strip().lower()
    if key not in TOPICS:
        raise ValueError(f"unknown topic '{topic}' (use {'|'.join(TOPICS)})")
    return TOPICS[key]
