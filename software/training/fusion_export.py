"""Fusion script: export PETG Cyberus mass properties and linkage hole axes to fusion_export.json.

Run it with the design open and active: Fusion > Utilities > Scripts and Add-Ins > + (this file).
It only reads the design. Then, in this folder:
  python geometry.py && python build_model.py && python model.py

Exports every visible solid body (mass, volume, CoM, inertia about the world origin, material) and the
cylindrical faces (r >= 2 mm) of the linkage parts, which geometry.py matches into O1, O2, P1, P2, P0, T.
"""
import json
import os
import time

import adsk.core
import adsk.fusion

OUT = os.path.dirname(os.path.abspath(__file__))
KEY = ("arm-1-plate", "arm-2-plate", "coupler", "foot-plate", "horn-htd-45h", "foot-dome", "dual-motor-mount",
       "hip-and-ab-ad", "outboard-bracket", "horn-adapter")


def v3(p, s=10.0):
    return [p.x * s, p.y * s, p.z * s]


def run(_context: str):
    app = adsk.core.Application.get()
    d = adsk.fusion.Design.cast(app.activeProduct)
    root = d.rootComponent
    bodies, cyl = [], []
    acc = adsk.fusion.CalculationAccuracy.HighCalculationAccuracy
    for occ in root.allOccurrences:
        if not occ.isLightBulbOn:
            continue
        path = occ.fullPathName
        for i in range(occ.bRepBodies.count):
            b = occ.bRepBodies.item(i)
            if not b.isLightBulbOn or not b.isSolid:
                continue
            pp = b.getPhysicalProperties(acc)
            ok, ixx, iyy, izz, ixy, iyz, ixz = pp.getXYZMomentsOfInertia()
            bodies.append(dict(path=path, body=b.name, material=b.material.name if b.material else "",
                               density_kg_cm3=pp.density, volume_mm3=pp.volume * 1000.0, mass_kg=pp.mass,
                               com_mm=v3(pp.centerOfMass),
                               I_origin_kgmm2=[ixx * 100, iyy * 100, izz * 100, ixy * 100, iyz * 100, ixz * 100]))
            leaf = path.split("+")[-1]
            if any(leaf.startswith(k) for k in KEY):
                for f in b.faces:
                    if f.geometry.surfaceType == adsk.core.SurfaceTypes.CylinderSurfaceType:
                        c = adsk.core.Cylinder.cast(f.geometry)
                        if c.radius * 10 >= 2.0:
                            bb = f.boundingBox
                            cyl.append(dict(path=path, r_mm=c.radius * 10, origin_mm=v3(c.origin),
                                            axis=v3(c.axis, 1.0), bbmin_mm=v3(bb.minPoint), bbmax_mm=v3(bb.maxPoint),
                                            area_mm2=f.area * 100))
    os.makedirs(OUT, exist_ok=True)
    doc = app.activeDocument
    meta = dict(document=doc.name, version=doc.dataFile.versionNumber if doc.dataFile else None,
                isModified=doc.isModified, exported=time.strftime("%Y-%m-%d %H:%M:%S"),
                units="mm, kg; inertia kg*mm^2 about the world origin (Fusion tensor elements)")
    with open(os.path.join(OUT, "fusion_export.json"), "w") as fh:
        json.dump(dict(meta=meta, bodies=bodies, cylinders=cyl), fh, indent=0)
    print("bodies", len(bodies), "cylinders", len(cyl), "mass", round(sum(x["mass_kg"] for x in bodies), 4), meta)
