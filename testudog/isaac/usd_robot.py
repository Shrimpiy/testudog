"""Author the Testudog articulation in USD straight from the compiled MJCF.

robot.xml stays the single source of truth. MuJoCo compiles it (meshes, mass
properties, the base -> lidar -> imu chain), and this module copies the result
into a UsdPhysics articulation. Nothing is re-measured, so the L1 mount and the
IMU lever arm are bit-for-bit the MJCF values.

Layout under ``root`` (one rigid body per MuJoCo link, flat, as PhysX expects):

    root/base                  articulation root, rigid body
    root/base/visual/*         render meshes (seen by the RTX LiDAR)
    root/base/collision/*      convex-hull colliders, purpose=guide (not rendered)
    root/base/lidar            Xform: L1 point-cloud frame (MJCF ``lidar`` body)
    root/base/lidar/imu        Xform: L1 built-in IMU (MJCF ``imu`` site)
    root/<link>                ...
    root/joints/<joint>        revolute joints, axis Z, MuJoCo sign and zero

Bodies welded to a link (no joint, e.g. ``lidar``) are folded into that link:
their geoms and sites become Xforms below it and their mass is merged into the
link's mass properties. Must run inside a Kit app (pxr from Isaac Sim).
"""

from dataclasses import dataclass

import mujoco
import numpy as np
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

VISUAL_GROUP = 2
COLLISION_GROUP = 3


def _quat(wxyz) -> Gf.Quatd:
    w, x, y, z = (float(v) for v in wxyz)
    return Gf.Quatd(w, Gf.Vec3d(x, y, z))


def _mat2quat(matrix) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(matrix, dtype=float).ravel())
    return q


def _set_pose(prim, pos, quat_wxyz):
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(
        Gf.Vec3d(*(float(v) for v in pos))
    )
    xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_quat(quat_wxyz))


def _safe(name: str) -> str:
    out = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    return out if out and not out[0].isdigit() else "_" + out


@dataclass(frozen=True)
class LinkFrame:
    """Pose of a MuJoCo body relative to the link (articulation body) it is welded to."""

    link: int
    pos: np.ndarray
    rot: np.ndarray


def _link_frames(model, data) -> dict[int, LinkFrame]:
    frames = {}
    for b in range(1, model.nbody):
        link = int(model.body_weldid[b])
        r_link = data.xmat[link].reshape(3, 3)
        frames[b] = LinkFrame(
            link,
            r_link.T @ (data.xpos[b] - data.xpos[link]),
            r_link.T @ data.xmat[b].reshape(3, 3),
        )
    return frames


def _link_mass(model, frames, link):
    """Total mass, COM and principal inertia of every body welded to ``link``."""
    members = [b for b, f in frames.items() if f.link == link]
    mass = sum(float(model.body_mass[b]) for b in members)
    coms = {}
    for b in members:
        f = frames[b]
        coms[b] = f.pos + f.rot @ model.body_ipos[b]
    com = sum(model.body_mass[b] * coms[b] for b in members) / mass
    inertia = np.zeros((3, 3))
    for b in members:
        r_ib = np.zeros(9)
        mujoco.mju_quat2Mat(r_ib, model.body_iquat[b])
        rot = frames[b].rot @ r_ib.reshape(3, 3)
        d = coms[b] - com
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T
        inertia += model.body_mass[b] * (d @ d * np.eye(3) - np.outer(d, d))
    principal, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 0] *= -1
    return mass, com, principal, _mat2quat(axes)


def _geom_color(model, g):
    mat = model.geom_matid[g]
    rgba = model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g]
    return Gf.Vec3f(*(float(c) for c in rgba[:3]))


def _author_mesh(stage, path, model, mesh_id, color=None) -> UsdGeom.Mesh:
    v0, nv = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    f0, nf = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(model.mesh_vert[v0 : v0 + nv]))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(nf, 3, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(
        Vt.IntArray.FromNumpy(model.mesh_face[f0 : f0 + nf].ravel().astype(np.int32))
    )
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    if color is not None:
        mesh.CreateDisplayColorAttr([color])
    return mesh


def _friction_material(stage, root, friction):
    """Shared physics material for one MJCF sliding-friction value.

    MuJoCo uses the larger friction of a contact pair; PhysX combines with the
    stricter mode of the two materials, so pair these with a "multiply" ground
    of friction 1.0 to get the robot's value.
    """
    path = f"{root}/materials/friction_{friction:.3f}".replace(".", "_")
    material = UsdShade.Material.Get(stage, path)
    if not material:
        material = UsdShade.Material.Define(stage, path)
        api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        api.CreateStaticFrictionAttr(friction)
        api.CreateDynamicFrictionAttr(friction)
        api.CreateRestitutionAttr(0.0)
    return material


def _author_primitive(stage, path, model, g):
    kind, size = mujoco.mjtGeom(int(model.geom_type[g])), model.geom_size[g]
    t = mujoco.mjtGeom
    if kind == t.mjGEOM_SPHERE:
        prim = UsdGeom.Sphere.Define(stage, path)
        prim.CreateRadiusAttr(float(size[0]))
    elif kind == t.mjGEOM_BOX:
        prim = UsdGeom.Cube.Define(stage, path)
        prim.CreateSizeAttr(2.0)
        prim.AddScaleOp().Set(Gf.Vec3f(*(float(s) for s in size)))
    elif kind in (t.mjGEOM_CAPSULE, t.mjGEOM_CYLINDER):
        cls = UsdGeom.Capsule if kind == t.mjGEOM_CAPSULE else UsdGeom.Cylinder
        prim = cls.Define(stage, path)
        prim.CreateRadiusAttr(float(size[0]))
        prim.CreateHeightAttr(2.0 * float(size[1]))
        prim.CreateAxisAttr("Z")
    else:
        raise ValueError(f"Unsupported geom type {kind} for geom {g}")
    return prim


def build_robot(
    stage,
    root: str,
    model,
    qpos=None,
    *,
    self_collisions=False,
    skip_sites=(),
    render_collision=False,
):
    """Author the robot at ``root`` in the pose ``qpos`` (default: model.qpos0).

    Sites become Xforms at their MJCF pose; ``skip_sites`` leaves a name free for
    a sensor prim that the caller creates at the same pose. Collision geoms get
    a physics material with their MJCF sliding friction. ``render_collision``
    makes them visible, for models whose collision geoms are the only geometry
    (robot_primitive.xml).

    Returns {"joints": [names], "links": {body: prim path}, "sites": {site: prim path}}.
    """
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0 if qpos is None else qpos
    mujoco.mj_kinematics(model, data)
    frames = _link_frames(model, data)
    links = sorted({f.link for f in frames.values()})
    UsdGeom.Xform.Define(stage, root)
    paths = {}

    for link in links:
        name = model.body(link).name
        path = f"{root}/{_safe(name)}"
        paths[name] = path
        prim = UsdGeom.Xform.Define(stage, path).GetPrim()
        _set_pose(prim, data.xpos[link], data.xquat[link])
        UsdPhysics.RigidBodyAPI.Apply(prim)
        mass_api = UsdPhysics.MassAPI.Apply(prim)
        mass, com, principal, axes = _link_mass(model, frames, link)
        mass_api.CreateMassAttr(mass)
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*(float(c) for c in com)))
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*(float(i) for i in principal)))
        w, x, y, z = (float(v) for v in axes)
        mass_api.CreatePrincipalAxesAttr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
        if model.body_parentid[link] == 0:
            UsdPhysics.ArticulationRootAPI.Apply(prim)
            PhysxSchema.PhysxArticulationAPI.Apply(
                prim
            ).CreateEnabledSelfCollisionsAttr(self_collisions)
        for kind in ("visual", "collision"):
            UsdGeom.Scope.Define(stage, f"{path}/{kind}")

    # Welded bodies with sites (lidar) become frames below their link.
    welded_frame = {}
    for b, f in frames.items():
        link_path = paths[model.body(f.link).name]
        if b == f.link:
            welded_frame[b] = link_path
            continue
        p = f"{link_path}/{_safe(model.body(b).name)}"
        _set_pose(UsdGeom.Xform.Define(stage, p).GetPrim(), f.pos, _mat2quat(f.rot))
        welded_frame[b] = p

    for s in range(model.nsite):
        if model.site(s).name in skip_sites:
            continue
        b = int(model.site_bodyid[s])
        p = f"{welded_frame[b]}/{_safe(model.site(s).name)}"
        _set_pose(UsdGeom.Xform.Define(stage, p).GetPrim(), model.site_pos[s], model.site_quat[s])

    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b == 0:
            continue
        f = frames[b]
        group = int(model.geom_group[g])
        if group not in (VISUAL_GROUP, COLLISION_GROUP):
            continue
        kind = "visual" if group == VISUAL_GROUP else "collision"
        name = _safe(model.geom(g).name or f"geom_{g}")
        path = f"{paths[model.body(f.link).name]}/{kind}/{name}"
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            geom = _author_mesh(stage, path, model, model.geom_dataid[g], _geom_color(model, g))
        else:
            geom = _author_primitive(stage, path, model, g)
            geom.CreateDisplayColorAttr([_geom_color(model, g)])
        r_bg = np.zeros(9)
        mujoco.mju_quat2Mat(r_bg, model.geom_quat[g])
        pos = f.pos + f.rot @ model.geom_pos[g]
        rot = f.rot @ r_bg.reshape(3, 3)
        xform = UsdGeom.Xformable(geom)
        ops = xform.GetOrderedXformOps()
        xform.ClearXformOpOrder()
        xform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*pos))
        xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(_quat(_mat2quat(rot)))
        for op in ops:  # keep the box scale after the pose
            xform.AddXformOp(op.GetOpType(), op.GetPrecision()).Set(op.Get())
        if kind == "collision":
            if not render_collision:
                geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
            UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
            UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(
                _friction_material(stage, root, float(model.geom_friction[g][0])),
                UsdShade.Tokens.weakerThanDescendants,
                "physics",
            )
            if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                UsdPhysics.MeshCollisionAPI.Apply(geom.GetPrim()).CreateApproximationAttr(
                    UsdPhysics.Tokens.convexHull
                )

    joints = []
    UsdGeom.Scope.Define(stage, f"{root}/joints")
    for j in range(model.njnt):
        kind = model.jnt_type[j]
        if kind == mujoco.mjtJoint.mjJNT_FREE:
            continue
        if kind != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Only hinge joints are supported, got {model.joint(j).name}")
        child = int(model.jnt_bodyid[j])
        parent = int(model.body_parentid[child])
        parent_link = frames[parent].link
        name = model.joint(j).name
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root}/joints/{_safe(name)}")
        joint.CreateBody0Rel().SetTargets([paths[model.body(parent_link).name]])
        joint.CreateBody1Rel().SetTargets([paths[model.body(child).name]])
        # Joint frame = child body frame at q = 0, moved to the hinge anchor, with
        # the hinge axis as Z, so that USD angle == MuJoCo qpos (sign and zero).
        axis = model.jnt_axis[j]
        align = np.zeros(4)
        mujoco.mju_quatZ2Vec(align, axis)
        r_align = np.zeros(9)
        mujoco.mju_quat2Mat(r_align, align)
        r_align = r_align.reshape(3, 3)
        r_cb = np.zeros(9)
        mujoco.mju_quat2Mat(r_cb, model.body_quat[child])
        r_pc = frames[parent].rot @ r_cb.reshape(3, 3)  # parent link <- child (q=0)
        p_pc = frames[parent].pos + frames[parent].rot @ model.body_pos[child]
        anchor = model.jnt_pos[j]
        joint.CreateLocalPos0Attr(Gf.Vec3f(*(float(v) for v in p_pc + r_pc @ anchor)))
        joint.CreateLocalRot0Attr(Gf.Quatf(*(float(v) for v in _mat2quat(r_pc @ r_align))))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*(float(v) for v in anchor)))
        joint.CreateLocalRot1Attr(Gf.Quatf(*(float(v) for v in align)))
        joint.CreateAxisAttr("Z")
        if model.jnt_limited[j]:
            lo, hi = np.rad2deg(model.jnt_range[j])
            joint.CreateLowerLimitAttr(float(lo))
            joint.CreateUpperLimitAttr(float(hi))
        prim = joint.GetPrim()
        drive = UsdPhysics.DriveAPI.Apply(prim, "angular")
        # Torque is computed in Python (PD -> voltage -> DC motor); no PhysX gains.
        drive.CreateTypeAttr("force")
        drive.CreateStiffnessAttr(0.0)
        drive.CreateDampingAttr(0.0)
        physx_joint = PhysxSchema.PhysxJointAPI.Apply(prim)
        # PhysX starts articulations from the joint state, not the authored link
        # poses: author the requested pose (degrees) so play() starts there.
        prim.ApplyAPI("PhysicsJointStateAPI", "angular")
        prim.CreateAttribute("state:angular:physics:position", Sdf.ValueTypeNames.Float).Set(
            float(np.rad2deg(data.qpos[model.jnt_qposadr[j]]))
        )
        prim.CreateAttribute("state:angular:physics:velocity", Sdf.ValueTypeNames.Float).Set(0.0)
        dof = model.jnt_dofadr[j]
        physx_joint.CreateArmatureAttr(float(model.dof_armature[dof]))
        # MuJoCo frictionloss is a Coulomb torque; PhysX 5 joint-axis friction
        # efforts are the same quantity (N m for an angular axis).
        prim.ApplyAPI("PhysxJointAxisAPI", "angular")
        for attr in ("staticFrictionEffort", "dynamicFrictionEffort"):
            prim.CreateAttribute(
                f"physxJointAxis:angular:{attr}", Sdf.ValueTypeNames.Float
            ).Set(float(model.dof_frictionloss[dof]))
        joints.append(name)

    sites = {
        model.site(s).name: f"{welded_frame[int(model.site_bodyid[s])]}/{_safe(model.site(s).name)}"
        for s in range(model.nsite)
    }
    return {"joints": joints, "links": paths, "sites": sites}
