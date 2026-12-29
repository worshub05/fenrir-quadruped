"""Parametric MJCF generator for FENRIR.

Leg length, payload mass and actuator torque limits are parameters, so the
leg-length x payload x achievable-gait sweep costs nothing extra.
Writes an MJX-compatible model: primitive geoms only, no meshes.
"""
import argparse
import math
import os

LEGS = (("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1))


def build(femur=0.40, tibia=0.40, hip_height=0.65, body_len=1.00, body_width=0.34,
          body_h=0.26, torso_mass=70.0, hip_mass=4.0, femur_mass=5.0,
          tibia_mass=3.0, foot_mass=0.5, foot_r=0.045,
          payload_mass=180.0, payload_z=0.26, payload_x=0.0,
          rider=True, rider_cg=0.35, rider_k=1500.0, rider_c=150.0,
          tau_abduct=450.0, tau_hip=750.0, tau_knee=1000.0,
          kp=4000.0, kd=100.0, scale=1.0):
    # --- scaling: lengths by s, masses by s^3, torques by s^4 ---
    s = scale
    femur, tibia, hip_height = femur*s, tibia*s, hip_height*s
    body_len, body_width, body_h = body_len*s, body_width*s, body_h*s
    foot_r, payload_z, payload_x = foot_r*s, payload_z*s, payload_x*s
    torso_mass, hip_mass = torso_mass*s**3, hip_mass*s**3
    femur_mass, tibia_mass, foot_mass = femur_mass*s**3, tibia_mass*s**3, foot_mass*s**3
    payload_mass = payload_mass*s**3
    rider_cg = rider_cg*s
    rider_k, rider_c = rider_k*s**5, rider_c*s**4
    tau_abduct, tau_hip, tau_knee = tau_abduct*s**4, tau_hip*s**4, tau_knee*s**4
    kp, kd = kp*s**4, kd*s**4

    # hip_height is the hip joint height above ground; the hip joints sit at the
    # base body origin, so base_z == hip_height and the leg must span to foot_r.
    L = (femur + tibia) / 2.0
    d = hip_height - foot_r
    ratio = d / (2.0 * L)
    if not 0.0 < ratio <= 1.0:
        raise ValueError(f"hip-to-foot {d:.3f} outside leg reach 0..{2*L:.3f}")
    phi = math.acos(ratio)
    th_hip, th_knee = phi, -2.0 * phi
    hx, hy = body_len / 2.0 - 0.06*s, body_width / 2.0
    base_z = hip_height

    legs_xml, act_xml, home = [], [], []
    for name, sx, sy in LEGS:
        px, py = sx * hx, sy * hy
        legs_xml.append(f"""
      <body name="{name}_hip" pos="{px:.4f} {py:.4f} 0">
        <joint name="{name}_abduct" axis="1 0 0" range="-0.6 0.6"/>
        <geom type="capsule" fromto="0 0 0 0 {sy*0.055*s:.4f} 0" size="{0.055*s:.4f}"
              mass="{hip_mass:.4f}" rgba=".85 .87 .9 1"/>
        <body name="{name}_femur" pos="0 {sy*0.075*s:.4f} 0">
          <joint name="{name}_hip" axis="0 1 0" range="-1.5 2.0"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-femur:.4f}" size="{0.045*s:.4f}"
                mass="{femur_mass:.4f}" rgba=".95 .96 .98 1"/>
          <body name="{name}_tibia" pos="0 0 {-femur:.4f}">
            <joint name="{name}_knee" axis="0 1 0" range="-2.6 -0.2"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-tibia:.4f}" size="{0.030*s:.4f}"
                  mass="{tibia_mass:.4f}" rgba=".80 .83 .88 1"/>
            <geom name="{name}" type="sphere" pos="0 0 {-tibia:.4f}" size="{foot_r:.4f}"
                  mass="{foot_mass:.4f}" rgba=".12 .14 .18 1"
                  friction="0.9 0.02 0.01" priority="1" condim="6"/>
          </body>
        </body>
      </body>""")
        for j, tau in ((f"{name}_abduct", tau_abduct), (f"{name}_hip", tau_hip),
                       (f"{name}_knee", tau_knee)):
            lo, hi = {"abduct": (-0.6, 0.6), "hip": (-1.5, 2.0),
                      "knee": (-2.6, -0.2)}[j.split("_")[-1]]
            act_xml.append(f'    <position name="{j}" joint="{j}" kp="{kp:.1f}" '
                           f'kv="{kd:.1f}" ctrlrange="{lo} {hi}" '
                           f'forcerange="{-tau:.1f} {tau:.1f}"/>')
        home += [0.0, th_hip, th_knee]

    if rider:
        payload_xml = f"""
      <body name="rider" pos="{payload_x:.4f} 0 {payload_z:.4f}">
        <joint name="rider_pitch" axis="0 1 0" range="-0.5 0.5"
               stiffness="{rider_k:.2f}" damping="{rider_c:.2f}" armature="0"/>
        <joint name="rider_roll" axis="1 0 0" range="-0.4 0.4"
               stiffness="{rider_k:.2f}" damping="{rider_c:.2f}" armature="0"/>
        <geom type="box" pos="0 0 {rider_cg:.4f}"
              size="{0.22*s:.4f} {0.14*s:.4f} {0.28*s:.4f}"
              mass="{payload_mass:.4f}" rgba=".16 .18 .22 1"/>
      </body>"""
        home_rider = " 0.0000 0.0000"
    else:
        payload_xml = f"""
      <geom type="box" pos="{payload_x:.4f} 0 {payload_z:.4f}"
            size="{0.26*s:.4f} {0.14*s:.4f} {0.10*s:.4f}"
            mass="{payload_mass:.4f}" rgba=".16 .18 .22 1"/>"""
        home_rider = ""

    hq = " ".join(f"{v:.4f}" for v in home) + home_rider
    return f"""<mujoco model="fenrir">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" iterations="4" ls_iterations="8" integrator="implicitfast"/>
  <default>
    <geom condim="3" friction="0.8 0.02 0.01"/>
    <joint damping="{0.6*s**4:.4f}" armature="{0.02*s**5:.6f}"/>
  </default>

  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse=".8 .8 .8"/>
    <geom name="floor" type="plane" size="0 0 .05" rgba=".55 .58 .62 1"
          friction="0.9 0.02 0.01" condim="3"/>
    <body name="base" pos="0 0 {base_z:.4f}">
      <freejoint/>
      <geom type="box" size="{body_len/2:.4f} {body_width/2:.4f} {body_h/2:.4f}"
            mass="{torso_mass:.4f}" rgba=".93 .95 .97 1"/>
      <site name="imu" pos="0 0 0"/>{''.join(legs_xml)}{payload_xml}
    </body>
  </worldbody>

  <actuator>
{chr(10).join(act_xml)}
  </actuator>

  <keyframe>
    <key name="home" qpos="0 0 {base_z:.4f} 1 0 0 0 {hq}"/>
  </keyframe>
</mujoco>
"""


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--femur", type=float, default=0.40)
    p.add_argument("--tibia", type=float, default=0.40)
    p.add_argument("--hip-height", type=float, default=0.65)
    p.add_argument("--payload", type=float, default=180.0)
    p.add_argument("--payload-x", type=float, default=0.0)
    p.add_argument("--tau-knee", type=float, default=1000.0)
    p.add_argument("--scale", type=float, default=1.0)
    p.add_argument("--no-rider", action="store_true")
    p.add_argument("-o", "--out", default="fenrir.xml")
    a = p.parse_args()
    xml = build(femur=a.femur, tibia=a.tibia, hip_height=a.hip_height,
                payload_mass=a.payload, payload_x=a.payload_x,
                tau_knee=a.tau_knee, scale=a.scale, rider=not a.no_rider)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write(xml)
    print(f"wrote {a.out}")
