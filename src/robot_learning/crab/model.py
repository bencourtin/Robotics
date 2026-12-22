"""Generador paramétrico del MJCF del cangrejo: 6 patas de locomoción + 2 brazos con pinza.

Inspirado en el render de referencia (EX-06 "Terrain Explorer"): cuerpo voluminoso con
cabeza de cámaras, patas en arco con la rodilla alta, y dos brazos delanteros con codo,
muñeca y pinza de dos mandíbulas.

MODELADO FÍSICO (valores TÍPICOS, sin hardware real todavía):
  - Masas: cada servo es una masa concentrada en su articulación; la estructura (aluminio /
    fibra de carbono) es ligera. Batería abajo en el torso, electrónica arriba, sensores en
    la cabeza. Así las inercias que calcula MuJoCo salen de una distribución realista y no
    de "densidad uniforme".
  - Articulaciones: inercia del rotor reflejada por la reductora (armature), fricción seca
    (frictionloss) y viscosa (damping).
  - Actuadores: tipo "motor" (torque). El PD y la curva torque-velocidad del servo se
    calculan en servo.py, como lo haría la electrónica de un servo real.
  - Contacto: pies y mandíbulas de goma (fricción alta + torsional), resto de aluminio.
  - Sensores: IMU en el torso, posición/velocidad/torque de cada articulación, y fuerza de
    contacto (touch) en cada pie.

Convenciones (marco del torso): +x = frente, +y = izquierda, +z = arriba.
Cada pata se define en su PROPIO marco local, donde la pata apunta hacia +x local.
OJO: el compilador usa angle="radian", así que todos los euler/rangos van en radianes.
"""
from __future__ import annotations

import numpy as np

# ------------------------------- GEOMETRÍA (m) -------------------------------
TORSO = (0.20, 0.14, 0.05)  # semiejes x, y, z de la caja del torso
COXA, FEMUR, TIBIA = 0.05, 0.11, 0.25
LEG_R = 0.016  # radio de las cápsulas de las patas
FOOT_R = 0.022
LEG_X = (0.11, 0.0, -0.11)  # posición de las 3 patas por lado a lo largo de x
# Abanico: las patas delanteras se abren hacia delante y las traseras hacia atrás (rad).
# Sin esto los pies de patas vecinas quedan a 11 cm y chocan con pasos de más de ~6 cm.
LEG_SPLAY = (0.6, 0.0, -0.6)

# Postura de pie por pata (cadera, fémur, tibia) en rad. El fémur SUBE (-0.6) y la tibia
# baja casi vertical (ángulo total = -0.6 + 2.1 = 1.5 rad) -> el arco de la referencia.
STAND = (0.0, -0.6, 2.1)

# Brazo: hombro-guiñada, hombro-cabeceo, codo, muñeca. La pinza se abre con ctrl en [0, 1.8].
ARM_UPPER, ARM_FORE, CLAW_LEN = 0.11, 0.13, 0.07
ARM_STAND = (0.25, -0.5, 1.4, -0.6)  # guiñada (hacia fuera), hombro, codo, muñeca
CLAW_OPEN = 1.0  # suma de los ángulos de las dos mandíbulas

# Límites articulares (rad). Los usan el XML y la cinemática (kinematics.py).
LEG_LIMITS = {"hip": (-0.9, 0.9), "knee1": (-1.6, 1.0), "knee2": (0.8, 2.9)}
ARM_LIMITS = {"yaw": (-1.0, 1.0), "pitch": (-1.9, 1.3), "elbow": (-0.2, 2.4), "wrist": (-1.5, 1.5)}
# Montaje del hombro: adelantado 1.5 cm respecto al borde del torso para que el brazo pueda
# girar hacia dentro sin chocar con él.
ARM_MOUNT_X = TORSO[0] + 0.015
ARM_SHOULDER_Y, ARM_SHOULDER_Z, ARM_OFFSET = 0.09, -0.02, 0.03
HAND_JAW_X = 0.04  # distancia muñeca -> bisagras de las mandíbulas

# ---------------------------- PRESUPUESTO DE MASAS (kg) ----------------------------
# Servos (valores típicos de servos robóticos con reductora):
M_SERVO_BIG = 0.165    # ~10 Nm: caderas, rodillas, hombros
M_SERVO_SMALL = 0.080  # ~4 Nm: codo, muñeca
M_SERVO_GRIP = 0.060   # pinza
# Torso
M_SHELL = 0.90         # carcasa/chasis (la caja de colisión)
M_BATTERY = 1.00       # batería LiPo, montada ABAJO para bajar el centro de masas
M_ELECTRONICS = 0.40   # computadora + drivers (módulo superior trasero)
M_CAMERA, M_LIDAR = 0.15, 0.15
# Estructura de las patas (sin servos)
M_COXA, M_FEMUR, M_TIBIA, M_FOOT = 0.03, 0.06, 0.09, 0.02
# Estructura de los brazos (sin servos)
M_BRACKET, M_UPPER, M_FORE, M_HAND, M_JAW = 0.03, 0.05, 0.04, 0.03, 0.02

# ------------------------------ DINÁMICA ARTICULAR ------------------------------
# armature = inercia del rotor reflejada (I_rotor · N²), frictionloss = fricción seca de la
# reductora (N·m), damping = fricción viscosa (N·m·s/rad).
JOINT_BIG = dict(armature=0.010, frictionloss=0.10, damping=0.10)
JOINT_SMALL = dict(armature=0.004, frictionloss=0.05, damping=0.05)
JOINT_JAW = dict(armature=0.001, frictionloss=0.02, damping=0.02)

# ----------------------------------- CONTACTO -----------------------------------
# friction = "deslizamiento torsional rodadura". MuJoCo usa el MÁXIMO de los dos geoms.
F_RUBBER = "1.2 0.01 0.001"     # goma (pies, mandíbulas)
F_ALU = "0.5 0.005 0.0001"      # aluminio/plástico (estructura)
F_FLOOR = "0.8 0.005 0.0001"    # suelo tipo hormigón/madera: la goma de los pies domina
# solref = (constante de tiempo, amortiguamiento): contacto algo más rígido que el por
# defecto (0.02); debe ser >= 2·timestep (0.004) para ser estable.
FOOT_CONTACT = 'condim="4" solref="0.008 1" solimp="0.95 0.99 0.001"'

# Colores (RGBA) inspirados en el render: placas claras, mecánica oscura, acentos naranja.
C_PLATE, C_DARK, C_ORANGE = "0.86 0.85 0.80 1", "0.17 0.17 0.19 1", "0.95 0.45 0.10 1"
VIS = 'contype="0" conaffinity="0"'   # geom solo visual/másico: no colisiona


def _rng(limits: dict, joint: str) -> str:
    """Texto 'min max' de un rango articular para el atributo range del XML."""
    lo, hi = limits[joint]
    return f"{lo} {hi}"


def _jdyn(p: dict) -> str:
    return " ".join(f'{k}="{v}"' for k, v in p.items())


def _servo(pos: str, mass: float, size: float, rgba: str = C_DARK) -> str:
    """Servo como caja pequeña con su masa: concentra la inercia en la articulación."""
    return f'<geom type="box" pos="{pos}" size="{size} {size} {size}" mass="{mass}" rgba="{rgba}" {VIS}/>'


def _leg(name: str, x: float, side: int, splay: float) -> str:
    """XML de una pata. side=+1 izquierda, -1 derecha. Devuelve el <body> completo.

    Dónde va cada servo: el de la cadera está fijo al torso (ver build_xml); el de knee1 va
    al final de la coxa y el de knee2 al final del fémur (cada servo pertenece al cuerpo
    "padre" de la articulación que mueve).
    """
    px, py = x, side * TORSO[1]
    yaw = side * (np.pi / 2 - splay)  # gira el marco local: hacia el lado, abierto en abanico
    return f"""
      <body name="{name}_coxa" pos="{px} {py} 0" euler="0 0 {yaw}">
        <joint name="{name}_hip" axis="0 0 1" range="{_rng(LEG_LIMITS, 'hip')}" {_jdyn(JOINT_BIG)}/>
        <geom type="capsule" fromto="0 0 0 {COXA} 0 0" size="{LEG_R}" mass="{M_COXA}" rgba="{C_DARK}" friction="{F_ALU}"/>
        {_servo(f"{COXA} 0 0", M_SERVO_BIG, 0.02, C_ORANGE)}
        <body name="{name}_femur" pos="{COXA} 0 0">
          <joint name="{name}_knee1" axis="0 1 0" range="{_rng(LEG_LIMITS, 'knee1')}" {_jdyn(JOINT_BIG)}/>
          <geom type="capsule" fromto="0 0 0 {FEMUR} 0 0" size="{LEG_R}" mass="{M_FEMUR}" rgba="{C_DARK}" friction="{F_ALU}"/>
          {_servo(f"{FEMUR} 0 0", M_SERVO_BIG, 0.02)}
          <body name="{name}_tibia" pos="{FEMUR} 0 0">
            <joint name="{name}_knee2" axis="0 1 0" range="{_rng(LEG_LIMITS, 'knee2')}" {_jdyn(JOINT_BIG)}/>
            <!-- Tibia: placa clara larga (la "pierna" blanca del render) -->
            <geom type="capsule" fromto="0 0 0 {TIBIA} 0 0" size="{LEG_R*1.2}" mass="{M_TIBIA}" rgba="{C_PLATE}" friction="{F_ALU}"/>
            <!-- Pie de goma: fricción alta + torsional (condim 4) y contacto algo más rígido -->
            <geom name="{name}_foot" type="sphere" pos="{TIBIA} 0 0" size="{FOOT_R}"
                  mass="{M_FOOT}" friction="{F_RUBBER}" {FOOT_CONTACT} rgba="{C_DARK}"/>
            <!-- Zona del sensor de contacto: algo más grande que el pie para captar su fuerza -->
            <site name="{name}_foot_site" pos="{TIBIA} 0 0" size="{FOOT_R + 0.004}" rgba="0 0 0 0"/>
            <!-- Sensor de la tibia (sin la zona del pie): detecta choques con obstáculos en vuelo -->
            <site name="{name}_shin_site" type="capsule" fromto="0.02 0 0 {TIBIA - FOOT_R - 0.012} 0 0"
                  size="{LEG_R * 1.2 + 0.004}" rgba="0 0 0 0"/>
          </body>
        </body>
      </body>"""


def _arm(name: str, side: int) -> str:
    """XML de un brazo con muñeca y pinza de dos mandíbulas (una por lado, bisagras en z).

    Servos: guiñada fijo al torso (ver build_xml); cabeceo al final del soporte del hombro;
    codo al final del brazo; muñeca al final del antebrazo; pinza en la mano.
    """
    jaw_len, jaw_y = CLAW_LEN, 0.014
    return f"""
      <body name="{name}_shoulder" pos="{ARM_MOUNT_X} {side * ARM_SHOULDER_Y} {ARM_SHOULDER_Z}">
        <joint name="{name}_yaw" axis="0 0 1" range="{_rng(ARM_LIMITS, 'yaw')}" {_jdyn(JOINT_BIG)}/>
        <geom type="capsule" fromto="0 0 0 {ARM_OFFSET} 0 0" size="0.014" mass="{M_BRACKET}" rgba="{C_DARK}" friction="{F_ALU}"/>
        {_servo(f"{ARM_OFFSET} 0 0", M_SERVO_BIG, 0.02)}
        <body name="{name}_upper" pos="{ARM_OFFSET} 0 0">
          <joint name="{name}_pitch" axis="0 1 0" range="{_rng(ARM_LIMITS, 'pitch')}" {_jdyn(JOINT_BIG)}/>
          <geom type="capsule" fromto="0 0 0 {ARM_UPPER} 0 0" size="0.017" mass="{M_UPPER}" rgba="{C_PLATE}" friction="{F_ALU}"/>
          {_servo(f"{ARM_UPPER} 0 0", M_SERVO_SMALL, 0.016, C_ORANGE)}
          <body name="{name}_fore" pos="{ARM_UPPER} 0 0">
            <joint name="{name}_elbow" axis="0 1 0" range="{_rng(ARM_LIMITS, 'elbow')}" {_jdyn(JOINT_SMALL)}/>
            <geom type="capsule" fromto="0 0 0 {ARM_FORE} 0 0" size="0.015" mass="{M_FORE}" rgba="{C_PLATE}" friction="{F_ALU}"/>
            {_servo(f"{ARM_FORE} 0 0", M_SERVO_SMALL, 0.015)}
            <body name="{name}_hand" pos="{ARM_FORE} 0 0">
              <joint name="{name}_wrist" axis="0 1 0" range="{_rng(ARM_LIMITS, 'wrist')}" {_jdyn(JOINT_SMALL)}/>
              <geom type="box" pos="0.02 0 0" size="0.02 0.022 0.016" mass="{M_HAND}" rgba="{C_DARK}" friction="{F_ALU}"/>
              {_servo("0.02 0 0", M_SERVO_GRIP, 0.012)}
              <!-- Mandíbulas de goma A (abre hacia +y) y B (abre hacia -y). Un solo actuador
                   sobre el tendón qA - qB las abre/cierra a la vez. -->
              <body name="{name}_jawA" pos="{HAND_JAW_X} {jaw_y} 0">
                <joint name="{name}_jawA" axis="0 0 1" range="0 0.9" {_jdyn(JOINT_JAW)}/>
                <geom name="{name}_jawA_g" type="box" pos="{jaw_len/2} 0 0" size="{jaw_len/2} 0.005 0.014"
                      mass="{M_JAW}" friction="{F_RUBBER}" condim="4" rgba="{C_DARK}"/>
              </body>
              <body name="{name}_jawB" pos="{HAND_JAW_X} {-jaw_y} 0">
                <joint name="{name}_jawB" axis="0 0 1" range="-0.9 0" {_jdyn(JOINT_JAW)}/>
                <geom name="{name}_jawB_g" type="box" pos="{jaw_len/2} 0 0" size="{jaw_len/2} 0.005 0.014"
                      mass="{M_JAW}" friction="{F_RUBBER}" condim="4" rgba="{C_DARK}"/>
              </body>
            </body>
          </body>
        </body>
      </body>"""


def _torso_internals() -> str:
    """Masas internas del torso (no colisionan): batería, electrónica, sensores y servos fijos."""
    tx, ty, tz = TORSO
    parts = [
        # Batería abajo y centrada: baja el centro de masas (más estabilidad).
        f'<geom type="box" pos="-0.02 0 {-tz + 0.02}" size="0.08 0.05 0.018" mass="{M_BATTERY}" rgba="0.1 0.1 0.1 1" {VIS}/>',
        # Módulo superior trasero (electrónica), visible como en el render.
        f'<geom type="box" pos="-0.1 0 {tz + 0.02}" size="0.09 0.08 0.02" mass="{M_ELECTRONICS}" rgba="{C_DARK}" {VIS}/>',
        # Cabeza con cámara, lidar y antena.
        f'<geom type="box" pos="{tx + 0.01} 0 0.0" size="0.03 0.10 0.035" mass="{M_CAMERA}" rgba="{C_DARK}" {VIS}/>',
        f'<geom type="cylinder" pos="{tx + 0.04} 0 0.0" euler="0 1.5708 0" size="0.03 0.012" mass="0.001" rgba="0.1 0.1 0.3 1" {VIS}/>',
        f'<geom type="cylinder" pos="0.05 0 {tz + 0.025}" size="0.04 0.025" mass="{M_LIDAR}" rgba="{C_DARK}" {VIS}/>',
        f'<geom type="capsule" fromto="-0.12 0.10 {tz} -0.12 0.10 {tz + 0.15}" size="0.004" mass="0.001" rgba="{C_DARK}" {VIS}/>',
    ]
    # Servos de cadera (6) y de guiñada de hombro (2): fijos al chasis, junto a su articulación.
    for side in (1, -1):
        for x in LEG_X:
            parts.append(_servo(f"{x} {side * (ty - 0.025)} 0", M_SERVO_BIG, 0.02))
        parts.append(_servo(f"{ARM_MOUNT_X - 0.035} {side * ARM_SHOULDER_Y} {ARM_SHOULDER_Z}", M_SERVO_BIG, 0.02))
    return "\n      ".join(parts)


def actuator_names() -> list[str]:
    """Orden de los actuadores (lo comparten el XML, servo.py y stand_ctrl)."""
    names = [f"{s}{i}_{j}" for s in "LR" for i in range(3) for j in ("hip", "knee1", "knee2")]
    for a in ("armL", "armR"):
        names += [f"{a}_{j}" for j in ("yaw", "pitch", "elbow", "wrist", "claw")]
    return names


def _terrain(max_h: float, seed: int, tile: float = 0.15) -> str:
    """Terreno irregular: baldosas cuadradas de altura aleatoria en [0, max_h].

    Empieza a 0.5 m delante del robot (x > 0.5) para que arranque en suelo plano.
    """
    rng = np.random.default_rng(seed)
    out = []
    for ix, x in enumerate(np.arange(0.5, 3.0, tile)):
        for iy, y in enumerate(np.arange(-1.0, 1.0, tile)):
            h = rng.uniform(0.0, max_h)
            if h < 0.002:
                continue
            g = 0.45 + 0.25 * h / max_h
            out.append(f'<geom type="box" pos="{x + tile/2:.3f} {y + tile/2:.3f} {h/2:.4f}" '
                       f'size="{tile/2:.3f} {tile/2:.3f} {h/2:.4f}" rgba="{g:.2f} {g:.2f} {g+0.02:.2f} 1" friction="{F_FLOOR}"/>')
    return "\n    ".join(out)


def _hfield_xml(hf: dict):
    """Asset + geom del heightmap y los obstáculos sueltos (ver terrain.generate)."""
    rx, ry, span, base = hf["size"]
    asset = (f'<hfield name="terrain" nrow="{hf["nrow"]}" ncol="{hf["ncol"]}" '
             f'size="{rx} {ry} {span} {base}" elevation="{hf["elevation"]}"/>')
    px, py, pz = hf["pos"]
    geoms = [f'<geom name="terrain" type="hfield" hfield="terrain" pos="{px} {py} {pz}" '
             f'rgba="0.55 0.53 0.5 1" friction="{F_FLOOR}"/>']
    for k, o in enumerate(hf.get("obstacles", [])):
        # Ocultos en violeta (para quien mira el video; el robot no los tiene en su mapa).
        rgba = "0.55 0.35 0.7 1" if o.hidden else "0.45 0.4 0.35 1"
        geoms.append(f'<geom name="obst{k}" type="box" pos="{o.pos[0]} {o.pos[1]} {o.pos[2]}" '
                     f'size="{o.size[0]} {o.size[1]} {o.size[2]}" rgba="{rgba}" friction="{F_FLOOR}"/>')
    return asset, "\n    ".join(geoms)


def build_xml(with_object: bool = True, terrain_h: float = 0.0, terrain_seed: int = 0,
              hfield: dict | None = None) -> str:
    """Devuelve el XML completo (suelo + cangrejo + objeto opcional + terreno opcional).

    terrain_h > 0 agrega baldosas de hasta esa altura (m) delante del robot.
    hfield = terrain.generate(spec).hfield -> heightmap de MuJoCo (reemplaza al plano).
    """
    legs = []
    for side, tag in ((+1, "L"), (-1, "R")):
        for i, (x, splay) in enumerate(zip(LEG_X, LEG_SPLAY)):
            legs.append(_leg(f"{tag}{i}", x, side, splay))
    arms = [_arm("armL", +1), _arm("armR", -1)]

    # Actuadores de TORQUE ("motor"). El ctrl es el torque en N·m; lo calcula servo.py con el
    # PD interno y la curva torque-velocidad. forcerange es solo un tope de seguridad.
    acts, tendons, sensors = [], [], []
    for n in actuator_names():
        if n.endswith("claw"):
            a = n.split("_")[0]
            # Tendón "fijo": longitud = qA - qB. Un único actuador mueve las dos mandíbulas.
            tendons.append(f'<fixed name="{a}_claw_t"><joint joint="{a}_jawA" coef="1"/>'
                           f'<joint joint="{a}_jawB" coef="-1"/></fixed>')
            acts.append(f'<motor name="{n}" tendon="{a}_claw_t" forcerange="-3 3"/>')
            sensors.append(f'<tendonpos name="{n}_pos" tendon="{a}_claw_t"/>')
        else:
            acts.append(f'<motor name="{n}" joint="{n}" forcerange="-12 12"/>')
            sensors.append(f'<jointpos name="{n}_pos" joint="{n}"/>')
            sensors.append(f'<jointvel name="{n}_vel" joint="{n}"/>')
        sensors.append(f'<actuatorfrc name="{n}_frc" actuator="{n}"/>')
    # IMU: orientación, velocidad angular (giróscopo), aceleración (acelerómetro), velocidad lineal.
    sensors = ['<framequat name="imu_quat" objtype="site" objname="imu"/>',
               '<gyro name="imu_gyro" site="imu"/>',
               '<accelerometer name="imu_acc" site="imu"/>',
               '<velocimeter name="imu_vel" site="imu"/>'] + sensors
    # Fuerza normal en cada pie (suma de contactos dentro de la esfera del site).
    sensors += [f'<touch name="{s}{i}_touch" site="{s}{i}_foot_site"/>' for s in "LR" for i in range(3)]
    sensors += [f'<touch name="{s}{i}_shin" site="{s}{i}_shin_site"/>' for s in "LR" for i in range(3)]

    obj = ""
    if with_object:
        obj = """
    <body name="cube" pos="0.55 0 0.025">
      <freejoint/>
      <geom type="box" size="0.025 0.025 0.025" mass="0.05" rgba="0.9 0.3 0.2 1"
            friction="0.8 0.005 0.0001"/>
    </body>"""

    if hfield is not None:
        hf_asset, floor = _hfield_xml(hfield)
    else:
        hf_asset = ""
        floor = f'<geom name="floor" type="plane" size="5 5 0.1" rgba="0.5 0.5 0.52 1" friction="{F_FLOOR}"/>'

    return f"""<mujoco model="crab">
  <compiler angle="radian"/>
  <!-- cone="elliptic" + impratio alto: sin esto el contacto blando de MuJoCo "repta" (creep):
       en una pendiente de 10° los pies se deslizaban ~6 mm/s aunque la fricción sobraba. -->
  <option timestep="0.002" integrator="implicitfast" gravity="0 0 -9.81" cone="elliptic" impratio="100"/>
  <visual>
    <global offwidth="1280" offheight="720"/>
    <headlight ambient="0.25 0.25 0.25" diffuse="0.5 0.5 0.5"/>
  </visual>
  <default>
    <geom condim="3" friction="{F_ALU}"/>
  </default>
  <asset>
    {hf_asset}
  </asset>
  <worldbody>
    <light pos="0 0 2" dir="0 0 -1"/>
    <light pos="3 0 3" dir="0 0 -1" diffuse="0.4 0.4 0.4"/>
    {floor}
    {_terrain(terrain_h, terrain_seed) if terrain_h > 0 else ""}
    <body name="torso" pos="0 0 0.32">
      <freejoint name="root"/>
      <site name="imu" pos="0 0 0" size="0.01" rgba="0 0 0 0"/>
      <geom name="torso_geom" type="box" size="{TORSO[0]} {TORSO[1]} {TORSO[2]}" mass="{M_SHELL}" rgba="{C_PLATE}"/>
      {_torso_internals()}
      {''.join(legs)}
      {''.join(arms)}
    </body>{obj}
  </worldbody>
  <tendon>
    {''.join(tendons)}
  </tendon>
  <actuator>
    {chr(10).join('    ' + a for a in acts)}
  </actuator>
  <sensor>
    {chr(10).join('    ' + s for s in sensors)}
  </sensor>
</mujoco>
"""


def stand_height() -> float:
    """Altura del torso con la postura de pie y los pies justo tocando el suelo (sin caída)."""
    return FEMUR * np.sin(STAND[1]) + TIBIA * np.sin(STAND[1] + STAND[2]) + FOOT_R


def stand_ctrl(model=None) -> np.ndarray:
    """Objetivos de POSICIÓN de pie (en el orden de actuator_names) con la pinza abierta.

    Ojo: ya no es el ctrl de MuJoCo (que ahora es torque): es la entrada de servo.py.
    """
    arm_k = {"yaw": 0, "pitch": 1, "elbow": 2, "wrist": 3}
    out = []
    for name in actuator_names():
        part = name.split("_")[1]
        if name.startswith("arm"):
            if part == "claw":
                out.append(CLAW_OPEN)
            else:
                side = 1 if name[3] == "L" else -1
                # Solo la guiñada cambia de signo según el lado (separa las pinzas hacia fuera).
                out.append(ARM_STAND[arm_k[part]] * (side if part == "yaw" else 1))
        else:
            out.append(STAND[{"hip": 0, "knee1": 1, "knee2": 2}[part]])
    return np.array(out)
