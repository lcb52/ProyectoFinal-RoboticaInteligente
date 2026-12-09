"""
Nodo ROS2 que ejecuta las políticas entrenadas (pick + place) en bucle cerrado.

Compatible con el formato de .pt generado por el notebook RI_P2.ipynb:
    {
        "model_state_dict": ...,
        "x_mean": ..., "x_std": ...,
        "y_mean": ..., "y_std": ...,
    }

La red predice velocidad articular normalizada (v_target). En cada paso:
    v      = v_MLP + K_P * (goal - q)        # feedforward + feedback residual
    q_next = q + v * TRAJ_DT_SEC             # integración
Se limita |v| a V_MAX y se publica (q_next, v) al controlador.

Uso:
    python3 eval_policy.py \
        --pick  mlp_policy_pick.pt  \
        --place mlp_policy_place.pt \
        --n 5 --seed 42
"""

import argparse
import json
import math
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint
from builtin_interfaces.msg import Duration
from rcl_interfaces.msg import (
    Parameter as ParameterMsg,
    ParameterValue,
    ParameterType,
)
from rclpy.parameter_client import AsyncParameterClient

from ri_pick_place.task_generator import TaskGenerator, Task


# Constantes

UR3E_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

HOME_JOINTS = [0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0]

CONTROLLER_TOPIC = "/scaled_joint_trajectory_controller/joint_trajectory"
CONTROLLER_NODE  = "/scaled_joint_trajectory_controller"

CONTROL_HZ = 50.0
CONTROL_DT = 1.0 / CONTROL_HZ # 20 ms — igual que la frecuencia de grabación
TRAJ_DT_SEC = 0.04 # horizonte de integración / time_from_start (40 ms)

GOAL_TOL = 0.05 # umbral de convergencia (rad, norma L2)
MAX_STEPS = 500 # 500 pasos × 20 ms = 10 s máximo por fase

JS_TIMEOUT = 30.0 # segundos esperando /joint_states al arrancar

# Estabilización en lazo cerrado
# La MLP imita la velocidad de las demostraciones, pero no es un controlador:
# si se usa sola, el error se acumula y el brazo deriva. Se añade un término
# proporcional residual (feedforward aprendido + feedback clásico)
K_P = 1.5 # ganancia proporcional sobre err = goal - q [1/s]
V_MAX = 1.5 # límite de velocidad articular (norma L2) [rad/s]
MLP_ATTEN_DIST = 0.3 # atenuar la MLP al acercarse al goal [rad]
VELOCITY_SCALE = 1.0 # NO amplificar la predicción de la red

# Arquitectura 

class PolicyMLP(nn.Module):
    """
    Input  (18): q(6) + dq(6) + err(6)   donde err = goal - q_actual
    Output  (6): velocidad articular v_target (rad/s), desnormalizada en inferencia
    """
    def __init__(self, in_dim=18, hidden_dim=256, out_dim=6, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# Carga de modelo

def load_policy(path: Path, device: torch.device):
    """
    Carga el checkpoint guardado por el notebook.
    Devuelve (model, x_mean, x_std, y_mean, y_std) como tensores.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = PolicyMLP(
        in_dim=cfg.get("in_dim", 18),
        hidden_dim=cfg.get("hidden_dim", 256),
        out_dim=cfg.get("out_dim", 6),
        dropout=0.0,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    x_mean = torch.tensor(ckpt["x_mean"], dtype=torch.float32, device=device)
    x_std  = torch.tensor(ckpt["x_std"],  dtype=torch.float32, device=device)
    y_mean = torch.tensor(ckpt["y_mean"], dtype=torch.float32, device=device)
    y_std  = torch.tensor(ckpt["y_std"],  dtype=torch.float32, device=device)

    return model, x_mean, x_std, y_mean, y_std


# Nodo de evaluación

class EvalPolicyNode(Node):

    def __init__(self, pick_path: Path, place_path: Path,
                 n_tasks: int, seed: Optional[int]):
        super().__init__(
            "eval_policy",
            parameter_overrides=[
                rclpy.parameter.Parameter(
                    "use_sim_time",
                    rclpy.parameter.Parameter.Type.BOOL,
                    True,
                )
            ],
        )

        self.n_tasks  = n_tasks
        self.task_gen = TaskGenerator(seed=seed)
        self.device   = torch.device("cpu")

        # Cargar políticas
        self.get_logger().info(f"Cargando políticas...")
        (self.model_pick,
         self.xm_pick, self.xs_pick,
         self.ym_pick, self.ys_pick) = load_policy(pick_path,  self.device)
        (self.model_place,
         self.xm_place, self.xs_place,
         self.ym_place, self.ys_place) = load_policy(place_path, self.device)
        self.get_logger().info(f"  pick  : {pick_path}")
        self.get_logger().info(f"  place : {place_path}")

        # Estado articular compartido (actualizado por callback)
        self._q   = None   # posición (6,)
        self._dq  = None   # velocidad (6,)
        self._lock = threading.Lock()
        self._nonzero_end_ok = False

        cb = ReentrantCallbackGroup()
        self._js_sub = self.create_subscription(
            JointState, "/joint_states", self._js_cb, 50, callback_group=cb)
        self._traj_pub = self.create_publisher(
            JointTrajectory, CONTROLLER_TOPIC, 10)
        # Información de tarea para task_visualizer.py (objetos de colores)
        self._task_pub = self.create_publisher(String, "/task_info", 10)

        self.get_logger().info(f"Tareas a ejecutar: {n_tasks}")

    # Publicación de información de tarea 
    def _publish_task(self, event: str, **fields):
        msg = String()
        msg.data = json.dumps({"event": event, **fields})
        self._task_pub.publish(msg)

    # Joint states callback

    def _js_cb(self, msg: JointState):
        n2i = {n: i for i, n in enumerate(msg.name)}
        pos, vel = [], []
        for joint in UR3E_JOINTS:
            idx = n2i.get(joint)
            if idx is None or idx >= len(msg.position):
                return
            pos.append(msg.position[idx])
            vel.append(msg.velocity[idx] if idx < len(msg.velocity) else 0.0)
        with self._lock:
            self._q  = np.array(pos, dtype=np.float32)
            self._dq = np.array(vel, dtype=np.float32)

    def _get_state(self):
        with self._lock:
            if self._q is None:
                return None, None
            return self._q.copy(), self._dq.copy()

    # Configuración del controlador

    def _enable_nonzero_end_velocity(self) -> bool:
        """
        El scaled_joint_trajectory_controller rechaza por defecto trayectorias
        cuyo último punto tenga velocidad != 0. Como aquí se hace streaming a
        50 Hz, se activa su parámetro para permitirlo. Si no se pudiera, se usa
        el fallback de 2 puntos con velocidad final cero en _send().
        """
        client = AsyncParameterClient(self, CONTROLLER_NODE)
        if not client.wait_for_services(timeout_sec=10.0):
            self.get_logger().warn(
                f"No disponible el servicio de parámetros de {CONTROLLER_NODE}. "
                "Se usará el fallback de velocidad final cero.")
            return False

        future = client.set_parameters([
            ParameterMsg(
                name="allow_nonzero_velocity_at_trajectory_end",
                value=ParameterValue(
                    type=ParameterType.PARAMETER_BOOL,
                    bool_value=True,
                ),
            )
        ])

        t0 = time.monotonic()
        while not future.done() and (time.monotonic() - t0) < 5.0:
            time.sleep(0.05)

        if not future.done():
            self.get_logger().warn(
                "Timeout activando allow_nonzero_velocity_at_trajectory_end. "
                "Se usará el fallback de velocidad final cero.")
            return False

        response = future.result()
        results = getattr(response, "results", response)
        ok = all(r.successful for r in results)
        if ok:
            self.get_logger().info(
                "Controlador: allow_nonzero_velocity_at_trajectory_end = True")
        else:
            self.get_logger().warn(
                "El controlador rechazó el parámetro; usando fallback de "
                "trayectoria con velocidad final cero.")
        return ok

    @staticmethod
    def _duration(sec: float) -> Duration:
        s = int(sec)
        return Duration(sec=s, nanosec=int(round((sec - s) * 1e9)))

    # Publicar al controlador

    def _send(self, q_target: np.ndarray, v_target: Optional[np.ndarray] = None):
        """
        Publica un punto de trayectoria. Se envía también la velocidad objetivo
        (en lugar de 0) para que el controlador no frene en cada ciclo.
        El horizonte (TRAJ_DT_SEC) coincide con el usado para integrar q_next.
        """
        msg = JointTrajectory()
        msg.joint_names = UR3E_JOINTS

        if v_target is None or not self._nonzero_end_ok:
            if v_target is None:
                # Parada / hold: un único punto con velocidad cero.
                pt = JointTrajectoryPoint()
                pt.positions  = [float(v) for v in q_target]
                pt.velocities = [0.0] * 6
                pt.time_from_start = self._duration(TRAJ_DT_SEC)
                msg.points = [pt]
            else:
                # Fallback: 2 puntos. El intermedio lleva la velocidad deseada
                # y el último cumple la restricción de velocidad cero. A 50 Hz
                # se preempta antes de llegar al segundo punto.
                v = np.asarray(v_target, dtype=np.float64)
                q = np.asarray(q_target, dtype=np.float64)

                p1 = JointTrajectoryPoint()
                p1.positions  = [float(x) for x in (q - v * TRAJ_DT_SEC / 2.0)]
                p1.velocities = [float(x) for x in v]
                p1.time_from_start = self._duration(TRAJ_DT_SEC / 2.0)

                p2 = JointTrajectoryPoint()
                p2.positions  = [float(x) for x in q]
                p2.velocities = [0.0] * 6
                p2.time_from_start = self._duration(TRAJ_DT_SEC)

                msg.points = [p1, p2]
        else:
            # Caso normal: un punto con la velocidad objetivo (el controlador
            # tiene allow_nonzero_velocity_at_trajectory_end = True).
            pt = JointTrajectoryPoint()
            pt.positions  = [float(v) for v in q_target]
            pt.velocities = [float(v) for v in v_target]
            pt.time_from_start = self._duration(TRAJ_DT_SEC)
            msg.points = [pt]

        self._traj_pub.publish(msg)

    def _go_home(self, timeout: float = 6.0):
        self.get_logger().info("  → HOME")
        msg = JointTrajectory()
        msg.joint_names = UR3E_JOINTS
        pt = JointTrajectoryPoint()
        pt.positions  = [float(v) for v in HOME_JOINTS]
        pt.velocities = [0.0] * 6
        pt.time_from_start = Duration(sec=4, nanosec=0)
        msg.points = [pt]
        self._traj_pub.publish(msg)

        # Esperar de verdad a llegar a HOME (con timeout de seguridad)
        home = np.array(HOME_JOINTS, dtype=np.float32)
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            q, _ = self._get_state()
            if q is not None and np.linalg.norm(q - home) < GOAL_TOL:
                return
            time.sleep(CONTROL_DT)
        self.get_logger().warn("  HOME no alcanzado dentro del timeout")

    # Inferencia de un paso

    def _infer(self, model, xm, xs, ym, ys,
               q: np.ndarray, dq: np.ndarray, goal: np.ndarray):
        """
        Predice la velocidad y devuelve (q_next, v).

        v = v_MLP + K_P * (goal - q)
        El término proporcional corrige el error residual y hace que el bucle
        cerrado sea estable aunque la red no sea un controlador perfecto.
        """
        err = goal - q
        x   = torch.tensor(np.concatenate([q, dq, err]), dtype=torch.float32)
        x_n = torch.clamp((x - xm) / xs, -10.0, 10.0)   # evitar extrapolaciones extremas
        with torch.no_grad():
            v_n = model(x_n.unsqueeze(0)).squeeze(0)
        v_mlp = (v_n * ys + ym).numpy()

        # Cerca del objetivo se atenúa la predicción de la red (que puede tener
        # un sesgo residual) y domina el término proporcional. Así v→0 en el goal.
        err_norm = float(np.linalg.norm(err))
        w = min(1.0, err_norm / MLP_ATTEN_DIST)
        v = w * v_mlp + K_P * err

        # Limitar la norma de la velocidad articular
        speed = float(np.linalg.norm(v))
        if speed > V_MAX:
            v *= V_MAX / speed

        q_next = q + v * TRAJ_DT_SEC * VELOCITY_SCALE
        return q_next, v

    # Bucle cerrado de una fase

    def _run_phase(self, model, xm, xs, ym, ys,
                   q_goal: np.ndarray, phase: str) -> bool:
        self.get_logger().info(
            f"  [{phase}] goal = [{', '.join(f'{v:.2f}' for v in q_goal)}]")

        for step in range(MAX_STEPS):
            q, dq = self._get_state()
            if q is None:
                time.sleep(0.02)
                continue

            q_next, v = self._infer(model, xm, xs, ym, ys, q, dq, q_goal)
            self._send(q_next, v)

            dist = float(np.linalg.norm(q - q_goal))
            if step % 50 == 0:
                self.get_logger().info(
                    f"  [{phase}] paso {step:3d}  dist={dist:.4f} rad  "
                    f"|v|={float(np.linalg.norm(v)):.2f} rad/s")

            if dist < GOAL_TOL:
                self.get_logger().info(
                    f"  [{phase}] ✓ Convergido en {step} pasos (dist={dist:.4f})")
                # Mantener la posición final un instante para que el controlador
                # termine de asentarse antes de cambiar de fase.
                for _ in range(5):
                    self._send(q_goal, np.zeros(6, dtype=np.float32))
                    time.sleep(CONTROL_DT)
                return True

            time.sleep(CONTROL_DT)

        self.get_logger().warn(f"  [{phase}] ✗ Timeout tras {MAX_STEPS} pasos")
        return False

    # Espera inicial

    def _wait_js(self):
        self.get_logger().info("Esperando /joint_states...")
        t0 = time.monotonic()
        while True:
            q, _ = self._get_state()
            if q is not None:
                self.get_logger().info("/joint_states listo.")
                return
            if time.monotonic() - t0 > JS_TIMEOUT:
                raise RuntimeError(
                    f"/joint_states no disponible tras {JS_TIMEOUT:.0f} s. "
                    "¿Está Gazebo lanzado y publicando /joint_states?")
            time.sleep(0.1)

    # Bucle principal

    def run(self):
        self._nonzero_end_ok = self._enable_nonzero_end_velocity()
        self._wait_js()
        self._go_home()

        results = []

        for idx in range(self.n_tasks):
            task: Task = self.task_gen.next_task()
            self.get_logger().info(
                f"\n[Tarea {idx+1}/{self.n_tasks}]  objeto={task.object_id}\n"
                f"  goal1 (pick)  = [{', '.join(f'{v:.2f}' for v in task.goal1)}]\n"
                f"  goal2 (place) = [{', '.join(f'{v:.2f}' for v in task.goal2)}]")

            g1 = np.array(task.goal1, dtype=np.float32)
            g2 = np.array(task.goal2, dtype=np.float32)

            self._publish_task(
                "task_start", task_index=idx, object_id=task.object_id,
                goal1=task.goal1, goal2=task.goal2)
            self._publish_task("phase", phase="pick")

            ok_pick = self._run_phase(
                self.model_pick, self.xm_pick, self.xs_pick,
                self.ym_pick, self.ys_pick, g1, "pick")
            time.sleep(0.5)

            ok_place = False
            if ok_pick:
                self._publish_task("phase", phase="place")
                ok_place = self._run_phase(
                    self.model_place, self.xm_place, self.xs_place,
                    self.ym_place, self.ys_place, g2, "place")
                time.sleep(0.5)
            else:
                self.get_logger().warn("  Fase pick fallida, saltando place")

            self._publish_task("task_end")
            results.append({"task": idx, "object_id": task.object_id,
                             "ok_pick": ok_pick, "ok_place": ok_place})
            self._go_home()

        n_pick  = sum(r["ok_pick"]  for r in results)
        n_place = sum(r["ok_place"] for r in results)
        self.get_logger().info(
            f"\n[Resultados] {self.n_tasks} tareas\n"
            f"  Pick  convergido : {n_pick}/{self.n_tasks}\n"
            f"  Place convergido : {n_place}/{self.n_tasks}")


# Entrypoint

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pick",  type=Path, required=True,
                        help="mlp_policy_pick.pt")
    parser.add_argument("--place", type=Path, required=True,
                        help="mlp_policy_place.pt")
    parser.add_argument("--n",    type=int,  default=5,
                        help="Número de tareas (default: 5)")
    parser.add_argument("--seed", type=int,  default=None)
    args, _ = parser.parse_known_args()

    rclpy.init()
    node = EvalPolicyNode(args.pick, args.place, args.n, args.seed)

    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    t = threading.Thread(target=executor.spin, daemon=True)
    t.start()

    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info("Interrumpido")
    except RuntimeError as e:
        node.get_logger().error(str(e))
    finally:
        executor.shutdown()
        rclpy.shutdown()
        t.join(timeout=3.0)


if __name__ == "__main__":
    main()