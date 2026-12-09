"""
record_joint_states.py

Nodo ROS2 (Jazzy) + MoveIt 2 para generación de demostraciones pick-and-place.

Implementa la arquitectura de dos fases:
  - Fase 1 (pick):  HOME → goal1 (posición del objeto)
  - Fase 2 (place): goal1 → goal2 (destino del objeto)

El CSV resultante etiqueta cada muestra con su fase, permitiendo entrenar
dos políticas independientes.
"""

import argparse
import csv
import json
import math
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from moveit_msgs.action import MoveGroup
from moveit_msgs.msg import MotionPlanRequest, Constraints, JointConstraint

from ri_pick_place.task_generator import TaskGenerator, Task

# Constantes UR3e 
UR3E_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

HOME_JOINTS = [0.0, -math.pi / 2, 0.0, -math.pi / 2, 0.0, 0.0]

MOVE_ACTION     = "/move_action"
PLANNING_GROUP  = "ur_manipulator"

VEL_STOP_THRESHOLD = 0.01
VEL_STOP_DURATION  = 0.3
MOTION_START_THRESHOLD = 0.05   

# Helpers 
def build_moveit_goal(
    joint_names: list[str],
    q_target: list[float],
    vel_scale: float = 0.3,
    accel_scale: float = 0.3,
) -> MoveGroup.Goal:
    goal = MoveGroup.Goal()

    req = MotionPlanRequest()
    req.group_name = PLANNING_GROUP
    req.num_planning_attempts = 10
    req.allowed_planning_time = 5.0
    req.max_velocity_scaling_factor = float(vel_scale)
    req.max_acceleration_scaling_factor = float(accel_scale)

    constraints = Constraints()
    constraints.name = "target_joint_constraints"

    for name, val in zip(joint_names, q_target):
        jc = JointConstraint()
        jc.joint_name   = name
        jc.position     = float(val)
        jc.tolerance_above = 0.01
        jc.tolerance_below = 0.01
        jc.weight       = 1.0
        constraints.joint_constraints.append(jc)

    req.goal_constraints.append(constraints)
    goal.request = req
    goal.planning_options.plan_only      = False
    goal.planning_options.look_around    = False
    goal.planning_options.replan         = True
    goal.planning_options.replan_attempts = 3

    return goal

def csv_header(n_joints: int) -> list[str]:
    """
    Cabecera del CSV. Se añaden:
      - demo_id  : identificador de la demostración completa (pick + place)
      - phase    : 'pick' | 'place'
      - traj_id  : índice único de trayectoria dentro de la sesión
    """
    h = ["timestamp", "demo_id", "phase", "traj_id"]
    h += [f"q{i}"      for i in range(n_joints)]
    h += [f"dq{i}"     for i in range(n_joints)]
    h += [f"effort{i}" for i in range(n_joints)]
    return h

# Nodo principal 
class MoveItAutoRecorder(Node):
    def __init__(
        self,
        output_dir:  Path,
        prefix:      str,
        n_demos:     int,
        hz:          float,
        seed:        Optional[int],
        vel_scale:   float,
        accel_scale: float,
    ):
        super().__init__("moveit_auto_recorder")

        self.joints      = UR3E_JOINTS
        self.n_joints    = len(self.joints)
        self.n_demos     = n_demos
        self.min_dt      = 1.0 / hz
        self.vel_scale   = vel_scale
        self.accel_scale = accel_scale

        # Generador de tareas 
        self.task_gen = TaskGenerator(seed=seed)

        output_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.meta_path = output_dir / f"{prefix}_{ts}_meta.json"
        self.csv_path  = output_dir / f"{prefix}_{ts}_all_trajs.csv"

        self._csv_file = open(self.csv_path, "w", newline="")
        self._writer   = csv.writer(self._csv_file)
        self._writer.writerow(csv_header(self.n_joints))

        # Estado de grabación
        self._recording    = False
        self._last_sample  = 0.0
        self._traj_id      = 0       # índice global de trayectoria
        self._demo_id      = 0       # índice de demostración (par pick+place)
        self._phase        = "pick"  # 'pick' | 'place'
        self._sample_count = 0
        self._stopped_event = threading.Event()
        self._stop_since: Optional[float] = None
        self._motion_started: bool = False
        self._first_sample_written: bool = False

        self._current_positions: list[float] = [0.0] * self.n_joints
        self._last_velocities:   list[float] = [999.0] * self.n_joints

        self._meta = {
            "session_start": datetime.now().isoformat(),
            "joints":        self.joints,
            "n_demos":       n_demos,
            "hz":            hz,
            "seed":          seed,
            "vel_scale":     vel_scale,
            "accel_scale":   accel_scale,
            "csv_file":      str(self.csv_path),
            "demos":         [],
        }

        cb_group = ReentrantCallbackGroup()

        self._js_sub = self.create_subscription(
            JointState,
            "/joint_states",
            self._js_callback,
            50,
            callback_group=cb_group,
        )

        self._action_client = ActionClient(
            self, MoveGroup, MOVE_ACTION, callback_group=cb_group
        )

        # Información de tarea para task_visualizer.py (objetos de colores)
        self._task_pub = self.create_publisher(String, "/task_info", 10)

        self.get_logger().info(
            f"[Recorder] Inicializado\n"
            f"  Demos   : {n_demos}\n"
            f"  Salida  : {self.csv_path}"
        )

    #  Callback de joint states 
    def _js_callback(self, msg: JointState):
        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        positions, velocities, efforts = [], [], []

        for joint in self.joints:
            idx = name_to_idx.get(joint)
            if idx is None:
                positions.append(float("nan"))
                velocities.append(float("nan"))
                efforts.append(float("nan"))
            else:
                positions.append(msg.position[idx] if idx < len(msg.position) else float("nan"))
                velocities.append(msg.velocity[idx] if idx < len(msg.velocity) else float("nan"))
                efforts.append(msg.effort[idx]      if idx < len(msg.effort)   else float("nan"))

        if all(not math.isnan(p) for p in positions):
            self._current_positions = positions

        if not self._recording:
            self._last_velocities = velocities
            return

        now = time.monotonic()
        if (now - self._last_sample) < self.min_dt:
            return
        self._last_sample = now

        max_vel = max((abs(v) for v in velocities if not math.isnan(v)), default=0.0)

        # Evitar muestras estáticas mientras MoveIt planifica
        # Se guarda una muestra inicial (estado de reposo) y después
        # solo se graba cuando el brazo ya se está moviendo
        if not self._motion_started:
            if not self._first_sample_written:
                self._write_sample(msg, positions, velocities, efforts)
                self._first_sample_written = True
            if max_vel < MOTION_START_THRESHOLD:
                self._last_velocities = velocities
                return
            self._motion_started = True
            self._last_velocities = velocities
            return

        self._write_sample(msg, positions, velocities, efforts)

        self._last_velocities = velocities
        if max_vel < VEL_STOP_THRESHOLD:
            if self._stop_since is None:
                self._stop_since = now
            elif (now - self._stop_since) >= VEL_STOP_DURATION:
                self._stopped_event.set()
        else:
            self._stop_since = None

    def _write_sample(self, msg, positions, velocities, efforts):
        """Escribe una fila del CSV con el estado articular actual."""
        t_ros = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        row = [f"{t_ros:.6f}", str(self._demo_id), self._phase, str(self._traj_id)]
        row += [f"{v:.6f}" for v in positions]
        row += [f"{v:.6f}" for v in velocities]
        row += [f"{v:.6f}" for v in efforts]
        self._writer.writerow(row)
        self._sample_count += 1

    #  MoveIt helper 
    def _send_moveit_goal_sync(self, q_target: list[float], timeout_sec: float = 15.0) -> bool:
        if not self._action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error(f"Action server '{MOVE_ACTION}' no disponible.")
            return False

        goal = build_moveit_goal(self.joints, q_target, self.vel_scale, self.accel_scale)
        future = self._action_client.send_goal_async(goal)

        deadline = time.monotonic() + 5.0
        while not future.done():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)

        goal_handle = future.result()
        if not goal_handle.accepted:
            return False

        result_future = goal_handle.get_result_async()
        deadline = time.monotonic() + timeout_sec
        while not result_future.done():
            if time.monotonic() > deadline:
                return False
            time.sleep(0.05)

        return result_future.result().result.error_code.val == 1

    # Grabación de una fase 
    def _record_phase(
        self,
        q_target: list[float],
        phase: str,
        demo_id: int,
        traj_id: int,
    ) -> dict:
        """
        Mueve el brazo a q_target grabando la trayectoria como 'phase'.
        Devuelve metadatos de la fase
        """
        self._demo_id      = demo_id
        self._phase        = phase
        self._traj_id      = traj_id
        self._stop_since   = None
        self._stopped_event.clear()
        self._motion_started = False
        self._first_sample_written = False
        self._recording    = True
        self._last_sample  = 0.0
        samples_before     = self._sample_count

        ok = self._send_moveit_goal_sync(q_target, timeout_sec=15.0)

        if not ok:
            self._recording = False
            self.get_logger().warn(f"  [{phase}] MoveIt falló (demo {demo_id})")
            return {"ok": False}

        reached = self._stopped_event.wait(timeout=10.0)
        self._recording = False
        self._csv_file.flush()

        n_samples = self._sample_count - samples_before
        self.get_logger().info(
            f"  [{phase}] OK {n_samples} muestras "
            f"({'parado' if reached else 'timeout'})"
        )
        return {
            "ok":       True,
            "phase":    phase,
            "traj_id":  traj_id,
            "q_target": q_target,
            "samples":  n_samples,
            "reached":  reached,
        }

    # Información de tarea para el visualizador 
    def _publish_task(self, event: str, **fields):
        msg = String()
        msg.data = json.dumps({"event": event, **fields})
        self._task_pub.publish(msg)

    # Bucle principal 
    def run(self):
        self.get_logger().info("[Recorder] Moviendo a HOME...")
        self._send_moveit_goal_sync(HOME_JOINTS, timeout_sec=10.0)
        time.sleep(1.0)

        global_traj_id = 0

        for demo_idx in range(self.n_demos):
            # Obtener goal1 y goal2 desde TaskGenerator 
            task: Task = self.task_gen.next_task()

            self.get_logger().info(
                f"\n[Demo {demo_idx+1}/{self.n_demos}]\n"
                f"  goal1 (pick)  = [{', '.join(f'{q:.2f}' for q in task.goal1)}]\n"
                f"  goal2 (place) = [{', '.join(f'{q:.2f}' for q in task.goal2)}]\n"
                f"  objeto        = {task.object_id}"
            )

            demo_meta = {
                "demo_id":   demo_idx,
                "object_id": task.object_id,
                "goal1":     task.goal1,
                "goal2":     task.goal2,
                "phases":    [],
            }

            self._publish_task(
                "task_start", task_index=demo_idx, object_id=task.object_id,
                goal1=task.goal1, goal2=task.goal2)
            self._publish_task("phase", phase="pick")

            # Fase 1: pick (HOME -> goal1)
            phase1 = self._record_phase(task.goal1, "pick", demo_idx, global_traj_id)
            global_traj_id += 1
            demo_meta["phases"].append(phase1)

            if not phase1["ok"]:
                self.get_logger().warn(f"  Demo {demo_idx+1}: fase pick fallida, saltando demo")
                # Volver a HOME antes de continuar
                self._send_moveit_goal_sync(HOME_JOINTS, timeout_sec=10.0)
                time.sleep(0.5)
                self._meta["demos"].append(demo_meta)
                continue

            time.sleep(0.3)

            # Fase 2: place (goal1 -> goal2) 
            self._publish_task("phase", phase="place")
            phase2 = self._record_phase(task.goal2, "place", demo_idx, global_traj_id)
            global_traj_id += 1
            demo_meta["phases"].append(phase2)
            self._publish_task("task_end")

            time.sleep(0.3)

            # Volver a HOME para la siguiente demo
            self.get_logger().info("  Volviendo a HOME...")
            self._send_moveit_goal_sync(HOME_JOINTS, timeout_sec=10.0)
            time.sleep(0.5)

            self._meta["demos"].append(demo_meta)

        self.get_logger().info(
            f"\n[Recorder] Completado: {self.n_demos} demos, "
            f"{self._sample_count} muestras totales"
        )

    # Cierre
    def close(self):
        self._csv_file.flush()
        self._csv_file.close()

        self._meta["session_end"]   = datetime.now().isoformat()
        self._meta["total_samples"] = self._sample_count

        with open(self.meta_path, "w") as f:
            json.dump(self._meta, f, indent=2)

        self.get_logger().info(
            f"[Recorder] Guardado.\n"
            f"  CSV      : {self.csv_path}\n"
            f"  Metadata : {self.meta_path}"
        )

# Entrypoint 
def main():
    parser = argparse.ArgumentParser(
        description="Generador de demostraciones pick-and-place para UR3e con MoveIt 2"
    )
    parser.add_argument("--n",      type=int,   default=20,
                        help="Número de demos completas pick+place (default: 20)")
    parser.add_argument("--output", type=Path,  default=Path.home() / "ros2_ws" / "demos",
                        help="Directorio de salida (default: ~/ros2_ws/demos)")
    parser.add_argument("--prefix", type=str,   default="demo",
                        help="Prefijo de los ficheros de salida (default: demo)")
    parser.add_argument("--hz",     type=float, default=50.0,
                        help="Frecuencia de grabación en Hz (default: 50)")
    parser.add_argument("--seed",   type=int,   default=None,
                        help="Semilla aleatoria para reproducibilidad")
    parser.add_argument("--vel",    type=float, default=0.3,
                        help="Escala de velocidad MoveIt [0-1] (default: 0.3)")
    parser.add_argument("--accel",  type=float, default=0.3,
                        help="Escala de aceleración MoveIt [0-1] (default: 0.3)")

    args, _ = parser.parse_known_args()

    rclpy.init()
    node = MoveItAutoRecorder(
        output_dir  = args.output,
        prefix      = args.prefix,
        n_demos     = args.n,
        hz          = args.hz,
        seed        = args.seed,
        vel_scale   = args.vel,
        accel_scale = args.accel,
    )

    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    spin_thread = threading.Thread(target=executor.spin, daemon=True)
    spin_thread.start()

    try:
        node.run()
    except KeyboardInterrupt:
        node.get_logger().info("Interrumpido por el usuario")
    finally:
        node.close()
        executor.shutdown()
        rclpy.shutdown()
        spin_thread.join(timeout=3.0)

if __name__ == "__main__":
    main()