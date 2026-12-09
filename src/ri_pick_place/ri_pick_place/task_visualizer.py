"""
Nodo de visualización para la demo pick-and-place.

Muestra en Gazebo un objeto distinto por clase:
  rojo     -> esfera roja
  azul     -> cubo azul
  verde    -> cilindro verde
  amarillo -> bloque amarillo

El objeto aparece en la posición de PICK (goal1) y una zona del mismo color
en la posición de PLACE (goal2). Cuando el brazo llega al objeto, éste se
"engancha" al TCP y lo sigue hasta el destino.

No interviene en el control: solo se suscribe a /joint_states y /task_info.
Requiere que eval_policy.py (o record_joint_states.py) publique /task_info.

Uso:
    python3 task_visualizer.py --world empty
"""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from typing import Optional

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener
from moveit_msgs.srv import GetPositionFK

from gz.transport13 import Node as GzNode
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.pose_pb2 import Pose as GzPose
from gz.msgs10.boolean_pb2 import Boolean


UR3E_JOINTS = [
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
]

BASE_FRAME = "base_link"
TCP_FRAME  = "tool0"

# Colores RGB intensos para que se distingan bien en Gazebo
COLORS = {
    "rojo":     (0.90, 0.05, 0.05),
    "azul":     (0.05, 0.20, 0.90),
    "verde":    (0.05, 0.80, 0.10),
    "amarillo": (1.00, 0.80, 0.00),
}

# Forma distinta por clase: además del color, ayuda a distinguirlos
SHAPES = {
    "rojo":     "<sphere><radius>0.045</radius></sphere>",
    "azul":     "<box><size>0.075 0.075 0.075</size></box>",
    "verde":    "<cylinder><radius>0.040</radius><length>0.100</length></cylinder>",
    "amarillo": "<box><size>0.055 0.055 0.120</size></box>",
}

def _material(r: float, g: float, b: float) -> str:
    return f"""
        <material>
          <ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>
          <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>
          <specular>0.20 0.20 0.20 1</specular>
          <emissive>{0.25*r:.3f} {0.25*g:.3f} {0.25*b:.3f} 1</emissive>
        </material>"""

def object_sdf(name: str, object_id: str) -> str:
    r, g, b = COLORS[object_id]
    return f"""<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <geometry>{SHAPES[object_id]}</geometry>{_material(r, g, b)}
      </visual>
    </link>
  </model>
</sdf>"""

def zone_sdf(name: str, object_id: str) -> str:
    r, g, b = COLORS[object_id]
    return f"""<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="visual">
        <geometry><cylinder><radius>0.100</radius><length>0.008</length></cylinder></geometry>
        <transparency>0.55</transparency>{_material(r, g, b)}
      </visual>
    </link>
  </model>
</sdf>"""

class TaskVisualizer(Node):

    def __init__(self, world: str, rate_hz: float):
        super().__init__("task_visualizer")

        self._world = world
        self._create_srv = f"/world/{world}/create"
        self._remove_srv = f"/world/{world}/remove"
        self._set_pose_srv = f"/world/{world}/set_pose"

        self._gz = GzNode()
        self._gz_lock = threading.Lock()

        # Si una ejecución anterior dejó modelos, los eliminamos antes de empezar
        self._cleanup_stale_models()

        self._tf_buffer = Buffer()
        self._tf_listener = TransformListener(self._tf_buffer, self)

        self._fk_client = self.create_client(GetPositionFK, "/compute_fk")

        self._vis_period = 1.0 / max(rate_hz, 1.0)
        self._last_vis = 0.0

        self._seq = 0
        self._object_name: Optional[str] = None
        self._zone_name: Optional[str] = None
        self._object_id = "rojo"
        self._object_pose = None
        self._phase = "idle"
        self._carrying = False
        self._goal1 = None
        self._goal2 = None

        self._task_sub = self.create_subscription(
            String, "/task_info", self._task_cb, 10)
        self._js_sub = self.create_subscription(
            JointState, "/joint_states", self._js_cb, 50)

        self.get_logger().info(
            f"[Visualizer] Mundo Gazebo: '{world}'. "
            "Esperando tareas en /task_info...")

    # Gazebo transport helpers 
    def _gz_call(self, service: str, request, request_type, response_type) -> bool:
        try:
            with self._gz_lock:
                ok, _ = self._gz.request(
                    service, request, request_type, response_type, 500)
            return bool(ok)
        except Exception as exc:
            self.get_logger().warn(f"Gazebo service '{service}': {exc}")
            return False

    def _remove_model(self, name: Optional[str]):
        if not name:
            return
        req = Entity(name=name, type=2)   # 2 = MODEL
        self._gz_call(self._remove_srv, req, Entity, Boolean)

    def _wait_gz_service(self, service: str, timeout: float = 3.0) -> bool:
        t0 = time.time()
        while (time.time() - t0) < timeout:
            try:
                if service in [s[0] for s in self._gz.service_list()]:
                    return True
            except Exception:
                pass
            time.sleep(0.2)
        return False

    def _gz_cli_remove(self, name: str) -> bool:
        """Borra un modelo usando la CLI de Gazebo"""
        try:
            subprocess.run(
                ["gz", "service", "-s", self._remove_srv,
                 "--reqtype", "gz.msgs.Entity",
                 "--reptype", "gz.msgs.Boolean",
                 "--timeout", "2000",
                 "--req", f'name: "{name}" type: 2'],
                capture_output=True, text=True, timeout=8)
            return True
        except Exception as exc:
            self.get_logger().warn(f"No se pudo borrar '{name}': {exc}")
            return False

    def _stale_model_names(self):
        try:
            out = subprocess.run(
                ["gz", "model", "--list"],
                capture_output=True, text=True, timeout=10).stdout
        except Exception as exc:
            self.get_logger().warn(f"No se pudo listar modelos de Gazebo: {exc}")
            return []
        names = []
        for line in out.splitlines():
            line = line.strip()
            if line.startswith("- "):
                name = line[2:].strip()
                if name.startswith(("task_object_", "task_zone_")):
                    names.append(name)
        return names

    def _cleanup_stale_models(self):
        """Elimina objetos/zonas que hayan quedado de ejecuciones anteriores"""
        names = self._stale_model_names()
        if not names:
            return
        removed = [name for name in names if self._gz_cli_remove(name)]
        self.get_logger().info(
            f"[Visualizer] Limpiados {len(removed)} modelos huérfanos: "
            f"{', '.join(removed) if removed else '(ninguno)'}")

    def shutdown_cleanup(self):
        """Quita los modelos de la tarea actual al cerrar el nodo"""
        self._remove_model(self._object_name)
        self._remove_model(self._zone_name)

    def _spawn_model(self, name: str, sdf: str, pose_msg, keep_world_orientation=False):
        req = EntityFactory()
        req.sdf = sdf
        req.name = name
        req.allow_renaming = False
        req.pose.position.x = float(pose_msg.position.x)
        req.pose.position.y = float(pose_msg.position.y)
        req.pose.position.z = float(pose_msg.position.z)
        if keep_world_orientation:
            req.pose.orientation.w = 1.0
        else:
            req.pose.orientation.x = float(pose_msg.orientation.x)
            req.pose.orientation.y = float(pose_msg.orientation.y)
            req.pose.orientation.z = float(pose_msg.orientation.z)
            req.pose.orientation.w = float(pose_msg.orientation.w)
        return self._gz_call(
            self._create_srv, req, EntityFactory, Boolean)

    def _set_object_pose(self, pose_msg):
        if not self._object_name:
            return
        req = GzPose()
        req.name = self._object_name
        req.position.x = float(pose_msg.position.x)
        req.position.y = float(pose_msg.position.y)
        req.position.z = float(pose_msg.position.z)
        req.orientation.x = float(pose_msg.orientation.x)
        req.orientation.y = float(pose_msg.orientation.y)
        req.orientation.z = float(pose_msg.orientation.z)
        req.orientation.w = float(pose_msg.orientation.w)
        self._gz_call(self._set_pose_srv, req, GzPose, Boolean)

    # Tareas 
    def _task_cb(self, msg: String):
        try:
            data = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn("Mensaje /task_info no es JSON válido")
            return

        event = data.get("event")
        if event == "task_start":
            self._start_task(data)
        elif event == "phase":
            self._phase = data.get("phase", self._phase)
            if self._phase == "place":
                # El pick ya ha terminado, a partir de aquí el objeto va con el TCP
                self._carrying = True
            self.get_logger().info(f"[Visualizer] Fase: {self._phase}")
        elif event == "task_end":
            self._phase = "done"

    def _start_task(self, data: dict):
        self._seq += 1
        seq = self._seq

        # Limpiar objetos de la tarea anterior
        self._remove_model(self._object_name)
        self._remove_model(self._zone_name)

        self._object_id = str(data.get("object_id", "rojo"))
        self._goal1 = np.array(data["goal1"], dtype=np.float64)
        self._goal2 = np.array(data["goal2"], dtype=np.float64)
        self._object_name = f"task_object_{seq}"
        self._zone_name = f"task_zone_{seq}"
        self._object_pose = None
        self._carrying = False
        self._phase = "pick"

        self.get_logger().info(
            f"[Visualizer] Tarea {seq}: objeto '{self._object_id}'")

        # FK de goal1 y goal2 para colocar los modelos en el espacio cartesiano
        self._request_fk(self._goal1, "object", seq)
        self._request_fk(self._goal2, "zone", seq)

    def _request_fk(self, joint_goal: np.ndarray, kind: str, seq: int):
        if not self._fk_client.service_is_ready():
            self.get_logger().warn(
                "/compute_fk no está disponible; no se podrá visualizar la tarea")
            return

        req = GetPositionFK.Request()
        req.header.frame_id = BASE_FRAME
        req.fk_link_names = [TCP_FRAME]
        req.robot_state.joint_state.name = list(UR3E_JOINTS)
        req.robot_state.joint_state.position = [float(x) for x in joint_goal]

        future = self._fk_client.call_async(req)
        future.add_done_callback(
            lambda f: self._fk_done(f, kind, seq))

    def _fk_done(self, future, kind: str, seq: int):
        if seq != self._seq:
            return
        try:
            response = future.result()
        except Exception as exc:
            self.get_logger().warn(f"Fallo en /compute_fk: {exc}")
            return

        if response.error_code.val != 1 or not response.pose_stamped:
            self.get_logger().warn(
                f"/compute_fk devolvió error {response.error_code.val}")
            return

        pose = response.pose_stamped[0].pose
        if kind == "object":
            self._object_pose = pose
            ok = self._spawn_model(
                self._object_name,
                object_sdf(self._object_name, self._object_id),
                pose,
            )
            self.get_logger().info(
                f"[Visualizer] Objeto {self._object_id} "
                f"{'creado' if ok else 'NO creado'} en "
                f"({pose.position.x:.2f}, {pose.position.y:.2f}, "
                f"{pose.position.z:.2f})")
        else:
            ok = self._spawn_model(
                self._zone_name,
                zone_sdf(self._zone_name, self._object_id),
                pose,
                keep_world_orientation=True,
            )
            self.get_logger().info(
                f"[Visualizer] Zona de destino "
                f"{'creada' if ok else 'NO creada'}")

    # Seguimiento del objeto 
    def _js_cb(self, msg: JointState):
        now = time.monotonic()
        if (now - self._last_vis) < self._vis_period:
            return
        self._last_vis = now

        if self._goal1 is None or self._phase in ("idle", "done"):
            return

        name_to_idx = {n: i for i, n in enumerate(msg.name)}
        try:
            q = np.array([msg.position[name_to_idx[j]] for j in UR3E_JOINTS])
        except KeyError:
            return

        if self._phase == "pick" and not self._carrying:
            if np.linalg.norm(q - self._goal1) < 0.12:
                self._carrying = True
                self._update_object_from_tf()
                self.get_logger().info(
                    f"[Visualizer] Objeto '{self._object_id}' cogido")

        elif self._phase == "place" and self._carrying:
            if np.linalg.norm(q - self._goal2) < 0.12:
                self._update_object_from_tf()
                self._carrying = False
                self.get_logger().info(
                    f"[Visualizer] Objeto '{self._object_id}' colocado")

        if self._carrying:
            self._update_object_from_tf()

    def _update_object_from_tf(self):
        try:
            tf = self._tf_buffer.lookup_transform(
                BASE_FRAME, TCP_FRAME, rclpy.time.Time())
        except Exception:
            return

        pose = GzPose()
        pose.position.x = float(tf.transform.translation.x)
        pose.position.y = float(tf.transform.translation.y)
        pose.position.z = float(tf.transform.translation.z)
        pose.orientation.x = float(tf.transform.rotation.x)
        pose.orientation.y = float(tf.transform.rotation.y)
        pose.orientation.z = float(tf.transform.rotation.z)
        pose.orientation.w = float(tf.transform.rotation.w)
        self._set_object_pose(pose)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=str, default="empty",
                        help="Nombre del mundo Gazebo (default: empty)")
    parser.add_argument("--rate", type=float, default=30.0,
                        help="Frecuencia de actualización del objeto (Hz)")
    args, _ = parser.parse_known_args()

    lock_path = os.path.join("/tmp", "task_visualizer.lock")
    lock_file = open(lock_path, "w")
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print(
            "ERROR: ya hay otro task_visualizer en ejecución.\n"
            "Ciérralo antes de lanzar otro:\n"
            "    pkill -f task_visualizer",
            file=sys.stderr)
        lock_file.close()
        sys.exit(1)

    rclpy.init()
    node = TaskVisualizer(args.world, args.rate)
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown_cleanup()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        fcntl.flock(lock_file, fcntl.LOCK_UN)
        lock_file.close()

if __name__ == "__main__":
    main()