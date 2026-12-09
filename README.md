# Proyecto RI — Pick & Place con Imitation Learning

Demo de **pick-and-place** sobre un **UR3e** simulado en **Gazebo Harmonic**, con
planificación mediante **MoveIt 2** y control en lazo cerrado con dos políticas
**MLP** entrenadas por imitación a partir de demostraciones generadas
automáticamente.

- **ROS 2 Jazzy** · **Gazebo Harmonic** · **MoveIt 2** · **PyTorch**
- Graba demostraciones a 50 Hz → entrena dos políticas (pick / place) → evalúa en simulación
- Visualizador opcional que recrea objetos de colores en Gazebo según la tarea

---

## Índice

- [Cómo funciona](#cómo-funciona)
- [Estructura del repositorio](#estructura-del-repositorio)
- [Requisitos](#requisitos)
- [Compilación](#compilación)
- [Uso rápido](#uso-rápido)
- [Uso por separado](#uso-por-separado)
- [Nodos y tópicos](#nodos-y-tópicos)
- [Datos y modelos](#datos-y-modelos)
- [Parámetros](#parámetros)
- [Solución de problemas](#solución-de-problemas)
- [Informe](#informe)
- [Autores](#autores)
- [Licencia](#licencia)

---

## Cómo funciona

El proyecto separa el problema en **dos fases** y entrena una red independiente
para cada una.

```text
record_joint_states.py ──▶ dataset_trayectorias.csv/json ──▶ RI_P2.ipynb
   (MoveIt 2 + /joint_states)          (demostraciones)      (entrenamiento)
                                                                    │
                                                                    ▼
                                                     mlp_policy_pick.pt / place.pt
                                                                    │
                                                                    ▼
             /joint_states ──▶ eval_policy.py ──▶ controlador MoveIt (50 Hz)
                                    │
                                    ├──▶ /task_info ──▶ task_visualizer.py ──▶ Gazebo
                                    └──▶ resumen de convergencia pick/place
```

1. **Generación de demostraciones** (`record_joint_states.py`)
   MoveIt 2 mueve el brazo a `goal1` (objeto) y después a `goal2` (destino),
   grabando `/joint_states` a 50 Hz. Cada muestra se etiqueta con su fase
   (`pick` / `place`), `demo_id` y `traj_id`. Se guarda un CSV y un JSON con
   metadatos (objeto, goals, muestras por fase, etc.).

2. **Entrenamiento** (`RI_P2.ipynb`)
   Para cada fase se construye la entrada `[q, dq, err]` con `err = goal − q` y
   se supervisa la velocidad `v_target = (q_next − q) / dt`. El split es **por
   trayectorias completas** (80/20) para evitar *data leakage*. Se entrena una
   MLP y se guarda junto con las estadísticas de normalización.

3. **Evaluación en lazo cerrado** (`eval_policy.py`)
   En cada paso (50 Hz) la red predice una velocidad articular que se combina
   con un término proporcional residual hacia el objetivo:

   ```text
   v      = w(err) · v_MLP + K_P · (goal − q)
   q_next = q + v · TRAJ_DT
   ```

   `w(err)` atenúa la red al acercarse al objetivo y `|v|` se limita a `V_MAX`.
   El resultado se publica como `JointTrajectory` al controlador de MoveIt.

4. **Visualización** (`task_visualizer.py`, opcional)
   Escucha `/task_info`, calcula la cinemática directa de los goals
   (`/compute_fk`) y crea en Gazebo una figura de color por clase de objeto
   (rojo = esfera, azul = cubo, verde = cilindro, amarillo = bloque), además de
   una zona de destino. El objeto se "engancha" al TCP al completar el pick.

### Arquitectura de la política

| Elemento | Valor |
|---|---|
| Entrada | 18 → `q(6) + dq(6) + err(6)` |
| Salida | 6 → velocidad articular `v` (rad/s) |
| Capas | `Linear(256) → LayerNorm → SiLU` ×3 → `Linear(6)` |
| Normalización | `x_std/x_mean`, `y_std/y_mean` guardados en el `.pt` |
| Control | 50 Hz, horizonte de integración 40 ms |
| Estabilización | `K_P = 1.5`, `V_MAX = 1.5 rad/s`, tolerancia 0.05 rad |
| Límite por fase | 500 pasos (10 s) |

---

## Estructura del repositorio

```text
ProyectoFinal-RoboticaInteligente/
├── src/
│   └── ri_pick_place/
│       ├── package.xml
│       ├── setup.py
│       ├── setup.cfg
│       ├── resource/ri_pick_place
│       ├── ri_pick_place/
│       │   ├── __init__.py
│       │   ├── eval_policy.py          # evaluación en lazo cerrado
│       │   ├── record_joint_states.py  # generación de demostraciones
│       │   ├── task_generator.py       # muestreo de tareas y zonas
│       │   └── task_visualizer.py      # objetos/zonas en Gazebo
│       └── launch/
│           ├── demo.launch.py          # simulación + visualizador + evaluación
│           └── record_joint_states.launch.py
├── dataset_trayectorias.csv   # 18 054 muestras (200 demos, 50 Hz)
├── dataset_trayectorias.json  # metadatos de las demostraciones
├── mlp_policy_pick.pt         # política pick entrenada
├── mlp_policy_place.pt        # política place entrenada
├── RI_P2.ipynb                # preprocesado y entrenamiento
├── Dockerfile                 # entorno ROS 2 Jazzy + Gazebo Harmonic
├── LICENSE                    # licencia MIT
└── informe/                   # grafo ROS, nodos/tópicos y capturas
```

---

## Requisitos

- Ubuntu 24.04
- ROS 2 **Jazzy**
- Gazebo **Harmonic** (`gz-harmonic`)
- `ros-jazzy-ur-simulation-gz`, `ros-jazzy-moveit`, `ros-jazzy-ros-gz`
- Python 3 con `numpy`, `torch`, `pandas` y `matplotlib` (estos dos últimos solo
  para el notebook)

Instalación de dependencias del paquete (desde la raíz del workspace):

```bash
rosdep install --from-paths src --ignore-src -r -y
```

También se incluye un `Dockerfile` con el entorno completo (ROS 2 Jazzy,
Gazebo Harmonic, UR y MoveIt 2) para quien no quiera instalar todo en local:

```bash
docker build -t ri-pick-place .
docker run -it --rm --network host --ipc=host \
  -e DISPLAY=$DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix \
  -v "$PWD":/home/developer/ros2_ws/src/proyecto \
  ri-pick-place
```

> El contenedor incluye ROS 2, Gazebo, UR y MoveIt 2, pero no PyTorch ni las
> librerías del notebook. Si vas a entrenar dentro de Docker, añade
> `torch`, `pandas` y `matplotlib` a la imagen (o instálalos en tu entorno).
> Para la GUI de Gazebo necesitarás acceso a X11 (`xhost +local:docker`).

---

## Compilación

Desde la raíz del repositorio (la carpeta que contiene `src/`):

```bash
colcon build --symlink-install
source install/setup.bash
```

> **Importante:** ejecuta los comandos desde la raíz del proyecto. Las rutas por
> defecto de los modelos (`mlp_policy_*.pt`) son relativas; si lanzas desde otro
> directorio, pasa rutas absolutas con `pick:=...` / `place:=...`.

---

## Uso rápido

Un solo comando lanza **simulación + visualizador + evaluación**:

```bash
ros2 launch ri_pick_place demo.launch.py ur_type:=ur3e n:=10 seed:=42
```

El launch espera unos segundos a que Gazebo y MoveIt estén listos (`visualizer_delay`
y `eval_delay`) y después arranca los nodos. Al terminar, `eval_policy` imprime un
resumen con las tareas convergidas en cada fase:

```text
[Resultados] 10 tareas
  Pick  convergido : x/10
  Place convergido : y/10
```

---

## Uso por separado

Útil para depurar cada pieza por su cuenta. En tres terminales, con
`source install/setup.bash` en todas:

```bash
# 1) Simulación UR3e + MoveIt 2
ros2 launch ur_simulation_gz ur_sim_moveit.launch.py ur_type:=ur3e use_sim_time:=true

# 2) Visualizador (opcional)
ros2 run ri_pick_place task_visualizer --world empty --rate 30

# 3) Evaluación de las políticas
ros2 run ri_pick_place eval_policy \
  --pick mlp_policy_pick.pt \
  --place mlp_policy_place.pt \
  --n 10 --seed 42
```

### Grabar nuevas demostraciones

```bash
ros2 run ri_pick_place record_joint_states \
  --n 20 --seed 42 --output ~/ros2_ws/demos
```

o mediante el launch equivalente:

```bash
ros2 launch ri_pick_place record_joint_states.launch.py n:=20 seed:=42
```

La grabación necesita que el *action server* `/move_action` de MoveIt esté
disponible. Genera `demo_<timestamp>_all_trajs.csv` y
`demo_<timestamp>_meta.json` en el directorio de salida.

### Reentrenar

Abre `RI_P2.ipynb`, ajusta `CSV_PATH` / `JSON_PATH` si es necesario y ejecuta las
celdas en orden. El notebook guarda `mlp_policy_pick.pt` y `mlp_policy_place.pt`
en la raíz del proyecto.

---

## Nodos y tópicos

| Nodo | Ejecutable | Función |
|---|---|---|
| `eval_policy` | `eval_policy` | Ejecuta ambas políticas en lazo cerrado y mide convergencia |
| `moveit_auto_recorder` | `record_joint_states` | Genera demostraciones con MoveIt 2 y las graba |
| `task_visualizer` | `task_visualizer` | Dibuja objeto y zona de destino en Gazebo |

| Tópico / servicio / acción | Tipo | Uso |
|---|---|---|
| `/joint_states` | `sensor_msgs/msg/JointState` | Estado articular (entrada de control y grabación) |
| `/task_info` | `std_msgs/msg/String` (JSON) | Eventos de tarea: `task_start`, `phase`, `task_end` |
| `/scaled_joint_trajectory_controller/joint_trajectory` | `trajectory_msgs/msg/JointTrajectory` | Comandos de posición/velocidad |
| `/move_action` | `moveit_msgs/action/MoveGroup` | Planificación usada al grabar |
| `/compute_fk` | `moveit_msgs/srv/GetPositionFK` | Cinemática directa para colocar los objetos |

El formato de `/task_info` es JSON sobre `std_msgs/String`:

```json
{"event": "task_start", "task_index": 0, "object_id": "rojo", "goal1": [...], "goal2": [...]}
{"event": "phase", "phase": "pick"}
{"event": "task_end"}
```

---

## Datos y modelos

El dataset incluido corresponde a una sesión de grabación reproducible:

| Propiedad | Valor |
|---|---|
| Demostraciones | 200 (pick + place cada una) |
| Trayectorias | 400 |
| Muestras | 18 054 (8 872 pick / 9 182 place) |
| Frecuencia | 50 Hz |
| Semilla | 42 |
| Escalas MoveIt | velocidad 0.3, aceleración 0.3 |

Columnas del CSV: `timestamp, demo_id, phase, traj_id, q0..q5, dq0..dq5, effort0..eff5`.

Clases de objeto y destino fijo (`task_generator.py`):

| Clase | Destino (`goal2`) |
|---|---|
| `rojo` | `[1.2, -1.2, 1.0, -1.2, 0.0, 0.0]` |
| `azul` | `[1.0, -1.4, 1.2, -1.0, 0.2, 0.1]` |
| `verde` | `[0.9, -1.3, 1.1, -1.1, -0.2, 0.0]` |
| `amarillo` | `[1.3, -1.1, 0.9, -1.3, 0.1, -0.1]` |

`goal1` se muestrea aleatoriamente en la zona de pick (delante del robot) con la
semilla indicada, de modo que la misma semilla reproduce las mismas tareas.

---

## Parámetros

### `demo.launch.py`

| Argumento | Por defecto | Descripción |
|---|---|---|
| `ur_type` | `ur3e` | Modelo de UR a simular |
| `world` | `empty` | Mundo de Gazebo para el visualizador |
| `rate` | `30.0` | Frecuencia de actualización del visualizador (Hz) |
| `pick` | `mlp_policy_pick.pt` | Ruta al modelo de la política pick |
| `place` | `mlp_policy_place.pt` | Ruta al modelo de la política place |
| `n` | `5` | Número de tareas a evaluar |
| `seed` | *(vacío)* | Semilla de tareas (vacío = aleatoria) |
| `visualizer_delay` | `5.0` | Espera antes de arrancar el visualizador |
| `eval_delay` | `20.0` | Espera antes de arrancar la evaluación |

### `eval_policy`

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--pick` | *(obligatorio)* | Checkpoint `.pt` de la política pick |
| `--place` | *(obligatorio)* | Checkpoint `.pt` de la política place |
| `--n` | `5` | Número de tareas |
| `--seed` | `None` | Semilla del generador de tareas |

### `record_joint_states`

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--n` | `20` | Demostraciones completas pick+place |
| `--output` | `~/ros2_ws/demos` | Directorio de salida |
| `--prefix` | `demo` | Prefijo de los ficheros |
| `--hz` | `50.0` | Frecuencia de grabación |
| `--seed` | `None` | Semilla de tareas |
| `--vel` | `0.3` | Escala de velocidad de MoveIt [0–1] |
| `--accel` | `0.3` | Escala de aceleración de MoveIt [0–1] |

### `task_visualizer`

| Argumento | Por defecto | Descripción |
|---|---|---|
| `--world` | `empty` | Nombre del mundo de Gazebo |
| `--rate` | `30.0` | Frecuencia de seguimiento del objeto (Hz) |


---

## Informe

En `informe/` se recopilan los artefactos de análisis del sistema en ejecución:

- `rosgraph.png` / `rosgraph.svg` / `rosgraph.dot`: grafo de nodos y tópicos
- `info_nodos_topics/`: volcado de `ros2 node info` y `ros2 topic info`
- `info.txt`: listado de nodos y tópicos observados
- `frames_*.pdf` / `.gv`: árbol de transformaciones

---

## Autores

Proyecto académico de **Robótica Inteligente**, desarrollado por:

- Marcos Francés Requena
- Carla Milán García
- Álex Garre Vera
- Luna Camacho Boluda

## Licencia

Este proyecto se distribuye bajo la licencia **MIT**. Consulta el archivo
[`LICENSE`](LICENSE) para el texto completo.

Copyright (c) 2026 Marcos Francés Requena, Carla Milán García, Álex Garre Vera y Luna Camacho Boluda.
