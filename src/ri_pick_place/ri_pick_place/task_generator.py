import random
from dataclasses import dataclass, field

# Tipos de objetos simulados 
OBJECT_CLASSES = ["rojo", "azul", "verde", "amarillo"]

#  Zonas de trabajo en espacio articular  
#
#   ZONA_PICK  : mesa de trabajo delantera, donde están los objetos
#   ZONA_PLACE : bandeja lateral de destino

ZONA_PICK: list[tuple[float, float]] = [
    (-0.8,  0.8),   # shoulder_pan — frente del robot
    (-1.8, -0.9),   # shoulder_lift — brazo semi-extendido hacia abajo
    ( 0.5,  1.5),   # elbow — codo doblado hacia adelante
    (-1.8, -0.5),   # wrist_1
    (-0.8,  0.8),   # wrist_2
    (-0.8,  0.8),   # wrist_3
]

ZONA_PLACE: list[tuple[float, float]] = [
    ( 0.8,  1.5),   # shoulder_pan — lateral derecho
    (-1.8, -0.9),   # shoulder_lift
    ( 0.5,  1.5),   # elbow
    (-1.8, -0.5),   # wrist_1
    (-0.8,  0.8),   # wrist_2
    (-0.8,  0.8),   # wrist_3
]

# Destinos fijos por clase de objeto
# Módulo de clasificación del objeto ficticio
PLACE_BY_CLASS: dict[str, list[float]] = {
    "rojo":     [ 1.2, -1.2,  1.0, -1.2,  0.0,  0.0],
    "azul":     [ 1.0, -1.4,  1.2, -1.0,  0.2,  0.1],
    "verde":    [ 0.9, -1.3,  1.1, -1.1, -0.2,  0.0],
    "amarillo": [ 1.3, -1.1,  0.9, -1.3,  0.1, -0.1],
}

# Dataclass de tarea 
@dataclass
class Task:
    """
    Representa una tarea pick-and-place completa.

    Atributos:
        object_id  : clase del objeto a manipular
        goal1      : configuración articular objetivo para el PICK (6 joints)
        goal2      : configuración articular objetivo para el PLACE (6 joints)
        metadata   : información adicional (posición cartesiana simulada, etc.)
    """
    object_id: str
    goal1:     list[float]
    goal2:     list[float]
    metadata:  dict = field(default_factory=dict)

#  Generador de tareas 

class TaskGenerator:
    """
    Genera tareas pick-and-place de forma pseudoaleatoria dentro de zonas
    de trabajo predefinidas.

    Args:
        seed          : semilla para reproducibilidad 
        fixed_place   : si True, goal2 es determinista según la clase del objeto
                        (simula tener reglas semánticas fijas de destino)
    """

    def __init__(self, seed: int | None = None, fixed_place: bool = True):
        self.rng = random.Random(seed)
        self.fixed_place = fixed_place
        self._task_count = 0

    def _sample_zone(self, zone: list[tuple[float, float]]) -> list[float]:
        """Muestrea una configuración articular aleatoria dentro de una zona."""
        return [self.rng.uniform(lo, hi) for lo, hi in zone]

    def next_task(self) -> Task:
        """
        Genera la siguiente tarea.

        Lógica:
          1. Elegir aleatoriamente qué objeto hay en la mesa (object_id)
          2. Muestrear goal1 en ZONA_PICK  → dónde está el objeto
          3. Determinar goal2:
             - Si fixed_place=True: destino fijo según clase (semántica)
             - Si fixed_place=False: muestreo aleatorio en ZONA_PLACE
        """
        object_id = self.rng.choice(OBJECT_CLASSES)

        goal1 = self._sample_zone(ZONA_PICK)

        if self.fixed_place:
            goal2 = list(PLACE_BY_CLASS[object_id])
        else:
            goal2 = self._sample_zone(ZONA_PLACE)

        task = Task(
            object_id=object_id,
            goal1=goal1,
            goal2=goal2,
            metadata={
                "task_index": self._task_count,
                "fixed_place": self.fixed_place,
            },
        )
        self._task_count += 1
        return task

    def preview(self, n: int = 5) -> None:
        """Imprime n tareas de ejemplo sin consumirlas del generador real."""
        preview_gen = TaskGenerator(seed=0, fixed_place=self.fixed_place)
        print(f"{'Demo':<6} {'Objeto':<10} {'goal1 (pick)':<55} {'goal2 (place)'}")
        print("-" * 120)
        for i in range(n):
            t = preview_gen.next_task()
            g1 = "[" + ", ".join(f"{q:.2f}" for q in t.goal1) + "]"
            g2 = "[" + ", ".join(f"{q:.2f}" for q in t.goal2) + "]"
            print(f"{i:<6} {t.object_id:<10} {g1:<55} {g2}")

#  Test rápido 
if __name__ == "__main__":
    gen = TaskGenerator(seed=42)
    gen.preview(n=8)