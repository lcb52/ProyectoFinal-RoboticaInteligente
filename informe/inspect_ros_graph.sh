#!/usr/bin/env bash
# inspect_ros_graph.sh
# Recorre uno por uno los nodos y topics de ROS 2 y guarda su informacion.
# Ejecutar DENTRO del contenedor, con la simulacion y eval_policy.py en marcha:
#   bash inspect_ros_graph.sh
#
# Salida: ./ros_graph_<fecha>/
#   nodes/<nodo>.txt     -> ros2 node info
#   topics/<topic>.txt   -> ros2 topic info -v (+ hz y 1 muestra si el topic esta en TOPICS_MUESTRA)
#   resumen.md           -> tabla topic | tipo | publicadores | suscriptores
#   nodes.txt, topics.txt

# ---- Parametros (ajustables) -------------------------------------------------
T_INFO=10        # timeout (s) para node info / topic info
T_HZ=6           # segundos midiendo frecuencia
T_ECHO=5         # timeout (s) para capturar 1 mensaje
MAX_CHARS=1500   # recorte del mensaje de ejemplo

# Nodos que se omiten (ruido de RViz/MoveIt). Poner "" para no omitir ninguno.
OMITIR_NODOS='transform_listener_impl|_private_|interactive_marker_display|^/moveit_[0-9]'

# Topics de los que se mide frecuencia y se captura 1 mensaje (los importantes)
TOPICS_MUESTRA=(
  /joint_states
  /task_info
  /scaled_joint_trajectory_controller/joint_trajectory
  /scaled_joint_trajectory_controller/controller_state
  /clock
)
# -----------------------------------------------------------------------------

set -u
OUT="ros_graph_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUT/nodes" "$OUT/topics"

safe() { echo "$1" | sed 's#^/##; s#/#__#g'; }   # /a/b -> a__b

en_muestra() {
  local t="$1" x
  for x in "${TOPICS_MUESTRA[@]}"; do [[ "$x" == "$t" ]] && return 0; done
  return 1
}

echo ">> Nodos (sin duplicados)"
ros2 node list 2>/dev/null | sort -u > "$OUT/nodes.txt"
if [[ -n "$OMITIR_NODOS" ]]; then
  grep -Ev "$OMITIR_NODOS" "$OUT/nodes.txt" > "$OUT/nodes_filtrados.txt"
else
  cp "$OUT/nodes.txt" "$OUT/nodes_filtrados.txt"
fi
echo "   $(wc -l < "$OUT/nodes.txt") unicos, $(wc -l < "$OUT/nodes_filtrados.txt") tras filtrar"

while read -r n; do
  [[ -z "$n" ]] && continue
  echo "   node info $n"
  timeout "$T_INFO" ros2 node info "$n" > "$OUT/nodes/$(safe "$n").txt" 2>&1 \
    || echo "(timeout o error)" >> "$OUT/nodes/$(safe "$n").txt"
done < "$OUT/nodes_filtrados.txt"

echo ">> Topics"
ros2 topic list -t 2>/dev/null | sort > "$OUT/topics.txt"   # formato: /topic [tipo]

{
  echo "# Resumen de topics"
  echo
  echo "| Topic | Tipo | Publicadores | Suscriptores |"
  echo "|---|---|---|---|"
} > "$OUT/resumen.md"

while read -r t tipo; do
  [[ -z "$t" ]] && continue
  tipo="${tipo//[\[\]]/}"
  f="$OUT/topics/$(safe "$t").txt"
  echo "   topic info $t"
  timeout "$T_INFO" ros2 topic info -v "$t" > "$f" 2>&1 || echo "(timeout o error)" >> "$f"

  npub=$(grep -m1 '^Publisher count:'  "$f" | awk '{print $3}')
  nsub=$(grep -m1 '^Subscription count:' "$f" | awk '{print $3}')
  echo "| \`$t\` | \`$tipo\` | ${npub:-?} | ${nsub:-?} |" >> "$OUT/resumen.md"

  if en_muestra "$t"; then
    {
      echo
      echo "===== Frecuencia (${T_HZ}s) ====="
      timeout "$T_HZ" ros2 topic hz "$t" 2>&1 | tail -n 5
      echo
      echo "===== 1 mensaje de ejemplo ====="
      timeout "$T_ECHO" ros2 topic echo --once "$t" 2>&1 | head -c "$MAX_CHARS"
      echo
    } >> "$f"
  fi
done < "$OUT/topics.txt"

echo ">> Listo. Resultados en: $OUT/"
echo "   Resumen: $OUT/resumen.md"
