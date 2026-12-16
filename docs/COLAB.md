# Colab como GPU remota autónoma (MCP alojado de Google)

Guía para Miguel y para futuras sesiones de Claude. Medido el 2026-12-02 en el PC Ryzen con una
cuenta de Colab gratuita. Si algo de aquí contradice a la realidad, manda la realidad: corrige
este documento.

## 1. Qué es

Google aloja un servidor MCP para Colab en `https://colaboratory.googleapis.com/mcp` (API de
Colab `v1beta`, scope OAuth `https://www.googleapis.com/auth/colaboratory`). Con él, Claude puede
crear runtimes de Colab (CPU, GPU T4, TPU), ejecutar código Python en ellos y mover ficheros **sin
navegador abierto**. No es lo mismo que:

- `googlecolab/colab-mcp` (servidor local que hace de puente con un cuaderno abierto en tu
  navegador): no se usa, exige navegador.
- `google-colab-cli` (CLI oficial, mismo servicio): alternativa si el endpoint dejara de servir.

Papel en el proyecto: prototipos y entrenamientos cortos en la T4 gratuita. El cluster de la
universidad sigue siendo el recurso principal (ver `CLAUDE.md`, sección Compute resources).

## 2. Qué está instalado (por PC, nada de esto viaja por git)

| Pieza | Dónde | Notas |
|---|---|---|
| Google Cloud CLI 594.0.1 | `~/google-cloud-sdk` | Sin PATH, sin telemetría, sin sudo. Solo sirve para el login. |
| Credenciales (ADC) | `~/.config/gcloud/application_default_credentials.json` | Modo 0600. Contiene el refresh token. |
| Proyecto de cuota | `coilgen-colab` | Gratis, sin facturación; solo tiene habilitada la API de Colab. |
| MCP `colab` | `~/.claude.json`, ámbito usuario | HTTP + `headersHelper` (ver 3). |
| Helper | `scripts/colab/colab_mcp.py`, `scripts/colab/bootstrap.sh` | Solo biblioteca estándar. |
| Estado del helper | `~/.config/coilgen/colab.json` | Qué runtimes creó el helper (para no borrar los ajenos). |

Comprobar el estado completo: `python3 scripts/colab/colab_mcp.py status`.

## 3. Autenticación y renovación

Cómo funciona:

1. Login único con `gcloud auth application-default login` (cliente OAuth de Google, ya
   verificado, pide offline access). Deja un **refresh token** en el fichero ADC.
2. Claude Code ejecuta `python3 scripts/colab/colab_mcp.py headers` (`headersHelper`) al conectar
   y de nuevo si recibe un 401/403. El helper canjea el refresh token por un access token de 1 h
   y añade `x-goog-user-project: coilgen-colab` (proyecto de cuota; es obligatorio).
3. Resultado: **no hay que renovar nada a mano cada hora.**

`headers` imprime un token vivo, por eso se niega a ejecutarse fuera de Claude Code salvo con
`--force`. Nunca lo ejecutes desde una sesión de Claude.

Qué puede caducar y qué hacer:

| Síntoma | Causa probable | Solución |
|---|---|---|
| `token refresh failed: invalid_grant` | Refresh token revocado, 6 meses sin usarlo, política de sesión de una cuenta Workspace, proyecto borrado | `python3 scripts/colab/colab_mcp.py login --project coilgen-colab` (abre el navegador, 1 min) |
| `403 ... SERVICE_DISABLED` | API de Colab deshabilitada en el proyecto | `python3 scripts/colab/colab_mcp.py status --enable` |
| `403 ... ACCESS_TOKEN_SCOPE_INSUFFICIENT` | Login hecho sin el scope `colaboratory` | Repetir `login` (ya lo pide) |
| `claude mcp get colab` dice "Failed to connect ... does not support dynamic client registration" | El helper no entrega cabeceras (credenciales ausentes o caducadas) y Claude Code cae al OAuth integrado, que Google no admite | Mismo `login` |

Revocar todo: `~/google-cloud-sdk/bin/gcloud auth application-default revoke`.

Por qué este camino y no otros (verificado):

- OAuth integrado de Claude Code: Google no admite registro dinámico de clientes (sale
  "Incompatible auth server: does not support dynamic client registration"); exigiría un cliente
  OAuth propio con pantalla de consentimiento, y en modo "Testing" el refresh token caduca a los
  7 días.
- `--header "Authorization: Bearer ..."`: el token dura 1 h.
- El cliente de gcloud sí admite el scope `colaboratory` (lo documenta el Colab CLI oficial).

## 4. Herramientas y límites medidos

Herramientas MCP (`tools/list` es público; `tools/call` exige credenciales): `create_runtime`,
`create_session`, `delete_session`, `execute_code`, `get_subscription`, `list_sessions`,
`delete_runtime` (irreversible), `get_runtime`, `list_runtimes`, `list_runtime_specs`.
`execute_code` solo devuelve texto (stdout, stderr, `result`, `executionError`,
`outputTruncated`).

| Medida | Resultado |
|---|---|
| Plan | `SUBSCRIPTION_TIER_FREE` |
| Specs elegibles | CPU estándar, **GPU T4 estándar**, TPU v5e-1 estándar |
| Specs no elegibles | CPU/T4/A100 highmem, A100, G4, H100, L4, TPU v6e-1 |
| Runtimes simultáneos | **1**: crear una T4 con una CPU activa dio `FAILED_PRECONDITION` ("Precondition check failed."); tras borrar la CPU, la T4 se creó |
| Tiempo de creación | CPU 4 s (dos veces); T4 4 s, 5 s, 65 s y 143 s (muy variable) |
| Máquina | Ubuntu 24.04, Python 3.13 (y 3.12.3), 2 vCPU Xeon 2.2 GHz, 12.7 GB RAM, ~110 GB de disco, root |
| T4 | 15 GB de VRAM, driver 580.82, CUDA 13.0; torch 2.14.1+cu130 y JAX 0.11.1 con GPU ya instalados en el Python del sistema |
| Rendimiento T4 | matmul 8192² en torch: 4.2 TFLOP/s fp32, 25 TFLOP/s fp16 |
| Latencia de `execute_code` | 1.3 a 2.2 s por llamada; la primera de una sesión +3.6 s |
| Transferencia de ficheros | ~1 MB/s (3 MB en ~3 s); troceado por `chunk` verificado con hashes idénticos |
| Colab Secrets | **No funcionan** vía API: `userdata.get` da "Secrets can only be fetched when running from the Colab UI" |
| Runtimes y suspensión del PC | Los 3 runtimes T4 que dejé sin cliente mientras el portátil estaba suspendido (`journalctl`, hora local: 07:24→16:04, 16:15→16:34 y 16:47→19:38) habían desaparecido al despertar: `NOT_FOUND` "Requested entity was not found." (el segundo, a ≤21 min de su última actividad; los otros, a ≤8.7 h y ≤2.9 h). No sé cuánto tarda Colab en reciclar un runtime inactivo con el PC despierto: ver abajo |
| Runtime inactivo con el PC despierto | No medido: el subagente se interrumpió (cierre de Claude Code el 2026-12-02) antes de esta prueba. Pendiente (ver sección 10) |

### Corte a ~300 s (medido), no a 600 s

La documentación habla de un corte a 600 s (`DEADLINE_EXCEEDED`). En la práctica, el front-end de
Google corta cada petición a **~300 s con un HTTP 502 en HTML** (no JSON). Medido con un bucle de
360 s que escribe un latido en un fichero:

- La llamada falló a los 301 s con el 502. **El kernel no se interrumpió**: el bucle siguió y
  terminó los 360 s.
- Repetir la llamada idéntica (misma sesión y mismo `executionId`) la **reengancha**: devolvió la
  salida completa a los 62 s, justo cuando el código terminó. El helper lo hace solo (trata el 502
  como `UNAVAILABLE`).
- Si el cliente **abandona** una llamada (cierra la conexión a los 45 s), el kernel tampoco se
  interrumpe y el código termina (a los 150 s), pero el reenganche posterior se quedó esperando sin
  devolver nada durante al menos 15 min (hasta que el PC se suspendió), aunque el código ya había
  acabado. Regla: no abandones llamadas; si debes dejar de esperar, lee el log desde otra sesión y
  usa un `executionId` nuevo.
- El límite de 600 s no llega a verse: antes salta el 502 de los 300 s.

Consecuencia para trabajos largos: nunca dependas de una sola llamada larga. Ver sección 6.

## 5. Flujo estándar: ejecutar un trabajo del repo en Colab

Todo con el helper (no imprime tokens y mueve ficheros sin pasar sus bytes por el contexto). Las
mismas operaciones existen como herramientas `mcp__colab__*`.

```bash
H="python3 scripts/colab/colab_mcp.py"
git push                                  # el commit a ejecutar debe estar en GitHub (repo público)
COMMIT=$(git rev-parse HEAD)

$H specs                                  # qué aceleradores hay disponibles
$H create --gpu T4                        # o sin flag para CPU; 1 runtime a la vez
$H put scripts/colab/bootstrap.sh /content/bootstrap.sh
$H job start boot -- "bash /content/bootstrap.sh $COMMIT"   # apt + uv + clone + uv sync --locked
$H job wait boot --timeout 300            # bloquea en celdas cortas; sale si termina
```

`bootstrap.sh` instala `cmake ninja-build libnetcdf-dev pkg-config` (hay root), clona el repo por
https en el commit fijo, inicializa el submódulo y ejecuta `uv sync --locked` (nunca modifica el
lock). Tarda unos 100 s (de ellos, 61 s `uv` descargando e instalando 254 paquetes; venv de 1.6 GB).

Verificación hecha el 2026-12-02 con el commit `90d76cf` en una T4: `uv run --locked pytest tests/`
→ 2 passed (14 s); `uv run --locked python scripts/check_env.py --n 1` → **S = 1.0000, strict,
PASS** (error relativo máximo 1.05e-15), 3 min 13 s en total: 91 s cargando datos del Hub, 14 s
construyendo equilibrio y bobinas, 64 s de métricas DESC, pico de memoria 4.4 GB (el runtime tiene
12.7 GB). En el runtime JAX corre en CPU, como en el PC local.

Después, el trabajo real, siempre como `job` y con ficheros de salida en `/content/out/`:

```bash
$H job start train --cwd /content/CoilStellaration -- \
  'export PATH=$HOME/.local/bin:/usr/local/bin:$PATH; uv run --locked python scripts/train.py --config configs/x.yaml --out /content/out/x'
$H job wait train --timeout 300 --tail 20   # repetir hasta status=finished
$H get /content/out/x/model.ckpt outputs/colab/x/model.ckpt
$H delete                                   # SIEMPRE al terminar (solo borra runtimes del helper)
```

Reglas del flujo:

- Un commit fijo y público; configuración en `configs/`; ningún secreto.
- Tope de tiempo por trabajo: decídelo antes de lanzar y bórralo al llegar. Cada comando del
  helper lleva un límite de reloj real (`--deadline SEGUNDOS`, opción global que va **antes** del
  subcomando; `job wait` usa su `--timeout` + 90 s).
- Los resultados (checkpoints, métricas) se bajan con `get` a `outputs/colab/` (ignorado por git).
  Si algo pesa mucho (~1 MB/s), comprímelo antes en el runtime.
- Para ver el log sin esperar: `$H job status NAME --tail 30`.

### Con las herramientas MCP (tras reiniciar Claude Code)

Las herramientas aparecen como `mcp__colab__<herramienta>`. Secuencia mínima, con los argumentos
exactos que acepta el servidor:

```text
list_runtimes {}                      # reutilizar antes de crear: el plan gratuito da 1 runtime
list_runtime_specs {}                 # elegible=true: CPU estándar, T4 estándar, TPU v5e-1
create_runtime {"runtime": {"runtimeSpec": {"variant": "VARIANT_GPU", "accelerator": "T4",
                "shape": "SHAPE_STANDARD"}}, "requestId": "<uuid4 nuevo>"}
execute_code {"code": "print(1)", "session": "runtimes/ID/sessions/coilgen",
              "executionId": "<uuid4 nuevo>"}       # la sesión se crea al usarla (create-or-get)
delete_runtime {"name": "runtimes/ID"}               # pide confirmación; solo runtimes propios
```

Reglas: un `executionId` nuevo por ejecución; si una llamada falla con 502, `UNAVAILABLE` o
`DEADLINE_EXCEEDED`, **repite la llamada idéntica** (misma sesión y mismo `executionId`) para
reengancharla; cada llamada, por debajo de ~4 min; lo largo, como proceso desacoplado
(`subprocess.Popen(..., start_new_session=True)` con log a fichero), consultado con llamadas
cortas. Según la documentación de Claude Code, una llamada MCP de más de 2 min pasa a segundo plano
y se avisa al terminar (`CLAUDE_CODE_MCP_AUTO_BACKGROUND_MS`; no lo he comprobado). Para subir y
bajar ficheros usa el helper (`put`/`get`), no el token de proxy que devuelven las herramientas.

### JAX con GPU

El lock del repo trae JAX 0.9.2 **de CPU**. El Python del sistema de Colab sí trae JAX con GPU,
pero otra versión. Para entrenar en GPU con el entorno del repo sin tocar el lock ni el entorno
local, instala el plugin CUDA solo en el venv del runtime:

```bash
# en el runtime (como job; ~60 s y ~3 GB de ruedas NVIDIA); misma versión que uv.lock
cd /content/CoilStellaration
uv pip install --python .venv/bin/python "jax[cuda12]==0.9.2"
.venv/bin/python script.py              # o: uv run --locked python script.py
```

Comprobado en una T4 (2026-12-02): `jax.devices()` da `[CudaDevice(id=0)]`; matmul 4096² en
fp32 24 ms y en fp64 541 ms (la T4 rinde poco en fp64, así que DESC en x64 no gana mucho);
`import desc` sigue funcionando; `git status` queda limpio (**`uv.lock` y `pyproject.toml` no se
tocan**) y `uv run --locked python -c "import jax; print(jax.devices())"` sigue viendo la GPU (`uv
run` no quita paquetes extra). No ejecutes `uv sync` después de instalar el plugin: deja el entorno
exacto al lock y, con toda probabilidad, lo quitaría (no lo probé). El entorno local no se ve
afectado: el cambio vive solo en el venv del runtime.

Dos avisos: (1) JAX en un kernel reserva el 75 % de la VRAM (visto: 12.4 GB de 15 GB tras una
prueba en la sesión); si luego lanzas un `job` en otro proceso, borra antes la sesión
(`delete_session`) o usa `XLA_PYTHON_CLIENT_PREALLOCATE=false`. (2) El Python del sistema de Colab
ya trae JAX 0.11.1 con GPU, útil para prototipos sin dependencias del repo.

## 6. Trabajos largos (más de 5 min)

1. Lanzar siempre como proceso desacoplado (`job start`): sobrevive al corte de los 300 s y
   incluso a `delete_session` (medido: borrar la sesión del kernel con el trabajo en marcha no lo
   mató; `job status` desde una sesión nueva lo vio vivo).
2. Esperar con `job wait --timeout N` (celdas de ≤45 s; límite de reloj real) o consultar con
   `job status`. Cada llamada es corta.
3. **Antes de esperar, el helper comprueba que el runtime existe** y falla rápido con un mensaje
   claro si ya no está (reciclado o borrado: todo lo que había en él se pierde: ficheros, logs,
   trabajos). `job wait` además detecta saltos de reloj (más de 150 s entre dos sondeos) y vuelve
   a comprobarlo.
4. **Lección real (medida): si el PC local se suspende, los runtimes se pierden y las esperas se
   atascan.** Los tres runtimes que dejé con el portátil suspendido (suspensión por inactividad de
   KDE) habían desaparecido al despertar, y los clientes que esperaban se quedaron "colgados"
   durante horas. Un cliente dormido es un cliente sin actividad. Medidas:
   - Mantener el PC despierto durante los trabajos: enchufado y/o
     `systemd-inhibit --what=sleep:idle --who=coilgen --why="job de Colab" python3
     scripts/colab/colab_mcp.py job wait NAME --timeout 900` (el inhibidor se toma sin root; que
     KDE lo respete en tu configuración lo he comprobado solo a medias, ver sección 10).
   - **Checkpoints**: el trabajo debe escribir checkpoints periódicos en `/content/out/`, poder
     arrancar desde el último, y los checkpoints deben bajarse al PC a menudo con `get`. No hay
     reanudación de un runtime perdido.
   - **El cliente debe tolerar la reanudación**: tras cualquier salto de reloj de pared, volver a
     comprobar que el runtime existe (`runtimes` / `get_runtime`) antes de seguir esperando.
5. Con la máquina suspendida los relojes monotónicos se paran: un `urlopen` con timeout puede
   tardar horas en notarlo. Por eso todos los comandos del helper llevan un **límite de reloj real**
   (`time.time()`, `--deadline`) aplicado por un vigilante: al vencer, el proceso sale con código
   124 (comprobado: tras una suspensión de ~2.9 h el `job wait` abortó con ese código nada más
   despertar).

## 7. Seguridad

- **Solo datos públicos.** Colab Secrets no es accesible por API, así que no hay forma segura de
  dar tokens al runtime. No pegues tokens (HF, W&B, GitHub) en `execute_code`: quedarían en el
  contexto y en los logs. Los resultados vuelven al PC con `get`.
- Nunca guardes ni imprimas tokens en el repo, la bitácora o los logs. `headers` se niega a
  imprimir fuera de Claude Code. Las herramientas `get_runtime`, `list_runtimes` y
  `create_runtime` devuelven el token de proxy del runtime (caduca en ~1 h y solo vale para ese
  runtime): no lo copies a ningún fichero; para transferir ficheros usa `put`/`get` del helper.
- `execute_code` es ejecución remota arbitraria en una VM de Google (hint `destructiveHint` y
  `openWorldHint`): ejecuta solo código del repo en un commit fijo o código que has escrito tú.
- Borra siempre los runtimes que crees; no toques runtimes ni sesiones de Miguel (`list_sessions`
  muestra también los suyos). `delete_runtime` es irreversible y pide confirmación.
- No habilites facturación ni compres unidades de cómputo. Si un paso exige pago, para.
- Las credenciales (`~/.config/gcloud/...`) tienen el scope `cloud-platform` (lo exige gcloud):
  mientras el proyecto no tenga facturación ni recursos, el alcance práctico es mínimo. Revoca con
  el comando de la sección 3 si ya no se usan.

## 8. Permisos (`permissions.allow`)

**Aplicado el 2026-12-12 (decisión de Miguel, ámbito usuario `~/.claude/settings.json` del PC
Ryzen):** `mcp__colab` (todas las herramientas, **incluida** `delete_runtime`) y los subcomandos
`status`, `runtimes`, `specs`, `subscription`, `create`, `delete`, `exec`, `put`, `get` y `job` del
helper (forma `Bash(python3 scripts/colab/colab_mcp.py <sub>:*)`). Siguen pidiendo confirmación
`login`, `register`, `call` y `headers`. La regla de conducta no cambia: borrar solo runtimes creados
por nosotros. Claude Code no deja que el agente edite sus propios permisos: los añadió Miguel con
`!` en el prompt. En otro PC hay que repetirlo.

Propuesta original (más conservadora): todas las herramientas del MCP salvo `delete_runtime`:

```json
{
  "permissions": {
    "allow": [
      "mcp__colab__get_subscription",
      "mcp__colab__list_runtime_specs",
      "mcp__colab__list_runtimes",
      "mcp__colab__get_runtime",
      "mcp__colab__list_sessions",
      "mcp__colab__create_runtime",
      "mcp__colab__create_session",
      "mcp__colab__execute_code",
      "mcp__colab__delete_session"
    ],
    "ask": ["mcp__colab__delete_runtime"]
  }
}
```

No se puede usar `mcp__colab__*` porque incluiría `delete_runtime`. Para el helper (opcional,
solo operaciones que no borran ni imprimen secretos):

```json
"Bash(python3 scripts/colab/colab_mcp.py status *)",
"Bash(python3 scripts/colab/colab_mcp.py runtimes *)",
"Bash(python3 scripts/colab/colab_mcp.py specs *)",
"Bash(python3 scripts/colab/colab_mcp.py subscription *)",
"Bash(python3 scripts/colab/colab_mcp.py create *)",
"Bash(python3 scripts/colab/colab_mcp.py exec *)",
"Bash(python3 scripts/colab/colab_mcp.py put *)",
"Bash(python3 scripts/colab/colab_mcp.py get *)",
"Bash(python3 scripts/colab/colab_mcp.py job *)"
```

`delete`, `login`, `register`, `call` y `headers` deben seguir pidiendo confirmación.

## 9. Configurar otro PC (p. ej. el Celeron)

Las credenciales y el registro son por máquina. En el otro PC: `git pull`; instalar gcloud (tarball
oficial de `dl.google.com/dl/cloudsdk/channels/rapid/downloads/google-cloud-cli-linux-x86_64.tar.gz`
en `~/google-cloud-sdk`, `./install.sh --quiet --usage-reporting=false --path-update=false
--command-completion=false`); luego `python3 scripts/colab/colab_mcp.py login --project
coilgen-colab` y `python3 scripts/colab/colab_mcp.py register`. El helper no usa JAX, así que
funciona en el Celeron (solo Python 3 estándar; no necesita AVX). Reiniciar Claude Code para cargar
las herramientas.

## 10. Problemas conocidos y abiertos

- Reciclaje de runtimes: no está medido con el PC despierto más allá de lo que dice la tabla de la
  sección 4; no se afirma que el plan gratuito recicle rápido. Lo medido es que un runtime sin
  cliente desaparece (sobre todo si el PC se suspende). No hay reanudación de runtimes perdidos.
- No he verificado que KDE (PowerDevil) respete `systemd-inhibit --what=sleep:idle`: el inhibidor
  se toma y aparece en `systemd-inhibit --list`, pero no esperé a una suspensión real. Si el PC se
  suspende igual, desactiva la suspensión por inactividad mientras corra un trabajo.
- Reenganche tras abandonar una llamada: se bloquea (sección 4). Evitar abandonar llamadas.
- Un solo runtime a la vez en el plan gratuito; la capacidad de T4 no está garantizada
  (`FAILED_PRECONDITION` sin más detalle). El mensaje no distingue "demasiados runtimes", "sin
  capacidad" y "cuota agotada".
- Medido el 2026-12-15/16: tras ~4 h de T4, la API negó T4 durante más de 18 h (y también TPU v5e-1),
  mientras una CPU estándar se creaba en 5 s. Parece una cuota de aceleradores; sin confirmar.
- Cuota de uso de la T4 gratuita sin cuantificar (Google no la publica; `colab usage` del CLI
  oficial muestra el saldo de unidades en cuentas de pago).
- `drive.mount` y Colab Secrets exigen la interfaz de Colab: no sirven para trabajos por API.
- La API es `v1beta`: puede cambiar. El Colab CLI oficial (`uv tool install google-colab-cli`) usa
  el mismo servicio y es el plan B.
