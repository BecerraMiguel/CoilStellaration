# Recursos de cómputo

Dónde se ejecuta cada cosa. Creado y comprobado el 2026-12-22. Colab tiene su propia guía: `docs/COLAB.md`.

| Recurso | Para qué | No usar para |
|---|---|---|
| **Este PC** (Ryzen, sin GPU) | Código, documentos, tests, análisis, `coilgen.physics` y DESC en pocas instancias | Entrenar de verdad o evaluar con DESC splits enteros |
| **Kaggle** (GPU T4) | Entrenamientos y evaluación con DESC | Nada que necesite un token |
| **Colab** gratuito (GPU T4) | Pruebas cortas en GPU | Trabajos largos: la cuota se agota |
| **GPUs de la universidad** | Serían el recurso principal | Sin acceso todavía (última noticia: 2026-12-16) |

## 1. Este PC

AMD Ryzen 5 3500U: 4 núcleos y 8 hilos, AVX2, 5.7 GB de RAM, 8 GB de swap, sin GPU útil, Ubuntu 26.04.

**La memoria es el límite.** Con DESC:
- La primera instancia tarda ~100 s, porque compila; las siguientes, unos 9–10 s.
- Un proceso ocupa ~3.7 GB o más (picos de hasta 5.1 GB) y crece ~35 MB por evaluación. Por eso se ejecuta de uno en uno
  y en bloques de 25 como máximo, en procesos nuevos (D-025). `scripts/fase2/run_desc_eval.sh` lo hace y se puede
  reanudar.
- Si se acaba la memoria, el sistema mata el proceso **sin mensaje**: la salida se corta. Se comprueba con
  `journalctl -k | grep -i oom`.

**Tiempos de referencia:**
- `coilgen.physics`: 2.5 s por instancia.
- Suite completa de tests: ~8 min.
- La receta con pérdida física tardaría unos 4 días (3.4 s por paso, 100,000 pasos): no se entrena aquí.

**Suspensión.** KDE no suspende por inactividad con el cargador puesto, pero sí puede hacerlo con batería. Una
suspensión detiene los trabajos y hace perder los runtimes de Colab. En trabajos largos, usar `systemd-inhibit` y
`kde-inhibit --power`. Para saber si hubo una: `journalctl | grep "PM: suspend"`.

**Instalado:** `uv` y `tectonic` (LaTeX) en `~/.local/bin`; `gcloud` en `~/google-cloud-sdk`, fuera del PATH.
**No instalado:** `gh`, Docker y `regcoil`. `sudo` pide contraseña.

**Si `uv sync` falla con `booz-xform`:** se compila desde el código y necesita `build-essential cmake ninja-build
libnetcdf-dev`, ya instalados. Si el error menciona una ruta antigua de `ninja`: `uv cache clean booz-xform` y repetir.

**Solo existe en este PC**, no en GitHub: `.venv/`, `data/`, `outputs/` (checkpoints incluidos), la caché de Hugging Face
y la memoria de Claude. Lo que deba conservarse va en el repo.

## 2. Kaggle

- **Cuota:** 30 h de GPU por semana, con dos T4 por sesión. Las máquinas sin GPU no gastan cuota.
- **Credencial:** `~/.kaggle/access_token`. No se imprime ni se envía al kernel.
- **Lanzar:** `scripts/kaggle/launch.sh` crea un kernel privado con el último commit subido a GitHub, así que antes hay
  que hacer `git push`.
- **Seguir y descargar:** `uvx --with six kaggle kernels status USUARIO/SLUG` y `... kernels output USUARIO/SLUG -p
  outputs/kaggle/SLUG`.

| Medido en una T4 | Tiempo |
|---|---|
| DESC, por instancia | 0.76 s (64 s la primera), unas 11 veces más rápido que este PC y con las mismas notas |
| `val-full` de fixed con DESC | ~35 min (estimado) |
| Una seed de la receta, 100,000 pasos en fixed | ~75 min |

## 3. Colab

Se maneja con las herramientas `mcp__colab__*` o con `scripts/colab/colab_mcp.py`. **Leer `docs/COLAB.md` antes de
usarlo.** Lo esencial:

- Plan gratuito: una T4 y un solo runtime a la vez.
- Cada llamada se corta a ~300 s; lo largo va como proceso desacoplado y con checkpoints.
- Tras unas 4 h de T4, la negó durante más de 18 h (2026-12-15/16).

## 4. GPUs de la universidad

Sin acceso todavía. Los entrenamientos se definen con archivos de `configs/`, para que funcionen allí sin cambios. El
plan de uso está en el ROADMAP §6.1.
