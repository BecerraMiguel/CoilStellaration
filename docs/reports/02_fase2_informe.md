---
title: "Fase 2 — Baselines, evaluador propio y receta pura fuerte"
subtitle: "Proyecto coilgen · benchmark CoilStellaration"
author: "Claude (Opus 5.5, sesión principal) para Miguel Becerra"
date: "2026-12-17"
---

# Fase 2 — Baselines, evaluador propio y receta pura fuerte

**Proyecto `coilgen` · benchmark CoilStellaration (Proxima Fusion, arXiv:2611.12689)**
Informe para Miguel Becerra · 2026-12-17 · Claude (Opus 5.5), sesión principal.
Fuente versionada de este PDF: `docs/reports/02_fase2_informe.md`; se genera con `make report`.

## Resumen ejecutivo

La Fase 2 debía dejar una **línea base creíble** para el Track A, el modelo puro de un solo pase.
Hacían falta tres cosas: un evaluador local fiable, los baselines del paper reproducidos con código
propio y la mejor receta pura pública entrenada por nosotros. Las tres están hechas.

1. **Nuestras métricas coinciden con las oficiales.** `coilgen.physics` calcula en JAX lo mismo que
   DESC. En 600 predicciones de nuestras recetas, evaluadas con los dos, la decisión strict coincide
   siempre (208 aciertos) y S difiere como mucho 1.3 × 10⁻⁵.
2. **Los baselines del paper se reproducen.** En el test oficial, ResMLP (fixed) da S = 0.075 y
   strict 3.7 % (paper: 0.076 y 3.8 %). PerCoilMLP (variable) da 0.075 y 2.3 % (paper: 0.082 y 2.5 %).
   Ambos quedan dentro de ±2σ.
3. **La receta pura fuerte se reproduce.** Nuestra versión fiel de `phanerozoic/direct` da **44.0 %
   strict** y S = 0.670 en test (3 seeds). Empata con uno de sus envíos (43.9 %) y queda 4.7 puntos
   por debajo del mejor (48.7 %), cuyas opciones de entrenamiento no están publicadas.
4. **Nuestros dos cambios físicos, D-026 y D-027, no empeoran, pero tampoco mejoran de forma
   demostrada.** Dan 44.4 % strict y S = 0.687. La diferencia en strict es +0.5 puntos, con un
   intervalo del 95 % de −1.7 a 2.5.
5. **El strict total engaña.** El 18 % del test fixed tiene objetivos degenerados, mucho más
   fáciles de cumplir. Las recetas aciertan ahí el 99.5 % y solo el **32 %** de los objetivos sanos. Los
   tres baselines que hemos reproducido no pasan del 0.12 % en los sanos; el mejor baseline publicado
   por Proxima (`per_coil_ensemble`) llega al 1.9 %.
6. **El error de campo es lo que falta.** Interviene en el 97 % de los fallos en objetivos sanos, y
   cuando se incumple supera el objetivo en un 85–91 % de mediana. No es un problema de margen.
7. **Las tres seeds aciertan y fallan casi en las mismas instancias.** El 63 % de las sanas no lo resuelve
   ninguna. Además, con el calendario usado strict se aplana desde el paso 60,000. No hemos probado
   si un entrenamiento más largo ayudaría.
8. **Un MSE menor no da más nota.** En el MLP, parar en el paso 55,000 da S = 0.069 y agotar el
   entrenamiento 0.059, aunque el MSE de validación siga bajando. Strict no cambia.

**Punto de partida para la Fase 5** (receta con D-026/D-027, `val-full`, objetivos sanos): strict 31.1 %,
IC 95 % [27.7, 34.8], y S = 0.605 [0.569, 0.640]. Como referencia, el mejor modelo puro público da
37.4 % en los sanos del test; ahí la nuestra da 32.3 %.

## 1. Objetivo y alcance

El ROADMAP pedía reproducir los baselines, validar el evaluador y reproducir una receta pública pura
con pérdida física. Miguel tomó cuatro decisiones al aprobar el plan:

- **Adelantar el núcleo de `coilgen.physics`** desde la Fase 4 (D-028). Sin él no hay pérdida física.
- **Reproducir `direct` en dos versiones**, fiel y con nuestros cambios (D-029).
- **No enviar nada al leaderboard por ahora** (D-030). En su lugar se comparan nuestras notas con las
  publicadas, instancia a instancia.
- **Seguimiento con W&B en local** (D-031), para sincronizarlo más adelante.

Tres puertas decidían si se podía seguir:

| Puerta | Criterio | Resultado |
|---|---|---|
| P1 | Métricas propias iguales a DESC: error ≤ 10⁻⁴ en geometría y ≤ 10⁻³ en ε; acuerdo strict ≥ 99 % | **Superada**: 2.2 × 10⁻⁵, 1.5 × 10⁻¹¹ y 100 % |
| P2 | S y strict en test dentro de ±2σ del paper en un modelo por track | **Superada**: ResMLP y PerCoilMLP |
| P3 | Strict de la receta en test compatible con 44–49 % (IC 95 %) | **Superada**: 44.0 % [40.3, 47.8] |

Dos de estas puertas son poco exigentes. En P2, la σ del ResMLP en S es grande (0.017 sobre 0.076). P3
solo pide que el intervalo toque el rango, no igualar al mejor envío: la versión fiel queda claramente
por debajo de ese 48.7 % (§4.3). P1 se midió con referencias del dataset y predicciones públicas.

## 2. Método

### 2.1 Métricas propias (`coilgen.physics`)

Reproducen los mismos nodos, cuadraturas y convenciones que el evaluador oficial, en float64. Hay
además un modo de entrenamiento en float32, con rejillas menores y dos opciones nuestras:

- **D-026:** el origen de los puntos de cada bobina se desplaza al azar en cada paso. Así la red no
  puede aprovechar los huecos de una rejilla fija.
- **D-027:** la distancia bobina–plasma lleva signo, de modo que entrar en el plasma penaliza. La
  métrica oficial no distingue dentro de fuera.

### 2.2 Evaluador (`coilgen.eval`)

Un solo comando evalúa un checkpoint, un ONNX o un fichero de predicciones. Desglosa por estrato y
métrica y añade dos comprobaciones que el benchmark no hace: si una bobina cruza el plasma y la
longitud total. Los conjuntos son:

| Conjunto | Instancias (fixed) | Uso |
|---|---|---|
| `dev-300` | 300 | Split de validación propio, estratificado; confirmación con DESC |
| `val-full` | 2,755 | Split de validación propio completo; todas las decisiones |
| `test` | 2,771 | Split oficial; un solo uso con modelos propios, con la lista fijada antes |

Los intervalos son del 95 % por bootstrap de fronteras, porque las instancias de una misma frontera
no son independientes. Al comparar versiones se remuestrean también las seeds. Con solo 3 seeds esos
intervalos son algo optimistas.

### 2.3 Objetivos sanos y degenerados

Un objetivo es **degenerado** si d_CP < 0.05 a, d_CC < 0.02 a, a·κ ≥ 10 o ε ≥ 50 %. Viene de una
optimización de referencia fallida y casi cualquier coilset lo cumple en esa métrica. Todos los
resultados se dan en total y en objetivos **sanos**.

### 2.4 Entrenamientos

| Modelo | Datos | Entrenamiento | Seeds |
|---|---|---|---|
| MLP, ResMLP (fixed), PerCoilMLP (variable) | Filtro de Proxima | MSE, hiperparámetros del paper | 3 (6 en el MLP) |
| Receta `direct`, fiel y con D-026/D-027 | Todas las filas salvo las de coeficientes > 3 m, más fronteras mezcladas | 3,000 pasos de MSE y 100,000 de pérdida física | 3 por versión |

La receta es una ResMLP de 7.3 M de parámetros (768 × 6). La pérdida física suma los incumplimientos de
las cuatro métricas. En la mitad de cada batch se usan fronteras mezcladas a partir de dos del train.
Es código de `phanerozoic` (licencia MIT) reescrito en JAX y contrastado con el original: término
de campo igual a 10⁻⁶ y gradientes con coseno ≥ 0.9985.

Todo se entrenó con un 5 % menos de fronteras que el paper, las reservadas para validación.

**Cómputo.** GPU T4 gratuitas de Colab y Kaggle. Cada entrenamiento de la receta tarda entre 71 y 77
minutos. En el portátil serían unos 4 días. Kaggle consumió unas 7.5 horas de su cuota semanal de 30.

## 3. Validación del evaluador

| Comprobación | Casos | Peor diferencia | Acuerdo strict |
|---|---|---|---|
| Referencias del dataset, las 17 combinaciones (N_FP, N_C) | 2,448 | 2.2 × 10⁻⁵ relativa | – |
| Predicciones de 5 modelos públicos | 1,500 | 5 × 10⁻⁶ relativa | 100 % |
| Nuestras recetas, DESC en `dev-300` | 600 | 1.3 × 10⁻⁵ en S | 600 de 600 |
| Nuestros baselines, DESC en `dev-300` | 284 | 1.0 × 10⁻⁵ en S | 284 de 284 |

La tercera fila es la que más pesa. En los baselines casi no hay aciertos strict, así que coincidir
era fácil. En las recetas hay 208 aciertos y 392 fallos, y coinciden todos.

En los baselines, 18 valores de geometría difieren de DESC más de 10⁻⁴ (máximo 4.3 × 10⁻⁴, en d_CC). La causa
probable, sin comprobar, es que las predicciones se calcularon en float32 en máquinas distintas. La
nota no lo nota: cambia 10⁻⁵ como mucho.

**Coste por instancia (fixed):**

| Evaluador | Máquina | Tiempo por instancia |
|---|---|---|
| DESC | PC Ryzen | 8.6 s (unos 100 s la primera) |
| DESC | Colab, CPU | 12.6 s |
| DESC | Kaggle, CPU, dos procesos a la vez | 10.4 s |
| DESC | Kaggle, GPU T4 | **0.76 s** (64 s la primera) |
| `coilgen.physics` | T4 | 0.1 s |
| `coilgen.physics` | PC Ryzen | 2.5 s |

DESC llega a ocupar entre 4 y 5 GB de memoria por proceso. **En la T4 es unas 11 veces más rápido que en el
portátil**, medido en 25 instancias y con las mismas notas. Evaluar `val-full` (2,755) con el
evaluador oficial costaría allí unos 35 minutos; con `coilgen.physics`, unos 5.

## 4. Resultados

### 4.1 Baselines del paper (test oficial)

| Modelo | S | S, paper | Strict (%) | Strict, paper (%) | Strict en sanos (%) |
|---|---|---|---|---|---|
| ResMLP, fixed | 0.075 ± 0.005 | 0.076 ± 0.017 | 3.7 ± 0.1 | 3.8 ± 0.6 | 0.04 |
| MLP, fixed | 0.063 ± 0.006 | 0.067 ± 0.002 | 2.3 ± 0.1 | 2.6 ± 0.4 | 0.04 |
| MLP con el código original, fixed | 0.080 ± 0.004 | 0.067 ± 0.002 | 2.5 ± 0.0 | 2.6 ± 0.4 | 0.26 |
| PerCoilMLP, variable | 0.075 ± 0.005 | 0.082 ± 0.005 | 2.3 ± 0.1 | 2.5 ± 0.1 | 0.12 |

Media ± desviación entre seeds. ResMLP y PerCoilMLP cumplen el criterio en S y en strict.
**El MLP no lo cumple en S**, aunque por poco: se queda a 0.0041 con un límite de 0.004. El mismo MLP entrenado con
el código original tampoco, en este caso por exceso. En strict cumplen los cuatro.

![Strict en test sobre todos los objetivos, los degenerados y los sanos. Los baselines y los círculos aciertan casi solo objetivos degenerados.](figures/fase2/r1_strict_by_target.png)

### 4.2 Por qué el MLP sacaba menos nota

Nuestro MLP daba S = 0.059 en validación y el mismo modelo entrenado con el código original, 0.076. El
original se corta a los 30 minutos, entre los pasos 32,000 y 48,000; nuestros mejores
checkpoints están entre los pasos 84,000 y 305,000. Para comprobar si era eso, repetí 6 seeds parando en el paso 55,000.

![S medio del MLP en validación según cuánto se entrena.](figures/fase2/r4_mlp_training_length.png)

Parar antes sube S en 0.009 (comparación pareada, p = 0.03). **El MSE y S no van juntos**: la red
se acerca algo más a los coeficientes de referencia y S baja. Strict no cambia (2.2 y 2.1 %). Queda
una diferencia de 0.008 con el código original que es compatible con el azar (p = 0.11), aunque no
puedo descartar otra causa.

### 4.3 La receta pura fuerte (test oficial, fixed)

| | Receta fiel | Con D-026/D-027 | `direct` `288071c` | `direct` `083eae4` |
|---|---|---|---|---|
| Strict, todos (%) | 44.0 ± 2.0 | 44.4 ± 0.7 | 43.9 | **48.7** |
| Strict, sanos (%) | 31.7 | 32.3 | 31.7 | **37.4** |
| S, todos | 0.670 ± 0.016 | 0.687 ± 0.009 | 0.678 | **0.742** |
| S, sanos | 0.598 | 0.619 | 0.607 | **0.685** |
| Incumple d_CC (%) | 17.5 | 14.4 | 6.2 | 14.7 |
| Incumple d_CP (%) | 4.9 | 5.1 | 4.6 | 4.3 |
| Incumple κ (%) | 3.6 | 3.8 | 1.9 | 4.2 |
| Incumple ε (%) | 53.9 | 53.8 | 55.9 | **48.3** |

**Frente a los envíos públicos**, instancia a instancia, la versión fiel empata con `288071c` (+0.1
puntos, [−1.9, 2.3]) y queda por debajo de `083eae4` (−4.7, [−7.0, −2.2]). La ventaja de este último
está sobre todo en el error de campo. No sabemos qué cambió, porque sus autores publican el código
pero no las opciones de cada envío.

Sus otros dos envíos puros, entrenados para ambos tracks, dan 45.1 % y 34.3 % en fixed. El mismo autor
tiene envíos que llegan al 78.6 %. Llevan una segunda red que lee el error de campo de
la primera respuesta, así que no son modelos puros y no entran en esta comparación.

![Strict en test por estrato.](figures/fase2/r2_strict_by_stratum.png)

### 4.4 Efecto de D-026 y D-027

| Diferencia (con cambios − fiel) | Validación | Test |
|---|---|---|
| Strict (puntos) | +1.3 [−0.5, 3.0] | +0.5 [−1.7, 2.5] |
| S | +0.013 [−0.004, 0.029] | +0.017 [−0.002, 0.034] |
| Incumple d_CC (puntos) | −3.9 [−7.3, −0.8] | −3.2 [−7.8, 2.1] |

Los intervalos incluyen seeds y fronteras. **No hay ventaja demostrada.** En validación, la mejora en
d_CC parecía el indicio más firme; en test el intervalo incluye el cero. La razón es la variación
entre seeds: una de las seeds fieles ya incumple d_CC solo en el 12 % de los casos.

El signo de d_CP tampoco cambia mucho aquí, porque la receta fiel casi nunca cruza el plasma (0.11 %
en test, frente a 0.06 %). **Recomiendo mantener los dos cambios**: no cuestan nota y quitan a la
red dos maneras conocidas de aprovechar defectos de la métrica.

### 4.5 Qué referencias usar para entrenar

ResMLP con 3 seeds por opción, en `val-full`:

| Filas de entrenamiento | S | Strict (%) | S, sanos | Strict, sanos (%) | Cruza el plasma (%) |
|---|---|---|---|---|---|
| Sin filtro | 0.071 | 3.4 | 0.028 | 0.12 | 8.4 |
| Filtro de Proxima | 0.073 | 3.8 | 0.025 | 0.04 | 12.2 |
| **Proxima + umbrales (D-032)** | **0.137** | **7.1** | 0.024 | 0.09 | **3.6** |
| Peso 0.1 a las degeneradas | 0.071 | 3.5 | 0.025 | 0.07 | 9.3 |

Los umbrales casi duplican la nota, pero **toda la mejora está en los objetivos degenerados**. En los
sanos no hay diferencia: −0.001 en S, [−0.013, 0.009]. Miguel los adoptó de forma provisional (D-032).

**Corrección a un argumento de D-032.** Para esa decisión conté como ventaja que bajan los cruces con el
plasma. Al separar los objetivos, esa bajada también está solo en los degenerados: en los sanos pasa de
1.6 a 1.6 %. La razón que queda es que no se aprecia perjuicio. Se revisará en la Fase 5.

### 4.6 Diagnóstico: dónde fallan las recetas

![Strict en validación (512 instancias) durante la fase física. Líneas finas: cada seed.](figures/fase2/r3_training.png)

- **Se aplana.** Entre los pasos 60,000 y 100,000 strict gana alrededor de 1 punto. Coincide con el final
  del calendario, cuando la tasa de aprendizaje tiende a cero, así que no prueba un techo. De hecho, pasar de
  20,000 a 100,000 pasos subió de 32.8 a 40.6 % (1 seed, 512 instancias).
- **Las seeds coinciden.** En los objetivos sanos, entre el 27 y el 28 % lo resuelven las tres seeds y el
  63 % no lo resuelve ninguna. Promediar
  varias redes no se ha probado aquí; en los baselines del paper sí sube S en los sanos.
- **Manda el error de campo.** Está en el 96–97 % de los fallos en sanos, y en el 60–65 % es lo único
  que falla.

![Cuánto supera ε su objetivo cuando lo incumple (receta con D-026/D-027, objetivos sanos, test).](figures/fase2/r5_eps_excess.png)

Solo el 4 % de los incumplimientos de ε está a menos del 5 % del objetivo. Ajustar márgenes no puede
resolver el problema: hace falta bajar ε casi a la mitad en el caso típico.

![Un acierto y dos fallos de la receta con D-026/D-027 en validación. Se ve un periodo; el color es el error de campo local y en gris, la parte trasera de las bobinas.](figures/fase2/r6_coils.png)

### 4.7 Exportación a ONNX

Se exportaron cinco modelos: ResMLP, MLP, PerCoilMLP y una seed de cada receta. Todos cumplen el
contrato del leaderboard y coinciden con JAX en 300 instancias (error relativo ≤ 2.5 × 10⁻⁶). Las
recetas ocupan 28 MiB de los 50 permitidos y tardan 1.7 ms por instancia en el portátil.

## 5. Decisiones

| ID | Decisión | De quién |
|---|---|---|
| D-028 | Adelantar el núcleo de `coilgen.physics` a esta fase | Miguel |
| D-029 | Reproducir `direct` en dos versiones | Miguel |
| D-030 | Sin envío al leaderboard por ahora; validar contra notas publicadas | Miguel |
| D-031 | W&B sin conexión y JSON local | Miguel |
| D-032 | Entrenar con filtro de Proxima más umbrales (**provisional**, se revisa en la Fase 5) | Miguel |
| D-033 | Abandonar la opción `even full` y entrenar 3 seeds por versión | Miguel |

Otras elecciones técnicas mías: mezclar un 50 % de fronteras en la receta (en el piloto, 33 % strict con
mezcla y 30 % sin ella, dentro del error) y 100,000 pasos en la fase física.

## 6. Hallazgos importantes

1. **La rejilla oficial tiene 401 puntos por bobina y 161 × 161 en la superficie**, no 200 y 80 × 80.
   En DESC, N = 200 significa 2N + 1 nodos. Corregido en toda la documentación.
2. **DESC cambia el origen del ángulo poloidal** según el sentido de giro de la frontera. Ignorarlo
   alteraba d_CP hasta un 41 % en un caso extremo.
3. **El 43 % de las referencias `loose` de fixed tiene bobinas que atraviesan el plasma.** En `tight`
   y `medium` casi no ocurre. El filtro de Proxima las quita todas.
4. **Los círculos planos públicos aciertan el 0 % de los objetivos sanos.** Su 6.6 % de strict viene
   entero de objetivos degenerados.
5. **Los baselines del paper reciben la curvatura objetivo sin acotar.** Con un objetivo degenerado
   (a·κ = 27,698) la red devuelve bobinas de cientos de metros.
6. **La opción `even full` del código original no ayudó.** A los 38,000 pasos daba 31.8 % de strict,
   frente a un 37 % sin ella (1 seed).

### Errores cometidos y corregidos

- **Alineación de resultados públicos (Fase 1).** Los 22 envíos del paper publican sus filas en otro
  orden. Corregido con fe de erratas en el primer informe; ninguna conclusión cambió.
- **Comparación pareada de strict.** Nuestra función convertía en acierto cualquier instancia acertada
  por una sola seed. Afectó a un intervalo de la ablation. Corregido y con test.

## 7. Limitaciones

- **Solo 3 seeds por versión.** Detectan diferencias grandes, no de 1 o 2 puntos.
- **Nada de esto se ha enviado al leaderboard.** La equivalencia con el evaluador oficial está medida
  con DESC y contra notas publicadas.
- **La receta solo cubre fixed_shape.** Variable queda para la Fase 5.
- **La selección de checkpoint usa 512 instancias de validación**, que forman parte de `val-full`. Los
  resultados de validación son por eso algo optimistas. Los de test no.
- **El split de test ya se ha usado una vez** con modelos propios. Antes se usaron hasta 300 instancias por
  envío público para validar el evaluador, sin decidir nada sobre modelos.
- **La definición de objetivo degenerado es nuestra**, con umbrales elegidos a mano.
- **El seguimiento en W&B sigue en local**, sin sincronizar.

## 8. Implicaciones para las siguientes fases

1. **Medir siempre en objetivos sanos.** Es donde hay margen: las recetas ya aciertan el 99.5 % del resto.
2. **Atacar el error de campo.** Ajustar márgenes no lo resuelve. Entrenar más tiempo y promediar redes
   son pruebas baratas que faltan por hacer. Las candidatas de fondo del
   ROADMAP siguen siendo el modelado multimodal (A5), el reetiquetado de objetivos (A4) y las
   parametrizaciones con sesgo físico (A6).
3. **No elegir modelos por MSE.** Seleccionar siempre con métricas físicas.
   Con la T4, además, se puede confirmar `val-full` con DESC en vez de solo `dev-300`.
4. **Plantear los experimentos con tamaño suficiente.** Entre seeds hay 1–2 puntos de strict de
   variación: una mejora menor de unos 3 puntos exige más de 3 seeds.
5. **Queda por proteger la pérdida física** contra corrientes nulas o bobinas colapsadas. No ha ocurrido,
   pero nada lo impide.
6. **La Fase 4 se reduce** a convergencia en resolución, estudio del margen y las derivaciones de Miguel.

## 9. Cómo reproducir

```bash
uv sync
make test                                   # tests propios
make reproduce-baseline                     # ResMLP, 3 seeds: entrenar y evaluar (~20 min en T4)
make reproduce-baseline DEBUG=--debug N=8 SET=dev-300                 # prueba de 2 min en CPU
uv run python scripts/train.py configs/recipes/direct_faithful.yaml   # receta (~75 min en T4)
uv run python scripts/evaluate.py --checkpoint CKPT.npz --track fixed_shape --set val-full
bash scripts/fase2/run_desc_eval.sh --checkpoint CKPT.npz --track fixed_shape --set dev-300
uv run python scripts/export_onnx.py CKPT.npz modelo.onnx --verify 300
make report                                 # cifras, figuras y PDF (usa outputs/, solo local)
```

Las cifras están en `docs/reports/figures/fase2/numbers_*.json`. Los checkpoints no se versionan; sus
huellas SHA-256 están en `outputs/kaggle/checkpoints.sha256`. Los entrenamientos en Kaggle se lanzan con
`scripts/kaggle/launch.sh`.

## 10. Glosario

- **B·n, ε:** componente del campo perpendicular a la frontera; ε = |B·n|/|B|. Debe ser casi cero.
- **Baseline:** modelo de referencia con el que se compara.
- **Bootstrap por fronteras:** se repite el cálculo eligiendo fronteras al azar para estimar la incertidumbre.
- **Checkpoint:** copia de los pesos de la red en un momento del entrenamiento.
- **d_CC, d_CP, κ:** distancia bobina–bobina, distancia bobina–plasma y curvatura máxima, normalizadas con
  el radio menor a.
- **EMA:** media móvil de los pesos durante el entrenamiento; suaviza el resultado.
- **IC 95 %:** intervalo de confianza; si incluye el cero, la diferencia no está demostrada.
- **MSE:** error cuadrático medio respecto a los coeficientes de referencia.
- **Modelo puro:** red de un solo pase, sin optimizador ni evaluación física dentro del grafo.
- **ONNX:** formato portable en el que se envían los modelos al leaderboard.
- **Pérdida física:** función de entrenamiento que mide directamente las restricciones del problema.
- **S:** nota de una instancia, entre 0 y 1. **Strict:** cumple las cuatro métricas con tolerancia 10⁻³.
- **Seed:** semilla aleatoria; varias seeds muestran cuánto cambia el resultado por azar.
- **σ:** desviación típica, aquí entre seeds.
- **Split:** partición de los datos (entrenamiento, validación, test).
- **tight / medium / loose:** tercios del dataset según el error de campo de la referencia.
