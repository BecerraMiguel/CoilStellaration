---
title: "Catálogo de arquitecturas, versión 2: número variable de bobinas"
subtitle: "Proyecto coilgen · benchmark CoilStellaration · Fase 3"
author: "Claude (Opus 5.5) para Miguel Becerra"
date: "2026-12-21"
---

# Catálogo de arquitecturas, versión 2: número variable de bobinas

**Proyecto `coilgen` · benchmark CoilStellaration · Fase 3**
Para Miguel Becerra · 2026-12-21 · Claude (Opus 5.5).
Fuente versionada de este PDF: `docs/reports/03b_catalogo_arquitecturas_v2.md`. Código de las redes: `src/coilgen/models/catalog_variable.py`.
**Sustituye a la versión 1 para la Fase 5** (D-038: la comparación se entrena con `variable_shape`). La versión 1, para 5 bobinas fijas, se conserva en `03b_catalogo_arquitecturas.pdf`.

## 1. Qué es este documento

Las mismas 17 redes de la versión 1, adaptadas para pasar de **un plasma, cuatro requisitos y el tipo de máquina** a **entre 4 y 8 bobinas**. La máquina tiene de 2 a 5 periodos (N_FP) y de 4 a 8 bobinas por medio periodo (N_C). Cada ficha explica la red, cómo viaja
la información, con su diagrama y tamaños, qué tiene a favor y en contra, y cómo maneja el número variable de bobinas. El plan de la Fase 5 está en el §7. Los datos de entrenamiento se describen en `03c_datos_entrenamiento.md`.

**Los tamaños están comprobados.** Cada red está escrita en código y se ha ejecutado con tres máquinas distintas (3 y 5, 2 y 8, 5 y 4). En todas, las ranuras de bobina sobrantes salen a cero. **Ninguna se ha entrenado**: lo que digo sobre cuál irá mejor es una previsión.

### Qué cambia respecto a la versión 1

| | Versión 1 (`fixed_shape`) | Versión 2 (`variable_shape`) |
|---|---|---|
| Máquina | Siempre 3 periodos y 5 bobinas | N_FP de 2 a 5 y N_C de 4 a 8: 17 combinaciones |
| Entrada | 85 números | **94**: los mismos más N_FP y N_C en listas de 0 y 1 (4 + 5) |
| Salida | 230 números (5 × 46) | **368** (8 ranuras × 46); una **máscara** pone a cero las ranuras de N_C en adelante |
| Cada bobina sabe dónde va | Implícito: siempre la misma ranura | Cada ranura recibe su posición, (i + 0.5) / N_C del medio periodo |
| Mapa del plasma (fichas 2, 3, 9 y 15) | 14 canales | 23: se añaden N_FP y N_C. La normal ya depende de N_FP |
| Atención entre bobinas | Las 5 | Solo entre las N_C reales |
| Ficha 1 | ResMLP actual y profunda | Además, una variante **por bobina** que comparte la red entre ranuras |
| Datos | 50,451 ejemplos (sin filtrar) | **125,125** ejemplos físicamente correctos, de 11,620 plasmas (D-039, D-040) |
| Batch | Todos iguales | Un solo tipo de máquina por batch, para calcular la física de una vez |

### Las 17 fichas de un vistazo

Todas tienen casi los mismos pesos a propósito (±2.5 % sobre la actual). Así, si una gana, no es por ser más grande. Con 7.3 M pesan unos 28 MiB; el límite del benchmark es 50. Las multiplicaciones cuentan las 8 ranuras, también las vacías.

**Pura** significa que al usarla no calcula física, no optimiza y no lleva datos dentro. Es nuestra definición (D-024), más estricta que el reglamento.

| # | Red | Cómo maneja N_C | Pesos | Multiplicaciones por diseño | ¿Pura? | En la Fase 5 |
|---|---|---|---|---|---|---|
| 1 | **ResMLP** (con máscara, profunda y por bobina) | Máscara; la variante por bobina repite la red en cada ranura | 7.45 / 7.29 / 7.21 M | 7 / 7 / 58 M | Sí | **Control** |
| 2 | **FNO pura** | Máscara; N_FP y N_C también en el mapa | 7.42 M | 176 M | Sí | **Se compara** |
| 3 | **FNO con Biot–Savart** | Física con las N_C bobinas reales | 7.31 M | 335 M + física | **No: híbrida** | **Aparte** |
| 4 | **Módulos especializados** | Máscara en las tres etapas | 7.25 M | 7 M | Sí | **Se compara** |
| 5 | **Transformer por bobina** | 8 consultas; las vacías no se miran | 7.44 M | 163 M | Sí | **Se compara** |
| 6 | **Varias respuestas y selector** | Máscara en cada propuesta | 7.16 M | 9 M | Sí | **Se compara** |
| 7 | **Difusión / *flow matching*** | Ruido y salida con máscara | 7.23 M | 29 M (4 pasos) | Sí | **Se compara** |
| 8 | **Generador de un paso con física** | Ruido y salida con máscara | 7.21 M | 7 M | Sí | **Se compara** |
| 9 | Transolver | 8 consultas, como la 5 | 7.36 M | 6,165 M | Sí | Reserva |
| 10 | DeepONet | Pesos para 8 ranuras | 7.33 M | 9 M | Sí | Reserva |
| 11 | Red recurrente | Máscara | 7.28 M | 29 M | Sí | Reserva |
| 12 | cVAE | Máscara | 7.48 M | 7 M | Sí | No |
| 13 | cGAN | Máscara | 7.48 M | 7 M | Sí | No |
| 14 | Flujo normalizante | Ruido, escala y desplazamiento a cero en las ranuras vacías | 7.29 M | 7 M | Sí | No |
| 15 | Red de grafos | Un grafo por máquina | 7.25 M | 496 M | Sí | No, de momento |
| 16 | KAN | Máscara | 7.33 M | 7 M | Sí | No |
| 17 | Mamba | Las ranuras van al final de la fila | 7.48 M | 373 M | Sí | No |

## 2. Lo que todas comparten

![Entrada, salida y entrenamiento comunes. Lo discontinuo solo existe al entrenar.](figures/fase3/v00_comun.png)

**Entran 94 números.**

- **81 describen la forma del plasma.** Son coeficientes de Fourier de un periodo: 41 para R (distancia al eje de la máquina) y 40 para Z (altura).
- **4 son los requisitos:** distancia mínima entre bobinas (d_CC), distancia mínima al plasma (d_CP), curvatura máxima (κ) y error de campo máximo (ε), en logaritmo.
- **9 dicen qué máquina es:** N_FP (2, 3, 4 o 5) y N_C (4 a 8), cada uno como una lista con un 1 en su sitio y 0 en el resto.

**Salen 368 números: 8 ranuras de 46.** Cada bobina es una curva cerrada: 15 coeficientes para x, 15 para y, 15 para z y una corriente. Las N_C primeras ranuras son las bobinas reales; una **máscara** pone a cero las demás. Así la salida tiene siempre
el mismo tamaño y el ONNX entrega solo las N_C filas reales.

**Se entrenan en dos etapas.** Primero 3,000 pasos imitando las bobinas de DESC, para empezar cerca. Después 100,000 pasos con la **pérdida física**: se calcula el campo de las N_C bobinas propuestas, se mide cuánto incumplen y se corrigen los pesos.
La física está en el entrenamiento, no en la red. Las excepciones son las fichas 3 (también al usarla) y 7 (solo imita). Cada batch tiene un solo tipo de máquina: la física se calcula de una vez para todo el batch y no se gasta cálculo en ranuras vacías.

### Tres piezas que se repiten

![Las tres piezas con las que se construyen casi todas las redes.](figures/fase3/v01_bloques.png)

- **Bloque residual.** Calcula una corrección y la suma a lo que entró. El atajo permite apilar muchas capas sin que el entrenamiento se estropee.
- **Capa F-FNO.** Descompone un mapa en ondas, multiplica cada onda por una matriz aprendida y lo recompone. En una sola capa, un punto del plasma se entera de lo que pasa en el lado opuesto.
- **Bloque de atención.** Cada bobina decide a qué partes del plasma y a qué otras bobinas hace caso, y cuánto. Las ranuras vacías no cuentan.

## 3. Candidatas principales

### Ficha 1. ResMLP: con máscara, más profunda y por bobina

Es nuestra mejor red pura y el **control** de todas las comparaciones.

![Las tres variantes de la ResMLP, con casi los mismos pesos.](figures/fase3/v1_resmlp.png)

**Cómo viaja la información**

1. Los 94 números se convierten en un vector de 768, que es la «memoria de trabajo».
2. Seis bloques residuales lo retocan uno tras otro. Cada número puede influir en todos los demás.
3. Una última capa convierte los 768 en las 8 ranuras, todas a la vez, y la máscara deja a cero las que sobran. Es la idea del MaskedMLP del paper.

La versión profunda reparte los mismos pesos en 24 bloques más estrechos (384).

**La variante por bobina** (idea del PerCoilMLP del paper) usa **una sola red para todas las ranuras**. Para cada ranura recibe los 94 números, cuál es la ranura (8 números) y su posición (1): 103 en total. Devuelve los 46 números de esa bobina. Tiene casi los mismos pesos,
pero hace ocho veces más cálculo, porque pasa una vez por cada ranura.

| A favor | En contra |
|---|---|
| Funciona: 32.3 % de aciertos completos en objetivos sanos de test | Generaliza mal: 66 % en plasmas vistos, 32 % en nuevos |
| La más barata y la más fácil de exportar | Trata el plasma como una lista de números; no sabe que es una superficie |
| Sirve de referencia limpia | Más profundidad no ayudó con datos fijos en el trabajo que la estudia |
| La variante por bobina aprende algo común a todas las bobinas | Con máscara, cada ranura tiene sus propios pesos de salida y algunas casi no se usan (solo 2 de las 17 máquinas tienen 8 bobinas) |
| | En la variante por bobina, cada bobina se predice sin ver las demás: la separación entre bobinas (d_CC, un fallo frecuente) solo se coordina a través de la entrada común |

- **Evidencia.** Es la arquitectura de `phanerozoic/direct`, reproducida en la Fase 2. Profundidad: Wang 2025.
- **Ojo:** el 32.3 % es de la versión de `fixed_shape` entrenada con mezclas y con ejemplos degenerados. La referencia nueva sale de reentrenarla con los datos correctos, de dos maneras (§7.3).
- **Con bobinas variables.** Se comparan la máscara y la variante por bobina; la mejor de las dos es el control del resto.
- **Veredicto: imprescindible.** Sin este control no se sabe si otra red mejora algo.

### Ficha 2. FNO pura: leer el plasma como un mapa

La primera de las dos versiones que pediste. La FNO **lee la forma** y no calcula ningún campo.

![FNO pura: la rama de arriba lee el plasma como un mapa y la de abajo conserva la entrada actual.](figures/fase3/v2_fno_pura.png)

**Cómo viaja la información**

1. **La lista se convierte en mapa.** Con los 81 coeficientes se calcula la superficie de un periodo en 32 × 32 puntos. En cada uno hay 23 valores: posición (R, Z), dirección de la normal (3), área, los dos ángulos (4), los requisitos (4) y la máquina (9).
2. **Cuatro capas F-FNO** recorren el mapa con 64 canales. Cada una usa 8 ondas por dirección.
3. **Se resume.** De cada canal se guardan las 45 ondas más suaves: 5,760 números que una capa reduce a 256.
4. **Se une a la entrada de siempre:** 94 + 256 = 350.
5. Una ResMLP de 4 bloques (dos menos que la actual) produce las 8 ranuras, con máscara.

| A favor | En contra |
|---|---|
| Sabe que el plasma es una superficie cerrada y usa los mismos pesos en toda ella. Con 11,704 plasmas de cuatro familias de N_FP, eso puede ayudar a generalizar | No recibe información nueva: el mapa sale de los mismos 81 números |
| Recibe ya calculadas la normal y el área | Eso también se le puede dar a la ResMLP sin FNO |
| En un estudio con salida vectorial y pocos datos, 2–3 veces menos error que una red densa | Ese estudio no igualó tamaños ni usó pérdida física |

- **Evidencia.** Li 2021 (FNO), Tran 2023 (F-FNO), Huang 2024 (la comparación con red densa).
- **Control obligatorio.** La misma red con las capas de ondas cambiadas por una media del mapa. Si empatan, lo que ayudaba era la normal y el área, no la FNO.
- **Coste.** 1.5–2 veces el entrenamiento de la ResMLP (estimado).
- **Con bobinas variables.** El mapa cubre siempre un periodo, sea cual sea N_FP, así que la malla no cambia. La red sabe la máquina por los mapas constantes y por la entrada directa.
- **Veredicto: se compara.**

### Ficha 3. FNO con Biot–Savart: ver el propio error y corregirlo

La segunda versión. Aquí la FNO hace lo que mejor le va: **leer un mapa de campo**. Es **híbrida**, porque calcula física al usarse.

![FNO con Biot–Savart. La caja naranja es física exacta, sin pesos.](figures/fase3/v3_fno_biot_savart.png)

**Cómo viaja la información**

1. Una ResMLP de 4 bloques propone un primer juego de bobinas.
2. **Biot–Savart** calcula el campo de las N_C bobinas reales, repetidas por la simetría de la máquina, en 32 × 32 puntos de un periodo del plasma. Se obtiene el mapa de error de **ese** diseño, dividido por el ε pedido, y las cuatro métricas.
3. El mapa de error se añade a los 23 del plasma y la máquina: 24 en total.
4. **Una F-FNO** de 12 ondas lo interpreta. Necesita más ondas que la ficha 2 porque el error fino tiene más detalle.
5. El resultado se trocea en 256 partes. Cada una de las 8 consultas lee las que le interesan y mira las cuatro métricas; las ranuras vacías no participan.
6. Sale una corrección que se suma a las bobinas. **Se repite una vez más**, con los mismos pesos.

| A favor | En contra |
|---|---|
| **Ve el error real** de cada diseño; las puras solo pueden intuirlo | No es pura: responde a otra pregunta |
| Comprobamos que su premisa se cumple: el 84 % de la operación corriente → campo no mezcla ondas | El entrenamiento atraviesa dos veces más Biot–Savart: 2–3 veces más lento (estimado) |
| Un envío público con una segunda red que lee el error de campo llega al 78.6 %; el mejor puro, al 48.7 % (todos los objetivos) | Los híbridos que optimizan dentro ya rozan el 100 %: aquí no hay ranking que ganar |

- **Para qué la queremos.** Para medir **cuánto vale ver la física al usar la red**. La diferencia entre las fichas 2 y 3 responde con números a la pregunta del paper: qué pierde una red cuando sustituye del todo al cálculo.
- **Control.** El mismo bucle sin F-FNO: las bobinas leen directamente el mapa de error. Así se separa lo que aporta la física de lo que aporta la FNO.
- **Cuidado con la física.** El cálculo usa 64 puntos por bobina y 32 × 32 en el plasma; el evaluador, 401 y 161 × 161. Hay que comprobar que no aprende a engañar a la malla gruesa.
- **Con bobinas variables.** Biot–Savart y las distancias se calculan con el N_FP de la máquina y solo con las bobinas reales. Por eso cada batch lleva un solo tipo de máquina.
- **Veredicto: se entrena, pero en una tabla aparte.** Nunca se mezcla con las puras.

### Ficha 4. Módulos especializados, todos activos

Tu segunda idea. Un módulo se ocupa del campo y otro de la geometría. Trabajan siempre los dos, sin un enrutador que elija.

![Módulos en cadena. Cada uno corrige el diseño anterior y tiene su propia pérdida.](figures/fase3/v4_modulos.png)

**Cómo viaja la información**

1. Un **tronco** de 4 bloques lee la entrada y hace un primer diseño, c₀.
2. El **módulo de campo** mira el tronco y c₀, y suma una corrección: c₁. Se entrena solo para bajar ε.
3. El **módulo geométrico** mira el tronco y c₁, y suma otra: c₂. Se entrena para las distancias y la curvatura, y **paga si empeora el campo**. No toca las corrientes.
4. c₂ es la respuesta final.

Al principio los dos módulos corrigen cero: la red empieza siendo una ResMLP normal y aprende a especializarse.

| A favor | En contra |
|---|---|
| Hay un conflicto medido: campo y distancia al plasma empujan los pesos en sentidos opuestos en 19 de 20 batches | En más de la mitad de los fallos de campo (56 %) la geometría ya se cumple con holgura y no empuja |
| **Se puede explicar**: qué cambia cada módulo y qué falla al apagarlo | En el trabajo más parecido, con el tamaño igualado, no superan a una red más ancha |
| c₀, c₁ y c₂ son bobinas completas: se puede medir cada etapa | Sin física al usarla, el segundo módulo corrige el error típico, no el de su caso |

- **Evidencia.** Nuestros diagnósticos E2, E3 y E5; Kim 2026; Kurin 2022, en contra.
- **Control.** El mismo esquema solo con la pérdida final. Si empata, la especialización no aporta nota, aunque sí interpretabilidad.
- **Coste.** 1.3–2 veces (estimado), por la segunda evaluación del campo.
- **Con bobinas variables.** Las tres etapas trabajan con las 8 ranuras y la máscara. El módulo geométrico sigue sin tocar las corrientes.
- **Veredicto: se compara.**

### Ficha 5. Transformer por bobina

Es la familia de los modelos de lenguaje. Aquí no hay palabras: hay **modos del plasma** y **bobinas**.

![Transformer por bobina: arriba se lee el plasma; abajo cada bobina lo consulta.](figures/fase3/v5_transformer.png)

**Cómo viaja la información**

1. Cada uno de los 41 modos del plasma se convierte en un vector de 320, con una marca que dice cuál es.
2. Dos bloques de atención dejan que los modos se relacionen. Sale una «memoria» del plasma.
3. Se crean 8 consultas, una por ranura. Cada una lleva los requisitos, la máquina y su posición en el medio periodo.
4. Tres veces seguidas, cada bobina **mira a las otras reales** (para no acercarse) y **mira la memoria** (para ajustarse al plasma). Las ranuras vacías quedan fuera de esa atención.
5. La misma capa final convierte cada consulta en los 46 números de su bobina.

| A favor | En contra |
|---|---|
| Trata cada bobina como un objeto y comparte lo aprendido entre ellas | No encontramos pruebas de que generalice mejor con unos miles de plasmas |
| **La más natural para `variable_shape`**: añadir bobinas es añadir consultas | La capa final de la ResMLP ya separa las bobinas |
| La atención se puede dibujar: qué mira cada bobina | 1.5–2 veces el coste (estimado) |

- **Evidencia.** Set Transformer (Lee 2019) y Perceiver IO (Jaegle 2022). En datos tabulares, un transformer ganó en la mayoría de 11 conjuntos, pero una ResNet bien ajustada quedó cerca (Gorishniy 2021).
- **Con bobinas variables.** Es la que mejor encaja: el número de bobinas solo cambia cuántas consultas cuentan, y lo aprendido para una bobina sirve para todas.
- **Veredicto: se compara.** Es la candidata con más motivos para ganar en `variable_shape`.

### Ficha 6. Varias respuestas y un selector

Para un mismo plasma puede haber varias bobinas buenas muy distintas. Esta red propone cuatro y elige.

![Cuatro propuestas en paralelo y un selector que predice cuál cumplirá mejor.](figures/fase3/v6_multihipotesis.png)

**Cómo viaja la información**

1. Un tronco ResMLP de 5 bloques lee la entrada.
2. Cuatro cabezas lo convierten en cuatro diseños completos.
3. El **selector**, otra red pequeña, mira cada diseño junto con el plasma y **predice** sus cuatro métricas, sin calcular física.
4. Sale el diseño con mejor predicción.

Al entrenar se mide con física cuál de los cuatro va mejor y esa cabeza recibe casi toda la corrección. Así se reparten el trabajo.

| A favor | En contra |
|---|---|
| No obliga a promediar soluciones incompatibles | El selector debe acertar las métricas con un ~5 % de error |
| Un solo paso y pocos pesos extra | Elegir con un oráculo entre nuestras 6 redes solo gana 5.4 puntos |
| En un resonador, muchas cabezas pasan del 44.7 al 95 % de casos con algún diseño válido | Ese 95 % es con un verificador físico, que aquí la haría híbrida |

- **Evidencia.** Rupprecht 2017, Letzelter 2023, Li 2026. Pariente cercana: la red de mezcla de gaussianas que Curvo 2024 usa para plasmas de stellarator.
- **Cómo se lee.** Se informan por separado el mejor de los cuatro (oráculo) y el elegido. Solo el segundo cuenta como resultado.
- **Coste.** Unas 4 veces el de la ResMLP: para saber qué cabeza gana y para entrenar el selector hay que calcular la física de las cuatro propuestas en cada paso. Se podría abaratar usando una malla más gruesa solo para elegir la ganadora.
- **Con bobinas variables.** Cada propuesta tiene 8 ranuras con máscara; el selector lee también la máquina.
- **Veredicto: se compara con una seed.** Sigue solo si el oráculo supera al control en 10 puntos.

### Ficha 7. Difusión y *flow matching*

La familia de los generadores de imágenes. Se parte de ruido y, en varios pasos, se convierte en unas bobinas. *Flow matching* es la variante moderna: caminos más rectos y menos pasos.

![Flow matching: al usarla repite cuatro veces la misma red; al entrenarla aprende la dirección del ruido a las bobinas.](figures/fase3/v7_flow_matching.png)

**Cómo viaja la información**

1. Se empieza con 368 números al azar; los de las ranuras vacías valen cero.
2. La red recibe esos números, los 94 de entrada y en qué momento del camino está (32 números).
3. Responde con una **dirección**: hacia dónde moverse para parecerse a unas bobinas reales.
4. Se avanza un cuarto del camino y se repite. Tras 4 pasos hay bobinas. Con otro ruido sale otro diseño.

**Cómo se entrena.** Se mezcla una bobina de DESC con ruido y se enseña a la red la dirección correcta. **No interviene la física.** Solo con los ejemplos correctos, y sin contar las ranuras vacías en la pérdida.

| A favor | En contra |
|---|---|
| No promedia soluciones distintas y da variedad | **Imita** bobinas que están justo en el límite de los cuatro requisitos: lo normal es caer un poco fuera |
| Entrenarla es barato: no calcula campos | En 3 de 5 problemas con restricciones, un modelo así no dio ninguna solución válida |
| La mejor familia generativa en las comparaciones que leímos | Cuatro pasadas en vez de una: hay que declararlo |

- **Evidencia.** Lipman 2023; Ding 2025 (en contra); Krüger 2026 (gana a GAN y flujos). En fusión: Padidar 2025 genera **formas de plasma** y deja una propiedad clave a menos del 12 % de lo pedido el 75 % de las veces. Nosotros necesitamos un 0.1 %.
- **Con bobinas variables.** El ruido, la dirección y la salida tienen máscara.
- **Veredicto: se compara.** Espero una nota baja en strict. La incluyo porque es la opción más conocida, cuesta poco y hace falta como profesora de la ficha 8.

### Ficha 8. Generador de un paso, entrenado con física

Lo mejor de las dos ideas: variedad como la difusión y precisión por la pérdida física.

![Generador de un paso: aprende de la ficha 7 y, sobre todo, de la física medida en sus bobinas finales.](figures/fase3/v8_un_paso.png)

**Cómo viaja la información**

1. Se unen 368 números de ruido (con máscara) y los 94 de entrada: 462.
2. Una ResMLP los convierte **directamente** en bobinas. Un solo paso.
3. Al entrenar recibe dos correcciones: parecerse a lo que habría generado su profesora (la ficha 7) y **cumplir la física** en las bobinas finales.

| A favor | En contra |
|---|---|
| En otro problema, la física redujo el error 7 veces frente al mismo generador sin ella | Necesita tres etapas: profesora, ejemplos y alumna |
| Rápida y pura, como la ResMLP | Puede ignorar el ruido; entonces es nuestra red de siempre |
| | Con un solo ruido da un solo diseño: la variedad solo sirve si hay selector |

- **Evidencia.** Zhang 2025: error físico de 1.642 sin física y 0.226 con ella, en un problema de flujo en medios porosos.
- **Control.** La ficha 1: quitando el ruido y la profesora, es la misma receta. Y medir cuánto cambian las bobinas con ruidos distintos.
- **Con bobinas variables.** Igual que la ficha 7: ruido y salida con máscara.
- **Veredicto: se compara.** Es la forma generativa con más sentido aquí.

## 4. En reserva

Tienen sentido, pero hay una candidata principal que prueba casi lo mismo.

### Ficha 9. Transolver

![Transolver: agrupa los puntos del plasma antes de aplicar la atención.](figures/fase3/v9_transolver.png)

**Cómo viaja la información.** El plasma se convierte en 1,024 puntos. Cada capa los reparte en 32 grupos aprendidos (por ejemplo, zonas de mucha curvatura), aplica atención entre grupos y devuelve el resultado a los puntos. Al final, ocho consultas, como las de la ficha 5, leen el
plasma y producen las bobinas.

- **A favor:** 2–4 veces menos error que la FNO en geometrías irregulares (Wu 2024). Serviría si el dominio dejase de ser una malla regular.
- **En contra:** nuestro plasma **sí** es una malla regular. Y hace 6,165 millones de multiplicaciones por diseño, unas 830 veces más que la ResMLP: a este tamaño, cada entrenamiento tardaría decenas de veces más (estimado).
- **Con bobinas variables.** Como la ficha 5.
- **Veredicto: reserva.** Solo si gana la ficha 2, y con una versión más pequeña.

### Ficha 10. DeepONet

![DeepONet: la rama decide cuánto usar de cada curva base; el tronco aprende las curvas.](figures/fase3/v10_deeponet.png)

**Cómo viaja la información.** La **rama** lee la entrada y decide 32 pesos por coordenada de cada una de las 8 ranuras. El **tronco** aprende 32 curvas base según la posición t. La bobina es la suma ponderada, que se pasa a coeficientes de Fourier con una matriz fija.

- **A favor:** sencilla y barata. Da las bobinas en cualquier punto.
- **En contra:** es casi lo mismo que tenemos. Nosotros usamos curvas base fijas (Fourier) y ella las aprende, pero el resultado se vuelve a expresar en Fourier.
- **Evidencia:** Lu 2021 y Lu 2022, prediciendo campos.
- **Con bobinas variables.** Solo cambia la rama; el tronco y sus curvas base son los mismos para todas las bobinas.
- **Veredicto: reserva,** con poca esperanza.

### Ficha 11. Red recurrente, con los mismos pesos en bucle

![Red recurrente: cuatro vueltas por los mismos seis bloques.](figures/fase3/v11_recurrente.png)

**Cómo viaja la información.** La red mantiene un **estado** (744 números) y una **respuesta** (368, con máscara). En cada vuelta vuelve a leer la entrada y su última respuesta, pasa por los mismos seis bloques y la mejora. Cuatro vueltas equivalen a 24 bloques sin más pesos.

- **A favor:** en puzles con solo unos 1,000 ejemplos, una red así de 7 M superó a modelos enormes (Jolicoeur-Martineau 2025). Pocos datos, buena generalización: es nuestro caso.
- **En contra:** esos puzles tienen reglas discretas. Y al repasar no ve su error real, porque no calcula física. Un análisis independiente atribuye parte de la mejora a corregir cada vuelta, no al bucle.
- **Veredicto: la primera de la reserva.** Entra si la ResMLP profunda gana a la actual.

## 5. Estudiadas para completar el mapa

Son las que faltaban por estudiar. Las he leído con menos profundidad (resumen y tablas decisivas) y **no recomiendo entrenarlas** ahora.

### Ficha 12. cVAE (autoencoder variacional condicionado)

![cVAE: el codificador solo existe al entrenar.](figures/fase3/v12_cvae.png)

**Cómo viaja la información.** Al entrenar, un codificador resume cada bobina de DESC en 32 números y un decodificador la reconstruye. Al usarla, esos 32 números se sacan al azar y el decodificador hace el resto.

- **A favor:** un paso, entrenamiento estable, variedad.
- **En contra:** encuentra la zona de las soluciones, pero rara vez la solución exacta (Ren 2020). Nuestro problema es justo de precisión. E imita bobinas que están en el límite.
- **Veredicto: no.** La ficha 8 hace lo mismo con física. Las fichas 12 a 14, si se entrenaran, no deberían contar las ranuras vacías en su pérdida de imitación.

### Ficha 13. cGAN (generador y crítico)

![cGAN: el crítico intenta distinguir bobinas reales de generadas.](figures/fase3/v13_cgan.png)

**Cómo viaja la información.** El generador convierte ruido y entrada en bobinas. El crítico intenta distinguirlas de las de DESC, y el generador aprende a engañarlo.

- **A favor:** un paso y resultados nítidos.
- **En contra:** entrenamiento inestable. En un estudio de neumáticos la retiraron por eso (Oubari 2025). En diseño de estructuras dejó un 47 % de piezas imposibles, frente al 6 % de la difusión (Mazé 2022). Y engañar a un crítico no es cumplir la física.
- **Veredicto: no.**

### Ficha 14. Flujo normalizante

![Flujo normalizante: cada capa deforma media respuesta según la otra media.](figures/fase3/v14_flujo_normalizante.png)

**Cómo viaja la información.** Los 368 números de ruido se parten en dos mitades de 184. Con una se decide cómo estirar y desplazar la otra, y se intercambian. Tras 12 capas, el ruido se ha deformado hasta ser unas bobinas. Todo es reversible.

**Con bobinas variables, cuidado.** Una máscara al final no basta: el ruido de las ranuras vacías se colaría en las reales al decidir cómo estirarlas, y anular la salida rompería la reversibilidad. Por eso el ruido de las ranuras vacías vale cero desde el principio, y su escala y desplazamiento valen cero en cada capa. Así la red es reversible solo sobre los 46 · N_C números reales, y la probabilidad exacta se refiere a ellos. Lo detectó la revisión independiente; el esqueleto ya está corregido y un test lo comprueba en las 19 redes.

- **A favor:** es la única que da la **probabilidad exacta** de cada diseño.
- **En contra:** la reversibilidad limita cada capa. Con 100,000 ejemplos, unas siete veces más error que *flow matching* en la misma tarea (Krüger 2026).
- **Veredicto: no.** Se reabriría si hiciera falta medir incertidumbre.

### Ficha 15. Red de grafos

![Red de grafos: mensajes entre puntos del plasma y bobinas, con conexiones fijas.](figures/fase3/v15_grafo.png)

**Cómo viaja la información.** Hay 64 nodos del plasma y 8 ranuras de bobina; solo las N_C reales mandan mensajes. Cada bobina está conectada con sus 16 puntos más cercanos y con sus vecinas. En cada ronda, los nodos se mandan mensajes por esas conexiones, suman lo que reciben y se actualizan.

- **A favor:** la cercanía física está en el propio dibujo del grafo. Muy buena simulando mallas de miles de nodos (Pfaff 2020).
- **En contra:** con 4 a 8 bobinas, es un transformer al que le prohibimos mirar lejos. Y el campo de Biot–Savart **sí** llega lejos: una bobina afecta a todo el plasma.
- **Con bobinas variables.** Las conexiones dependen de N_C: cada máquina tiene su grafo. La síntesis L9 decía que los grafos merecían otra mirada en `variable_shape`. Sigo sin incluirlos: el transformer (ficha 5) ya cubre la idea de bobinas como objetos, y las tablas de vecinos por N_C complican el ONNX.
- **Veredicto: no, de momento.** Interesante si algún día hay bobinas con grosor o mallas irregulares.

### Ficha 16. KAN

![KAN: las conexiones son curvas aprendidas.](figures/fase3/v16_kan.png)

**Cómo viaja la información.** Como una red densa, pero cada conexión es una pequeña curva aprendida en lugar de un número. Cada curva cuesta 10 pesos, así que con el mismo tamaño solo caben 3 capas.

- **A favor:** con pocas variables, se pueden leer las curvas y sacar una fórmula.
- **En contra:** a igual tamaño, la MLP gana en 6 de 8 conjuntos de datos tabulares (Yu 2024). La versión original es lenta y poco precisa en problemas físicos (Shukla 2024). Con 94 entradas, la ventaja de leer curvas se pierde.
- **Veredicto: no.**

### Ficha 17. Mamba

![Mamba: recorre los datos en fila, actualizando una memoria.](figures/fase3/v17_mamba.png)

**Cómo viaja la información.** Los 41 modos y las 8 ranuras se ponen en fila. La red la recorre de izquierda a derecha con una memoria, y en cada elemento decide cuánto olvidar y cuánto guardar. Las ranuras van al final, así que ya han «oído» todo el plasma, y las vacías no influyen en las reales, porque se leen después.

- **A favor:** muy eficiente con secuencias largas; en ecuaciones físicas en malla iguala o supera a la atención (Cheng 2024).
- **En contra:** nuestra fila tiene 49 elementos, no miles. Leer los modos en orden no tiene sentido físico. El bucle complica la exportación.
- **Veredicto: no.** La ficha 5 hace lo mismo sin imponer un orden.

### Otras que no tienen ficha

| Red | Por qué no |
|---|---|
| *Mixture of experts* con enrutador | Es lo que querías evitar: solo trabajan algunos expertos. Con los cuatro requisitos siempre presentes, no hay nada que enrutar |
| Geo-FNO y FNO esférica | Son para dominios irregulares o esferas. El plasma ya es un toro con malla regular |
| Redes equivariantes (EGNN) | Aprovechan que girar el problema no lo cambia. Aquí los ejes están fijados por el dataset |
| Árboles de decisión (XGBoost) | Fuertes en tablas, pero encajan mal con 368 salidas acopladas y una pérdida física que se corrige por gradientes |

## 6. Qué espero de cada una

Es un juicio mío, **no una medida**. Sirve para que al acabar la Fase 5 se vea en qué me equivoqué.

| Pregunta | Previsión |
|---|---|
| ¿Cuál puede generalizar mejor entre las puras? | El transformer o la FNO pura. Margen probable: pocos puntos |
| ¿Máscara o por bobina? | Por bobina, si compartir lo aprendido entre ranuras compensa el cálculo extra |
| ¿Ayudan los demás tipos de máquina en `fixed_shape`? | Probablemente algo, por ver más plasmas; lo medirá el control (§7.3) |
| ¿Cuál explica mejor lo que hace? | Los módulos |
| ¿Cuál tendrá peor strict? | La difusión, por imitar diseños en el límite |
| ¿Cuánto gana ver el campo? | Bastante más que cualquier cambio entre puras |
| ¿Y si todas empatan? | El límite estaría en los datos o en el entrenamiento, no en la arquitectura. También sería un resultado publicable |

## 7. Cómo se compararán en la Fase 5

Decisiones tuyas: **comparar arquitecturas con `variable_shape`** (D-038), **solo con ejemplos físicamente correctos** (D-039), con datos oficiales y sin mezclas (D-037). Detalle técnico en `03_literature_review.md` §5; los datos, en `03c_datos_entrenamiento.md`.

### 7.1 Reglas iguales para todas

- **Datos:** 125,125 ejemplos correctos de 11,620 plasmas: nuestro train de `variable_shape` sin degenerados, sin bobinas dentro del plasma, sin plasmas con punta y sin bobinas que no rodean el plasma.
- **Entrada:** sentido de θ unificado (aprobado el 2026-12-20). En `variable_shape` se decide con el área de la sección.
- **Mismo tamaño** (±5 %), mismos pasos, misma pérdida física y mismo presupuesto para ajustar cada red: dos velocidades de aprendizaje.
- **Batches de un solo tipo de máquina**, elegidos al azar en proporción a sus ejemplos.
- **Se mide** en los ejemplos correctos de validación (6,971), en total, por N_FP y en la celda de `fixed_shape` (2,293). También en ejemplos de entrenamiento, para ver si generaliza, y el tiempo. Se informa además de todos los ejemplos, como puntúa el benchmark.
- **Control físico de las salidas:** ninguna bobina atraviesa el plasma ni a otra bobina, y las finalistas se confirman con DESC.

### 7.2 Coste por entrenamiento
El cálculo físico de cada paso crece con N_FP · N_C². Con la mezcla real de máquinas, cuesta de media **1.20 veces** lo de `fixed_shape` (`03c_datos_entrenamiento.md` §7). Una unidad pasa de ~75 a **~90 minutos de T4** (estimado). Si en un batch se mezclaran máquinas, habría
que rellenar hasta N_FP = 5 y N_C = 8: 4.3 veces el coste de `fixed_shape`, 3.6 veces el agrupado. Por eso se agrupan. El factor es aproximado (1.17–1.20 según cómo se cuente la distancia al plasma), y no incluye compilar la física para las 17 máquinas, en el entrenamiento y en la evaluación. Eso lo medirá la etapa 0.

### 7.3 Etapas

| Etapa | Qué se hace | Coste (unidades de ~75 min de T4) |
|---|---|---|
| **0. Preparación** | Filtro de datos, θ y batches por máquina en el entrenamiento, la evaluación y el ONNX. Comprobar que cada red ajusta 64 ejemplos y medir su tiempo | 3–4 |
| **1. El control, de dos maneras** | ResMLP con máscara, 3 seeds solo con `fixed_shape` y 3 con `variable_shape`, con los mismos pasos. Las dos se comparan en la celda de `fixed_shape`; la de `variable_shape`, además, en todas las máquinas | 6.5–7 |
| **2. Ajuste corto** | Dos velocidades de aprendizaje por red, con pocos pasos | 4–5 |
| **3. Primera ronda** | Con 1 seed y `variable_shape`: ResMLP profunda y por bobina, FNO pura y su control, módulos, transformer, varias respuestas, difusión y generador de un paso. Aparte, FNO con Biot–Savart y su control | 20–27 |
| **4. Final** | Las tres mejores puras, con 3 seeds **nuevas** cada una | 11–18 |
| **5. Confirmación** | La lista se fija antes y se usa `test` una sola vez | – |

En total, **44–61 unidades: 55–76 horas de T4**, entre dos y dos semanas y media de la cuota gratuita de Kaggle (30 h por semana). Son estimaciones; la etapa 0 medirá el tiempo real de cada red.

**Qué mide exactamente el control de dos maneras.** Con los mismos pasos, la red de `variable_shape` dedica solo un tercio de su entrenamiento a la celda de `fixed_shape`: ve cada ejemplo de esa celda unas 76 veces, frente a unas 230 de la otra. El resultado dice cuánto aportan los demás tipos de máquina **a igual cómputo**, no con cómputo ilimitado. Si hiciera falta separar las dos cosas, se añadiría una seed de `variable_shape` con el triple de pasos (~3.6 unidades). La red entrenada solo con `fixed_shape` no se evalúa en las otras máquinas: nunca las vio.

### 7.4 Cómo se decide

- **Con una seed solo se descarta.** Pasan las tres con mejor S y menor error de campo, que son medidas menos ruidosas que strict.
- **La seed con la que se elige no cuenta en la comparación final.** Si contara, una red elegida por haber tenido suerte en esa seed saldría favorecida justo en el umbral de 3 puntos. Por eso la final usa 3 seeds nuevas. Las velocidades de aprendizaje también se eligen con la validación; la confirmación única en `test` corrige ese optimismo.
- **Gana** la que supere al control en al menos 3 puntos de strict, con 3 seeds y un intervalo que no incluya el cero. Es lo mínimo que distinguimos.
- **Los controles mandan.** Si la FNO empata con su versión sin ondas, el mérito no es de la FNO.
- **La híbrida va en otra tabla.**
- Se mira también por N_FP: una red puede ganar en conjunto y perder en las máquinas con pocos ejemplos.

### 7.5 Lo que queda fuera por ahora

Plasmas externos, mezclas, optimizadores nuevos y regularización. Se retomarían sobre la red ganadora, y solo si lo decides. Si alguna vez volvemos a inventar plasmas, antes se comprobará que son físicamente válidos.

## 8. Limitaciones

- **Nada está entrenado.** Las redes funcionan, pero con pesos al azar.
- **Igualar pesos no es igualar cálculo.** La FNO hace 24 veces más operaciones que la ResMLP, y la variante por bobina, 8 veces. Por eso se informará también del tiempo.
- **Las ranuras vacías también se calculan** dentro de la red, aunque salgan a cero. No afecta a la física, que solo usa las reales.
- **La posición de cada ranura es nominal.** En los ejemplos sanos de validación, el centro de cada bobina se aparta de (i + 0.5)/N_C una mediana de 0.047 del medio periodo, y hasta 0.15 en el 5 % de los casos (medido por el revisor). Como dato de entrada sirve. Si la Fase 5 predice correcciones sobre círculos colocados en esa posición, la corrección no será pequeña. El orden de las bobinas por ángulo sí es consistente (99.4 % de las filas).
- **El ONNX con máquinas variables tiene trabajo.** La híbrida necesita 2·N_FP copias de las bobinas y quedarse con N_C dentro del grafo; la red de grafos, tablas de vecinos por N_C; la difusión y el generador de un paso, ruido dentro del ONNX (fijo o aleatorio, con su efecto en la reproducibilidad). Se resuelve en la etapa 0.
- **Los costes de entrenamiento son estimaciones**, hechas a partir del número de multiplicaciones y del tiempo de la receta actual.
- **La evidencia viene casi toda de otros problemas.** De bobinas de stellarator hay muy poco publicado. Existe un póster de 2025 (Pavone, congreso APS) que menciona autoencoders y modelos generativos de bobinas; solo he podido leer su
  resumen en un buscador, así que no sé qué resultados obtuvo.
- **Las fichas 12–17** se apoyan en el resumen y las tablas principales de cada trabajo.
- **La literatura es la misma que en la versión 1.** Casi ningún trabajo leído trata un número variable de piezas de salida; el argumento a favor del transformer y de la variante por bobina es de diseño, no una medida.

## 9. Fuentes y cómo reproducir

Notas completas por tema en `docs/literature/`; la última carpeta, `L9_otras_arquitecturas/`, es nueva.

| Ficha | Trabajos | Carpeta |
|---|---|---|
| 1 y 11 | Wang 2025 (arXiv:2503.14858), Jolicoeur-Martineau 2025 (2510.04871) | `L8_exploracion` |
| 2, 3, 9 y 10 | Li 2021 (2010.08895), Tran 2023 (2111.13802), Huang 2024 (2402.06031), Wu 2024 (2402.02366), Lu 2021 (1910.03193), Lu 2022 (2111.05512) | `L5_operadores` |
| 4 | Kim 2026 (2605.10136), Kurin 2022 (2201.04122) | `L6_modular` |
| 5 | Lee 2019 (1810.00825), Jaegle 2022 (2107.14795), Gorishniy 2021 (2106.11959) | `L7_geometria` |
| 6, 7 y 8 | Rupprecht 2017 (1612.00197), Letzelter 2023 (2311.01052), Li 2026 (2612.12738), Lipman 2023 (2210.02747), Ding 2025 (2502.10330), Krüger 2026 (2601.23238), Zhang 2025 (2505.22391), Padidar 2025 (2511.20445) | `L4_generativos` |
| 12 a 17 | Ren 2020 (2009.12919), Mazé 2022 (2208.09591), Oubari 2025 (2507.11639), Pfaff 2020 (2010.03409), Yu 2024 (2407.16674), Shukla 2024 (2406.02917), Cheng 2024 (2410.02113), Curvo 2024 (2409.00564) | `L9_otras_arquitecturas` |

```bash
JAX_PLATFORMS=cpu uv run python scripts/fase3/architecture_diagrams_variable.py   # tamaños y diagramas
uv run pytest tests/test_catalog_variable.py            # las 19 redes, con tres máquinas distintas
JAX_PLATFORMS=cpu uv run python scripts/fase3/count_training_data.py fixed_shape variable_shape   # datos
uv run python scripts/fase1/build_report_pdf.py docs/reports/03b_catalogo_arquitecturas_v2.md
```

## 10. Glosario

- **Batch:** grupo de ejemplos que la red usa en cada paso de entrenamiento.
- **Cabeza:** última parte de una red, la que produce la respuesta.
- **Canal:** cada uno de los valores que hay en un punto de un mapa.
- **Control:** versión igual en todo salvo en lo que se quiere probar.
- **F-FNO:** FNO que trata cada dirección por separado y gasta menos pesos.
- **Lineal (capa):** multiplica por una matriz de pesos; «94 → 768» dice cuántos números entran y salen.
- **Máscara:** operación que pone a cero las ranuras de bobina que la máquina no tiene.
- **MLP:** red de capas lineales con una función no lineal entre ellas.
- **Modo:** cada onda con la que se describe la forma del plasma.
- **N_FP, N_C:** número de periodos de la máquina y de bobinas distintas por medio periodo.
- **Objetivo sano:** el que no viene de una optimización de referencia fallida.
- **Oráculo:** elección perfecta, imposible en la práctica.
- **Pesos o parámetros:** los números que la red aprende.
- **Ranura:** sitio reservado en la salida para una bobina; hay 8 y se usan las N_C primeras.
- **Seed:** semilla aleatoria de un entrenamiento.
- **Strict:** cumple los cuatro requisitos con una tolerancia de 10⁻³.
- **Tronco:** parte común de la red, antes de que se divida.
