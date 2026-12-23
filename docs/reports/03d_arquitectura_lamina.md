---
title: "LÁMINA: operadores de Fourier con módulos especializados"
subtitle: "Proyecto coilgen · benchmark CoilStellaration · Propuesta para la Fase 5"
author: "Claude (Opus 5.6) para Miguel Becerra"
date: "2026-12-22"
---

# LÁMINA: operadores de Fourier con módulos especializados

**Proyecto `coilgen` · benchmark CoilStellaration · Propuesta para la Fase 5**
Para Miguel Becerra · 2026-12-22 · Claude (Opus 5.6).
Fuente versionada de este PDF: `docs/reports/03d_arquitectura_lamina.md`. Código: `src/coilgen/models/lamina.py`.
Animación: `docs/reports/03d_lamina_animacion.html` (se abre en el navegador, con internet).

## 1. En una página

**Tu idea se sostiene, y hay una forma natural de juntar las dos mitades:** que cada módulo especializado sea *un tipo distinto de operador de Fourier*, elegido por la física del requisito que cuida.

La red no dibuja bobinas sueltas. Dibuja una **lámina de corriente** continua que envuelve el plasma y luego la **corta** en N_C bobinas. De ahí el nombre. Con eso, plasma y respuesta son funciones sobre el mismo toro, que es donde una FNO trabaja bien, y el número de bobinas solo decide por dónde se corta.

Hay dos versiones gemelas, con el mismo tamaño y todas las piezas iguales menos una, el **sensor** que dice dónde falla el primer diseño:

| | **LÁMINA-P** (pura) | **LÁMINA-F** (con física) |
|---|---|---|
| El sensor | Lo **adivina** con dos capas de Fourier | Lo **calcula** con Biot–Savart y distancias, una sola vez |
| Pesos | 7.37 M | 7.39 M |
| Multiplicaciones por diseño | 196 M | 198 M + una evaluación de física |
| Optimizador, bucles o datos dentro | No | No |
| Tabla en la que compite | Puras | Híbridas |

**Lo que he medido:**

- **Antes de entrenar:** los datos y la física apoyan cada pieza (§4).
- **Piloto corto en Colab** (una seed, cinco máquinas, 560 casos de validación, malla oficial): LÁMINA-P supera a la ResMLP, sobre todo en **generalización**.

| Redes puras | S en plasmas de entrenamiento | S en plasmas nuevos | strict en plasmas nuevos |
|---|---|---|---|
| ResMLP, mismos pasos | 0.54 | 0.33 | 16.6 % |
| ResMLP, mismo tiempo de GPU | **0.76** | 0.39 | 19.3 % |
| **LÁMINA-P** | 0.66 | **0.45** | **20.5 %** |

Con el mismo tiempo de GPU, la ResMLP memoriza mejor y generaliza peor. Generalizar es justo el límite que encontramos en la Fase 3. La ventaja en S es clara (+0.06, intervalo de +0.04 a +0.08). **La de strict no lo es** (+1.3 puntos, de −1.3 a +3.6).

LÁMINA-F, que va en su propia tabla (§5.2), llega a S 0.57 y strict 27.5 %.

Además, LÁMINA-P sabe dibujar **un número de bobinas que nunca vio** casi igual de bien que los conocidos; la ResMLP, no (§5.5).

**Lo que sigue sin saberse:** si gana a la ResMLP con el entrenamiento completo. Eso solo lo dirá la Fase 5.

## 2. La idea

### 2.1 El problema de juntarlas sin más

Las fichas 2 y 4 del catálogo tienen cada una un punto débil:

- **La FNO pura** lee el plasma con ondas, pero al final lo resume en 256 números y una red densa escribe las bobinas. Se pierde justo la estructura que la FNO había respetado.
- **Los módulos** se especializan solo por la pérdida con la que se entrenan. Por dentro son iguales, así que nada les impide aprender lo mismo.

Pegar una detrás de otra heredaría los dos defectos.

### 2.2 Una lámina en lugar de una lista de bobinas

Una bobina es una curva: depende de un ángulo `t` que la recorre. Las bobinas de medio periodo van en orden: la 1, la 2, la 3... Si se añade un segundo ángulo `s` que avanza de bobina a bobina, todas juntas forman una superficie **U(t, s)**. La bobina *i* es el corte en `s = π(i + ½)/N_C`.

![Una lámina de LÁMINA-P (medio periodo) y la misma lámina cortada en 4, 6 y 8 bobinas. En rosa, el plasma.](figures/fase5/l_idea.png)

Esto arregla tres cosas a la vez:

1. **El número variable de bobinas.** Con 4 u 8 se dibuja la misma lámina con los mismos pesos. No hay ranuras vacías ni máscaras.
2. **La salida de la FNO.** El plasma es una función de (θ, ζ) y la lámina, de (t, s). Son el mismo toro, así que la FNO puede ir de una a otra onda a onda, sin resumir.
3. **La física.** Lo que produce el campo del plasma *es* una lámina de corriente. Las bobinas son su versión troceada: Rodriguez y Sengupta (2026) demuestran que cada plasma tiene una lámina propia y única sobre su superficie, y que las bobinas son su límite al alejarse y discretizar.

### 2.3 Cada módulo, un tipo de onda

Los cuatro requisitos del benchmark no se comportan igual. Al perturbar la lámina con cada onda y medir la respuesta, sale una **huella** distinta para cada uno (§4.1). Cada módulo recibe el operador que corresponde a su huella:

| Módulo | Cuida | Su operador | Qué puede mover |
|---|---|---|---|
| **Campo** | ε, el error de campo | Ondas en las dos direcciones (FNO 2D) | Todo, y las corrientes |
| **Separación** | d_CC, entre bobinas | Ondas de bobina a bobina (FNO 1D en `s`) | Solo desliza bobinas alrededor de la máquina |
| **Curvatura** | κ | Ondas a lo largo de la bobina (FNO 1D en `t`) | La forma de la bobina |
| **Holgura** | d_CP, al plasma | Punto a punto, sin ondas | Solo acerca o aleja del plasma, según la normal |

La especialización queda **en la forma de la red**, no solo en la pérdida: el módulo de curvatura no puede invadir el trabajo del de separación.

## 3. Las dos arquitecturas

![Las dos versiones de LÁMINA. Solo cambia la caja del sensor.](figures/fase5/l_arquitectura.png)

**Cómo viaja la información** (32 × 32 son los puntos de los mapas):

1. **Entrada, 94 números.** Los 81 coeficientes del plasma, 4 requisitos y 9 para la máquina (N_FP y N_C).
2. **Preparación, sin pesos.** Se unifica el sentido de θ y se calculan 10 mapas de la forma del plasma: posición, normal, área y ángulos. También la **lámina base**: el plasma, alejado dos veces la d_CP pedida.
3. **Tronco: 4 capas de Fourier en 2D.** Trabajan con 145 ondas y 2 × 45 canales (2 × 50 en F, para igualar los pesos). Los requisitos y la máquina ajustan cada capa.
4. **Primera lámina U₀.** Una matriz por onda convierte el tronco en 128 ondas × 3 direcciones, que se suman a la base.
5. **Sensor.** Da 6 mapas de error de U₀: 3 del campo y 1 por cada requisito geométrico. **Aquí se separan P y F.**
6. **Cuatro módulos, siempre activos.** Cada uno lee su mapa y propone un desplazamiento de la lámina.
7. **Árbitro.** Para cada una de las 128 ondas decide cuánto pesa cada propuesta, y las suma. Empieza en cero: al principio, U₁ = U₀.
8. **Lectura, sin pesos.** La lámina final se corta en N_C bobinas: 45 coeficientes y una corriente cada una, en el formato exacto del benchmark.

**LÁMINA-P es pura** según nuestra definición (D-024): profundidad fija, sin campo ni distancias calculados a partir de las bobinas, sin optimizador y sin datos guardados. El campo exacto solo se usa al entrenar, para enseñar al sensor.

**LÁMINA-F usa física y nada más.** Una evaluación hacia delante de Biot–Savart (32 × 48 puntos del plasma, 64 por bobina) y de las tres medidas geométricas. No usa gradientes de la física, ni repite el cálculo.

**Dónde están los pesos (P):** tronco 5.0 M, sensor 1.14 M, módulo de campo 0.74 M, separación y curvatura 0.11 M cada uno, holgura 0.07 M y árbitro 0.01 M. En F no hay pesos en el sensor; van al tronco.

## 4. Por qué cada pieza

En cada una: qué se decidió, qué lo apoya y qué hay en contra. Las medidas son nuestras, con datos de entrenamiento o validación y **sin entrenar ninguna red**, salvo donde se dice. El `test` no se ha tocado.

### 4.1 Cuatro módulos con operadores distintos

**Decisión.** El tipo de onda de cada módulo sale de la huella de su requisito.

![Cuánto responde cada requisito a cada onda de la lámina (tres máquinas).](figures/fase5/l_huellas.png)

**A favor.** Movimos la lámina onda a onda en tres máquinas y medimos la respuesta:

- **Curvatura:** depende solo de la onda a lo largo de la bobina (100 % de la variación). En parte es una identidad: la curvatura de una bobina no sabe nada de las demás.
- **Holgura:** responde igual a todas las ondas (rango ×1.00). Es un efecto punto a punto. Moverse según la normal pesa 0.8–1.2 y deslizarse, 0.3.
- **Separación:** manda la onda de bobina a bobina (64–84 %).
- **Campo:** responde a las dos direcciones y se debilita con las ondas finas (rango ×2.2–3.0). Es un filtro global: el caso de libro para una FNO.

Además, el diagnóstico E3 de la Fase 3 encontró que campo y geometría empujan los pesos en sentidos opuestos en 19 de 20 batches. Separarlos tiene sentido.

**En contra.** Con el tamaño igualado, los módulos no superaron a una red más ancha en el trabajo más parecido (Kim 2026), y una suma simple de pérdidas suele bastar (Kurin 2022). Por eso el control de cambiar los operadores de sitio (§7) es obligatorio.

### 4.2 Fourier en el tronco

**Decisión.** Se usa FNO para leer el plasma porque la relación entre plasma y lámina es casi «cada onda con la suya».

![Tres premisas: la lámina, las ondas y la ley física.](figures/fase5/l_premisas.png)

**A favor.** Ajustamos un modelo lineal del plasma a la lámina y lo probamos en plasmas no vistos. Dejando solo las conexiones entre la misma onda o sus vecinas, que son el 20 %, conserva el **93–94 %** de su acierto en las cuatro familias de N_FP. Con otro 20 % al azar conserva entre el 45 y el 74 %. Una capa de Fourier es justo eso: una matriz por onda.

La simetría del stellarator también encaja: los campos pares son cosenos y los impares, senos, así que todos los pesos son reales y la red **no puede** romper la simetría. Helwig y otros (2023) muestran que imponer simetrías en el espacio de Fourier mejora a las FNO.

**En contra.** Es una prueba lineal: no dice cuánto ayuda en la parte no lineal, que es donde está lo difícil. Y la FNO no recibe información nueva respecto a la ResMLP.

### 4.3 La lámina como salida

**Decisión.** Se predicen 128 ondas de una lámina y las bobinas se leen con una operación fija.

**A favor.**

- **No pierde nada.** Cualquier juego de hasta 8 bobinas se escribe como lámina y se recupera con un error de 10⁻¹⁵ m.
- **Las máquinas se ayudan entre sí.** Para un mismo plasma, las bobinas con otros N_C predicen las de un N_C que no se ha visto: R² 0.83, con un techo de 0.86. Con plasmas barajados, 0.00.

**En contra.** Copiar la bobina más cercana de otra máquina ya da 0.82. La mayor parte de la ventaja está en **compartir por posición**, no en la interpolación fina. Una red por bobina podría aprovecharlo también, y por eso está en el piloto (§5).

Hay antecedentes de cortar láminas en bobinas (Landreman 2017; Panici y otros 2025), siempre con optimización. No encontré ningún operador neural publicado que lo haga para stellarators, aunque hice una sola búsqueda.

### 4.4 La longitud física de cada onda

**Decisión.** Cada capa ajusta sus ondas según su longitud en radios menores y la distancia al plasma, no solo según su índice.

**A favor.** La onda (2, 1) no mide lo mismo en una máquina de 2 periodos que en una de 5. La teoría dice que el campo de una onda decae como e^(−k·d). Medido en 51 plasmas, con tres números se explica el **86 %** de la atenuación (pendiente −0.95; la teoría plana da −1). Una tabla por índices explica el 48 %. Y al predecir un N_FP no visto, el error típico es ×1.18–1.26 con la ley física y ×1.27–1.72 con la tabla.

Dar los parámetros físicos a los pesos de Fourier (Jing y otros 2026) y la escala (Li y otros 2025) ha reducido el error en otras ecuaciones.

**En contra.** Una red grande podría aprender sola esta ley, porque N_FP ya está en la entrada.

### 4.5 La lámina base

**Decisión.** La red no parte de cero ni de un círculo: parte del plasma alejado **2 × d_CP**.

**A favor.** Las bobinas rodean el plasma desde el primer paso. En 340 casos, su distancia a las bobinas de referencia es de **1.12** radios menores, frente a 1.55 del círculo y 1.34 de la bobina media. Las alturas 1.5 y 2.5 dan 1.17 y 1.16: el resultado no depende de afinar ese número. Biu y Jorge (2025) también obtienen buenas superficies para bobinas escalando el borde del plasma.

**En contra.** En plasmas con secciones muy cóncavas, alejarse por la normal puede cruzar la superficie consigo misma. La red puede corregirlo, pero hay que vigilarlo.

### 4.6 El rizado de las bobinas

**Decisión.** El mapa de campo se separa en una parte suave y otra que oscila al ritmo de las bobinas, y las dos entran con 8 ondas.

![Energía del error de campo que conservan 8 ondas, con y sin la banda del rizado.](figures/fase5/l_rizado.png)

**A favor.** Las bobinas dejan un rizado con 2·N_C ondas por periodo. Con 8 bobinas son 16, y una FNO normal de 8 ondas no lo ve: conserva entre el 42 y el 62 % de la energía del error. Con la banda del rizado llega al **90–95 %** en las cuatro máquinas medidas. Es la técnica de una radio: se baja la señal a la frecuencia que el receptor entiende.

**En contra.** Añade dos mapas y un cálculo que depende de N_C. En P, el sensor tiene que adivinar ese rizado sin verlo, y es lo más difícil que se le pide.

### 4.7 El sensor: adivinar o calcular

**Decisión.** Es la única diferencia entre las gemelas.

**A favor.** Así la comparación es limpia. En el catálogo, las fichas 2 y 3 difieren en muchas cosas a la vez; aquí, la distancia entre P y F mide **cuánto vale ver la física al usar la red**. El sensor de P se puede puntuar, porque al entrenar conocemos los mapas exactos.

**En contra.** Un sensor aprendido es, en el fondo, un Biot–Savart aproximado. Es puro según D-024, pero conviene decirlo abiertamente si se publica.

### 4.8 El árbitro

**Decisión.** Las propuestas se pesan onda a onda, en lugar de sumarse o encadenarse.

**A favor.** Un paso de Gauss–Newton amortiguado tiene esa misma forma: suma lo que pide cada requisito y divide por cuánto responde. Lo comprobamos con física exacta sobre los diseños de la receta de la Fase 2 (400 objetivos sanos de validación, `fixed_shape`):

![Una sola corrección ideal, mirando los cuatro requisitos o solo el campo.](figures/fase5/l_correccion.png)

| Una corrección ideal | S | strict |
|---|---|---|
| Sin corregir | 0.616 | 29.8 % |
| Solo el campo, en su mejor ajuste | 0.683 | ≤ 31 % |
| **Los cuatro requisitos a la vez** | **0.759** | **34.0 %** |

Corregir solo el campo con un paso largo destroza la geometría. **Hacen falta los cuatro módulos y alguien que los equilibre.**

**En contra.** La misma prueba avisa: una corrección sube mucho S, pero strict solo unos 4 puntos. Es una referencia, no un techo, porque una red puede aprender pasos mejores que Gauss–Newton.

### 4.9 Una corrección, sin bucle

**Decisión.** Un primer diseño y una corrección. Nada más.

**A favor.** Es lo que pediste para F, y mantiene la gemela pura con la misma forma. Predecir y corregir por partes ya ha funcionado en operadores neurales (Qin y otros 2026).

**En contra.** Repetir la corrección seguramente mejoraría F. Queda como trabajo futuro: sería otra pregunta.

### 4.10 Lo que probé y no salió bien

Intenté leer la corrección directamente del mapa de campo con un operador lineal de Fourier. Acierta poco: R² 0.19 con ondas vecinas, 0.14 denso y 0.05 al azar. El orden apoya la estructura de ondas, pero el valor dice que **no basta con un filtro fijo**: por eso cada módulo lee también el tronco y la lámina.

## 5. El piloto

### 5.1 Qué se hizo

Un entrenamiento corto en una T4 de Colab para ver si las redes aprenden y si sus partes hacen lo que deben. **No es la Fase 5 y no elige ningún modelo.**

- **Datos:** cinco máquinas (N_FP y N_C: 5-4, 3-5, 4-6, 2-7 y 2-8), 63,619 ejemplos que pasan los filtros de D-039 y D-040.
- **Entrenamiento:** 2,500 pasos de imitación y 4,000 con la pérdida física de nuestra receta, una seed, sin ajustar nada.
- **Medida:** 560 casos de validación (112 por máquina) de 258 plasmas, con la malla del evaluador oficial. Las notas de entrenamiento usan la malla gruesa de la receta; en validación, esa malla da entre 0.003 y 0.008 más de S.
- **Dos controles.** Cada paso de LÁMINA tarda unas cinco veces más que uno de la ResMLP. Por eso hay una ResMLP con los mismos pasos y otra con el **mismo tiempo de GPU** en la fase con física (20,000 pasos).

### 5.2 Resultados

![Piloto: notas en plasmas de entrenamiento y nuevos, y prueba con un número de bobinas no visto.](figures/fase5/l_piloto.png)

**Redes puras**

| | S, entrenamiento | S, validación | strict, validación | S en `tight` |
|---|---|---|---|---|
| ResMLP, mismos pasos | 0.54 | 0.33 | 16.6 % | 0.09 |
| ResMLP, mismo tiempo | 0.76 | 0.39 | 19.3 % | 0.15 |
| **LÁMINA-P** | 0.66 | **0.45** | **20.5 %** | **0.23** |

**Red híbrida.** LÁMINA-F llega a S 0.80 en entrenamiento y **0.57** en validación, con strict del **27.5 %** y S de 0.39 en `tight`.

Lo que se lee:

1. **LÁMINA-P generaliza mejor.** De entrenamiento a validación pierde 0.21 de S; la ResMLP con el mismo tiempo, 0.37.
2. **Gana en los casos difíciles** (`tight`, 0.23 frente a 0.15) y en las máquinas de 6, 7 y 8 bobinas (entre 0.09 y 0.12 de S). En las de 4 y 5 bobinas empata con la ResMLP a igual tiempo.
3. **En strict no hay diferencia demostrada** a igual tiempo.
4. **Ver la física vale 0.12 de S y 7 puntos de strict** (F menos P, por parejas: 0.10–0.13 y 4.4–9.6). Es el número que buscaban las gemelas, medido en un entrenamiento corto.

Los intervalos cuentan el azar de los plasmas elegidos, **no el de la seed**. Con una sola seed, todo esto es un indicio, no una prueba.

### 5.3 ¿Hace cada módulo su trabajo? Solo en parte

Apagué cada módulo en las redes ya entrenadas. Los números son el cambio, en puntos, del porcentaje de casos que cumplen cada requisito. El recuadro negro marca el que le toca a cada módulo.

![Qué se rompe al apagar cada módulo.](figures/fase5/l_apagar.png)

- **Campo y separación: sí.** Al apagarlos, lo que más empeora es su requisito.
- **Curvatura: casi sobra.** La curvatura ya se cumple en más del 90 % de los casos.
- **Holgura: no es un especialista.** Hace más de la mitad de la corrección y afecta a todo. En P, sin él, S cae de 0.46 a 0.09 (malla gruesa).

La explicación más probable es que Holgura trabaja punto a punto y además ve todo el tronco: es el camino más corto entre el tronco y la lámina, y la red lo usa como atajo. **Mi propuesta** es que lea solo su mapa y la altura de la lámina, sin el tronco. No la he probado, así que entra como control (§7).

### 5.4 ¿Acierta el sensor de P?

![Contribución de cada módulo por onda, y acierto del sensor aprendido.](figures/fase5/l_dentro.png)

Bastante: R² de 0.87 en la parte principal del mapa de campo y 0.89 en separación. Falla en una de las dos partes del **rizado** (0.23), sobre todo con 7 y 8 bobinas. Es lo que avisaba el §4.6. En holgura (0.44) y curvatura (0.56) queda a medias.

### 5.5 Un número de bobinas nunca visto

Entrené tres redes puras solo por imitación (4,000 pasos), con todas las máquinas **menos las de 6 bobinas**. Después les pedí 6 bobinas en plasmas nuevos. Se mide la distancia mediana a la referencia, en radios menores (menos es mejor):

| Red | Plasmas nuevos, N_C conocido | Plasmas nuevos, 6 bobinas |
|---|---|---|
| ResMLP | 0.93 | 1.41 |
| ResMLP por bobina | 0.90 | 1.25 |
| **LÁMINA-P** | 0.93 | **0.97** |

Con números de bobinas conocidos, las tres empatan. Con uno nuevo, **LÁMINA-P casi no pierde (+4 %)** y las otras pierden un 52 y un 39 %. Compartir pesos entre bobinas no basta; lo que parece ayudar es que la salida sea una lámina.

**Ojo:** aquí se mide parecido con la referencia, no la nota del benchmark: una bobina parecida puede fallar igual en el campo. Es una seed y los mismos pasos para las tres, no el mismo tiempo.

## 6. Qué espero, y qué me quitaría la razón

Es un juicio mío, **no una medida**.

| Pregunta | Previsión | Me equivoco si... |
|---|---|---|
| ¿P supera a la ResMLP con el entrenamiento completo? | En S, sí; en strict, no es seguro que llegue a los 3 puntos que pedimos | Empatan en S con 3 seeds y el mismo tiempo |
| ¿Se mantiene la ventaja al generalizar? | Sí, pero menor: con más pasos, P también empezará a memorizar | La caída de entrenamiento a validación se iguala |
| ¿F supera a P? | Sí, claramente | El sensor de P llega a acertar casi como el exacto |
| ¿Se especializan los módulos? | Campo y separación, sí; Holgura, solo si se le quita el atajo | Sin el atajo sigue haciendo de todo |

## 7. Cómo probarlo en la Fase 5

**Decisión de Miguel (D-043, 2026-12-22):** LÁMINA-P entra en los entrenamientos de la Fase 5, en la primera ronda y con las mismas reglas que las demás puras (catálogo, §7). LÁMINA-F se deja para después, con las híbridas, y siempre en su propia tabla.

Propongo estos controles, para saber de dónde viene cada punto:

| Control | Qué se cambia | Si empata, entonces... |
|---|---|---|
| **Sin módulos** | Los pesos van al tronco: una FNO con salida en lámina | Los módulos no aportan nota |
| **Operadores iguales** | Los cuatro módulos usan ondas 2D | La especialización física no importa |
| **Sin ondas** | Las capas de Fourier se cambian por la media del mapa | El mérito es de la normal y la lámina base, no de la FNO |
| **Holgura sin tronco** | Solo lee su mapa y la altura de la lámina | El atajo no era el problema |
| **Sin longitud física** | Se quita el ajuste del §4.4 | La red aprende sola la ley |

**Prueba extra:** repetir la de las 6 bobinas (§5.5) con la pérdida física y medir S. El benchmark no lo pide, pero mide si la red ha entendido el problema.

**Coste.** En la T4, un paso con física cuesta 0.21 s en las dos gemelas y 0.04 s en la ResMLP (batch de 64). Un entrenamiento completo de 100,000 pasos serían **unas 6–9 horas**, según el tamaño del batch (estimado). Es caro: 3 seeds de P gastan casi la cuota semanal de Kaggle. Por eso conviene comparar siempre **a igual tiempo de GPU, además de a igual número de pasos**.

## 8. Límites y zonas grises

- **Nada está entrenado de verdad.** El piloto usa el 4 % de los pasos con física previstos, una seed y cinco de las 17 máquinas.
- **La validación del piloto no es `val-full`:** son 112 casos por máquina, y sin objetivos degenerados. Sus notas no se pueden comparar con las de la Fase 2.
- **Datos.** Las medidas usan 125,143 ejemplos y no los 125,125 oficiales, porque no repetí la comprobación de plasmas con punta. Son 18 de diferencia: no cambia nada de lo que digo.
- **La malla de F es más gruesa que la del evaluador** (32 × 48 frente a 161 × 161). Hay que vigilar que no aprenda a engañarla.
- **Lo que recibe P.** El ajuste del §4.4 usa el producto k·d. Es un número de la entrada, no un campo, pero lleva conocimiento físico dentro.
- **Exportar a ONNX está sin probar.** Las transformadas de Fourier se pueden escribir como matrices fijas. En F, el número de bobinas cambia el tamaño del cálculo, y habrá que rellenar hasta 8 con máscara.
- **Varias N_C.** La malla interna es fija y se entrena con todas las máquinas, porque las FNO no generalizan solas a resoluciones que no han visto (Sakarvadia y otros 2026).

## 9. Fuentes y cómo reproducir

| Tema | Trabajos (arXiv) |
|---|---|
| Lámina de corriente y bobinas | Rodriguez y Sengupta 2026 (2604.12339), Panici 2025 (2508.09321), Biu y Jorge 2025 (2505.07703), Landreman 2017 (1609.04378) |
| FNO y simetría | Li 2021 (2010.08895), Helwig 2023 (2306.05697), Huang 2024 (2402.06031) |
| Parámetros físicos, escala y resolución | Jing 2026 (2607.23466), Li 2025 (2507.18813), Sakarvadia 2026 (2510.06646) |
| Corregir por partes y expertos por frecuencia | Qin 2026 (2606.18305), Chen 2025 (2505.06858) |
| Módulos, en contra | Kim 2026 (2605.10136), Kurin 2022 (2201.04122) |

Chen y otros reparten las frecuencias entre expertos con un enrutador que elige. Aquí no hay enrutador: los cuatro módulos trabajan siempre, como pedía la ficha 4. Las siete referencias nuevas están en `docs/literature/L10_lamina/refs.bib`.

```bash
uv run pytest tests/test_lamina.py                        # 21 pruebas de las dos redes
uv run python scripts/fase5/lamina_evidence.py data       # y sheet, spectral, symbol, fingerprints...
uv run python scripts/fase5/lamina_pilot.py physics lamina_pure --out DIR --used DIR   # con GPU
uv run python scripts/fase5/lamina_figures.py
uv run python scripts/fase5/lamina_diagrams.py
JAX_PLATFORMS=cpu uv run python scripts/fase5/lamina_animation.py
uv run python scripts/fase1/build_report_pdf.py docs/reports/03d_arquitectura_lamina.md
```

Números de este informe: `docs/reports/figures/fase5/numbers_lamina.json`, `numbers_lamina_sizes.json` y `numbers_lamina_pilot.json`.

## 10. Glosario

- **FNO:** red que separa un mapa en ondas, multiplica cada onda por unos pesos y lo reconstruye.
- **Lámina de corriente:** superficie por la que circula corriente de forma continua. Cortada en tiras, da bobinas.
- **U₀ y U₁:** la primera lámina y la corregida.
- **k_t y k_s:** cuántas veces oscila una onda a lo largo de una bobina y de bobina a bobina.
- **Radio menor (a):** el grosor medio del plasma; la unidad de longitud del benchmark.
- **R²:** parte de la variación que se explica. 1 es perfecto; 0, como decir siempre la media.
- **Gauss–Newton:** método clásico que calcula de una vez el paso que más reduce varios errores a la vez.
- **Rizado:** ondulación del campo causada por tener bobinas separadas en vez de una lámina continua.
- **S y strict:** la nota media del benchmark y el porcentaje de diseños que cumplen los cuatro requisitos.
- **Seed:** semilla del azar. Repetir con varias dice cuánto cambia el resultado por suerte.
