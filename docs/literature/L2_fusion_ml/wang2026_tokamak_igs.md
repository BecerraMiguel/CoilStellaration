# Red inversa de Grad-Shafranov para control magnético de tokamak (Wang et al., 2026)

- **Referencia:** A. M. Wang, A. Mele, C. Heiß, C. Galperti et al., «An Inverse Grad-Shafranov Neural Network Approach to Tokamak Magnetic Control», 2026. arXiv:2608.23976 (v3, 1 sep 2026; MIT, EPFL/TCV, CFS, entre otros). Preprint, sin revisión por pares conocida. Clave `wang2026igs`.
- **Nivel de lectura:** resumen, Sec. III (generación de datos, arquitectura, entrenamiento, rendimiento en test; texto completo), partes de Sec. IV (experimentos en TCV) y el apéndice con el modelo de inductancias. No se leyeron la teoría del control (Sec. II) ni las comparaciones por pulso.
- **Apuestas:** contexto para A2/A6 (aprendizaje de un mapa inverso frontera → corrientes de bobinas con un solo pase) y A4 (el tamaño y diseño del dataset); no toca A5, A7 ni A8.

## Qué problema resuelve
Dada una forma de plasma deseada (frontera y puntos de contacto) y parámetros físicos escalares, producir las corrientes de las bobinas de campo poloidal (PF) de TCV en tiempo real. Sustituye un solver inverso de Grad-Shafranov (FBT) por una red; el control clásico mantiene las restricciones de operación (resumen, Sec. III).

## Cómo lo hace
- **Datos** (Sec. III.A): ejecuciones masivas de FBT sobre formas sintéticas del flujo de preparación de pulsos de TCV más un barrido paramétrico de formas de doble nulo, con barridos de β_p, I_p y q_A. Primer dataset ≈ 3.6×10⁵ equilibrios; el usado en el resto de resultados ≈ 2.2×10⁶. El diseño del dataset «se ajustó a lo largo de iteraciones sucesivas junto con la estructura de la red».
- **Red** (Sec. III.B): descriptores de forma (r, z + categoría, de 8 dimensiones) → bloque de atención sobre conjuntos (admite número variable de puntos y es invariante al orden) → concatenado con (I_p, β_p, q_A, r·B_t) y una codificación lineal de la geometría del limitador → MLP con ReLU → corrientes. Barrido bayesiano: anchura {128, 256}, profundidad {2, 3, 4}, cabezas de atención 4–8, dropout 0–0.5 (Tbl. III).
- **Entrenamiento** (Sec. III.C): partición 70/15/15; lote 16,384; hasta 5,000 épocas con validación cada 10 y el mejor modelo en validación; pérdida Huber (δ = 0.1) sobre corrientes normalizadas (I_norm = 7,500 A) —elegida «para reducir la sensibilidad a equilibrios atípicos» (Eq. 18); AdamW, decaimiento de peso 5×10⁻³; dropout 0.33 a la salida de la atención. **Solo supervisión sobre las salidas del solver; sin pérdida física.**

## Resultados (con lugar)
- Sec. III.C.4: error de corriente por bobina en test ≈ **18 A** de mediana, **56 A** al 95 % y **105 A** al 99 %. Los autores lo comparan con la incertidumbre de medida aceptable en TCV (algunas decenas de amperios). Relativo a I_norm = 7,500 A: 0.24 %, 0.75 % y 1.4 % (cálculo nuestro).
- Sec. IV (pulso #86708, fase con divertor): puntos de control interno y externo con error de ≈ 5 mm y RMSE global ≈ 7 mm, atribuido en parte a errores sistemáticos de la red y del control de corriente; la posición radial, que tiene un lazo de realimentación adicional, tiene ≈ 1 mm. Los autores lo comparan con ~1 cm de error típico de reconstrucción de equilibrio. Solo leído este pasaje.
- Apéndice: una sola red controla las formas de dos demostraciones; entrenada en una A100 en ≈ 6 h, frente a «decenas a cientos de simuladores en paralelo durante ~10 h o días» del aprendizaje por refuerzo.

## Qué no dice
- No da el número de bobinas PF ni el de parámetros de la red en el texto leído.
- En el texto leído no hay curva de aprendizaje frente al tamaño del dataset: aparecen dos tamaños (3.6×10⁵ y 2.2×10⁶) usados en experimentos distintos y no comparados entre sí.
- No hay pérdida física ni de forma en el entrenamiento: las corrientes proceden de FBT y la forma se verifica después.

## Ventajas
Ejemplo de **regresión directa de corrientes** con un dataset muy grande y bien curado (2.2 M) que alcanza precisión de ingeniería y se despliega en el control real. Muestra que el diseño del dataset (cobertura de formas) iteró junto con la red.

## Desventajas y límites
- Problema distinto: pocas bobinas fijas de geometría conocida y solo corrientes como incógnita; aquí la geometría de cada bobina es salida. El mapa forma → corrientes es esencialmente único para un solver dado (inferencia nuestra), mientras que el nuestro es no inyectivo.
- La tolerancia viene de la medida de corriente (decenas de amperios), no de un máximo sobre una superficie como nuestro ε; no hay una métrica de cola equivalente.
- El 99 % del error está a 1.4 % de I_norm: es un resultado de mediana y cuantiles, no de «todas las instancias cumplen».

## Relación con nuestro proyecto
(Inferencia nuestra.) Lo más útil es el contraste de escala: 2.2×10⁶ ejemplos para un mapa casi único y de pocas salidas frente a 5×10⁴ para un mapa no único con 230 salidas. No demuestra que más datos arreglen nuestro cuello de botella, pero es el único ejemplo cercano de regresión inversa de bobinas con precisión de ingeniería, y su dataset creció 6 veces (3.6×10⁵ a 2.2×10⁶) con rediseño. Es modelo puro en inferencia. La atención sobre conjuntos es la técnica de L7 aplicable si algún día los requisitos o puntos de superficie son variables.

## Idea accionable
No aplica un experimento directo. Como control de datos: curva de aprendizaje de nuestra receta con 25, 50 y 100 % de las fronteras de entrenamiento (5,808 según la síntesis de L3) (mismas seeds, strict en sanos). Si el strict sigue subiendo casi lineal en log N, justifica los datos extra de fronteras sin coilset; si se aplana, no.
