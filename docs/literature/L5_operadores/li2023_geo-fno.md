# Geo-FNO: FNO con deformaciones aprendidas (Li et al., 2023)

- **Referencia:** Zongyi Li, Daniel Zhengyu Huang, Burigede Liu, Anima Anandkumar. *Fourier Neural Operator with Learned Deformations for PDEs on General
  Geometries*. JMLR 24 (2023). arXiv:2207.05209v2. Clave `li2023geofno`.
- **Nivel de lectura:** §1, §3.1–3.3, §4 y tablas 1–3 completas; §3.4–3.5 y §5, en diagonal.
- **Apuestas:** ninguna de A1–A8.

## Qué problema resuelve
La FFT pide una malla rectangular uniforme. Geo-FNO lleva un dominio irregular a un espacio latente uniforme, aplica ahí la FNO y vuelve al dominio físico.

## Cómo lo hace
- Una deformación φ_a entre el dominio físico y el computacional, **dada** (malla estructurada) o **aprendida** con una red pequeña (§3.2–3.3).
- Si la malla estructurada ya existe, la deformación es analítica y Geo-FNO **equivale a una FNO normal** cuya entrada son las coordenadas físicas de los nodos (§4.2 y §4.4).
- Para topologías distintas del toro, descomposición en parches (§3.5); lo prueban en la esfera.

## Resultados (con sección o tabla)
- Elasticidad, 1,000 datos (tabla 1), error de test: Geo-FNO aprendida 2.3 % (1.55 M de parámetros), DeepONet 9.7 % (1.03 M), interpolar y FNO 5.1 % (1.19 M), U-Net 5.3 % (7.8 M).
- Mallas estructuradas (tabla 2), error de test: perfil 1.4 % frente a 4.2 % de interpolar; tubería 0.67 % frente a 1.5 %; plasticidad 0.74 %.
- Esfera (tabla 3): con dos parches 3.3 %; FNO 2D tratando la esfera como un toro 3.8 %; FNO 3D embebiendo la esfera en un cubo, error > 100 %. Elegir bien el dominio
  latente importa más que el tamaño del modelo.
- **Cambio de malla (§4.4):** entrenada en 56 × 51, da 1.5 % en esa malla, 3.3 % en 111 × 51 y 4.3 % en 221 × 51. El error se triplica sin cambiar el problema.
- Diseño inverso (§4.4): optimizan los nodos de un perfil **por gradiente a través** de la FNO. No es un modelo amortizado de un pase.

## Ventajas
- Aclara cuándo hace falta aprender la deformación: no, si existe una parametrización natural.
- Usa solo coordenadas de los nodos como entrada y obtiene errores del 1 %.

## Desventajas y límites
- Ninguna comparación con un MLP sobre los parámetros de la forma, aunque el perfil se genera con 7–8 parámetros. Ese contraste está en `huang2024_mapas-neuronales-fourier.md`.
- 900–1,000 datos por tarea.
- La tabla 1 no iguala parámetros (DeepONet 1.0 M, U-Net 7.8 M).
- Trabajos posteriores muestran que se degrada al ganar profundidad (ver `tran2023_f-fno.md`).

## Relación con nuestro proyecto
Inferencia nuestra:
- **No necesitamos la deformación aprendida.** La frontera ya es la imagen de un toro por (θ, ζ) → (R cos φ, R sin φ, Z): estamos en el caso «malla estructurada».
  Geo-FNO se reduce a una FNO 2D con las coordenadas como canales.
- Tampoco necesitamos SFNO (`bonev2023spherical`): corrige que una FFT en latitud–longitud trata la esfera como un toro. Nuestro dominio **sí** es un toro.
- La lección de la tabla 3: trabajar en 2D sobre la superficie, no en una caja 3D con la frontera dentro.
- La lección del cambio de malla: **fijar la malla** en entrenamiento y en inferencia. Nuestro ONNX tiene la entrada fija (5 × 9 coeficientes), así que no cuesta nada.
- El muestreo uniforme en (θ, ζ) no es uniforme en área. Dar el elemento de área como canal permite que la red lo tenga en cuenta.
- Puro y exportable.

## Idea accionable
Canales de entrada para el codificador: R − R₀, Z, normal (3 componentes), elemento de área, y (cos θ, sin θ, cos ζ, sin ζ), más los 4 requisitos. Control: solo R − R₀ y Z. Si la
versión con geometría derivada no mejora a la de solo posiciones, sobra ese preproceso.
