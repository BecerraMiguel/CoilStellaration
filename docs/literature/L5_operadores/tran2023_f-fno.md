# F-FNO: FNO factorizada (Tran et al., 2023)

- **Referencia:** Alasdair Tran, Alexander Mathews, Lexing Xie, Cheng Soon Ong. *Factorized Fourier Neural Operators*. ICLR 2023. arXiv:2111.13802v4. Clave `tran2023factorized`.
- **Nivel de lectura:** §3, §5 y §6 completas; tablas 2, A.3 y A.7; el resto, en diagonal.
- **Apuestas:** ninguna de A1–A8. Decide qué capa espectral usar si se prueba una FNO.

## Qué problema resuelve
La FNO original gasta casi todos sus parámetros en los pesos espectrales y **empeora o diverge al ganar capas**. F-FNO la hace más barata y entrenable en profundidad.

## Cómo lo hace
- Factoriza la transformada: una convolución espectral 1D por cada dimensión, y suma los resultados (ec. 8). Los parámetros pasan de O(L H² M^D) a O(L H² M D).
- Conexión residual **después** de la no linealidad y un MLP puntual de dos capas, como en un transformer (ec. 7).
- Opción de compartir los pesos espectrales entre capas (F-FNO-WS).
- Entrenamiento: entradas normalizadas, algo de ruido gaussiano, tasa coseno.

## Resultados (con sección o tabla)
- **Navier–Stokes en el toro (tabla A.3).** FNO reproducida: 13.8 % con 4 capas, 18.4 % con 20, y diverge con 24. FNO++ (residuos mejorados y trucos), 24 capas: 3.73 % con 101 M de parámetros.
  **F-FNO, 24 capas: 2.41 % con 7.1 M.** Con pesos compartidos, 2.37 % y 1.07 M.
- Con 4 capas, FNO++ y F-FNO empatan (5.05 %), con 16.9 M y 1.19 M: a poca profundidad factorizar no mejora el error, solo quita parámetros.
- Geometrías (tabla 2): perfil, 0.58 % con 24 capas frente a 1.35 % de la mejor Geo-FNO. En elasticidad con 4 capas, Geo-FNO va mejor (2.5 % frente a 3.2 ± 1.3 %).
- **Coordenadas como canal:** ayudan en todos los datasets, aunque la malla ya fije la posición (§5, tabla A.7). Su explicación: la capa puntual no sabe dónde está si no se le dice.
- Canales redundantes no perjudican de forma apreciable (§5).

## Ventajas
- Reduce los parámetros unas 14 veces sin perder precisión en sus pruebas.
- Los residuos y el MLP puntual son lo que más baja el error (de FNO-TF a FNO++ en la tabla A.3), y no cuestan modos.

## Desventajas y límites
- La factorización solo mezcla a lo largo de cada eje. Un modo diagonal (m, n) necesita varias capas.
- Más lenta en inferencia que la FNO (§5), irrelevante en nuestro tamaño.
- Los resultados en el toro son de evolución temporal; los de geometría, con ~1,000 datos.
- La comparación del 35 % de mejora se da con 24 capas, no con 4.

## Relación con nuestro proyecto
Inferencia nuestra:
- En un presupuesto de ~7 M de parámetros, una FNO densa en 2D no cabe bien: 4 capas de 64 canales con |m| ≤ 8, 0 ≤ n ≤ 8 son 5.0 M solo en pesos espectrales.
  Factorizada, 4 capas completas de 64 canales y 8 modos por eje son **0.66 M** (cuenta nuestra, con el MLP puntual).
- La física de nuestro problema acopla m y n (las normales y la torsión mezclan modos), así que la factorización es una hipótesis a vigilar; con 4–6 capas hay mezcla de sobra.
- Parte de la ganancia atribuida a «la FNO» puede ser de los residuos y del MLP puntual. **Nuestro control debe tenerlos también**, o mediremos eso.
- Las coordenadas (cos θ, sin θ, cos ζ, sin ζ) deben ir como canales: en ζ dicen a qué distancia está el plano de simetría y dónde va cada bobina.
- Puro y exportable: la versión 1D se escribe con dos matrices fijas por eje (4.6 kB en total para 32 puntos y 8 modos, medido).

## Idea accionable
Usar F-FNO (64 canales, 8 modos, 4 capas) como bloque por defecto del diseño P1. Control: la misma red sin la rama espectral, ensanchando el MLP puntual hasta igualar
parámetros. Si empatan, lo que ayudaba era la malla y no la convolución espectral.
