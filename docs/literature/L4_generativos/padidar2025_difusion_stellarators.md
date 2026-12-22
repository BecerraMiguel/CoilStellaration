# Difusión para diseñar stellarators (Padidar et al., 2025)

- **Referencia:** M. Padidar, T. Huang, A. Giuliani y M. Spivak, *Diffusion for Fusion: Designing Stellarators with Generative AI*, taller AI4Science de NeurIPS 2025.
  arXiv:2511.20445. Clave `padidar2025diffusion`.
- **Nivel de lectura:** texto completo (§1–4) y apéndice B; la sección C (otros trabajos), por encima.
- **Apuestas:** cuestiona la precisión de A5 generativo sin física; apoya A2 como siguiente paso, que los propios autores proponen.

## Qué problema resuelve
Generar la **forma del plasma** de un stellarator cuasisimétrico con las propiedades que se pidan: relación de aspecto, transformada rotacional media (ι), número de periodos y tipo de simetría. No genera bobinas.

## Cómo lo hace
- Datos: QUASR, más de 300,000 stellarators optimizados. Usan la superficie más externa, 661 coeficientes de Fourier, con una forma única por dispositivo.
- Modelo: difusión condicional (DDPM) de 200 pasos, con una red densa de 4 capas de 2,048 (apéndice B).
- No hay física en la pérdida ni en el muestreo. La física solo evalúa.

## Resultados (con sección o tabla)
- **Condiciones vistas en entrenamiento:** la desviación de cuasisimetría queda cerca del 1 % deseado, algo peor que en los datos. La relación de aspecto suele quedar a menos del 5 % (§3.1, Fig. 4).
- **ι es más difícil:** queda a menos del 12 % de lo pedido el 75 % de las veces (§3.1).
- **Condiciones nuevas** (ocho): desviación de cuasisimetría menor del 10 %, y en algunos casos por debajo del 1 % (§3.1, Fig. 5).
- Los autores reconocen el hueco: muchos generados quedan por debajo del 5 % y el objetivo es bajar del 1 % (resumen).
- Dicen ser, hasta donde saben, el primer uso de difusión en diseño de stellarators (§2.1).

## Ventajas
- Dominio casi idéntico al nuestro: coeficientes de Fourier, cantidad de campo muy sensible, varias soluciones.
- Publican datos y código (§3).

## Desventajas y límites
- La tolerancia que consideran buena (5 % en las condiciones) es mucho más ancha que la nuestra (0.1 % para strict).
- No comparan con una regresión ni con elegir el mejor de K.
- El 8 % de los datos estaba repetido y menos del 1 % tenía un fallo de normalización; reentrenaron y dicen que no cambia lo principal (§3).
- Trabajo de taller, corto, con un solo modelo.

## Relación con nuestro proyecto
(Inferencia nuestra.)
- Es la única referencia cercana sobre precisión: con más de 300,000 ejemplos, una difusión sin física deja errores de varios puntos porcentuales en cantidades derivadas del campo. Nosotros
  necesitamos que ε no pase de su objetivo ni un 0.1 %.
- Las cifras no se trasladan directamente: su objetivo es «parecerse a lo pedido» y el nuestro es «no superar un máximo». Pero el orden de magnitud no invita a un generativo sin física.
- **Coinciden con nuestra receta:** proponen como trabajo futuro pérdidas físicas con DESC y guiado por gradientes (§4). También mencionan generar el par bobinas–superficie.
- No hemos encontrado ningún modelo generativo de **bobinas** de stellarator. Búsquedas en arXiv del 2026-12-18: «stellarator» con «diffusion» y «generative», y «stellarator» y «coil» con «generative» o
  «neural network». No es una prueba de que no exista.

## Idea accionable
Posible uso para otra apuesta: un generador de **fronteras** de plasma como fuente de datos sin etiquetar (E2 de L3).
- **Control:** las 17,501 fronteras reales sin usar que contó L3. Mientras no se agoten, un generador no hace falta.
