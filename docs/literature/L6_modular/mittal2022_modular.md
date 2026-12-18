# ¿Basta con una arquitectura modular? (Mittal, Bengio y Lajoie, 2022)

- **Referencia:** S. Mittal, Y. Bengio, G. Lajoie. *Is a Modular Architecture Enough?* 2022. arXiv:2206.02713. Clave `mittal2022modular`.
- **Nivel de lectura:** secciones 1–7 completas; del apéndice, solo el control de parámetros.
- **Apuestas:** no toca A1–A8. Es la evidencia central sobre la idea modular.

## Qué problema resuelve
Se suele decir que una red con módulos gana porque cada uno se especializa. Los autores lo comprueban con datos sintéticos en los que se sabe qué regla
generó cada ejemplo, de modo que se puede medir si cada módulo aprendió la suya.

## Cómo lo hace
Cada ejemplo trae un contexto c que indica qué regla aplicar. Comparan cuatro modelos con un número de parámetros parecido (apéndice):
- **Monolítico:** una red que recibe todo.
- **Modular:** suma ponderada de módulos, con pesos aprendidos a partir de la entrada y c.
- **Modular-op:** pesos aprendidos solo a partir de c.
- **GT-Modular:** pesos fijados con la regla verdadera (especialización perfecta, dada desde fuera).

Miden rendimiento, **colapso** (módulos sin usar) y **especialización** (si cada módulo se queda con una regla). Son unos 20,000
entrenamientos, con 2 a 32 reglas y redes MLP, atención y recurrentes.

## Resultados (con sección o figura)
- **Figura 3:** GT-Modular gana en el 61.4 % de los experimentos; el modular aprendido, en el 7.3 %. Cara a cara, el modular gana al monolítico en
  el 59.6 % y pierde en el 40.4 %.
- **§6 y fig. 4:** la ventaja del modular aprendido es «a menudo solo por un margen pequeño». La de la especialización perfecta es clara **con muchas reglas**.
- **§7:** con pocas reglas, la red monolítica rinde parecido o mejor.
- **Figs. 5 y 6:** el entrenamiento de extremo a extremo no encuentra la especialización y sufre colapso, más cuantas más reglas hay.
- **Conclusión de los autores:** hacen falta sesgos adicionales para que los módulos se especialicen.

**Trabajo afín** (`bena2021dynamics`, leído el cuerpo salvo métodos suplementarios): en redes recurrentes pequeñas con dos módulos, separar la estructura no
garantiza separar la función (§3.1). La especialización aparece si las subtareas son separables, si los recursos son escasos y,
sobre todo, si **cada módulo recibe una entrada distinta** (§3.2).

## Ventajas
- Control de parámetros y especialización perfecta como techo. Es el diseño experimental que necesitamos copiar.
- Métricas directas de colapso y especialización.

## Desventajas y límites
- Datos sintéticos, infinitos y sin ajuste de hiperparámetros (lo dicen los autores).
- Reparte **ejemplos** entre módulos: en cada dato actúa una regla. No estudia módulos que actúan todos sobre el mismo dato.

## Relación con nuestro proyecto
*Inferencia nuestra.*
- Tenemos 4 «reglas», no 32, y las cuatro se aplican a la vez en cada instancia. Es el extremo donde el paper ve menos ventaja.
- A favor: sabemos qué pérdida corresponde a cada módulo, como en GT-Modular. No hay que descubrir el reparto, así que el colapso por enrutador no existe.
- En contra: ese reparto conocido es de **pérdidas**, no de subproblemas independientes. Los cuatro requisitos dependen de los mismos 230 números.
- Todos los módulos verían la misma entrada (frontera y requisitos), la condición en la que Béna y Goodman ven menos especialización.
- Puro y exportable: son capas normales.

## Idea accionable
Adoptar su control: entrenar **el mismo grafo modular sin pérdidas por módulo ni stop-gradient** (solo la pérdida final), además de la red
única con los mismos parámetros.
- Si el grafo con pérdidas por módulo no supera al mismo grafo sin ellas, la especialización no aporta.
- Medir la especialización por ablation: quitar el módulo k debe empeorar su requisito y cambiar poco los demás.
