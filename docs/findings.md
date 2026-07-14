# Hallazgos del proyecto

Resumen de resultados de las tres partes del trabajo: (1) el modelo generativo, de baseline a GCVAE;
(2) la exploración del espacio latente del modelo final; (3) la simulación de política (intervención
educativa contrafactual). Cada notebook correspondiente tiene el detalle completo y el código; acá se
sintetizan los hallazgos con la definición precisa de cada indicador y su unidad de análisis, para que
los números sean interpretables sin tener que volver al código.

Cohorte usada en todo el proyecto: panel estable de **8.511 personas** presentes en las 15 olas de
Understanding Society (UKHLS+BHPS, 2009-2024/25) — ver `notebooks/main.ipynb` sección 1 para la
justificación de este recorte y sus límites (sesgo hacia personas con alta continuidad en el panel).

---

## 1. Modelo generativo: de baseline a GCVAE

**Notebook:** `notebooks/main.ipynb`

### 1.1 Datos de entrenamiento

Split por persona (no por fila): 70% train / 15% val / 15% test, semilla fija (`data/processed/panel_v1_splits.json`).
Unidad de análisis en todo el entrenamiento: **persona** (cada ejemplo es la secuencia completa de 15
olas de una persona, no una ola individual). 11 variables dinámicas (7 continuas + 4 categóricas) + 5 de
condición fija por persona.

### 1.2 Entrenamiento de cada modelo

| Modelo | Búsqueda de hiperparámetros | Configuración ganadora | Entrenamiento final |
|---|---|---|---|
| **Baseline (GRU step-ahead)** | 10 combinaciones al azar (`core`, `hidden_dim`, `cat_embed_dim`, `lr`), presupuesto de 20 épocas máx. por combinación | GRU, `hidden_dim=64, cat_embed_dim=4, lr=5e-4` — `val_loss=1.520` en la búsqueda | 70 épocas (early stopping), `val_loss=1.476` final |
| **CVAE v1** | 10 combinaciones al azar (`d_model`, `n_heads`, `n_layers`, `d_z`, `beta_final`, `lr`, `cat_embed_dim`), presupuesto de 20 épocas máx. | `d_model=64, n_heads=4, n_layers=2, d_z=4, beta_final=0.5, lr=1e-3, cat_embed_dim=8` — `val_loss=3.593` en la búsqueda (un intento inicial a mano, sin búsqueda, había llegado solo a `val_loss=3.86`) | 30 épocas hasta el corte por early stopping, `val_loss=3.580` final |
| **GCVAE final** (rango 3 + cabezas profundas) | Dos barridos independientes de 10 combinaciones cada uno, seleccionando por un compuesto de métricas de generación sobre el set de **validación** (no por `val_loss` — ver 1.4) | `copula_rank=3, cont_head_hidden=64, lr=0.001, d_z=16, beta_final=0.5, anneal_epochs=10, dim_feedforward=256` | Entrenamiento de producción: 62 épocas hasta el corte por early stopping, 221.7 segundos en CPU, `val_loss=2.932` final (evaluado a `beta=0.5`; se descompone en `recon=2.132` — de la cual `cont_nll=0.932` continuas y `cat_nll=2.098` categóricas —, `copula=-0.898` y `kl=1.601`) (checkpoint: `models/gcvae_final.pt`) |

`val_loss` es el ELBO negativo de validación (reconstrucción + KL, evaluado en `beta_final` fijo para que
sea comparable entre épocas) — más bajo es mejor *como criterio de entrenamiento*, pero ver 1.4 sobre por
qué no basta para elegir el modelo final.

### 1.3 Comparación final entre modelos

Todos los números de esta tabla son sobre el **test set generado desde cero** (sin ningún dato real de
la persona, solo su perfil `c` fijo — la tarea más difícil y la más relevante para un modelo generativo)
y, salvo donde se indica, son el **promedio de 5 semillas** de entrenamiento independientes (arquitectura
idéntica, solo cambia la inicialización aleatoria), para no reportar un resultado que sea suerte de una
sola corrida.

| Indicador | Qué mide exactamente | Unidad de análisis |
|---|---|---|
| Brecha de coherencia | Diferencia absoluta promedio entre la matriz de correlación de Pearson **real** y la **generada**, sobre los 21 pares únicos de las 7 variables continuas | Par de variables (21 pares) |
| GHQ↔satisfacción | Correlación de Pearson generada entre esas 2 variables específicas (la relación real más fuerte del dataset, -0.547) | Par de variables (1 par específico) |
| Brecha marginal continuas | Diferencia de **medias** (real vs. generada, en unidades estandarizadas) por variable y por ola, promediada en las 15 olas y luego en las 7 variables continuas — mide el nivel promedio de cada variable, no su distribución completa | Variable-ola (7 variables × 15 olas) |
| Brecha marginal categóricas | Distancia de variación total (TVD) entre la **distribución completa** de categorías real y generada, por variable y por ola, promediada en las 15 olas y luego en las 4 variables categóricas | Variable-ola (4 variables × 15 olas) |

| Variante | Brecha coherencia ↓ | GHQ↔satisf. (real=-0.547) | Brecha marg. continuas ↓ | Brecha marg. categóricas ↓ |
|---|---|---|---|---|
| Baseline (MLP/GRU step-ahead) | 0.093 | -0.254 | 0.065 | 0.040 |
| CVAE v1 | 0.112 | -0.091 | 0.048 | 0.030 |
| CVAE v2.2 (Cramér-Wold) | 0.107 | -0.117 | 0.047 | 0.031 |
| Cópula gaussiana clásica (sin red neuronal) | 0.056 | -0.439 | 0.066 | 0.042 |
| GCVAE rango 1 | 0.083 | -0.172 | 0.071 | 0.032 |
| GCVAE rango 1 + cabezas profundas | 0.066 | -0.176 | 0.041 | 0.031 |
| **GCVAE rango 3 + cabezas profundas (final)** | **0.017** | **-0.540** | **0.037** | 0.035 |

**Camino descartado (documentado para que no se repita):** una penalización de correlación agregada
directamente a la función de pérdida del CVAE (`corr_weight`) pareció funcionar en un primer chequeo
(brecha de coherencia 0.164→0.026 comparando checkpoints de una sola corrida cada uno), pero **no
sobrevivió la validación con 5 semillas**: entrenando la misma arquitectura con y sin la penalización,
esta empeoró la coherencia en las 5 de 5 semillas (0.112-0.119 sin penalización vs. 0.143-0.151 con
penalización — unidad de análisis: semilla de entrenamiento, 5 corridas independientes por condición).
El resultado inicial fue producto de comparar arquitecturas con sesgos de base distintos, no un efecto
real del término. Se abandonó a favor de Cramér-Wold y GCVAE.

### 1.4 Por qué no se seleccionó el modelo final por `val_loss`

Un barrido de hiperparámetros para GCVAE, seleccionado por menor `val_loss` (ELBO), dio una configuración
que resultó **peor** en las métricas reales de generación (coherencia, brechas marginales) que la
configuración heredada — la combinación con el peor `val_loss` de 10 candidatas tuvo, en un barrido
posterior, las mejores métricas reales. Se corrigió el criterio de selección para usar directamente un
compuesto de esas métricas de generación, calculado sobre el set de validación (nunca sobre test, para
no contaminar la evaluación final reportada arriba).

---

## 2. Exploración del espacio latente del modelo final

**Notebook:** `notebooks/latent_exploration.ipynb`

**Unidad de análisis:** persona. A diferencia de la sección 1 (que evalúa sobre test, para medir qué tan
bien generaliza el modelo), esta sección usa **las 8.511 personas completas** — el modelo está congelado
(no se reentrena ni se ajusta nada), así que no hay riesgo de fuga de información por incluir train/val.

### 2.1 Extracción y estructura de z

Para cada persona, `z` = la media (`mu`, no una muestra) de `q(z|x,c)` del encoder ya entrenado — un
vector de 16 números por persona. De esas 16 dimensiones, **solo 4 tienen varianza real** (z0=0.59,
z2=0.25, z5=0.81, z8=0.40; el resto tiene varianza ≈0.001-0.003, el decoder las ignora — posterior
collapse, normal en un VAE). Verificado que esto no distorsiona nada downstream: clusterizar con las 16
dimensiones completas o solo con las 4 vivas da esencialmente el mismo resultado (Adjusted Rand Index =
0.998, donde 1.0 = clusters idénticos).

### 2.2 Clustering

K-means sobre `z`, número de clusters elegido por el mayor silhouette score entre k=3 y k=8: **k=6**
(silhouette=0.396). Cada cluster es un grupo de personas con vectores `z` similares (es decir,
trayectorias con una forma parecida más allá de lo explicado por el perfil sociodemográfico `c`).

Definición de los indicadores usados para caracterizar cada cluster (unidad de análisis: persona,
agregada después por cluster):

| Indicador | Cómo se calcula |
|---|---|
| Nivel (variables continuas) | Media del valor de la variable por persona (sobre sus 15 olas), promediada entre las personas del cluster |
| Tendencia | Valor en la ola 15 menos valor en la ola 1, por persona, promediada por cluster |
| Volatilidad | Desvío estándar de los residuos de esa persona tras remover su tendencia lineal (cuánto fluctúa más allá de cualquier tendencia sistemática), promediado por cluster |
| Categoría dominante | Moda sobre todas las celdas persona-ola del cluster (todas las olas pesan igual) — salvo `urban_dv`, que usa la moda **por persona** (ver nota) |
| Tasa de transición | % de pares de olas consecutivas en las que la categoría de esa persona cambió, promediado por cluster |

*Nota sobre `urban_dv`:* se investigó por qué esta variable daba resultados muy distintos según la ola
usada, incluyendo una búsqueda de si hubo una reclasificación geográfica oficial (no se encontró
evidencia de eso). La causa real es ruido de medición a nivel individual — de un cluster de 1.494
personas, solo 5 tienen clasificación urbana estable en las 15 olas. Por eso este indicador usa la moda
por persona, más robusta a mediciones puntuales ruidosas que el pooled directo o una sola ola.

**Los 6 clusters** (tabla completa en `latent_exploration.ipynb`, sección "Tabla comparativa"): un
núcleo típico (empleados, casados, ~55-57% mujeres, urbano o rural), dos clusters de solteros/divorciados
(urbano/rural), un **cluster vulnerable** (n=931: solo 29-33% empleo según la ola, 70% mujeres, 58-62%
con enfermedad de larga duración, GHQ más alto = peor salud mental de todos los clusters) y un **cluster
de altos ingresos e independientes** (n=584: 63-75% trabajadores independientes, 59% hombres, mayor
educación, la volatilidad de ingreso más alta de todos los clusters — 2-4x el resto).

### 2.3 Qué representan las 4 dimensiones vivas de z

Primero se verificó que `z` no esté simplemente repitiendo el perfil `c`: la asociación de las 4
dimensiones vivas con edad/sexo/etnia/educación/región es débil en todos los casos (correlación de
Pearson con edad ≤0.12 en valor absoluto; eta² con las categóricas ≤0.003) — el encoder separó bien
ambas fuentes de variación, como se buscaba con `q(z|x,c)`.

Después se correlacionó cada dimensión con medidas de la **forma** de la trayectoria real de cada
persona (pendiente, volatilidad y tasa de transición, definidas igual que en 2.2, calculadas para las 7
variables continuas y las 4 categóricas — 21 medidas en total, unidad de análisis: persona):

| Dimensión | Con qué correlaciona más fuerte | Interpretación |
|---|---|---|
| z2 | Volatilidad del ingreso laboral (r=0.39) | La correlación más limpia de las 4 — un solo tema domina |
| z8 | Volatilidad del ingreso neto (r=-0.36) y tasa de transición laboral (r=-0.33) | Estabilidad económica y laboral en conjunto. Esta correlación **sobrevive casi intacta** al controlar por el nivel de ingreso (correlación parcial r=-0.35 vs. r simple -0.36) — no es un proxy del nivel de ingreso, captura algo adicional |
| z5 | Tasa de transición de estado civil (r=0.29), volatilidad de nº de hijos, situación financiera y salud mental (r≈0.17-0.21, todas en rango similar) | Sin un tema único dominante — parece capturar turbulencia general del hogar/familia |
| z0 | Nada supera r=0.16 | La más débil de las 4, sin interpretación sustantiva defendible |

---

## 3. Simulación de política: intervención educativa contrafactual

**Notebook:** `notebooks/policy_simulation.ipynb`

**Unidad de análisis:** persona. Igual que en la sección 2, se usa **toda la población** con la
característica de interés (no solo test) — el modelo está congelado, no hay riesgo de fuga de
información.

### 3.1 Diseño del contrafactual

Población: **779 personas** con `hiqual_dv` = "No qual" (sin calificación educativa) en el perfil real,
de las 8.511 totales. Para cada una: se codifica su trayectoria real a `z` (la media de `q(z|x,c)`, no
una muestra, para no mezclar el efecto de la intervención con ruido de muestreo del encoder). Se decodifica
dos veces con el **mismo `z`**: una con su `c` real ("factual"), otra con `hiqual_dv` cambiado a "Degree"
("contrafactual") — la diferencia entre ambas es el efecto que el modelo atribuye al cambio de
educación, con la variación propia de la persona controlada. La decodificación es **determinista** (media
de la distribución para las continuas, categoría más probable para las categóricas), no una muestra, por
la misma razón.

**Límite explícito:** esto es la diferencia que el modelo aprendió que covaría con la educación en los
datos históricos, vía su factorización `z`/`c` — no es una estimación con garantías causales de un
experimento controlado (no hay variable instrumental ni diseño experimental detrás). Sirve para explorar
heterogeneidad y generar hipótesis.

### 3.2 Métricas y efecto promedio (ATE simulado)

8 métricas por persona (definidas igual que "nivel"/"volatilidad" en 2.2, pero calculadas sobre las
trayectorias factual y contrafactual **decodificadas**, no sobre datos reales): nivel y volatilidad de
ingreso neto y laboral, GHQ promedio, satisfacción promedio, % de olas en empleo estable (`jbstat` =
Paid employment), y percepción financiera (`finnow`) promedio. El efecto individual es
contrafactual − factual, por persona; el ATE simulado es el promedio de esos efectos individuales sobre
las 779 personas.

**Sanity check (aprobado):** los 6 signos con predicción teórica clara resultaron consistentes —
ingreso neto +0.52, ingreso laboral +0.32, GHQ -0.18 (menos malestar), satisfacción +0.26, empleo
estable +0.07 (puntos porcentuales), `finnow` -0.55 (mejor percepción financiera; confirmado contra la
documentación oficial que 1="viviendo cómodo"...5="dificultad severa", menor es mejor). Las primeras 6
métricas están en unidades estandarizadas (desvíos estándar del set de entrenamiento).

### 3.3 Heterogeneidad

% de personas (de las 779) cuyo efecto individual va en la dirección esperada: ingreso neto 100%,
`finnow` 100%, ingreso laboral 97.6%, satisfacción 92.9%, GHQ 81.1% — pero **empleo estable solo 21.6%**.
El ATE positivo en empleo estable está siendo empujado por una minoría con efectos grandes; la mayoría no
cambia de categoría dominante en `jbstat` con este cambio de `c` (decisión categórica "pegajosa" —
`argmax`, no cualquier cambio en la probabilidad subyacente alcanza para cambiar la categoría más
probable).

**Patrones opuestos según el dominio** (correlación entre el nivel factual de cada persona y su efecto
individual, unidad de análisis: persona):
- **Ingreso neto**: correlación +0.50 — quienes ya tienen mayor ingreso factual reciben un impulso
  mayor ("efecto Mateo", ventaja acumulada).
- **GHQ**: correlación -0.93 — quienes parten con peor salud mental (GHQ más alto) son quienes más
  mejoran (patrón compensatorio/nivelador).

**Evolución temporal del efecto** (promedio de la trayectoria decodificada, ola por ola, sobre las 779
personas): el efecto en ingreso **se acumula** con el tiempo (brecha factual-contrafactual: 0.49 en ola
1 → 0.55 en ola 15); el efecto en GHQ **converge** con el tiempo (brecha grande en ola 1, casi
desaparece hacia la ola 15). Direcciones opuestas — no visibles en las métricas agregadas por persona
(que promedian las 15 olas en un solo número).

### 3.4 Efecto por cluster

Cruzando con los clusters de la sección 2 (mismas 6 categorías, mismas definiciones): el **cluster
vulnerable** (n=132 en esta población de baja educación) muestra por lejos el mayor efecto simulado en
salud mental (GHQ -0.52 vs. -0.06 a -0.17 en el resto) y satisfacción (+0.56); el **cluster de altos
ingresos/independientes** (n=35) muestra el mayor efecto en ingreso (+0.79 neto, +0.92 laboral) y
también el mayor en empleo estable (+0.29, empatado con el vulnerable en +0.26). El cluster rural
"típico" (n=120) es el único con un efecto levemente negativo en empleo estable (-0.02) — chico, pero
con esta muestra ya no descartable como ruido.
