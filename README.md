# Modelos generativos sobre trayectorias UKHLS

Investigación sobre modelos generativos de secuencias longitudinales usando
[Understanding Society (UKHLS)](https://www.understandingsociety.ac.uk/), olas 1-15
(2009-2024/25), dataset SN 6614 (UKHLS armonizado con BHPS). Se compara un
**CVAE** (encoder/decoder transformer) contra un **baseline step-ahead**
(MLP o GRU de una capa que predice la ola `t+1` a partir de la ola `t`).

## Estructura

```text
data/
  raw/          # zip original de UKDA (no versionado, ver .gitignore)
  interim/      # datos intermedios (tablas long, secuencias por persona)
  processed/    # datasets listos para entrenar (tensors, splits)
docs/
  common_variables_indresp.md  # ficha de las 444 variables comunes a las 15 olas,
                                #   con descripcion y tasa de respuesta (para elegir target)
notebooks/
  main.ipynb    # notebook principal: orquesta las funciones de src/
src/ukhls_gen/
  paths.py      # rutas del proyecto
  waves.py      # mapeo ola-letra <-> ola-numero/años
  io.py         # lectura de .dta directo desde el zip (sin extraer todo)
  eda.py        # utilidades de exploración (completitud, retención de panel,
                #   variables comunes a todas las olas y su tasa de respuesta)
  preprocessing.py  # cohorte estable, build_sequences()/save_sequences(),
                    #   build_panel()/save_panel() (multi-dominio)
  dataset.py    # panel de pandas -> tensores PyTorch: split por persona,
                #   estandarizacion, codebooks categoricos
  cvae.py       # arquitectura CVAE (encoder/decoder transformer) + loss (ELBO)
  baseline.py   # baseline step-ahead (MLP/GRU): predice ola t+1 desde ola t,
                #   mismas losses que el CVAE, con rollout autoregresivo
  training.py   # loop de entrenamiento (KL annealing, early stopping),
                #   checkpoints y busqueda de hiperparametros (agnostico al
                #   tipo de modelo: sirve para CVAE y para el baseline)
  evaluation.py # metricas de comparacion CVAE vs baseline, variable por
                #   variable, sobre el mismo test set
models/         # checkpoints entrenados (no versionado)
```

Los datos crudos (`data/raw/understanding_society.zip`) y los archivos derivados
grandes (`data/interim/`, `data/processed/`, `models/`) están excluidos de git
por tamaño y por licencia de uso restringido de los microdatos.

## Setup

```bash
uv sync
uv run jupyter notebook notebooks/main.ipynb
```

El paquete `ukhls_gen` se instala en modo editable como parte del proyecto uv,
así que `from ukhls_gen.io import ...` funciona directo desde el notebook o
desde `uv run python`.

## Estado actual

- Carga de datos: `io.py` lee cualquier `.dta` de UKHLS/BHPS directo desde el
  zip (sin extraer los ~900MB), vía `read_dta`, `read_wave`, `list_wave_files`,
  `list_dta_columns`.
- Exploración inicial (`notebooks/main.ipynb`): completitud de variables
  candidatas (`jbstat`, `health`, `scghq1_dv`, `fimnnet_dv`) y retención de
  panel a través de las 15 olas.
- **Decisión de cohorte:** panel estable/balanceado — las ~8.511 personas
  presentes en las 15 olas (`preprocessing.stable_panel_ids()`), para tener
  secuencias de longitud fija sin huecos. Es una submuestra sesgada hacia
  personas con alta continuidad en el panel; no representativa de la
  población general ni de quienes entran/salen del estudio.
- **Target** para el HMM/CVAE: secuencia de `jbstat` (estado de actividad
  económica) por persona, por ser casi completa (~99.6-100%) en todas las
  olas y naturalmente categórica. Extensión futura a vector multi-dominio
  (`jbstat` + `health` + `scghq1_dv` + `fimnnet_dv`).
- De las 1.393-3.483 variables por ola de `indresp`, solo 444 sobreviven en
  las 15 olas con el mismo nombre (el resto son módulos rotativos). Dentro de
  esas 444, el tope de respuesta (100%) es administrativo (ids, punteros de
  relaciones familiares); `jbstat` (~99.9%), `health` (~99.7%) y `fimnnet_dv`
  (~99.9%) están entre las variables de contenido con mayor y más estable
  tasa de respuesta — confirma la elección de `jbstat`. `scghq1_dv` es más
  baja y desigual (~89% promedio, 78% en ola 1).
- **Ficha para elegir más variables:** `docs/common_variables_indresp.md`
  lista las 444 variables comunes con su descripción, tasa de respuesta
  (media/min/max) y si viven en el **cuestionario de autocompletado**
  (columna "Autocompletado"), generada por `eda.write_variable_summary_md()`
  — pensada para decidir con calma qué preguntas sumar al vector
  multi-dominio, más allá de las 4 exploradas manualmente al principio.
- **Cuestionario de autocompletado (bienestar subjetivo):** UKHLS separa la
  entrevista principal (interviewer-led) de una sección privada de
  autocompletado (satisfacción con la vida, GHQ/salud mental) que no
  responde todo el mundo. `eda.self_completion_dependency()` identificó 18
  variables comunes que viven ahí (los 12 ítems del GHQ + 4 de satisfacción
  con la vida). Ojo: la bandera `scflag_dv` que marca si alguien la hizo deja
  de ser un proxy confiable desde ~ola 6 (cambio de modalidad de entrevista a
  web), así que `preprocessing.self_completion_coverage()` mide respuesta
  real en vez de confiar en la bandera. Para el panel estable específicamente
  la cobertura es alta: 89.1% en la ola 1, subiendo a ~98-99% desde la ola 12
  — más alta que en la muestra general porque el panel estable ya está
  sesgado hacia gente muy cooperadora. Viable sumar estas variables con la
  misma estrategia de "missing" explícito que se usó para `jbstat`.
- **Secuencias construidas:** `preprocessing.build_sequences("jbstat")` arma
  la matriz 8.511 × 15 de estados enteros contiguos (17 estados: missing +
  15 categorías sustantivas + "doing something else"; los códigos de Stata
  son consistentes entre olas, las olas recientes solo agregan categorías
  nuevas como furlough/apprenticeship). La no-respuesta dentro del panel
  estable es marginal (67/127.665 celdas, 0.052%) y se colapsa en un estado
  explícito `missing/non-response` en vez de descartar personas. Persistida
  vía `save_sequences()` en `data/processed/jbstat_sequences.parquet` +
  `jbstat_codebook.json`.
- **Panel multi-dominio (primera prueba, 2026-07-08):** `preprocessing.build_panel()`
  arma un dataset con 11 variables dinámicas (`jbstat`, `fimnnet_dv`,
  `fimnlabnet_dv`, `health`, `mastat_dv`, `nchild_dv`, `hhsize`, `urban_dv`,
  `finnow`, `scghq1_dv`, `sclfsato`) por persona y ola, más 5 variables de
  condición fijas leídas de la ola 1 (`sex_dv`, `age_dv`, `ethn_dv`,
  `hiqual_dv`, `gor_dv`). A diferencia de `build_sequences()`, acá se
  conserva el valor original de Stata (missing → `NaN` de pandas, no un
  estado fabricado), porque la mezcla de tipos (categóricas, ordinales,
  continuas) hace que la codificación final sea una decisión de modelado
  para más adelante. Completitud alta en todas (≥99%, salvo `scghq1_dv`/
  `sclfsato` ~96% por lo del autocompletado). Persistido vía `save_panel()`
  en `data/processed/panel_v1_dynamic.parquet` + `panel_v1_conditions.parquet`.
- **CVAE — primer entrenamiento end-to-end (2026-07-08):** de las 11
  variables dinámicas, 4 nominales sin orden real (`jbstat`, `health`,
  `mastat_dv`, `urban_dv`) van por embedding + entropía cruzada; las otras 7
  (ingresos, hijos, tamaño del hogar, GHQ, satisfacción, situación
  financiera) van estandarizadas y por MSE. Mismo criterio en las
  condiciones: `sex_dv`/`ethn_dv`/`hiqual_dv`/`gor_dv` categóricas, `age_dv`
  continua. `dataset.prepare_datasets()` separa el panel 70/15/15 por
  persona (semilla fija, split persistido en
  `data/processed/panel_v1_splits.json`), ajusta estandarización y
  codebooks **solo con train** (evita fuga de val/test). El encoder
  transformer se condiciona en el perfil `c` además de en la secuencia
  (`q(z|x,c)`, no solo `q(z|x)`), para que `z` capture la variación que no
  explica el perfil sociodemográfico — el decoder recibe `z` concatenado con
  `c`. Missing continuo: imputado en la media de train para la entrada,
  excluido del MSE via máscara; missing categórico: clase explícita
  "missing" (mismo criterio que `jbstat` antes). `training.py` entrena con
  Adam + *KL annealing* lineal (evita posterior collapse) y early stopping
  sobre el ELBO de validación. Primer entrenamiento de prueba (config chica,
  a mano): ~38 épocas hasta el corte por early stopping, loss de validación
  ~6.3 → ~3.86. Checkpoint en `models/cvae_v1.pt`.
- **CVAE — búsqueda de hiperparámetros y modelo final (2026-07-08):**
  `training.random_search()` probó 10 combinaciones al azar de `d_model`,
  `n_heads`, `n_layers`, `d_z`, `beta_final` y `lr` (presupuesto chico por
  trial: 20 épocas máx., paciencia 5, para descartar rápido las malas). La
  ganadora (`d_model=64, n_heads=4, n_layers=2, d_z=4, beta_final=0.5,
  lr=1e-3, cat_embed_dim=8`) ya superó al intento a mano con `val_loss=3.593`.
  Llamativo: ganó un espacio latente chico (`d_z=4`) — sugiere que la
  variación de una trayectoria que no explica el perfil sociodemográfico no
  necesita muchas dimensiones para resumirse. Reentrenada con más presupuesto
  (hasta 80 épocas, paciencia 10), converge en 30 épocas a `val_loss=3.580`,
  la mejor marca hasta ahora. **El checkpoint vigente es `models/cvae_best.pt`**
  (no `cvae_v1.pt`, que fue solo la prueba inicial).
- **Se descartó el HMM como baseline (2026-07-08):** `hmmlearn` solo soporta
  una variable categórica por paso, así que un HMM habría comparado 1
  variable contra las 11+5 del CVAE — no era comparable. Se reemplazó por
  un **baseline step-ahead**: MLP o GRU de una capa que predice la ola
  `t+1` a partir de la ola `t` (+ perfil `c`), sin espacio latente ni
  atención sobre toda la secuencia, entrenado con las mismas funciones de
  pérdida (MSE/entropía cruzada) y el mismo split que el CVAE
  (`src/ukhls_gen/baseline.py`).
- **Baseline entrenado + comparación en test (2026-07-08):** búsqueda de
  hiperparámetros (10 combos de `core`/`hidden_dim`/`cat_embed_dim`/`lr`)
  ganada por una GRU (`hidden_dim=64, cat_embed_dim=4, lr=5e-4`,
  `val_loss=1.520`); reentrenada a `val_loss=1.476` en 70 épocas
  (`models/baseline_best.pt`). Comparación variable por variable en las
  1.277 personas de test (`evaluation.per_variable_test_metrics()`): el
  baseline gana en las 11 variables — pero **no es una comparación pareja**:
  predice cada ola viendo la ola anterior *real*, mientras que el CVAE
  reconstruye las 15 olas completas desde un vector de 4 números sin ninguna
  pista intermedia (tarea bastante más difícil por diseño). En generación
  pura (sin ningún dato real): el baseline arranca de la ola 1 real y seguí
  la tendencia real de empleo razonablemente (57.9%→44.1% vs real
  57.9%→38.3%); el CVAE, sin ningún dato real como pista, sobreestima el
  nivel de empleo en todas las olas (75.3%→46.4%) pero enfrenta una tarea
  bastante más difícil (inventa hasta la ola 1). Conclusión: ambas
  comparaciones favorecen al baseline por tener acceso a información real
  que el CVAE no tiene — pendiente repetir el chequeo de generación dándole
  al baseline la misma desventaja (ola 1 también inventada).
- **Comparación pareja de generación (2026-07-08):** se agregó `Wave1Model`
  (`baseline.py`) — un modelo chico que predice la ola 1 solo a partir del
  perfil `c` (sin ver ningún dato de la persona) — y se encadenó su salida
  como semilla del `rollout()` del baseline, para sacarle la ventaja
  injusta de arrancar con la ola 1 real. También se agregó
  `continuous_residual_std()` para inyectar ruido a las variables continuas
  generadas (antes eran predicciones puntuales determinísticas, subestimando
  la variación real). Resultado, ninguno de los dos modelos usa ya ningún
  dato real, solo el perfil `c`:

  | ola | 1 | 8 | 15 |
  |---|---|---|---|
  | real | 57.9% | 46.9% | 38.3% |
  | CVAE generado | 73.9% | 58.7% | 46.6% |
  | baseline generado (ola 1 inventada) | 57.2% | 49.3% | 41.0% |

  En esa única categoría ("empleado"), el baseline le gana claro al CVAE, y
  no era un artefacto de la ventaja injusta anterior.
- **Corrección importante (2026-07-08): mirar una sola variable — y encima
  una sola categoría de esa variable — daba una imagen incompleta.** El
  usuario cuestionó por qué la comparación se basaba solo en `jbstat`.
  Extendiendo `evaluation.generation_quality_report()` a las **11 variables
  dinámicas completas** (TVD por ola para categóricas, diferencia de medias
  para continuas, promediado en las 15 olas), el panorama cambia bastante:
  **el CVAE gana en 7 de 11 variables** (`jbstat` en su distribución
  completa —no solo la categoría "empleado"—, `mastat_dv`, `finnow`,
  `fimnnet_dv`, `fimnlabnet_dv`, `scghq1_dv`, `sclfsato`); **el baseline
  gana en 4** (`health`, `urban_dv`, `nchild_dv`, `hhsize` — todas
  variables que cambian muy poco de una ola a otra dentro de una misma
  persona, donde un modelo de memoria corta tiene ventaja natural). O sea:
  el CVAE sobreestima específicamente la categoría "empleado" de `jbstat`,
  pero calibra mejor la distribución completa de esa variable (las otras 16
  categorías) que el baseline. La conclusión anterior ("el baseline gana
  claramente") no se sostenía con el chequeo completo — es mucho más
  parejo, y depende de la variable.
- **Coherencia interna: ¿se mueven juntas las variables? (2026-07-08).**
  Pregunta del usuario: ninguna métrica anterior mira si las variables
  generadas se correlacionan entre sí de forma realista dentro de la misma
  persona (ej. salud mental baja ↔ satisfacción con la vida baja), solo si
  cada una por separado "se ve bien". `evaluation.coherence_report()`
  compara la matriz de correlación completa entre las 7 variables
  continuas, real vs generada. Ingreso↔satisfacción es débil incluso en la
  realidad (0.07) y ambos modelos la reproducen bien. Pero la relación real
  más fuerte de toda la tabla — GHQ (salud mental) ↔ satisfacción,
  **-0.55** en los datos reales — se pierde bastante en ambos generados:
  CVAE se queda con ~17% de esa relación, baseline con ~50%. **Ningún
  modelo preserva bien la coherencia interna más fuerte del dataset**,
  aunque el baseline algo mejor. Límite estructural compartido: ambos
  predicen cada variable con una cabeza de salida independiente sobre un
  resumen compartido, sin que las cabezas "se vean" entre sí dentro de la
  misma ola.
- **Diagnóstico del espacio latente del CVAE (2026-07-08): hipótesis
  descartada.** Antes de tocar la función de pérdida, se chequeó una
  hipótesis más barata: si la "posterior agregada" del CVAE (los `z` reales
  de la gente) no llena bien la campana `N(0,1)` de la que se samplea al
  generar. Con `evaluation.aggregate_posterior_vs_prior()` sobre el set de
  entrenamiento: media por dimensión ~0, desvío agregado ~1,
  **KL(posterior agregada, prior) ≈ 0.005 nats — prácticamente cero**. El
  espacio latente está muy bien calibrado, **la hipótesis queda descartada
  con evidencia real**. Quedaron como explicación más probable las cabezas
  de salida independientes del decoder.
- **CVAE v2 — penalización de correlación (2026-07-08): implementada,
  primer resultado prometedor, luego refutado con evidencia más sólida —
  ver abajo.** Se agregó `cvae.correlation_penalty()`: en cada paso de
  entrenamiento, además de la reconstrucción habitual, el modelo genera un
  lote **desde cero** (`z` del prior, igual que en generación real - no la
  reconstrucción, que ya preserva correlaciones casi gratis) y se penaliza
  la diferencia entre la matriz de correlación de ese lote generado y la
  real (fija, calculada una vez sobre todo el train). Viable de forma
  limpia solo para el CVAE (el muestreo de `z` es derivable vía
  reparametrización; el muestreo categórico del baseline no lo es sin
  trucos tipo Gumbel-softmax) — por eso v2 se compara contra v1, no contra
  el baseline. v2 tiene su propia búsqueda de hiperparámetros (10 combos
  incluyendo `corr_weight` en la grilla, no hereda los de v1) — nota de
  proceso: el ranking automático por `best_val_loss` no sirve para elegir
  el ganador acá porque mezcla `recon + KL + corr_weight·corr_pen`, no
  comparable entre trials con distinto `corr_weight`; hubo que reordenar
  manualmente por `recon`/`corr_pen` sin ponderar. Primer resultado
  (comparando contra el `cvae_best.pt` original, arquitectura de 149K
  parámetros): coherencia 0.164→0.026, GHQ↔satisfacción -0.85→-0.59 -
  parecía funcionar espectacularmente.
- **Revertido con evidencia más sólida (2026-07-08): el chequeo
  multi-semilla muestra que NO funciona.** El primer resultado comparaba
  arquitecturas distintas (v1 grande de 149K parámetros vs v2 chica de 25K,
  cada una salida de su propia búsqueda) — parte de la "mejora" era en
  realidad diferencia de arquitectura, no del término nuevo. Entrenando la
  **misma arquitectura** (la ganadora de v2, 25K parámetros) con
  `corr_weight=0` vs `corr_weight=10`, en **5 semillas distintas**:

  | semilla | coherencia sin penalización | coherencia con penalización (`corr_weight=10`) |
  |---|---|---|
  | 1-5 | 0.112 – 0.119 (estable) | 0.143 – 0.151 (**peor en las 5**) |

  Lo mismo para GHQ↔satisfacción (siempre más lejos del real -0.55 con la
  penalización) y para la varianza generada (siempre más baja con la
  penalización). **En las 5 de 5 semillas, con arquitectura controlada, la
  penalización de correlación empeora la coherencia, no la mejora.** El
  resultado inicial fue producto de comparar dos arquitecturas con sesgos
  de base distintos (la v1 original de 149K sobreestimaba fuerte, -0.85; la
  arquitectura chica de 25K subestima, -0.08 a -0.11 sin penalización), no
  un efecto real del término.
- **Hipótesis investigada en el camino:** ¿el problema es que β es muy alto
  y el modelo prefiere ignorar `z` (evitar la penalización KL) en vez de
  usarlo para variación idiosincrática? Confirmado parcialmente: bajar β de
  0.5→0.1 sí recupera algo de varianza generada (0.34→0.44, sobre un ideal
  de ~1.0) y mejora un poco la coherencia general (0.146→0.121), pero la
  relación GHQ↔satisfacción específica apenas se mueve (-0.026→-0.060,
  todavía muy lejos de -0.55) — β explica parte del problema pero no todo.
  Normalizar el peso de la penalización por la magnitud del error de
  reconstrucción (para que no domine al gradiente cuando la reconstrucción
  ya es chica) tampoco resolvió la inestabilidad de fondo.
- **Estado actual: sin arreglo funcional para la pérdida de coherencia.**
  Las explicaciones que quedan en pie: la arquitectura puede ser demasiado
  chica para aprender simultáneamente reconstrucción + KL + coherencia (la
  ganadora de la búsqueda de v2 tiene solo 25K parámetros); o el problema de
  fondo sigue siendo el de las cabezas de salida independientes del
  decoder (cada variable se predice sin ver lo que predicen las demás), que
  ningún ajuste de peso/normalización puede arreglar del todo - haría falta
  un cambio de arquitectura (cabezas secuenciales/autoregresivas dentro de
  la misma ola).
- **Pivote final (2026-07-09): de la penalización de correlación a GCVAE
  rango 3 + cabezas profundas.** La penalización de correlación de v2 no
  sobrevivió la validación multi-semilla (empeoró la coherencia en 5/5
  semillas con arquitectura controlada) y se abandonó. En su lugar:
  1. **v2.2 — Cramér-Wold distance**: regularizador con respaldo en la
     literatura, mejora la coherencia 5/5 semillas sin costo marginal
     (mejora modesta pero segura).
  2. **v2.1 — Gaussian Copula VAE (GCVAE)** (Suh & Choi 2016, `gcvae.py`):
     en vez de penalizar desde afuera, el propio decoder modela la
     dependencia conjunta vía una cópula gaussiana. Mejora mucho más la
     coherencia, con un costo real de precisión marginal concentrado en
     `nchild_dv`/`hhsize` (variables de conteo).
  3. **Cópula de rango k**: se generalizó `Psi = omega·I + a·aᵗ` (rango 1)
     a `Psi = omega·I + A·Aᵗ` (rango k, vía Woodbury + lema del
     determinante generalizado). Rango 2/3 recuperan la correlación
     GHQ↔satisfacción casi exacta (rango 1 solo capturaba ~1/3 de su
     magnitud real), validado 5/5 semillas en cada rango.
  4. **Cabezas de salida continuas más profundas** (`cont_head_hidden`):
     el cambio individual más efectivo — una capa extra solo en las
     cabezas de `mu`/`sigma` continuas mejoró simultáneamente la brecha
     marginal continua (-45%) y la coherencia (-24%), 5/5 semillas.
  5. **Lección de barrido de hiperparámetros:** seleccionar por `val_loss`
     (ELBO) llevó a una config *peor* en las métricas reales que la
     heredada — hubo que rehacer el barrido seleccionando directamente por
     un compuesto de coherencia + brechas marginales sobre el set de
     **validación** (nunca test).
  6. **Sanity check con cópula gaussiana clásica** (MLE, sin red neuronal,
     sin covariables ni tiempo): le gana en coherencia al baseline, a v1,
     a v2.2 y a GCVAE rango 1 — evidencia de que buena parte de la ganancia
     de coherencia no requería aprendizaje profundo. Solo GCVAE rango≥2 la
     supera claramente, justificando la arquitectura más compleja.
  - **Configuración final:** GCVAE rango 3 + cabezas profundas
    (`copula_rank=3, cont_head_hidden=64, lr=0.001, d_z=16, beta_final=0.5,
    anneal_epochs=10, dim_feedforward=256`). Dos búsquedas de
    hiperparámetros independientes convergieron al mismo ganador.

  | Variante | Brecha coherencia ↓ | GHQ↔satisf. (real=-0.547) | Brecha marg. continuas ↓ | Brecha marg. categóricas ↓ |
  | --- | --- | --- | --- | --- |
  | Baseline (MLP/GRU) | 0.093 | -0.254 | 0.065 | 0.040 |
  | CVAE v1 | 0.112 | -0.091 | 0.048 | 0.030 |
  | CVAE v2.2 (Cramér-Wold) | 0.107 | -0.117 | 0.047 | 0.031 |
  | Cópula gaussiana clásica (sin red) | 0.056 | -0.439 | 0.066 | 0.042 |
  | GCVAE rango 1 | 0.083 | -0.172 | 0.071 | 0.032 |
  | GCVAE rango 1 + cabezas profundas | 0.066 | -0.176 | 0.041 | 0.031 |
  | **GCVAE rango 3 + cabezas profundas (final)** | **0.017** | **-0.540** | **0.037** | 0.035 |

- Pendiente: entrenar el HMM baseline original sobre las secuencias de
  `jbstat` (quedó pendiente desde el principio, reemplazado por el
  baseline step-ahead); considerar si vale la pena persistir un checkpoint
  final de GCVAE rango 3 + cabezas profundas entrenado con más presupuesto
  (los resultados reportados vienen de corridas de validación, no de un
  entrenamiento final "de producción").
