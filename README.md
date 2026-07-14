# Modelos generativos sobre trayectorias UKHLS

Investigación sobre modelos generativos de secuencias longitudinales usando
[Understanding Society (UKHLS)](https://www.understandingsociety.ac.uk/), olas 1-15
(2009-2024/25), dataset SN 6614 (UKHLS armonizado con BHPS). Modelo final: un
**GCVAE** (Gaussian Copula VAE, cópula de rango 3 + cabezas de salida continuas
profundas) que genera trayectorias sintéticas de 11 variables socioeconómicas
y de bienestar a lo largo de 15 años, condicionado en el perfil sociodemográfico
de cada persona.

## Empezar acá

Todo el trabajo vive en tres notebooks, en este orden:

1. **`notebooks/main.ipynb`** — el camino hasta el modelo final: datos y cohorte,
   baseline (MLP/GRU), CVAE, y el pivote a GCVAE.
2. **`notebooks/latent_exploration.ipynb`** — qué aprendió el espacio latente del
   modelo final: clustering de trayectorias e interpretación de sus dimensiones.
3. **`notebooks/policy_simulation.ipynb`** — simulación contrafactual de una
   intervención educativa usando el modelo ya entrenado.

Resumen de hallazgos, con la definición precisa de cada métrica y su unidad de
análisis: [`docs/findings.md`](docs/findings.md).

## Setup

```bash
uv sync
uv run jupyter notebook notebooks/main.ipynb
```

El paquete `ukhls_gen` se instala en modo editable como parte del proyecto uv,
así que `from ukhls_gen... import ...` funciona directo desde los notebooks.

Datos: microdatos de UKHLS/BHPS (SN 6614), con licencia restringida — se
descargan aparte desde el [UK Data Service](https://ukdataservice.ac.uk/) y no
están incluidos en este repo (`data/` está en `.gitignore`).

## Estructura

```text
notebooks/        los tres notebooks de arriba
src/ukhls_gen/     implementaciones de los modelos (baseline.py, cvae.py, gcvae.py)
                   y el resto de la lógica reutilizable que los notebooks orquestan
docs/
  findings.md                    hallazgos de las tres partes del trabajo
  common_variables_indresp.md    ficha de las 444 variables comunes a las 15 olas
data/, models/     no versionados (datos con licencia restringida / checkpoints)
```
