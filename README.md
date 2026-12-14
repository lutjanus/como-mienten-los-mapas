# Cómo mienten los mapas de biodiversidad marina

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25137705.svg)](https://doi.org/10.5281/zenodo.25137705)

Código para reproducir el análisis del manuscrito **«Cómo mienten los mapas de biodiversidad marina: naturaleza, dinero y acceso en la cartografía de los registros de México»**.

El análisis reúne los registros de fauna marina de OBIS y GBIF en la zona económica exclusiva de México, los asigna a celdas de 0.1° de la plataforma (0–200 m, con costa, islas y bancos) y mide cuánto de su distribución explican el ambiente y cuánto el dinero y el acceso. Usa modelos binomiales negativos con partición de la devianza, mapas de eigenvectores de Moran, validación cruzada por bloques espaciales y detección de puntos de quiebre en la serie anual.

## Estructura

```
config.py                      rutas, constantes y funciones comunes
scripts/
  01_descargar_datos.py        ZEE, OBIS, GBIF, publicadores y Bio-ORACLE
  02_limpiar_y_celdas.py       limpieza, malla de estudio, islas y predictores básicos
  03_predictores.py            pozos, ANP, hábitats, corales del SNIB, turismo y tabla de modelos
  04_modelos.py                partición de la devianza, validación, efectos parciales y exceso
  05_temporal_y_tablas.py      quiebres temporales, publicadores y tablas del manuscrito
  06_figuras.py                figuras 1 a 7
data/
  insumos_propios/             listas compiladas para este estudio (incluidas)
  externos/                    capas que se descargan a mano (ver abajo; no incluidas)
  descargas/                   se llena con 01_descargar_datos.py
  intermedios/                 tablas intermedias (se generan)
resultados/                    tablas CSV y figuras (se generan)
```

## Requisitos

Python 3.10 o posterior y los paquetes de `requirements.txt`.

**Antes de instalar, verifica** que estás en la carpeta del repositorio y que la versión de Python es la correcta:

```bash
pwd                 # debe terminar en como-mienten-los-mapas
python3 --version   # 3.10 o posterior
ls config.py scripts/
```

Después instala las dependencias en un entorno nuevo:

```bash
python3 -m venv .venv
source .venv/bin/activate          # en Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Datos externos que se descargan a mano

Colócalos en `data/externos/` con estos nombres:

| Carpeta y archivo | Contenido | Fuente |
|---|---|---|
| `pozos/pozos_1.geojson`, `pozos_2.geojson`, `pozos_3.geojson` | Pozos petroleros (34 147), capa Pozos 2024 | CNH, mapa de hidrocarburos de SEMARNAT/SENER |
| `anp/ANP.gpkg` | Áreas naturales protegidas federales | CONANP |
| `habitats/PastosMexico.gpkg` | Pastos marinos | CONABIO |
| `habitats/Reef_Mexico.gpkg` | Arrecifes de coral (polígonos) | Capa de arrecifes de México |
| `habitats/mx_man25cw.shp` (con .shx, .dbf, .prj) | Distribución de los manglares en México en 2025 | CONABIO (2026), SMMM |
| `snib/SNIB-AS007-CSV-Original.csv`, `SNIB-H337-…`, `SNIB-HJ017-…`, `SNIB-HJ026-…`, `SNIB-HJ029-…` | Cinco bases de coral del SNIB | SNIB-CONABIO |
| `denue/*.zip` | DENUE, sectores 71 y 72 (archivos CSV en zip) | INEGI |

## Cómo correrlo

**Antes de correr, verifica** que están los insumos propios y las capas externas:

```bash
ls data/insumos_propios/      # instituciones_marinas.csv, puertos.csv, ciudades_100k.csv, eventos_financiamiento.csv
ls -R data/externos/          # los archivos de la tabla anterior
```

Después corre los scripts en orden:

```bash
python scripts/01_descargar_datos.py      # varias horas; se puede interrumpir y retomar
python scripts/02_limpiar_y_celdas.py
python scripts/03_predictores.py
python scripts/04_modelos.py              # unos 15 minutos
python scripts/05_temporal_y_tablas.py
python scripts/06_figuras.py
```

OBIS y GBIF se actualizan continuamente, así que una descarga nueva dará conteos algo distintos a los del artículo. Los datos del artículo se descargaron el 7 de diciembre de 2026; los registros de GBIF usados están en el conjunto derivado de GBIF citado abajo, y `resultados/gbif_datasetkeys_usados.csv` lista sus conjuntos de datos.

## Qué produce y dónde aparece en el manuscrito

| Resultado | Archivo |
|---|---|
| Limpieza de registros (Métodos) | `limpieza_registros.csv` |
| Fig. 1a, densidad de registros | `figuras/fig1_densidad_y_exceso.png` |
| Fig. 1b, exceso respecto al ambiente | `exceso_registros_vs_ambiente.csv` |
| Tabla 1, hábitats | `tabla_habitats.csv` |
| Tabla 2 y Fig. 2, partición de la devianza | `particion_varianza_espacial.csv`, `validacion_bloques_espaciales.csv`, `moran_residuos.csv` |
| Partición sin término espacial | `particion_varianza_completa.csv` |
| Corales del SNIB en el Pacífico | `particion_pacifico_con_corales_SNIB.csv` |
| Tabla S1, robustez por variable de respuesta | `particion_por_variable_respuesta.csv` |
| Fig. 3, efectos parciales | `efectos_parciales_curvas.csv` |
| Tabla 3, geografía del acceso | `geografia_radio_instituciones.csv` |
| Fig. 4 y Fig. 5, pulsos temporales | `registros_anuales_region.csv`, `puntos_quiebre.csv`, `periodos_quiebre_resumen.csv` |
| Fig. 6, quién publica | `publicador_region_decada.csv` |
| Fig. 7, publicador dominante | `celdas_respuesta_predictores.csv` |
| Islas oceánicas | `islas_resumen.csv` |
| Tabla S2, iNaturalist frente a otras fuentes | `inaturalist_vs_otras_fuentes.csv` |
| Tabla de celdas con todos los predictores | `celdas_respuesta_predictores.csv` |

## Notas de reproducibilidad

- Con los mismos datos de entrada, los scripts 02 a 06 reproducen las cifras del manuscrito. Las partes que no dependen de un ajuste numérico (limpieza, celdas, series anuales, quiebres, publicadores, islas, Tablas 1 y S2 y las distancias de la Tabla 3) salen idénticas.
- Los modelos exigen un ajuste convergido. Por eso las fracciones de la devianza pueden diferir hasta en 0.006 de las de una primera versión del análisis, sin cambiar ninguna cifra redondeada que reporta el manuscrito.
- La variable de áreas naturales protegidas entra a los modelos como presencia de ANP en la celda; `anp_frac` conserva la fracción de la celda dentro de ANP para otros usos.
- `01_descargar_datos.py` se armó con el mismo código que hizo la descarga del artículo, pero una descarga nueva traerá registros publicados después del 7 de diciembre de 2026.

## Datos de GBIF

Los registros de GBIF que entraron al análisis (572 datasets, 305,448 registros) están registrados como *derived dataset*; cítalos así:

> GBIF.org (14 December 2026) Filtered export of GBIF occurrence data. https://doi.org/10.15468/dd.mphnvf

La lista de datasets y registros por dataset está en `resultados/gbif_datasetkeys_usados.csv`.

## Cómo citar

Código y resultados:

> Ramírez-Chávez, E. J., Granja-Fernández, R. y López-Pérez, R. A. (2026). *Cómo mienten los mapas de biodiversidad marina: naturaleza, dinero y acceso en la cartografía de los registros de México (código y resultados)* (v1.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25137705

Artículo: *[agregar la cita cuando se publique]*.

## Licencia

Código bajo licencia MIT; tablas de resultados e insumos propios bajo CC BY 4.0. Los datos de terceros conservan sus propias licencias y no se redistribuyen aquí (ver `LICENSE`).
