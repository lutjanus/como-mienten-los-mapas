"""Rutas, constantes y funciones comunes del análisis.

Todos los scripts importan este módulo. Las rutas son relativas a la carpeta
del repositorio, así que el análisis corre igual en cualquier computadora.
"""
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

# ----------------------------------------------------------------- rutas
RAIZ = Path(__file__).resolve().parent
DATOS = RAIZ / "data"
PROPIOS = DATOS / "insumos_propios"   # listas compiladas para este estudio (incluidas)
EXTERNOS = DATOS / "externos"         # capas que el usuario descarga a mano (ver README)
DESCARGAS = DATOS / "descargas"       # lo que baja 01_descargar_datos.py
INTERMEDIOS = DATOS / "intermedios"   # tablas intermedias (parquet)
RESULTADOS = RAIZ / "resultados"
FIGURAS = RESULTADOS / "figuras"
for _d in (DESCARGAS, DESCARGAS / "obis", DESCARGAS / "gbif", DESCARGAS / "biooracle",
           INTERMEDIOS, RESULTADOS, FIGURAS):
    _d.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------- malla de 0.1°
LAT0, LON0 = 11.5, -123.0      # esquina suroeste de la malla
NLAT, NLON = 215, 390          # 11.5–33.0° N, 123–84° O
RES = 0.1
MRGID_ZEE = 8429               # ZEE de México en Marine Regions
OBIS_AREAID = "146"            # México en OBIS

PACIFICO = "Pacífico"
GOLFO = "Golfo de México + Caribe"
REGIONES = [PACIFICO, GOLFO]


def region_de(lat, lon):
    """Golfo de México + Caribe si lon > −99 y lat > 17.5; Pacífico en otro caso."""
    return np.where((np.asarray(lon) > -99) & (np.asarray(lat) > 17.5), GOLFO, PACIFICO)


def celda_de(lat, lon):
    """Identificador de celda de 0.1°: fila*1000 + columna."""
    ri = np.floor((np.asarray(lat, float) - LAT0) / RES).astype(int)
    ci = np.floor((np.asarray(lon, float) - LON0) / RES).astype(int)
    return ri * 1000 + ci


# ----------------------------------------------------------------- distancias
def xyz(lat, lon):
    la, lo = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def dist_km(lat, lon, plat, plon):
    """Distancia (km, sobre la esfera) de cada punto al punto más cercano de (plat, plon)."""
    d, _ = cKDTree(xyz(plat, plon)).query(xyz(lat, lon))
    return 2 * 6371 * np.arcsin(np.clip(d / 2, 0, 1))


def cuerda(km):
    """Distancia de cuerda en la esfera unitaria equivalente a `km` (para búsquedas por radio)."""
    return 2 * np.sin(km / 6371 / 2)


# ----------------------------------------------------------------- conjuntos de datos
# iNaturalist (GBIF y OBIS); además se suman los conjuntos de OBIS cuyo título menciona iNaturalist o Naturalista
INAT_KEYS = {"50c9509d-22c7-4a22-a47d-8c48425ef4a7", "eaea291a-1e1d-4382-b86f-ac3cc15b8d5a"}

# Las cinco bases de coral del SNIB-CONABIO publicadas en GBIF: sus registros se quitan de las
# variables de respuesta porque sus localidades de coral se usan como predictor de hábitat
SNIB = {
    "AS007": "7ffbedb8-f762-11e1-a439-00145eb45e9a",
    "H337": "7fb6f7a8-f762-11e1-a439-00145eb45e9a",
    "HJ017": "ee6be9b3-f850-4a0b-bddc-73c13a078e52",
    "HJ026": "e731aee1-da7b-4c30-97bf-f7c27581a71d",
    "HJ029": "a1229594-2bce-4682-8674-d3db51da9923",
}
SNIB_KEYS = list(SNIB.values())

# Familias de corales hermatípicos usadas para marcar celdas con coral
FAMILIAS_HERMATIPICAS = ["Pocilloporidae", "Agariciidae", "Siderastreidae", "Fungiidae",
                         "Poritidae", "Acroporidae", "Psammocoridae"]

# Proyección de igual área para superficies (Albers centrada en México)
ALBERS_MX = "+proj=aea +lat_1=17.5 +lat_2=29.5 +lat_0=12 +lon_0=-102 +datum=WGS84 +units=m"

# Términos de los modelos (splines cúbicos de regresión con 3 g.l.)
BLOQUE_NATURALEZA = ["cr(sst_surf_thetao_mean,df=3)", "cr(sst_surf_thetao_range,df=3)",
                     "cr(temp_bottom_thetao_mean,df=3)", "cr(l_chl,df=3)", "cr(l_prof,df=3)",
                     "cr(terrain_slope,df=3)"]
BLOQUE_DINERO = ["cr(l_inst,df=3)", "cr(l_puerto,df=3)", "cr(l_ciudad,df=3)", "cr(l_pozo,df=3)",
                 "l_npozos", "anpf", "isla", "cr(l_hot,df=3)", "cr(l_buc,df=3)"]
COSTA = "cr(l_costa,df=3)"
HABITATS = ["pastos", "manglar", "arrecife"]
