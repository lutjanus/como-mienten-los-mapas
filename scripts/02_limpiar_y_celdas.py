"""02. Limpieza de registros, malla de estudio, islas y predictores básicos.

Entradas: data/descargas (de 01) y data/insumos_propios.
Salidas:
  data/intermedios/occ_clean.parquet   registros limpios, sin duplicados entre fuentes
  data/intermedios/cells_base.parquet  celdas de estudio con respuesta y predictores básicos
  resultados/limpieza_registros.csv    registros que quedan tras cada filtro
  resultados/gbif_datasetkeys_usados.csv  conjuntos de GBIF y registros usados (para el derived dataset)
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, geopandas as gpd, shapely
from shapely.geometry import box
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (DESCARGAS, PROPIOS, INTERMEDIOS, RESULTADOS, LAT0, LON0, NLAT, NLON,
                    INAT_KEYS, region_de, celda_de, dist_km)

log = []
def anota(paso, fuente, n):
    log.append((paso, fuente, n)); print(f"{fuente:5s} {paso:48s} {n:>9,}")

num = lambda s: pd.to_numeric(s.replace({"None": np.nan, "nan": np.nan}), errors="coerce")

# ----------------------------------------------------------------- 1. armonizar OBIS y GBIF
ob = pd.read_parquet(DESCARGAS / "obis_mex_eez_raw.parquet")
gb = pd.read_parquet(DESCARGAS / "gbif_mex_eez_raw.parquet")
o = pd.DataFrame({"src": "OBIS", "rid": ob.id.astype(str), "dataset": ob.dataset_id, "kingdom": ob.kingdom,
                  "phylum": ob.phylum, "class": ob["class"], "genus": ob.genus,
                  "name": ob.species.where(ob.species.notna() & (ob.species != "None"), ob.scientificName),
                  "species": ob.species, "lat": num(ob.decimalLatitude), "lon": num(ob.decimalLongitude),
                  "year": num(ob.date_year), "date": ob.eventDate.str[:10], "basis": ob.basisOfRecord.str.upper(),
                  "status": ob.occurrenceStatus.str.lower(), "unc": num(ob.coordinateUncertaintyInMeters),
                  "pub_country": None})
g = pd.DataFrame({"src": "GBIF", "rid": gb.key.astype(str), "dataset": gb.datasetKey, "kingdom": gb.kingdom,
                  "phylum": gb.phylum, "class": gb["class"], "genus": gb.genus,
                  "name": gb.species.where(gb.species.notna() & (gb.species != "None"), gb.scientificName),
                  "species": gb.species, "lat": num(gb.decimalLatitude), "lon": num(gb.decimalLongitude),
                  "year": num(gb.year), "date": gb.eventDate.str[:10], "basis": gb.basisOfRecord,
                  "status": gb.occurrenceStatus.str.lower(), "unc": num(gb.coordinateUncertaintyInMeters),
                  "pub_country": gb.publishingCountry})
del ob, gb
for d in (o, g):
    for c in ["species", "genus", "phylum", "class", "date"]:
        d.loc[d[c].isin(["None", "nan", ""]), c] = np.nan

# ----------------------------------------------------------------- 2. limpieza
anota("raw", "OBIS", len(o)); anota("raw", "GBIF", len(g))
o = o[o.kingdom == "Animalia"]; anota("Animalia", "OBIS", len(o))
generos_marinos = set(o.genus.dropna())
filos_marinos = {"Cnidaria", "Porifera", "Echinodermata", "Bryozoa", "Brachiopoda", "Chaetognatha", "Ctenophora",
                 "Hemichordata", "Sipuncula", "Phoronida", "Kinorhyncha", "Priapulida", "Entoprocta", "Echiura"}


def limpia(d, src):
    d = d[~d.status.isin(["absent", "not_detected"])]; anota("sin ausencias", src, len(d))
    d = d[~d.basis.isin(["FOSSIL_SPECIMEN", "FOSSILSPECIMEN", "LIVING_SPECIMEN", "LIVINGSPECIMEN"])]
    anota("sin fósiles ni vivos", src, len(d))
    d = d[d.year.between(1800, 2026)]; anota("con año 1800–2026", src, len(d))
    # pruebas equivalentes a las de CoordinateCleaner (Zizka et al. 2019)
    d = d[d.lat.notna() & d.lon.notna() & ~((d.lat == 0) | (d.lon == 0)) & (d.lat != d.lon)]
    anota("coordenadas válidas", src, len(d))
    d = d[~((d.lat % 1 == 0) & (d.lon % 1 == 0))]; anota("sin coordenadas en grados enteros", src, len(d))
    d = d[~(d.unc > 20000)]; anota("incertidumbre ≤20 km o sin dato", src, len(d))
    return d


o = limpia(o, "OBIS"); g = limpia(g, "GBIF")
g = g[g.genus.isin(generos_marinos) | g.phylum.isin(filos_marinos)]
anota("taxón marino (género en OBIS o filo marino)", "GBIF", len(g))

# ----------------------------------------------------------------- 3. celdas de estudio
# Celda de 0.1° que toca la ZEE y (contiene costa o algún píxel de 0.05° con profundidad mínima ≥ −200 m)
bx = xr.open_dataset(DESCARGAS / "biooracle" / "bathy3.nc").isel(time=0)
somero = np.fmax(bx.bathymetry_min.values, bx.bathymetry_max.values)   # parte más somera de cada píxel
prof_media = bx.bathymetry_mean.values
tierra = np.isnan(prof_media)                                          # tierra = sin batimetría
LA, LO = np.meshgrid(bx.latitude.values, bx.longitude.values, indexing="ij")
px = pd.DataFrame({"ri": np.floor((LA.ravel() - LAT0) / 0.1).astype(int), "ci": np.floor((LO.ravel() - LON0) / 0.1).astype(int),
                   "land": tierra.ravel(), "shallow": somero.ravel(), "depth": prof_media.ravel()})
px = px[px.ri.between(0, NLAT - 1) & px.ci.between(0, NLON - 1)]
cells = px.groupby(["ri", "ci"]).agg(land_px=("land", "sum"), ocean_px=("depth", "count"),
                                      shallowest=("shallow", "max"), depth_mean=("depth", "mean")).reset_index()
cells = cells[cells.ocean_px > 0]
cells["lat"] = LAT0 + 0.1 * cells.ri + 0.05; cells["lon"] = LON0 + 0.1 * cells.ci + 0.05
zee = gpd.read_file(DESCARGAS / "eez_mex.gpkg").geometry.iloc[0]; pz = shapely.prepared.prep(zee)
cells["in_eez"] = [pz.intersects(box(x - .05, y - .05, x + .05, y + .05)) for x, y in zip(cells.lon, cells.lat)]
cells["costa"] = cells.land_px > 0
cells = cells[cells.in_eez & (cells.costa | (cells.shallowest >= -200))].copy()
cells["region"] = region_de(cells.lat, cells.lon)
cells["cell"] = cells.ri * 1000 + cells.ci

# ----------------------------------------------------------------- 4. islas
lab, nl = ndimage.label(tierra)
tam = ndimage.sum(tierra, lab, range(1, nl + 1))
continentes = np.where(tam > 20000)[0] + 1          # componentes de tierra grandes = continente
continente = np.isin(lab, continentes)
cells["d_costa_km"] = dist_km(cells.lat, cells.lon, LA[tierra], LO[tierra])
cells["d_continente_km"] = dist_km(cells.lat, cells.lon, LA[continente], LO[continente])
from scipy.spatial import cKDTree
from config import xyz
_, idx = cKDTree(xyz(LA[tierra], LO[tierra])).query(xyz(cells.lat, cells.lon))
cells["comp"] = lab[tierra][idx]                     # componente de tierra más cercano
islas_ids = np.setdiff1d(np.unique(cells.comp), continentes)
mtree = cKDTree(xyz(LA[continente], LO[continente]))
d_isla = {}
for c in islas_ids:
    m = lab == c
    d, _ = mtree.query(xyz(LA[m], LO[m]))
    d_isla[c] = float((2 * 6371 * np.arcsin(np.clip(d / 2, 0, 1))).min())
cells["isla_d_cont"] = cells.comp.map(d_isla)
cells["isla"] = cells.comp.isin(islas_ids) & (cells.d_costa_km <= 30)
# isla oceánica: isla a más de 50 km del continente, bancos arrecifales alejados de la costa,
# o celdas a ≤15 km de las islas y bancos listados (algunas islas pequeñas no aparecen como tierra a 0.05°)
bancos = {"Arrecife Alacranes": (22.3, 22.65, -89.85, -89.5), "Cayos Arcas": (20.1, 20.3, -91.95, -91.9),
          "Arrecifes Triángulos": (20.85, 21.05, -92.35, -92.15), "Cayo Arenas": (22.05, 22.2, -91.45, -91.35),
          "Banco Chinchorro": (18.3, 18.85, -87.5, -87.2)}
en_banco = np.zeros(len(cells), bool)
for a0, a1, o0, o1 in bancos.values():
    en_banco |= (cells.lat.between(a0, a1) & cells.lon.between(o0, o1)).values
puntos = {"Isla Socorro": (18.79, -110.97), "Isla San Benedicto": (19.31, -110.81), "Isla Clarión": (18.36, -114.73),
          "Roca Partida": (18.99, -112.07), "Isla Guadalupe": (29.03, -118.28), "Rocas Alijos": (24.96, -115.75),
          "Islas Marías": (21.6, -106.5), "Arrecife Alacranes": (22.48, -89.68), "Banco Chinchorro": (18.58, -87.33)}
cerca = np.zeros(len(cells), bool)
for la, lo in puntos.values():
    cerca |= dist_km(cells.lat, cells.lon, [la], [lo]) <= 15
cells["isla_oceanica"] = (cells.isla & (cells.isla_d_cont > 50)) | en_banco | cerca
print("celdas:", cells.region.value_counts().to_dict(), "| islas oceánicas:", int(cells.isla_oceanica.sum()))

# ----------------------------------------------------------------- 5. asignar a celdas y fusionar sin duplicados
cellset = set(cells.cell)
def asigna(d):
    d = d.copy(); d["cell"] = celda_de(d.lat, d.lon); return d[d.cell.isin(cellset)]
o = asigna(o); anota("en celdas de estudio de la ZEE", "OBIS", len(o))
g = asigna(g); anota("en celdas de estudio de la ZEE", "GBIF", len(g))
a = pd.concat([o, g], ignore_index=True); del o, g
a["dkey"] = (a.name.str.lower().str.strip() + "|" + a.lat.round(2).astype(str) + "|" + a.lon.round(2).astype(str)
             + "|" + a.date.fillna(a.year.astype(int).astype(str)))
a = a[~a.duplicated("dkey", keep="first")].drop(columns=["dkey"])   # OBIS va primero: se conserva su copia
anota("fusión sin duplicados (nombre, coord. 0.01°, fecha)", "ALL", len(a))
a = a.merge(cells[["cell", "region", "isla", "isla_oceanica"]], on="cell")
a["year"] = a.year.astype(int)

# ----------------------------------------------------------------- 6. publicador
op = pd.read_csv(DESCARGAS / "obis_dataset_publisher.csv")
a.loc[a.src == "OBIS", "pub_country"] = a.loc[a.src == "OBIS", "dataset"].map(op.set_index("dataset_id").pub_country)
a["pub_country"] = a.pub_country.replace({"None": None, "nan": None})
inat = INAT_KEYS | set(op[op.title.fillna("").str.contains("iNaturalist|Naturalista", case=False)].dataset_id)
a["pub_grp"] = np.where(a.dataset.isin(inat), "Ciencia ciudadana (iNaturalist)",
                        np.where(a.pub_country == "MX", "México",
                                 np.where(a.pub_country.isna(), "Sin dato", "Extranjero")))
a["ev"] = a.date.fillna(a.year.astype(str)) + "|" + a.lat.round(3).astype(str) + "|" + a.lon.round(3).astype(str)
a["q5"] = a.year // 5 * 5; a["decada"] = a.year // 10 * 10
for c in a.columns:
    if a[c].dtype == object:
        a[c] = a[c].astype(str).replace({"nan": None, "None": None})
a.to_parquet(INTERMEDIOS / "occ_clean.parquet")
pd.DataFrame(log, columns=["paso", "fuente", "registros"]).to_csv(RESULTADOS / "limpieza_registros.csv", index=False)
a[a.src == "GBIF"].dataset.value_counts().rename_axis("datasetKey").reset_index(name="records") \
    .to_csv(RESULTADOS / "gbif_datasetkeys_usados.csv", index=False)

# ----------------------------------------------------------------- 7. respuesta por celda y predictores básicos
resp = a.groupby("cell").agg(records=("rid", "size"), events=("ev", "nunique"), species=("species", "nunique")).reset_index()
P = cells.merge(resp, on="cell", how="left").fillna({"records": 0, "events": 0, "species": 0})
inst = pd.read_csv(PROPIOS / "instituciones_marinas.csv"); puertos = pd.read_csv(PROPIOS / "puertos.csv")
ciudades = pd.read_csv(PROPIOS / "ciudades_100k.csv")
mx = inst[inst.tipo != "Extranjera cercana"]
P["d_inst_mx_km"] = dist_km(P.lat, P.lon, mx.lat, mx.lon)
P["d_inst_any_km"] = dist_km(P.lat, P.lon, inst.lat, inst.lon)
P["d_puerto_km"] = dist_km(P.lat, P.lon, puertos.lat, puertos.lon)
P["d_ciudad100k_km"] = dist_km(P.lat, P.lon, ciudades.latitude, ciudades.longitude)


def a_celda(ds, var):
    x = ds[var].mean("time") if "time" in ds[var].dims else ds[var]
    d = x.to_dataframe(name="v").reset_index()
    d["cell"] = celda_de(d.latitude, d.longitude)
    return d.groupby("cell").v.mean()


for f, vs in {"sst_surf": ["thetao_mean", "thetao_range"], "temp_bottom": ["thetao_mean", "thetao_range"],
              "chl_surf": ["chl_mean", "chl_range"], "terrain": ["slope"]}.items():
    ds = xr.open_dataset(DESCARGAS / "biooracle" / f"{f}.nc")
    for v in vs:
        P[f"{f}_{v}"] = P.cell.map(a_celda(ds, v))
P.to_parquet(INTERMEDIOS / "cells_base.parquet")
print("registros finales:", len(a))
print(P.groupby("region").agg(celdas=("cell", "size"), registros=("records", "sum"), especies_med=("species", "median")))
