"""05. Pulsos temporales, publicadores y tablas descriptivas del manuscrito.

Entradas: data/intermedios (de 02–04) y resultados/exceso_registros_vs_ambiente.csv.
Salidas en resultados/:
  registros_anuales_region.csv, puntos_quiebre.csv   serie anual 1950–2024 y quiebres (PELT)
  periodos_quiebre_resumen.csv                      resumen por periodo entre quiebres (Fig. 5)
  publicador_region_decada.csv                      registros por grupo de publicador y década (Fig. 6)
  islas_resumen.csv                                 sistemas de islas oceánicas y bancos
  tabla_habitats.csv                                Tabla 1
  geografia_radio_instituciones.csv                 Tabla 3
  inaturalist_vs_otras_fuentes.csv                  Tabla S2
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, ruptures as rpt
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DESCARGAS, INTERMEDIOS, RESULTADOS, PACIFICO, GOLFO, REGIONES, SNIB_KEYS

a = pd.read_parquet(INTERMEDIOS / "occ_clean.parquet")
P = pd.read_parquet(INTERMEDIOS / "cells_predictores.parquet")

# ----------------------------------------------------------------- 1. serie anual y puntos de quiebre
ann = a.groupby(["region", "year"]).size().unstack(0).reindex(range(1950, 2025)).fillna(0)
ann.to_csv(RESULTADOS / "registros_anuales_region.csv")
quiebres = []
for r in ann.columns:
    y = np.log10(ann[r].values + 1).reshape(-1, 1)
    pen = 2 * np.log(len(y)) * np.var(np.diff(y[:, 0]))       # penalización tipo BIC sobre la varianza del ruido
    for i in rpt.Pelt(model="l2", min_size=4).fit(y).predict(pen=pen)[:-1]:
        quiebres.append({"region": r, "año": int(ann.index[i])})
Q = pd.DataFrame(quiebres); Q.to_csv(RESULTADOS / "puntos_quiebre.csv", index=False)
print("quiebres:", Q.groupby("region").año.apply(list).to_dict())

# ----------------------------------------------------------------- 2. periodos entre quiebres
per = {}
for rg in REGIONES:
    q = sorted(Q[Q.region == rg].año)
    ini = [1950] + q; fin = [x - 1 for x in q] + [2024]
    per[rg] = list(zip(ini, fin))
filas = []; Pp = P[["cell", "ri", "ci", "lat", "lon", "region"]].copy()
for rg, ps in per.items():
    pc = Pp[Pp.region == rg]
    for y0, y1 in ps:
        d = a[(a.region == rg) & a.year.between(y0, y1)]; c = d.groupby("cell").size(); n = y1 - y0 + 1
        filas.append({"region": rg, "periodo": f"{y0}–{y1}", "años": n, "registros": len(d), "registros_por_año": len(d) / n,
                      "celdas_con_registros": int(c.size), "pct_celdas": 100 * c.size / len(pc),
                      "top10pct_celdas_%reg": 100 * c.sort_values(ascending=False).head(int(len(pc) * .1)).sum() / max(len(d), 1),
                      "lat_media_ponderada": float((pc.set_index("cell").lat.reindex(c.index) * c).sum() / c.sum())})
        Pp[f"r_{rg[:3]}_{y0}"] = Pp.cell.map(c / n)
pd.DataFrame(filas).to_csv(RESULTADOS / "periodos_quiebre_resumen.csv", index=False)
Pp.to_parquet(INTERMEDIOS / "cells_periodos.parquet")

# ----------------------------------------------------------------- 3. publicadores por década
a[a.year >= 1950].groupby(["region", "decada", "pub_grp"]).size().unstack(fill_value=0) \
    .to_csv(RESULTADOS / "publicador_region_decada.csv")

# ----------------------------------------------------------------- 4. islas oceánicas y bancos
cajas = {"Revillagigedo": (17.9, 19.6, -115.2, -110.4), "Isla Guadalupe": (28.7, 29.4, -118.6, -118.0),
         "Rocas Alijos": (24.8, 25.1, -115.9, -115.6), "Islas Marías": (21.1, 22.0, -107.0, -106.0),
         "Arrecife Alacranes": (22.3, 22.65, -89.85, -89.5), "Cayos Arcas y Triángulos": (20.1, 21.05, -92.35, -91.85),
         "Cayo Arenas": (22.05, 22.2, -91.45, -91.35), "Banco Chinchorro": (18.3, 18.85, -87.5, -87.2)}
filas = []
for n_, (a0, a1, o0, o1) in cajas.items():
    d = P[P.isla_oceanica & P.lat.between(a0, a1) & P.lon.between(o0, o1)]; rr = a[a.cell.isin(d.cell)]
    filas.append({"sistema": n_, "celdas": len(d), "registros": int(d.records.sum()), "especies": rr.species.nunique(),
                  "registros_por_celda_mediana": float(d.records.median()),
                  "pct_mexico": round(100 * (rr.pub_grp == "México").mean(), 1),
                  "pct_extranjero": round(100 * (rr.pub_grp == "Extranjero").mean(), 1),
                  "pct_inat": round(100 * rr.pub_grp.str.startswith("Ciencia").mean(), 1),
                  "año_mediano": int(rr.year.median())})
pd.DataFrame(filas).to_csv(RESULTADOS / "islas_resumen.csv", index=False)

# ----------------------------------------------------------------- 5. Tabla 1: hábitats
filas = []
def agrega(lbl, m, d, r="records", s="species"):
    filas.append({"Categoría": lbl, "Celdas con": int(m.sum()), "Registros con": d[m][r].median(), "Registros sin": d[~m][r].median(),
                  "Especies con": d[m][s].median(), "Especies sin": d[~m][s].median()})
agrega("Arrecife de coral (capa de polígonos)", P.arrecife_frac > 0, P)
agrega("Manglar", P.manglar_frac > 0, P)
agrega("Pastos marinos", P.pastos_frac > 0, P)
agrega("Dentro de ANP", P.anp.astype(bool), P)
agrega("Isla oceánica", P.isla_oceanica.astype(bool), P)
b = a[~a.dataset.isin(SNIB_KEYS)]
pac = P[P.region == PACIFICO].assign(r2=lambda d: d.cell.map(b.groupby("cell").size()).fillna(0),
                                     s2=lambda d: d.cell.map(b.dropna(subset=["species"]).groupby("cell").species.nunique()).fillna(0))
agrega("Corales del SNIB (Pacífico; sin registros SNIB)", pac.coral_snib.astype(bool), pac, "r2", "s2")
pd.DataFrame(filas).to_csv(RESULTADOS / "tabla_habitats.csv", index=False)

# ----------------------------------------------------------------- 6. Tabla 3: geografía del acceso
X = pd.read_csv(RESULTADOS / "exceso_registros_vs_ambiente.csv")
X["exc_c"] = X.exceso_log - X.groupby("region").exceso_log.transform("median")
P["campeche"] = (P.region == GOLFO) & (P.lat >= 18.5) & P.lon.between(-93.5, -86.8) & (P.shallowest >= -200)
P["prof"] = -P.depth_mean.clip(upper=0)
X = X.merge(P[["cell", "d_inst_mx_km", "campeche"]], on="cell")
def geo(d, x):
    s = d.prof.between(20, 200); xi = x[x.d_inst_mx_km < 20]
    return pd.Series({"celdas": len(d), "% a <20 km de institución": (d.d_inst_mx_km < 20).mean() * 100,
                      "% a <50 km de institución": (d.d_inst_mx_km < 50).mean() * 100,
                      "d_costa mediana km": d.d_costa_km.median(), "d_costa p90 km": d.d_costa_km.quantile(.9),
                      "% a >50 km de costa": (d.d_costa_km > 50).mean() * 100,
                      "% celdas 20–200 m a <20 km de inst.": ((s) & (d.d_inst_mx_km < 20)).sum() / max(1, s.sum()) * 100,
                      "% sin registros": (d.records == 0).mean() * 100,
                      "% sin registros a >50 km costa": (d[d.d_costa_km > 50].records == 0).mean() * 100,
                      "d_inst mediana km": d.d_inst_mx_km.median(),
                      "exceso a <20 km de institución (veces)": 10 ** xi.exc_c.median(), "celdas a <20 km de institución": len(xi)})
pd.concat({PACIFICO: geo(P[P.region == PACIFICO], X[X.region == PACIFICO]),
           GOLFO: geo(P[P.region == GOLFO], X[X.region == GOLFO]),
           "Banco de Campeche y Yucatán": geo(P[P.campeche], X[X.campeche])}, axis=1).round(2) \
    .to_csv(RESULTADOS / "geografia_radio_instituciones.csv")

# ----------------------------------------------------------------- 7. Tabla S2: iNaturalist frente a otras fuentes
bx = xr.open_dataset(DESCARGAS / "biooracle" / "bathy3.nc").isel(time=0)
z = bx.bathymetry_min.values
la, lo = np.meshgrid(bx.latitude.values, bx.longitude.values, indexing="ij"); ok = ~np.isnan(z)
_, ix = cKDTree(np.c_[la[ok], lo[ok]]).query(np.c_[a.lat, a.lon])
a["prof"] = -z[ok][ix]                       # parte más somera del píxel de 0.05° más cercano (aproximación)
a["inat"] = a.pub_grp.eq("Ciencia ciudadana (iNaturalist)")
a["hot"] = a.cell.map(P.set_index("cell").hoteles_10km); a["dbuc"] = a.cell.map(P.set_index("cell").d_buceo_km)
a["g"] = np.select([a.inat, a.year >= 2010], ["iNaturalist", "Otras fuentes 2010–2024"], "Otras fuentes antes de 2010")
s = a[a.year <= 2024]
def resumen(d):
    ph = lambda f: (d.phylum == f).mean() * 100
    return pd.Series({"n": len(d), "%<=20m": (d.prof <= 20).mean() * 100, "%20-200m": d.prof.between(20, 200, inclusive="right").mean() * 100,
                      "%>200m": (d.prof > 200).mean() * 100, "prof_mediana": d.prof.median(),
                      "%celda con hoteles": (d.hot > 0).mean() * 100, "%<20km buceo": (d.dbuc < 20).mean() * 100,
                      "celdas": d.cell.nunique(), "%Chordata": ph("Chordata"), "%Mollusca": ph("Mollusca"),
                      "%Arthropoda": ph("Arthropoda"), "%Annelida": ph("Annelida"), "%Cnidaria": ph("Cnidaria"),
                      "%Echinodermata": ph("Echinodermata"), "especies": d.species.nunique()})
s.groupby("g").apply(resumen).T.round(2).to_csv(RESULTADOS / "inaturalist_vs_otras_fuentes.csv")
print("tablas listas")
