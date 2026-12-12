"""03. Predictores de dinero/acceso y de hábitat, y tabla para los modelos.

Entradas: data/intermedios (de 02) y las capas de data/externos (ver README):
  pozos/pozos_*.geojson                 pozos de la CNH (capa Pozos 2024, SEMARNAT)
  anp/ANP.gpkg                          áreas naturales protegidas federales (CONANP)
  habitats/PastosMexico.gpkg            pastos marinos
  habitats/Reef_Mexico.gpkg             arrecifes de coral (polígonos)
  habitats/mx_man25cw.shp               manglares de México 2025 (CONABIO 2026)
  snib/SNIB-<proyecto>-CSV-Original.csv las cinco bases de coral del SNIB-CONABIO
  denue/*.zip                           DENUE de INEGI, sectores 71 y 72
Salidas:
  data/intermedios/cells_predictores.parquet, data/intermedios/model_data.parquet
  resultados/celdas_respuesta_predictores.csv
  resultados/bases_coral_SNIB_resumen.csv, resultados/celdas_coral_pacifico_SNIB.csv
"""
import sys, zipfile, glob
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (EXTERNOS, INTERMEDIOS, RESULTADOS, PACIFICO, SNIB, SNIB_KEYS, FAMILIAS_HERMATIPICAS,
                    ALBERS_MX, celda_de, dist_km, xyz, cuerda)

P = pd.read_parquet(INTERMEDIOS / "cells_base.parquet")
a = pd.read_parquet(INTERMEDIOS / "occ_clean.parquet", columns=["dataset", "cell", "ev", "species", "pub_grp"])
cuadros = lambda crs: gpd.GeoDataFrame(P[["cell"]].copy(), geometry=[box(x - .05, y - .05, x + .05, y + .05)
                                       for x, y in zip(P.lon, P.lat)], crs=4326).to_crs(crs)
centros = lambda crs: gpd.GeoSeries(gpd.points_from_xy(P.lon, P.lat), crs=4326).to_crs(crs)

# ----------------------------------------------------------------- 1. pozos petroleros
w = pd.concat([gpd.read_file(f) for f in sorted((EXTERNOS / "pozos").glob("*.geojson"))], ignore_index=True)
w["lat"] = w.geometry.y; w["lon"] = w.geometry.x
w["anio"] = pd.to_numeric(w.fecha_inic.astype(str).str.strip().str[-4:], errors="coerce")
w["marino"] = w.pozos.isin(["Zona Aguas Someras", "Zona Aguas Profundas"])
w["cell"] = celda_de(w.lat, w.lon)
wc = w.groupby("cell").agg(pozos_n=("pozo", "size"), pozos_marinos_n=("marino", "sum"), pozo_primer_anio=("anio", "min")).reset_index()
P = P.merge(wc, on="cell", how="left")
P[["pozos_n", "pozos_marinos_n"]] = P[["pozos_n", "pozos_marinos_n"]].fillna(0)
P["d_pozo_km"] = dist_km(P.lat, P.lon, w.lat, w.lon)
P["d_pozo_marino_km"] = dist_km(P.lat, P.lon, w[w.marino].lat, w[w.marino].lon)
print("pozos:", len(w))

# ----------------------------------------------------------------- 2. áreas naturales protegidas
anp = gpd.read_file(EXTERNOS / "anp" / "ANP.gpkg").set_crs(4326, allow_override=True)
anp["decreto"] = pd.to_datetime(anp.PRIM_DEC, errors="coerce").dt.year
anp["marina"] = anp.S_MARINA.fillna(0) > 0
cg = cuadros(4326)
inter = gpd.overlay(cg, anp[["NOMBRE", "CAT_MANEJO", "decreto", "marina", "geometry"]], how="intersection", keep_geom_type=True)
inter["a"] = inter.to_crs(6372).area
area_celda = cg.to_crs(6372).set_index(cg.cell).area
P["anp_frac"] = P.cell.map(inter.groupby("cell").a.sum() / area_celda).fillna(0).clip(upper=1)
ia = inter.groupby("cell").agg(anp_decreto_min=("decreto", "min"),
                               anp_nombre=("NOMBRE", lambda s: "; ".join(sorted(set(s))))).reset_index()
P = P.merge(ia, on="cell", how="left")
P["anp"] = P.anp_frac > 0
P["anp_marina_frac"] = P.cell.map(inter[inter.marina].groupby("cell").a.sum() / area_celda).fillna(0).clip(upper=1)
P["d_anp_marina_km"] = centros(6372).distance(anp[anp.marina].to_crs(6372).union_all()).values / 1000

# ----------------------------------------------------------------- 3. hábitats: pastos y arrecifes (EPSG:6372)
cg = cuadros(6372); cg["area"] = cg.area
for k, f in {"pastos": "PastosMexico.gpkg", "arrecife": "Reef_Mexico.gpkg"}.items():
    h = gpd.read_file(EXTERNOS / "habitats" / f).to_crs(6372)[["geometry"]]
    h["geometry"] = h.geometry.buffer(0)
    it = gpd.overlay(cg[["cell", "geometry"]], h, how="intersection", keep_geom_type=True)
    it["a"] = it.area
    P[f"{k}_frac"] = P.cell.map(it.groupby("cell").a.sum() / cg.set_index("cell").area).fillna(0).clip(upper=1)
    P[f"d_{k}_km"] = centros(6372).distance(h.union_all()).values / 1000

# ----------------------------------------------------------------- 4. manglar 2025 (CONABIO 2026), Albers de igual área
cg = cuadros(ALBERS_MX)
mg = gpd.read_file(EXTERNOS / "habitats" / "mx_man25cw.shp")[["geometry"]].to_crs(ALBERS_MX)
mg["geometry"] = mg.geometry.buffer(0)
ov = gpd.overlay(cg, mg, how="intersection", keep_geom_type=True)
ha = ov.assign(a=ov.area).groupby("cell").a.sum()
P["manglar_frac"] = P.cell.map(ha).fillna(0).values / cg.area.values
P["manglar_ha"] = P.cell.map(ha).fillna(0).values / 1e4
cen = gpd.GeoDataFrame(P[["cell"]], geometry=centros(ALBERS_MX).values, crs=ALBERS_MX)
P["d_manglar_km"] = P.cell.map(gpd.sjoin_nearest(cen, mg, distance_col="d").groupby("cell").d.min()).values / 1000
print("celdas con manglar:", int((P.manglar_frac > 0).sum()))

# ----------------------------------------------------------------- 5. corales del SNIB (localidades de corales hermatípicos)
def lee(f):
    for enc in ["utf-8", "latin-1"]:
        try:
            return pd.read_csv(f, encoding=enc, low_memory=False)
        except Exception:
            pass

dec = lambda x: x.astype(str).str.split(".").str[1].fillna("").str.len()
celdas_coral, filas = set(), []
for proy, key in SNIB.items():
    d = lee(EXTERNOS / "snib" / f"SNIB-{proy}-CSV-Original.csv")
    d = d[d.family.isin(FAMILIAS_HERMATIPICAS)].copy()
    d["lat"] = pd.to_numeric(d.decimalLatitude, errors="coerce"); d["lon"] = pd.to_numeric(d.decimalLongitude, errors="coerce")
    # solo coordenadas con al menos dos decimales y no en grados enteros
    d = d[d.lat.notna() & (dec(d.decimalLatitude) >= 2) & (dec(d.decimalLongitude) >= 2) & ~((d.lat % 1 == 0) | (d.lon % 1 == 0))]
    cs = set(celda_de(d.lat, d.lon)) & set(P.cell); celdas_coral |= cs
    filas.append({"base": proy, "registros_hermatipicos": len(d), "localidades": d.groupby(["lat", "lon"]).ngroups,
                  "celdas": len(cs), "registros_en_base_limpia": int((a.dataset == key).sum())})
pd.DataFrame(filas).to_csv(RESULTADOS / "bases_coral_SNIB_resumen.csv", index=False)
pd.DataFrame({"cell": sorted(celdas_coral)}).merge(P[["cell", "lat", "lon"]], on="cell") \
    .to_csv(RESULTADOS / "celdas_coral_pacifico_SNIB.csv", index=False)
P["coral_snib"] = P.cell.isin(celdas_coral)
print("celdas con coral del SNIB:", len(celdas_coral))

# ----------------------------------------------------------------- 6. turismo: DENUE (INEGI)
cols = ["CLEE", "NOM_ESTAB", "RAZ_SOCIAL", "CODIGO_ACT", "NOMBRE_ACT", "PER_OCU", "ENTIDAD", "MUNICIPIO", "LATITUD", "LONGITUD"]
partes = []
for z in sorted((EXTERNOS / "denue").glob("*.zip")):
    with zipfile.ZipFile(z) as zz:
        for n in zz.namelist():
            if n.lower().endswith(".csv") and "diccionario" not in n.lower():
                with zz.open(n) as fh:
                    partes.append(pd.read_csv(fh, encoding="latin-1", usecols=cols, dtype={"CODIGO_ACT": str}, low_memory=False))
den = pd.concat(partes, ignore_index=True)
hot = den[den.CODIGO_ACT.str.startswith("7211")].copy()                   # alojamiento temporal
txt = (den.NOM_ESTAB.fillna("") + " " + den.RAZ_SOCIAL.fillna("")).str.upper()
pat = r"\bBUCEO\b|\bBUCEOS\b|\bDIVE\b|\bDIVERS?\b(?!SI)|DIVING|SNORKEL|SCUBA|\bPADI\b"
buc = den[txt.str.contains(pat, regex=True) & ~txt.str.contains("DIVERSION|DIVERTI|DIVERSI")].copy()
for d in (hot, buc):
    d["lat"] = pd.to_numeric(d.LATITUD, errors="coerce"); d["lon"] = pd.to_numeric(d.LONGITUD, errors="coerce")
hot = hot.dropna(subset=["lat", "lon"]); buc = buc.dropna(subset=["lat", "lon"])
tc = xyz(P.lat, P.lon); th = cKDTree(xyz(hot.lat, hot.lon)); tb = cKDTree(xyz(buc.lat, buc.lon))
P["hoteles_10km"] = [len(x) for x in th.query_ball_point(tc, cuerda(10))]
P["buceo_20km"] = [len(x) for x in tb.query_ball_point(tc, cuerda(20))]
P["d_hotel_km"] = 2 * 6371 * np.arcsin(np.clip(th.query(tc)[0] / 2, 0, 1))
P["d_buceo_km"] = 2 * 6371 * np.arcsin(np.clip(tb.query(tc)[0] / 2, 0, 1))
print("alojamientos:", len(hot), "| operadores de buceo:", len(buc))

# ----------------------------------------------------------------- 7. publicador dominante por celda
g = a[a.pub_grp != "Sin dato"].groupby(["cell", "pub_grp"]).size().unstack(fill_value=0)
sh = g.div(g.sum(axis=1), axis=0)
P["publicador_dominante"] = P.cell.map(sh.idxmax(axis=1))
P["fraccion_publicador_dominante"] = P.cell.map(sh.max(axis=1))

P.to_parquet(INTERMEDIOS / "cells_predictores.parquet")
P.drop(columns=["in_eez", "comp"], errors="ignore").to_csv(RESULTADOS / "celdas_respuesta_predictores.csv", index=False)

# ----------------------------------------------------------------- 8. tabla para los modelos
# La respuesta excluye los registros de las cinco bases del SNIB (sus localidades son el predictor de coral)
b = a[~a.dataset.isin(SNIB_KEYS)]
D = P.copy()
D["records"] = D.cell.map(b.groupby("cell").size()).fillna(0)
D["events"] = D.cell.map(b.groupby("cell").ev.nunique()).fillna(0)
D["species"] = D.cell.map(b.dropna(subset=["species"]).groupby("cell").species.nunique()).fillna(0)
D["l_inst"] = np.log1p(D.d_inst_mx_km); D["l_puerto"] = np.log1p(D.d_puerto_km); D["l_ciudad"] = np.log1p(D.d_ciudad100k_km)
D["l_costa"] = np.log1p(D.d_costa_km); D["l_pozo"] = np.log1p(D.d_pozo_marino_km); D["l_npozos"] = np.log1p(D.pozos_n)
D["l_hot"] = np.log1p(D.hoteles_10km); D["l_buc"] = np.log1p(D.d_buceo_km)
D["l_chl"] = np.log(D.chl_surf_chl_mean); D["l_prof"] = np.log1p(-D.depth_mean.clip(upper=0))
# ANP entra al modelo como presencia en la celda (1 si la celda toca un ANP federal); anp_frac guarda la fracción
D["isla"] = D.isla_oceanica.astype(int); D["anpf"] = D.anp.astype(int)
D["pastos"] = (D.pastos_frac > 0).astype(int); D["manglar"] = (D.manglar_frac > 0).astype(int)
D["arrecife"] = ((D.arrecife_frac > 0) | D.coral_snib).astype(int)
D = D.dropna(subset=["sst_surf_thetao_mean", "l_chl"])
D.to_parquet(INTERMEDIOS / "model_data.parquet")
print("celdas para modelos:", len(D), "| registros SNIB quitados de la respuesta:", int(a.dataset.isin(SNIB_KEYS).sum()))
