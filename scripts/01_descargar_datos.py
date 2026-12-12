"""01. Descarga de datos públicos.

- ZEE de México (Marine Regions, MRGID 8429).
- Ocurrencias de OBIS (API v3, areaid 146) y metadatos de sus conjuntos de datos.
- Ocurrencias de GBIF dentro de la ZEE (búsqueda por predicado en mosaicos de 1°),
  Animalia sin Aves (212) ni Insecta (216), con coordenadas y sin problemas geoespaciales.
- País del publicador de cada conjunto de OBIS (vía su conjunto espejo en GBIF o el nodo OBIS).
- Capas de Bio-ORACLE v3 (ERDDAP).

Se puede interrumpir y volver a correr: lo ya descargado no se repite.
La descarga completa tarda varias horas (sobre todo GBIF) y ocupa unos 2 GB.
Los conteos cambian con el tiempo: OBIS y GBIF se actualizan continuamente.
Datos del artículo: descargados el 7 de diciembre de 2026.
"""
import sys, json, os, re, time, threading
import concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd, requests, shapely, geopandas as gpd
from shapely import wkt
from shapely.geometry import box
from shapely.geometry.polygon import orient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DESCARGAS, RESULTADOS, OBIS_AREAID, MRGID_ZEE

D = DESCARGAS


def get_json(url, params=None, tries=5, timeout=300):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout)
            r.raise_for_status()
            return r.json()
        except Exception as e:
            print("reintento", k + 1, e)
            time.sleep(10 * (k + 1))
    raise RuntimeError(f"falló {url}")


# ----------------------------------------------------------------- 1. ZEE
def descargar_zee():
    f = D / "eez_mex.gpkg"
    if f.exists():
        return gpd.read_file(f).geometry.iloc[0]
    j = get_json(f"https://www.marineregions.org/rest/getGazetteerGeometries.jsonld/{MRGID_ZEE}/")
    w = re.sub(r"^<[^>]+>\s*", "", j["mr:hasGeometry"][0]["gsp:asWKT"])
    geom = wkt.loads(w)
    gpd.GeoDataFrame({"mrgid": [MRGID_ZEE], "name": ["Mexican EEZ"]}, geometry=[geom], crs=4326).to_file(f)
    return geom


# ----------------------------------------------------------------- 2. OBIS
OBIS_CAMPOS = ["id", "scientificName", "aphiaID", "kingdom", "phylum", "class", "order", "family", "genus",
               "species", "taxonRank", "decimalLongitude", "decimalLatitude", "eventDate", "date_year", "depth",
               "minimumDepthInMeters", "maximumDepthInMeters", "bathymetry", "shoredistance", "sst",
               "basisOfRecord", "dataset_id", "institutionCode", "ownerInstitutionCode", "datasetName",
               "recordedBy", "country", "flags", "absence", "dropped", "occurrenceStatus", "individualCount",
               "coordinateUncertaintyInMeters"]


def descargar_obis():
    out = D / "obis_mex_eez_raw.parquet"
    if out.exists():
        return
    P = D / "obis"; estado = P / "estado.json"
    after, n, page = None, 0, 0
    if estado.exists():
        st = json.load(open(estado)); after, n, page = st["after"], st["n"], st["page"]
    while True:
        p = {"areaid": OBIS_AREAID, "size": 10000, "fields": ",".join(OBIS_CAMPOS)}
        if after:
            p["after"] = after
        res = get_json("https://api.obis.org/v3/occurrence", p)["results"]
        if not res:
            break
        df = pd.DataFrame(res)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        df.to_parquet(P / f"page_{page:04d}.parquet")
        page += 1; n += len(df); after = res[-1]["id"]
        json.dump({"after": after, "n": n, "page": page}, open(estado, "w"))
        if page % 10 == 0:
            print("OBIS páginas", page, "registros", n, flush=True)
        if len(res) < 10000:
            break
    ob = pd.concat([pd.read_parquet(f) for f in sorted(P.glob("page_*.parquet"))], ignore_index=True)
    ob.to_parquet(out)
    print("OBIS:", len(ob), "registros")


def descargar_obis_datasets():
    f = D / "obis_datasets_mex.json"
    if not f.exists():
        out, skip = [], 0
        while True:
            res = get_json("https://api.obis.org/v3/dataset", {"areaid": OBIS_AREAID, "size": 200, "skip": skip})["results"]
            out += res
            if len(res) < 200:
                break
            skip += 200
        json.dump(out, open(f, "w"))
    out = json.load(open(f))
    rows = []
    for d in out:
        inst = d.get("institutes") or []
        rows.append({"dataset_id": d["id"], "title": d.get("title"), "url": d.get("url"),
                     "records_total": (d.get("statistics") or {}).get("Occurrence"),
                     "institutes": "; ".join(i.get("name", "") for i in inst),
                     "inst_countries": "; ".join(sorted(set(str(i.get("country")) for i in inst if i.get("country")))),
                     "node": "; ".join(n.get("name", "") for n in (d.get("nodes") or [])),
                     "published": d.get("published"), "doi": d.get("doi")})
    pd.DataFrame(rows).to_csv(D / "obis_datasets_mex.csv", index=False)
    return out


def pais_publicador_obis(meta):
    """País del publicador de cada conjunto de OBIS: el de su organización en GBIF si tiene
    conjunto espejo; si no, el del nodo OBIS que lo publica."""
    f = D / "obis_dataset_publisher.csv"
    if f.exists():
        return
    def gbif_country(uuid):
        try:
            d = get_json(f"https://api.gbif.org/v1/dataset/{uuid}", timeout=60, tries=3)
            org = get_json(f"https://api.gbif.org/v1/organization/{d['publishingOrganizationKey']}", timeout=60, tries=3)
            return org.get("country"), org.get("title")
        except Exception:
            return None, None
    ids = [(d["id"], d.get("gbif_uuid")) for d in meta if d.get("gbif_uuid")]
    with cf.ThreadPoolExecutor(8) as ex:
        res = list(ex.map(lambda t: gbif_country(t[1]), ids))
    pub = {k: r for (k, _), r in zip(ids, res)}
    node_country = {"OBIS USA": "US", "OBIS UK": "GB", "OBIS Canada": "CA", "OBIS Japan": "JP", "OBIS Belgium": "BE",
                    "OBIS Germany": "DE", "OBIS France": "FR", "OBIS Spain": "ES", "OBIS Australia": "AU", "OBIS Brazil": "BR"}
    rows = []
    for d in meta:
        c, org = pub.get(d["id"], (None, None))
        nodes = [n["name"] for n in (d.get("nodes") or [])]
        src = "GBIF publisher"
        if not c:
            c = next((node_country[n] for n in nodes if n in node_country), None)
            src = "OBIS node" if c else "sin dato"
        rows.append({"dataset_id": d["id"], "title": d.get("title"), "pub_country": c, "publisher": org,
                     "country_source": src, "nodes": "; ".join(nodes)})
    pd.DataFrame(rows).to_csv(f, index=False)


# ----------------------------------------------------------------- 3. GBIF
GBIF_CAMPOS = ["key", "datasetKey", "publishingOrgKey", "publishingCountry", "institutionCode", "collectionCode",
               "basisOfRecord", "occurrenceStatus", "scientificName", "acceptedScientificName", "taxonKey",
               "acceptedTaxonKey", "taxonRank", "kingdom", "phylum", "class", "order", "family", "genus", "species",
               "decimalLatitude", "decimalLongitude", "coordinateUncertaintyInMeters", "year", "eventDate", "depth",
               "elevation", "countryCode", "individualCount", "establishmentMeans", "issues", "recordedBy",
               "protocol", "lastInterpreted"]


def mosaicos_zee(geom):
    """Corta la ZEE (con un margen de 0.02°, ~2 km) en mosaicos de 1° para no exceder el tamaño de consulta."""
    gb = shapely.make_valid(geom.buffer(0.02))
    piezas = []
    for x in np.arange(-123, -84, 1.0):
        for y in np.arange(11, 33, 1.0):
            b = box(x, y, x + 1, y + 1)
            if not gb.intersects(b):
                continue
            it = shapely.make_valid(gb.intersection(b).simplify(0.005))
            for g in getattr(it, "geoms", [it]):
                if g.geom_type != "Polygon" or g.area < 1e-5:
                    continue
                g = orient(shapely.Polygon(g.exterior), 1.0)
                piezas.append({"x": x, "y": y, "wkt": shapely.wkt.dumps(g, rounding_precision=3), "full": g.area > 0.999})
    return piezas


def conteo_gbif(p, **kw):
    q = {"geometry": p["wkt"], "hasCoordinate": "true", "hasGeospatialIssue": "false", "limit": 0}
    q.update(kw)
    try:
        return get_json("https://api.gbif.org/v1/occurrence/search", q, tries=3, timeout=120)["count"]
    except Exception:
        return -1


def predicado(w, yr=None):
    ps = [{"type": "within", "geometry": w}, {"type": "equals", "key": "TAXON_KEY", "value": "1"},
          {"type": "not", "predicate": {"type": "in", "key": "TAXON_KEY", "values": ["212", "216"]}},
          {"type": "equals", "key": "HAS_COORDINATE", "value": "true"},
          {"type": "equals", "key": "HAS_GEOSPATIAL_ISSUE", "value": "false"}]
    if yr is not None:
        if yr[0] is None:
            ps.append({"type": "not", "predicate": {"type": "isNotNull", "parameter": "YEAR"}})
        else:
            ps.append({"type": "and", "predicates": [{"type": "greaterThanOrEquals", "key": "YEAR", "value": str(yr[0])},
                                                     {"type": "lessThan", "key": "YEAR", "value": str(yr[1])}]})
    return {"type": "and", "predicates": ps}


def post(pred, off, lim):
    for k in range(6):
        try:
            r = requests.post("https://api.gbif.org/v1/occurrence/search/predicate",
                              json={"predicate": pred, "limit": lim, "offset": off}, timeout=180)
            if r.status_code in (200, 201):
                return r.json()
        except Exception:
            pass
        time.sleep(5 * (k + 1))
    raise RuntimeError("GBIF no respondió")


def descargar_gbif(geom):
    out = D / "gbif_mex_eez_raw.parquet"
    if out.exists():
        return
    G = D / "gbif"; ft = D / "gbif_tiles_counts.csv"
    if not ft.exists():
        piezas = mosaicos_zee(geom)
        with cf.ThreadPoolExecutor(8) as ex:
            n = list(ex.map(lambda p: conteo_gbif(p, kingdomKey=1), piezas))
            aves = list(ex.map(lambda p: conteo_gbif(p, taxonKey=212), piezas))
            ins = list(ex.map(lambda p: conteo_gbif(p, taxonKey=216), piezas))
        for p, a, b, c in zip(piezas, n, aves, ins):
            p["n"], p["aves"], p["ins"] = a, b, c
        pd.DataFrame(piezas).to_csv(ft, index=False)
    t = pd.read_csv(ft); t["rest"] = t.n - t.aves - t.ins
    t = t[t.rest > 0].reset_index(drop=True)
    # GBIF no pagina más allá de 100 000 registros: los mosaicos grandes se parten por año
    cortes = [None, 1900, 1950, 1970, 1980, 1990, 1995, 2000, 2005, 2008, 2010, 2012, 2014, 2016, 2018, 2019,
              2020, 2021, 2022, 2023, 2024, 2025, 2026, 2030]
    trabajos = []
    for i, row in t.iterrows():
        if row.rest <= 99000:
            trabajos.append((f"t{i:03d}", predicado(row.wkt)))
        else:
            trabajos.append((f"t{i:03d}_noyr", predicado(row.wkt, (None, None))))
            for a, b in zip([1500] + cortes[1:-1], cortes[1:]):
                trabajos.append((f"t{i:03d}_{a}", predicado(row.wkt, (a, b))))

    def correr(job):
        nombre, pred = job
        f = G / f"{nombre}.parquet"
        if f.exists():
            return
        n = post(pred, 0, 0)["count"]
        if n > 100000:
            print("DEMASIADO GRANDE", nombre, n); return
        rows, off = [], 0
        while off < n:
            res = post(pred, off, 300)["results"]
            if not res:
                break
            rows += [{c: (json.dumps(o.get(c)) if isinstance(o.get(c), (list, dict)) else o.get(c)) for c in GBIF_CAMPOS} for o in res]
            off += 300
        df = pd.DataFrame(rows, columns=GBIF_CAMPOS)
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)
        df.to_parquet(f)

    print("GBIF: consultas", len(trabajos), flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        for k, _ in enumerate(ex.map(correr, trabajos), 1):
            if k % 50 == 0:
                print("  ", k, "de", len(trabajos), flush=True)
    gb = pd.concat([pd.read_parquet(f) for f in sorted(G.glob("t*.parquet"))], ignore_index=True).drop_duplicates("key")
    gb.to_parquet(out)
    print("GBIF:", len(gb), "registros")


# ----------------------------------------------------------------- 4. Bio-ORACLE v3
def descargar_biooracle():
    B = D / "biooracle"
    sub = "[(11.5):(33.0)][(-123.0):(-84.0)]"
    capas = {"sst_surf": ("thetao_baseline_2000_2019_depthsurf", ["thetao_mean", "thetao_range"]),
             "temp_bottom": ("thetao_baseline_2000_2019_depthmax", ["thetao_mean", "thetao_range"]),
             "chl_surf": ("chl_baseline_2000_2018_depthsurf", ["chl_mean", "chl_range"]),
             "terrain": ("terrain_characteristics", ["bathymetry_mean", "slope", "landmass"]),
             "bathy3": ("terrain_characteristics", ["bathymetry_min", "bathymetry_max", "bathymetry_mean"])}
    for nombre, (ds, vs) in capas.items():
        f = B / f"{nombre}.nc"
        if f.exists():
            continue
        t = "[(1970-01-01T00:00:00Z)]" if ds == "terrain_characteristics" else "[0:1:last]"
        q = ",".join(f"{v}{t}{sub}" for v in vs)
        r = requests.get(f"https://erddap.bio-oracle.org/erddap/griddap/{ds}.nc?{q}", timeout=600)
        r.raise_for_status()
        f.write_bytes(r.content)
        print("Bio-ORACLE", nombre, len(r.content) // 1024, "KB")


# ----------------------------------------------------------------- 5. tablas de conjuntos de datos
def tablas_conjuntos():
    ob = pd.read_parquet(D / "obis_mex_eez_raw.parquet", columns=["dataset_id"])
    gb = pd.read_parquet(D / "gbif_mex_eez_raw.parquet", columns=["datasetKey"])
    gb.datasetKey.value_counts().rename_axis("datasetKey").reset_index(name="records") \
        .to_csv(RESULTADOS / "gbif_datasetkeys_counts.csv", index=False)
    meta = pd.read_csv(D / "obis_datasets_mex.csv")[["dataset_id", "title", "url"]]
    ob.dataset_id.value_counts().rename_axis("dataset_id").reset_index(name="records") \
        .merge(meta, on="dataset_id", how="left").to_csv(RESULTADOS / "obis_datasets_counts.csv", index=False)


if __name__ == "__main__":
    geom = descargar_zee()
    descargar_biooracle()
    descargar_obis()
    meta = descargar_obis_datasets()
    pais_publicador_obis(meta)
    descargar_gbif(geom)
    tablas_conjuntos()
    print("Descarga terminada.")
