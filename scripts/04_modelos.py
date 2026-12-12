"""04. Modelos binomiales negativos, partición de la devianza, validación por bloques,
efectos parciales y exceso de registros respecto al ambiente.

Entradas: data/intermedios/model_data.parquet y cells_predictores.parquet (de 03).
Salidas en resultados/:
  particion_varianza_completa.csv        partición sin término espacial (con y sin turismo)
  particion_varianza_espacial.csv        partición con 30 mapas de eigenvectores de Moran (número de registros)
  particion_por_variable_respuesta.csv   la misma partición para registros, eventos y especies (Tabla S1)
  moran_residuos.csv                     I de Moran de los residuos con y sin término espacial
  validacion_bloques_espaciales.csv      D² fuera de muestra, validación cruzada por bloques de 2°
  efectos_parciales_curvas.csv           curvas de la Fig. 3
  particion_pacifico_con_corales_SNIB.csv  efecto de agregar los corales del SNIB (Pacífico, sin espacio)
  exceso_registros_vs_ambiente.csv       registros observados frente a lo que predice solo la naturaleza
"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (INTERMEDIOS, RESULTADOS, REGIONES, PACIFICO, GOLFO, BLOQUE_NATURALEZA as NAT,
                    BLOQUE_DINERO as DIN, COSTA, HABITATS, xyz)

warnings.filterwarnings("ignore")
D = pd.read_parquet(INTERMEDIOS / "model_data.parquet")
ESC = lambda hab: [("costa = acceso", NAT + hab, DIN + [COSTA]), ("costa = naturaleza", NAT + hab + [COSTA], DIN)]
habitats = lambda dd: [k for k in HABITATS if dd[k].sum() >= 10]


def ajusta(resp, rhs, dd, fam):
    """GLM binomial negativo con α fijo. Exige un ajuste convergido: prueba IRLS con más
    iteraciones y otros optimizadores; si ninguno converge, devuelve el de menor devianza."""
    mod = smf.glm(f"{resp} ~ {rhs}", dd, family=fam)
    sp = np.zeros(mod.exog.shape[1]); sp[0] = np.log(dd[resp].mean() + 1)
    validos = []
    for kw in [dict(maxiter=1000), dict(start_params=sp, maxiter=1000), dict(method="lbfgs", maxiter=6000, start_params=sp),
               dict(method="bfgs", maxiter=6000, start_params=sp)]:
        try:
            m = mod.fit(**kw)
        except Exception:
            continue
        if not (np.isfinite(m.deviance) and m.deviance <= m.null_deviance * 1.0001):
            continue
        conv = m.converged if kw.get("method") is None else bool((getattr(m, "mle_retvals", None) or {}).get("converged", False))
        if conv:
            return m
        validos.append(m)
    return min(validos, key=lambda m: m.deviance) if validos else None


def d2(m):
    return 1 - m.deviance / m.null_deviance


def alfa(resp, terms, dd, maxiter=800):
    """α de la binomial negativa estimado por máxima verosimilitud en el modelo completo.
    maxiter: 800 en los modelos con término espacial y 500 en los demás, como en el análisis del artículo."""
    return float(smf.negativebinomial(f"{resp} ~ " + " + ".join(terms), dd).fit(disp=0, maxiter=maxiter).params["alpha"])


def mem(dd, k=8, nkeep=30):
    """Mapas de eigenvectores de Moran (grafo de 8 vecinos más cercanos), estandarizados."""
    X = xyz(dd.lat, dd.lon); n = len(X); _, idx = cKDTree(X).query(X, k + 1)
    W = np.zeros((n, n))
    for i in range(n):
        W[i, idx[i, 1:]] = 1
    W = np.maximum(W, W.T); H = np.eye(n) - 1 / n
    ev, V = np.linalg.eigh(H @ W @ H); o = np.argsort(ev)[::-1]
    V = V[:, [j for j in o if ev[j] > 1e-8][:nkeep]]
    return (V - V.mean(0)) / V.std(0)


def moran(x, dd, k=8):
    X = xyz(dd.lat, dd.lon); _, idx = cKDTree(X).query(X, k + 1); idx = idx[:, 1:]; z = x - x.mean()
    return float((z[:, None] * z[idx]).sum() / k / (z ** 2).sum())


# ----------------------------------------------------------------- 1. partición sin término espacial
filas = []
for rg, dd in [(PACIFICO, D[D.region == PACIFICO]), (GOLFO, D[D.region == GOLFO]), ("Ambas", D)]:
    for esc, nat, din in ESC(habitats(dd)):
        for turismo in [False, True]:
            din_ = din if turismo else [m for m in din if "l_hot" not in m and "l_buc" not in m]
            fam = sm.families.NegativeBinomial(alpha=alfa("records", nat + din_, dd, 500))
            fN, fM, fF = [d2(ajusta("records", " + ".join(x), dd, fam)) for x in (nat, din_, nat + din_)]
            filas.append({"region": rg, "escenario": esc, "turismo": turismo, "D2_completo": fF,
                          "solo_naturaleza": fF - fM, "solo_dinero_acceso": fF - fN, "compartida": fN + fM - fF})
pd.DataFrame(filas).to_csv(RESULTADOS / "particion_varianza_completa.csv", index=False)
print("partición sin espacio: lista")

# ----------------------------------------------------------------- 2. partición con término espacial (tres respuestas)
filas, morans, MEMS, ALFA = [], [], {}, {}
for resp in ["records", "events", "species"]:
    for rg in REGIONES:
        dd = D[D.region == rg].reset_index(drop=True).copy()
        V = mem(dd); S = [f"mem{j}" for j in range(V.shape[1])]
        for j, s in enumerate(S):
            dd[s] = V[:, j]
        hab = habitats(dd)
        # un solo α por región y respuesta: el modelo completo es el mismo en ambos escenarios
        a_ = alfa(resp, NAT + hab + DIN + [COSTA] + S, dd); fam = sm.families.NegativeBinomial(alpha=a_)
        if resp == "records":
            MEMS[rg], ALFA[rg] = dd, a_
        for esc, nat, din in ESC(hab):
            ms = {n: ajusta(resp, " + ".join(x), dd, fam) for n, x in [("S", S), ("SN", S + nat), ("SM", S + din), ("F", nat + din + S)]}
            r = {n: d2(m) for n, m in ms.items()}
            filas.append({"respuesta": resp, "region": rg, "escenario": esc, "alpha": a_, "D2_completo": r["F"],
                          "D2_solo_espacio": r["S"], "solo_naturaleza|espacio": r["F"] - r["SM"],
                          "solo_dinero_acceso|espacio": r["F"] - r["SN"], "resto_compartido_con_espacio": r["SN"] + r["SM"] - r["F"]})
            if resp == "records" and esc == "costa = acceso":
                mNS = ajusta(resp, " + ".join(nat + din), dd, fam)
                morans.append({"region": rg, "Moran_sin_espacio": moran(np.clip(mNS.resid_pearson.values, -10, 10), dd),
                               "Moran_con_MEM": moran(np.clip(ms["F"].resid_pearson.values, -10, 10), dd)})
    print("partición espacial:", resp)
R = pd.DataFrame(filas)
R.to_csv(RESULTADOS / "particion_por_variable_respuesta.csv", index=False)
vs = R[R.respuesta == "records"].drop(columns="respuesta")
vs.to_csv(RESULTADOS / "particion_varianza_espacial.csv", index=False)
pd.DataFrame(morans).to_csv(RESULTADOS / "moran_residuos.csv", index=False)
print(vs.round(3).to_string())

# ----------------------------------------------------------------- 3. validación cruzada por bloques de 2°
def nb_dev(y, mu, a_):
    y = np.asarray(y, float); mu = np.clip(np.asarray(mu, float), 1e-9, None)
    t1 = np.where(y > 0, y * np.log(y / mu), 0.0); t2 = (y + 1 / a_) * np.log((1 + a_ * y) / (1 + a_ * mu))
    return 2 * np.sum(t1 - t2)

rng = np.random.default_rng(42); filas = []
for rg in REGIONES:
    dd = D[D.region == rg].reset_index(drop=True).copy()
    blq = np.floor(dd.lat / 2).astype(int) * 1000 + np.floor(dd.lon / 2).astype(int)
    ub = blq.unique(); rng.shuffle(ub); dd["fold"] = blq.map(dict(zip(ub, np.arange(len(ub)) % 5)))
    for esc, nat, din in ESC(habitats(dd)):
        a_ = float(vs[(vs.region == rg) & (vs.escenario == esc)].alpha.iloc[0]); fam = sm.families.NegativeBinomial(alpha=a_)
        for nombre, x in [("naturaleza", nat), ("dinero_acceso", din), ("completo", nat + din)]:
            pred = np.full(len(dd), np.nan)
            for f in range(5):
                tr, te = dd[dd.fold != f], dd[dd.fold == f]
                m = ajusta("records", " + ".join(x), tr, fam)
                if m is None:
                    continue
                try:
                    pred[te.index] = m.predict(te)
                except Exception:
                    pass   # spline fuera del intervalo de entrenamiento
            ok = ~np.isnan(pred); y = dd.records.values[ok]; mu = pred[ok]
            nulo = nb_dev(y, np.full_like(mu, y.mean()), a_)
            filas.append({"region": rg, "escenario": esc, "modelo": nombre, "D2_fuera_de_muestra": 1 - nb_dev(y, mu, a_) / nulo,
                          "rho_spearman": spearmanr(y, mu).statistic, "celdas_evaluadas": int(ok.sum()), "bloques": len(ub)})
pd.DataFrame(filas).to_csv(RESULTADOS / "validacion_bloques_espaciales.csv", index=False)
print("validación por bloques: lista")

# ----------------------------------------------------------------- 4. efectos parciales (Fig. 3)
specs = [("d_inst_mx_km", "l_inst", np.log1p), ("hoteles_10km", "l_hot", np.log1p),
         ("sst_surf_thetao_mean", "sst_surf_thetao_mean", lambda x: x),
         ("depth_mean", "l_prof", lambda x: np.log1p(-np.minimum(x, 0)))]
filas = []
for rg in REGIONES:
    dd = MEMS[rg]; S = [c for c in dd.columns if c.startswith("mem")]; hab = habitats(dd)
    m = ajusta("records", " + ".join(NAT + hab + DIN + [COSTA] + S), dd, sm.families.NegativeBinomial(alpha=ALFA[rg]))
    ref = {c: dd[c].median() for c in dd.columns if dd[c].dtype.kind in "fi"}
    for c in S + hab + ["isla", "anpf", "l_npozos"]:
        ref[c] = 0.0
    for raw, var, tf in specs:
        lo, hi = dd[raw].quantile([0.02, 0.98]); xs = np.linspace(lo, hi, 60)
        nd = pd.DataFrame([ref] * 60); nd[var] = tf(xs)
        sf = m.get_prediction(nd).summary_frame(alpha=0.05)
        filas += [{"region": rg, "predictor": raw, "x": x, "media": a_, "ic_inf": b_, "ic_sup": c_}
                  for x, a_, b_, c_ in zip(xs, sf["mean"], sf["mean_ci_lower"], sf["mean_ci_upper"])]
pd.DataFrame(filas).to_csv(RESULTADOS / "efectos_parciales_curvas.csv", index=False)
print("efectos parciales: listos")

# ----------------------------------------------------------------- 5. corales del SNIB en el Pacífico (sin término espacial)
dd = D[D.region == PACIFICO].copy(); dd["coral"] = dd.coral_snib.astype(int)
nat0 = NAT + ["manglar"]; din0 = [m for m in DIN if "l_hot" not in m and "l_buc" not in m]
filas = []
for coral in [False, True]:
    for esc, nat, din in [("costa = acceso", nat0, din0 + [COSTA]), ("costa = naturaleza", nat0 + [COSTA], din0)]:
        nat_ = nat + (["coral"] if coral else [])
        fam = sm.families.NegativeBinomial(alpha=alfa("records", nat_ + din, dd, 500))
        fN, fM, fF = [d2(ajusta("records", " + ".join(x), dd, fam)) for x in (nat_, din, nat_ + din)]
        filas.append({"coral": "5 bases SNIB" if coral else "sin coral", "escenario": esc, "D2_completo": fF,
                      "solo_naturaleza": fF - fM, "solo_dinero_acceso": fF - fN, "compartida": fN + fM - fF})
pd.DataFrame(filas).to_csv(RESULTADOS / "particion_pacifico_con_corales_SNIB.csv", index=False)

# ----------------------------------------------------------------- 6. exceso de registros respecto al ambiente (Fig. 1b)
# Modelo solo de naturaleza (incluye distancia a la costa) con todos los registros de la celda
P = pd.read_parquet(INTERMEDIOS / "cells_predictores.parquet")
E = P.copy()
E["l_costa"] = np.log1p(E.d_costa_km); E["l_chl"] = np.log(E.chl_surf_chl_mean); E["l_prof"] = np.log1p(-E.depth_mean.clip(upper=0))
E["l_inst"] = np.log1p(E.d_inst_mx_km); E["l_puerto"] = np.log1p(E.d_puerto_km); E["l_ciudad"] = np.log1p(E.d_ciudad100k_km)
E["l_pozo"] = np.log1p(E.d_pozo_marino_km); E["l_npozos"] = np.log1p(E.pozos_n); E["isla"] = E.isla_oceanica.astype(int); E["anpf"] = E.anp.astype(int)
for k in HABITATS:
    E[k] = (E[f"{k}_frac"] > 0).astype(int)
nat_e = NAT + [COSTA]; din_e = [m for m in DIN if "l_hot" not in m and "l_buc" not in m]
res, mor = [], []
for rg in REGIONES:
    dd = E[E.region == rg].dropna(subset=["sst_surf_thetao_mean", "l_chl"]).reset_index(drop=True).copy()
    hab = habitats(dd)
    fam = sm.families.NegativeBinomial(alpha=alfa("records", nat_e + hab + din_e, dd, 500))
    mN = ajusta("records", " + ".join(nat_e + hab), dd, fam)
    dd["pred_nat"] = mN.fittedvalues; dd["exceso_log"] = np.log10((dd.records + 1) / (dd.pred_nat + 1))
    mor.append({"region": rg, "Moran_log_registros": moran(np.log1p(dd.records.values), dd)})
    res.append(dd[["cell", "ri", "ci", "lat", "lon", "region", "records", "pred_nat", "exceso_log"]])
X = pd.concat(res); X.to_csv(RESULTADOS / "exceso_registros_vs_ambiente.csv", index=False)
mm = pd.read_csv(RESULTADOS / "moran_residuos.csv").merge(pd.DataFrame(mor), on="region")
mm.to_csv(RESULTADOS / "moran_residuos.csv", index=False)
X["exc_c"] = X.exceso_log - X.groupby("region").exceso_log.transform("median")
X = X.merge(P[["cell", "d_inst_mx_km", "isla_oceanica"]], on="cell")
print("exceso a <20 km de una institución: ×%.1f" % 10 ** X[X.d_inst_mx_km < 20].exc_c.median(),
      "| islas oceánicas: ×%.1f" % 10 ** X[X.isla_oceanica].exc_c.median())
