"""06. Figuras del manuscrito (Fig. 1 a Fig. 7), con la numeración del texto.

Entradas: data/descargas, data/insumos_propios, data/intermedios y resultados/ (de 01–05).
Salidas: resultados/figuras/fig1 … fig7 (PNG, 400 dpi, 18.3 cm de ancho).
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr, geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.colors as mc, matplotlib.ticker as mt
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (DESCARGAS, PROPIOS, INTERMEDIOS, RESULTADOS, FIGURAS, LAT0, LON0, NLAT, NLON,
                    PACIFICO, GOLFO, REGIONES)

# ----------------------------------------------------------------- estilo
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "legend.frameon": False, "savefig.dpi": 400,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})
COLR = {PACIFICO: "#1f6fb4", GOLFO: "#d9822b"}
COLP = {"México": "#2b6a4f", "Extranjero": "#8a5a9e", "Ciencia ciudadana (iNaturalist)": "#e0a43a", "Sin dato": "#cfcfcf"}
ETQP = {"México": "Publicador mexicano", "Extranjero": "Publicador extranjero",
        "Ciencia ciudadana (iNaturalist)": "iNaturalist", "Sin dato": "Sin dato"}
kfmt = mt.FuncFormatter(lambda v, p: f"{int(v / 1000)}k" if v >= 1000 else f"{v:g}")
ap = dict(arrowstyle="-", color="0.4", lw=0.5)


def letra(ax, l, dx=-0.1, dy=1.02):
    ax.text(dx, dy, l, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")


P = pd.read_parquet(INTERMEDIOS / "cells_predictores.parquet")
bx = xr.open_dataset(DESCARGAS / "biooracle" / "bathy3.nc").isel(time=0); tierra = np.isnan(bx.bathymetry_mean.values)
zee = gpd.read_file(DESCARGAS / "eez_mex.gpkg").geometry.iloc[0]
inst = pd.read_csv(PROPIOS / "instituciones_marinas.csv"); puertos = pd.read_csv(PROPIOS / "puertos.csv")
imx = inst[inst.tipo != "Extranjera cercana"]; ifo = inst[inst.tipo == "Extranjera cercana"]
lon_e = LON0 + 0.1 * np.arange(NLON + 1); lat_e = LAT0 + 0.1 * np.arange(NLAT + 1)


def malla(cells, vals):
    g = np.full((NLAT, NLON), np.nan)
    for ri, ci, v in zip(cells.ri, cells.ci, vals):
        g[ri, ci] = v
    return g


def base(ax, ext=(-122.3, -84.6, 11.9, 33.0), zee_=True):
    ax.pcolormesh(bx.longitude, bx.latitude, np.where(tierra, 1, np.nan), cmap=mc.ListedColormap(["#e6e3dc"]), shading="auto", zorder=0)
    if zee_:
        gpd.GeoSeries([zee]).boundary.plot(ax=ax, color="0.5", lw=0.5, zorder=3)
    ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3]); ax.set_aspect(1 / np.cos(np.radians((ext[2] + ext[3]) / 2)))


# ----------------------------------------------------------------- Fig. 1: densidad y exceso
X = pd.read_csv(RESULTADOS / "exceso_registros_vs_ambiente.csv")
X["exc_c"] = X.exceso_log - X.groupby("region").exceso_log.transform("median")
exc = P.cell.map(X.set_index("cell").exc_c)
x20 = 10 ** X.merge(P[["cell", "d_inst_mx_km"]], on="cell").query("d_inst_mx_km < 20").exc_c.median()
s10 = {r: 100 * d.records.sort_values(ascending=False).head(int(len(d) * .1)).sum() / d.records.sum() for r, d in P.groupby("region")}
grid = malla(P, P.records.values); pos = np.where(grid > 0, grid, np.nan)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.2, 7.9))
base(ax1)
ax1.pcolormesh(lon_e, lat_e, np.where(grid == 0, 1, np.nan), cmap=mc.ListedColormap(["#cfcfcf"]), zorder=1)
pm = ax1.pcolormesh(lon_e, lat_e, pos, cmap="viridis", norm=mc.LogNorm(1, np.nanmax(pos)), zorder=2)
ax1.scatter(puertos.lon, puertos.lat, s=12, marker="s", facecolor="white", edgecolor="black", lw=0.7, zorder=4, label="Puerto")
ax1.scatter(imx.lon, imx.lat, s=20, marker="^", facecolor="#c0392b", edgecolor="white", lw=0.5, zorder=5, label="Institución marina mexicana")
ax1.scatter(ifo.lon, ifo.lat, s=20, marker="^", facecolor="white", edgecolor="#c0392b", lw=0.9, zorder=5, label="Institución de EE. UU. cercana")
ax1.annotate("Revillagigedo", xy=(-111.0, 18.8), xytext=(-117.0, 21.6), fontsize=7, color="0.25", arrowprops=ap, ha="center")
ax1.annotate("", xy=(-114.7, 18.4), xytext=(-116.6, 21.1), arrowprops=ap)
ax1.annotate("Isla Guadalupe", xy=(-118.3, 29.0), xytext=(-119.2, 26.6), fontsize=7, color="0.25", arrowprops=ap, ha="center")
ax1.annotate("Arrecife Alacranes", xy=(-89.7, 22.5), xytext=(-92.5, 26.0), fontsize=7, color="0.25", arrowprops=ap, ha="center")
cb = fig.colorbar(pm, ax=ax1, shrink=0.8, pad=0.02); cb.set_label("Registros por celda"); cb.ax.yaxis.set_major_formatter(kfmt)
h, l = ax1.get_legend_handles_labels(); h.append(Patch(facecolor="#cfcfcf")); l.append("Celda sin registros")
ax1.legend(h, l, loc="lower left", fontsize=7, handletextpad=0.4); ax1.set_ylabel("Latitud (°)"); ax1.set_xlabel("")
ax1.set_title(f"El 10 % de las celdas reúne entre {min(s10.values()):.0f} % y {max(s10.values()):.0f} % de los registros")
letra(ax1, "a")
base(ax2)
pm2 = ax2.pcolormesh(lon_e, lat_e, malla(P, exc.values), cmap="RdBu_r", norm=mc.TwoSlopeNorm(0, -1.5, 1.5), zorder=2)
ax2.scatter(imx.lon, imx.lat, s=18, marker="^", facecolor="black", edgecolor="white", lw=0.4, zorder=5, label="Institución marina mexicana")
cb2 = fig.colorbar(pm2, ax=ax2, shrink=0.8, pad=0.02, ticks=[-1.5, -1, -0.5, 0, 0.5, 1, 1.5])
cb2.ax.set_yticklabels(["÷30", "÷10", "÷3", "0", "×3", "×10", "×30"]); cb2.set_label("Registros respecto al ambiente")
ax2.legend(loc="lower left", fontsize=7); ax2.set_xlabel("Longitud (°)"); ax2.set_ylabel("Latitud (°)")
ax2.set_title(f"A menos de 20 km de una institución hay {x20:.1f} veces más registros que lo esperado")
letra(ax2, "b")
fig.subplots_adjust(hspace=0.12)
fig.savefig(FIGURAS / "fig1_densidad_y_exceso.png"); plt.close(fig)

# ----------------------------------------------------------------- Fig. 2: partición de la devianza
vs = pd.read_csv(RESULTADOS / "particion_varianza_espacial.csv"); cv = pd.read_csv(RESULTADOS / "validacion_bloques_espaciales.csv")
CN, CS, CM = "#3a8f5c", "#b9b9b9", "#d9822b"
orden = [(PACIFICO, "costa = acceso"), (PACIFICO, "costa = naturaleza"), (GOLFO, "costa = acceso"), (GOLFO, "costa = naturaleza")]
etq = {k: ("Pacífico" if k[0] == PACIFICO else "Golfo + Caribe") + "\ncosta como " + ("acceso" if "acceso" in k[1] else "ambiente") for k in orden}
y = np.arange(len(orden))[::-1]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [2.1, 1], "wspace": 0.06})
for yi, k in zip(y, orden):
    r = vs[(vs.region == k[0]) & (vs.escenario == k[1])].iloc[0]
    a_, b_, c_ = r["solo_naturaleza|espacio"], r["resto_compartido_con_espacio"], r["solo_dinero_acceso|espacio"]
    ax1.barh(yi, a_, color=CN, height=0.62); ax1.barh(yi, b_, left=a_, color=CS, height=0.62); ax1.barh(yi, c_, left=a_ + b_, color=CM, height=0.62)
    ax1.text(a_ / 2 + 0.002, yi, f"{a_:.2f}", ha="center", va="center", fontsize=7, color="white")
    ax1.text(a_ + b_ + c_ / 2, yi, f"{c_:.2f}", ha="center", va="center", fontsize=7, color="black")
ax1.set_yticks(y); ax1.set_yticklabels([etq[k] for k in orden]); ax1.set_xlim(0, 0.5); ax1.set_xlabel("Devianza explicada (D²)")
ax1.set_title("La mayor parte de lo explicado es compartida")
ax1.legend([Patch(color=CN), Patch(color=CS), Patch(color=CM)], ["Solo ambiente", "Compartida (con espacio)", "Solo dinero y acceso"],
           loc="upper center", bbox_to_anchor=(0.45, -0.24), ncol=3, fontsize=7, handlelength=1, columnspacing=1)
letra(ax1, "a", dx=-0.33)
mk = {"naturaleza": ("o", CN, "Ambiente"), "dinero_acceso": ("s", CM, "Dinero y acceso"), "completo": ("D", "black", "Ambos")}
for yi, k in zip(y, orden):
    for j, (mn, (m_, c_, l_)) in enumerate(mk.items()):
        v = cv[(cv.region == k[0]) & (cv.escenario == k[1]) & (cv.modelo == mn)].D2_fuera_de_muestra.iloc[0]
        ax2.plot(v, yi + (j - 1) * 0.18, marker=m_, color=c_, ms=4.5, ls="none", label=l_ if yi == y[0] else None)
ax2.set_yticks(y); ax2.set_yticklabels([]); ax2.set_xlim(0.18, 0.46); ax2.set_xticks([0.2, 0.3, 0.4]); ax2.set_xlabel("D² fuera de muestra")
ax2.set_title("Validación por bloques")
ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, fontsize=7, handletextpad=0.1, columnspacing=0.6)
for ax in (ax1, ax2):
    ax.axhline(1.5, color="0.85", lw=0.6)
letra(ax2, "b", dx=-0.06)
fig.savefig(FIGURAS / "fig2_particion_devianza.png"); plt.close(fig)

# ----------------------------------------------------------------- Fig. 3: efectos parciales
C3 = pd.read_csv(RESULTADOS / "efectos_parciales_curvas.csv")
spec = [("d_inst_mx_km", "Distancia a la institución más cercana (km)", "Golfo + Caribe: menos registros al alejarse"),
        ("hoteles_10km", "Alojamientos a menos de 10 km", "Más alojamientos, más registros"),
        ("sst_surf_thetao_mean", "Temperatura superficial media (°C)", "La temperatura cambia poco los registros"),
        ("depth_mean", "Profundidad media de la celda (m)", "Menos registros en celdas más profundas")]
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0), sharey=True)
for ax, (raw, xl, tit), L in zip(axs.flat, spec, "abcd"):
    for rg in REGIONES:
        d = C3[(C3.region == rg) & (C3.predictor == raw)]
        xp = -d.x if raw == "depth_mean" else d.x
        ax.fill_between(xp, d.ic_inf, d.ic_sup, color=COLR[rg], alpha=0.18, lw=0); ax.plot(xp, d.media, color=COLR[rg], lw=1.5)
    ax.set_yscale("log"); ax.set_xlabel(xl); ax.set_title(tit, fontsize=8.5)
    if raw == "d_inst_mx_km":
        ax.set_xscale("log"); ax.set_xticks([20, 50, 100, 200, 400])
        ax.xaxis.set_major_formatter(mt.ScalarFormatter()); ax.xaxis.set_minor_formatter(mt.NullFormatter())
    if raw == "hoteles_10km":
        ax.set_xscale("symlog", linthresh=1); ax.set_xticks([0, 1, 10, 100])
        ax.xaxis.set_major_formatter(mt.ScalarFormatter()); ax.xaxis.set_minor_formatter(mt.NullFormatter())
    letra(ax, L, dx=-0.2, dy=1.04)
for ax in axs[:, 0]:
    ax.set_ylabel("Registros por celda (predicción)")
axs[0, 0].yaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}"))
for rg, f, va in [(PACIFICO, 1.3, "bottom"), (GOLFO, 0.7, "top")]:
    d = C3[(C3.region == rg) & (C3.predictor == "d_inst_mx_km")]
    axs[0, 0].text(d.x.iloc[-1], d.media.iloc[-1] * f, "Pacífico" if rg == PACIFICO else "Golfo + Caribe", color=COLR[rg], fontsize=8, ha="right", va=va)
fig.tight_layout(h_pad=1.6, w_pad=2.0)
fig.savefig(FIGURAS / "fig3_efectos_parciales.png"); plt.close(fig)

# ----------------------------------------------------------------- Fig. 4: registros por año
ann = pd.read_csv(RESULTADOS / "registros_anuales_region.csv", index_col=0); Q = pd.read_csv(RESULTADOS / "puntos_quiebre.csv")
fig, ax = plt.subplots(figsize=(7.2, 3.0))
for r in REGIONES:
    ax.plot(ann.index, ann[r].clip(lower=1), color=COLR[r], lw=1.4)
    for b_ in Q[Q.region == r].año:
        ax.axvline(b_, color=COLR[r], ls="--", lw=0.9)
for yr, t in [(1979, "Ixtoc I"), (2010, "Deepwater Horizon")]:
    ax.axvline(yr, color="0.6", lw=0.8, zorder=0); ax.text(yr + 0.5, 2.6e4, t, color="0.4", fontsize=7, va="top")
ax.set_yscale("log"); ax.yaxis.set_major_formatter(kfmt); ax.set_ylim(8, 3.5e4); ax.set_xlim(1949, 2025)
ax.set_ylabel("Registros por año"); ax.set_xlabel("Año")
ax.set_title("El Golfo + Caribe se acerca al Pacífico desde los años 80; ambos suben desde 2020")
ax.text(2025.6, ann[PACIFICO].iloc[-1] * 1.15, "Pacífico", color=COLR[PACIFICO], fontsize=8, va="center")
ax.text(2025.6, ann[GOLFO].iloc[-1] * 0.85, "Golfo +\nCaribe", color=COLR[GOLFO], fontsize=8, va="center")
ax.text(1950.5, 12, "líneas discontinuas: puntos de quiebre detectados", fontsize=7, color="0.4")
fig.savefig(FIGURAS / "fig4_registros_anuales.png"); plt.close(fig)

# ----------------------------------------------------------------- Fig. 5: mapas por periodo
Pp = pd.read_parquet(INTERMEDIOS / "cells_periodos.parquet"); S = pd.read_csv(RESULTADOS / "periodos_quiebre_resumen.csv")
cols = [c for c in Pp.columns if c.startswith("r_")]
norm = mc.LogNorm(0.02, np.nanmax(Pp[cols].values))
ext = {PACIFICO: (-119.2, -92.0, 14.0, 32.9), GOLFO: (-98.3, -85.6, 17.6, 26.4)}
fig = plt.figure(figsize=(7.2, 8.4))
gs = fig.add_gridspec(3, 2, width_ratios=[1.35, 1], hspace=0.22, wspace=0.1, left=0.03, right=0.87, top=0.89, bottom=0.02)
letras = {(PACIFICO, 0): "a", (PACIFICO, 1): "c", (PACIFICO, 2): "e", (GOLFO, 0): "b", (GOLFO, 1): "d", (GOLFO, 2): "f"}
for c, rg in enumerate(REGIONES):
    pc = Pp[Pp.region == rg]; Sr = S[S.region == rg].reset_index(drop=True)
    for r, row in Sr.iterrows():
        y0 = int(row.periodo.split("–")[0]); ax = fig.add_subplot(gs[r, c])
        v = pc[f"r_{rg[:3]}_{y0}"].values
        base(ax, ext[rg], zee_=False)
        ax.pcolormesh(lon_e, lat_e, np.where(malla(pc, np.isnan(v).astype(float)) == 1, 1, np.nan), cmap=mc.ListedColormap(["#d2d2d2"]))
        pm = ax.pcolormesh(lon_e, lat_e, malla(pc, v), cmap="viridis", norm=norm)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True); s.set_color("0.6"); s.set_linewidth(0.6)
        ax.set_title(f"     {row.periodo} · {row.pct_celdas:.0f} % de celdas con registros", fontsize=8)
        ax.text(0, 1.035, letras[(rg, r)], transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom")
        if r == 0:
            ax.text(0.0, 1.17, rg, transform=ax.transAxes, fontsize=9, fontweight="bold")
cax = fig.add_axes([0.9, 0.3, 0.018, 0.4]); cb = fig.colorbar(pm, cax=cax); cb.set_label("Registros por celda por año")
cb.ax.yaxis.set_major_formatter(mt.FuncFormatter(lambda v, p: f"{v:g}"))
g = S[S.region == GOLFO].pct_celdas
fig.suptitle(f"El Golfo + Caribe pasó de {g.iloc[0]:.0f} % a {g.iloc[-1]:.0f} % de celdas con registros entre periodos",
             x=0.03, y=0.985, ha="left", fontsize=9)
fig.savefig(FIGURAS / "fig5_mapas_por_periodo.png"); plt.close(fig)

# ----------------------------------------------------------------- Fig. 6: quién publica, por década
h = pd.read_csv(RESULTADOS / "publicador_region_decada.csv")
grp = [g_ for g_ in ["México", "Extranjero", "Ciencia ciudadana (iNaturalist)", "Sin dato"] if g_ in h.columns]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True, gridspec_kw={"wspace": 0.08})
for ax, rg, L in zip(axs, REGIONES, "ab"):
    d = h[h.region == rg].set_index("decada")[grp]; tot = d.sum(axis=1); sh = d.div(tot, axis=0) * 100
    x = np.arange(len(d)); bot = np.zeros(len(d))
    for g_ in grp:
        ax.bar(x, sh[g_].values, bottom=bot, color=COLP[g_], width=0.78, label=ETQP[g_]); bot += sh[g_].values
    for xi, t in zip(x, tot):
        ax.text(xi, 101.5, f"{t / 1000:.0f}k", ha="center", va="bottom", fontsize=7, color="0.35")
    ax.set_xticks(x); ax.set_xticklabels([f"{int(v)}s" for v in d.index])
    ax.set_ylim(0, 110); ax.set_yticks([0, 25, 50, 75, 100]); ax.set_title(rg); letra(ax, L)
axs[0].set_ylabel("Registros (%)")
h_, l_ = axs[0].get_legend_handles_labels()
fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02), fontsize=7, handlelength=1)
fig.suptitle("Publicadores mexicanos dominaron de 1980 a 2009; en los 2020, iNaturalist es más del 90 %", x=0.06, ha="left", fontsize=9)
fig.subplots_adjust(bottom=0.2, top=0.84)
fig.savefig(FIGURAS / "fig6_quien_publica.png"); plt.close(fig)

# ----------------------------------------------------------------- Fig. 7: publicador dominante por celda
fig, ax = plt.subplots(figsize=(7.2, 4.4))
base(ax)
ax.pcolormesh(lon_e, lat_e, np.where(malla(P, P.records.values) == 0, 1, np.nan), cmap=mc.ListedColormap(["#e2e2e2"]), zorder=1)
fuerte = (P.fraccion_publicador_dominante >= 0.5).values
for k in ["México", "Extranjero", "Ciencia ciudadana (iNaturalist)"]:
    m = (P.publicador_dominante == k).values
    for sel, al in [(m & fuerte, 1.0), (m & ~fuerte, 0.4)]:
        ax.pcolormesh(lon_e, lat_e, np.where(malla(P, sel.astype(float)) == 1, 1, np.nan), cmap=mc.ListedColormap([COLP[k]]), alpha=al, zorder=2)
for nm, xy, xt in [("Isla Guadalupe", (-118.3, 29.0), (-119.2, 26.6)), ("Revillagigedo", (-111.0, 18.8), (-116.5, 16.2)),
                   ("Banco Chinchorro", (-87.4, 18.6), (-90.0, 15.4)), ("Arrecife Alacranes", (-89.7, 22.5), (-92.5, 26.0))]:
    ax.annotate(nm, xy=xy, xytext=xt, fontsize=7, color="0.25", arrowprops=ap, ha="center")
hh, ll = [], []
for k in ["México", "Extranjero", "Ciencia ciudadana (iNaturalist)"]:
    hh += [Patch(facecolor=COLP[k]), Patch(facecolor=COLP[k], alpha=0.4)]; ll += [ETQP[k] + " (≥ 50 %)", ETQP[k] + " (< 50 %)"]
hh.append(Patch(facecolor="#e2e2e2")); ll.append("Celda sin registros")
fig.legend(hh, ll, loc="lower center", ncol=4, fontsize=7, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.0)
pc = pd.crosstab(P.region, P.publicador_dominante, normalize="index") * 100
ax.set_title(f"Lo extranjero predomina en el {pc.loc[PACIFICO, 'Extranjero']:.0f} % de las celdas del Pacífico; "
             f"lo mexicano, en el {pc.loc[GOLFO, 'México']:.0f} % del Golfo + Caribe", fontsize=8.5)
ax.set_xlabel("Longitud (°)"); ax.set_ylabel("Latitud (°)")
fig.subplots_adjust(bottom=0.2, top=0.93)
fig.savefig(FIGURAS / "fig7_publicador_dominante.png"); plt.close(fig)
print("figuras listas en", FIGURAS)
