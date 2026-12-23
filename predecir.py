"""Pronostica los proximos partidos con las IA y crea predicciones.json."""
import json, os, runpy
import joblib
import pandas as pd
import requests
from sklearn.linear_model import Ridge

def funciones(archivo):
    ns = {}
    exec(open(archivo).read().split("\ndatos = preparar")[0], ns)
    return ns

def modelo(archivo, entrenar):
    if not os.path.exists(archivo):
        print("Entrenando primero con", entrenar)
        runpy.run_path(entrenar)
    return joblib.load(archivo)

def proximos(tabla, local, visita):
    """Solo el siguiente partido de cada equipo."""
    usados, filas = set(), []
    for f in tabla.to_dict("records"):
        if f[local] not in usados and f[visita] not in usados:
            filas.append(f)
        usados.update([f[local], f[visita]])
    return filas

salida = []
ahora = pd.Timestamp.now(tz="UTC")

def agregar(dep, liga, fecha, h, a, opciones, prob, minimo, **extra):
    i = max(range(len(prob)), key=lambda k: prob[k])
    salida.append(dict(dep=dep, liga=liga, fecha=fecha, local=h, visita=a,
                       pick=opciones[i], conf=float(prob[i]), alta=bool(prob[i] >= minimo),
                       prob=[float(p) for p in prob], **extra))

# ---------- FUTBOL ----------
try:
    fb = funciones("entrenar3.py")
    modelos = modelo("modelo3.joblib", "entrenar3.py")
    hist = fb["descargar"]()
    fx = pd.read_csv("https://www.football-data.co.uk/fixtures.csv",
                     encoding="utf-8-sig", encoding_errors="replace")
    fx = fx[fx.Div.isin(fb["GRANDES"])].copy()
    fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
    fx = fx[fx.Date >= ahora.tz_localize(None).normalize()].sort_values("Date")
    nuevos = proximos(fx, "HomeTeam", "AwayTeam")
    if nuevos:
        con = []
        for f in nuevos:
            con.append(all(f.get(c, 0) > 1 for c in fb["CUOTAS"]))
            for c in fb["CUOTAS"]:
                if not con[-1]:
                    f[c] = 3.0
            for par in fb["PARES"]:
                f.update({c: 0 for c in par})
            f.update(liga=f["Div"], temporada="futuro")
        filas = fb["preparar"](pd.concat([hist, pd.DataFrame(nuevos)])).fillna(1.3).tail(len(nuevos))
        nombres = {"E0": "Premier League", "SP1": "La Liga", "I1": "Serie A",
                   "D1": "Bundesliga", "F1": "Ligue 1"}
        for n, f in enumerate(nuevos):
            m, cols = modelos["con cuotas" if con[n] else "sin cuotas"]
            agregar("futbol", nombres[f["Div"]], f["Date"].strftime("%d/%m"),
                    f["HomeTeam"], f["AwayTeam"],
                    ["Gana " + f["HomeTeam"], "Empate", "Gana " + f["AwayTeam"]],
                    m.predict_proba(filas.iloc[[n]][cols])[0], 0.60)
    print("Partidos de futbol:", len(nuevos))
except Exception as error:
    print("ERROR en futbol:", error)

# ---------- NBA ----------
try:
    nb = funciones("entrenar_nba.py")
    m, cols = modelo("modelo_nba.joblib", "entrenar_nba.py")
    hist = nb["descargar"]()
    futuros = {}
    for dia in (ahora, ahora + pd.Timedelta(days=7)):
        r = requests.get(nb["URL"], params={"dates": dia.strftime("%Y%m"), "limit": 500}, timeout=30)
        r.raise_for_status()
        for e in r.json().get("events", []):
            c = e["competitions"][0]
            fecha = pd.Timestamp(e["date"])
            if c["status"]["type"]["state"] != "pre" or not ahora < fecha < ahora + pd.Timedelta(days=7):
                continue
            lados = {x["homeAway"]: x["team"]["displayName"] for x in c["competitors"]}
            lideres = []
            for x in c["competitors"]:
                for cat in x.get("leaders", []):
                    tipo = cat.get("name", "").lower()
                    es = "puntos" if "point" in tipo else "rebotes" if "rebound" in tipo else "asistencias" if "assist" in tipo else None
                    if es and cat.get("leaders"):
                        top = cat["leaders"][0]
                        lideres.append(f'{top["athlete"]["displayName"]} ({x["team"]["abbreviation"] if "abbreviation" in x["team"] else x["team"]["displayName"]}): {top["displayValue"]} {es}')
            futuros[e["id"]] = dict(lideres=lideres, fecha=fecha, temporada=e["season"]["year"],
                                    local=lados["home"], visita=lados["away"], pl=0, pv=0)
    tabla = pd.DataFrame(futuros.values())
    nuevos = proximos(tabla.sort_values("fecha"), "local", "visita") if futuros else []
    if nuevos:
        todo = nb["preparar"](pd.concat([hist, pd.DataFrame(nuevos)]))
        pasado, filas = todo.iloc[:len(hist)], todo.tail(len(nuevos))
        puntos = []
        for col in ("pl", "pv"):
            viejo = ~pasado.temporada.isin(sorted(pasado.temporada.unique())[-2:])
            y = hist[col].values
            r = Ridge(alpha=10).fit(pasado[viejo][cols], y[viejo])
            print(f"Error medio de puntos ({col}): {abs(r.predict(pasado[~viejo][cols]) - y[~viejo]).mean():.1f}")
            puntos.append(Ridge(alpha=10).fit(pasado[cols], y).predict(filas[cols]))
        for f, p, pl, pv in zip(nuevos, m.predict_proba(filas[cols]), *puntos):
            local = f["fecha"].tz_convert("America/La_Paz")
            agregar("nba", "NBA", local.strftime("%d/%m %H:%M"), f["local"], f["visita"],
                    ["Gana " + f["visita"], "Gana " + f["local"]], p, 0.70,
                    pl=round(float(pl)), pv=round(float(pv)), jugadores=f["lideres"])
    print("Partidos de NBA:", len(nuevos))
except Exception as error:
    print("ERROR en NBA:", error)

with open("predicciones.json", "w") as archivo:
    json.dump(dict(generado=ahora.tz_convert("America/La_Paz").strftime("%d/%m/%Y %H:%M"),
                   partidos=salida), archivo)
print("Listo: predicciones.json con", len(salida), "partidos")
