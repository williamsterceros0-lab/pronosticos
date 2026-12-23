"""Version 3: mas temporadas y ligas. Se prueba solo en las 5 grandes."""
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss

GRANDES = ["E0", "SP1", "I1", "D1", "F1"]
LIGAS = GRANDES + ["E1", "E2", "E3", "SC0", "SP2", "I2", "D2", "F2",
                   "N1", "B1", "P1", "T1", "G1"]
TEMPORADAS = [f"{a:02d}{a+1:02d}" for a in range(5, 27)]
# goles, tiros, tiros a puerta, corneres, amarillas, rojas (local, visitante)
PARES = [("FTHG", "FTAG"), ("HS", "AS"), ("HST", "AST"),
         ("HC", "AC"), ("HY", "AY"), ("HR", "AR")]
CUOTAS = ["B365H", "B365D", "B365A"]

def descargar():
    tablas = []
    for t in TEMPORADAS:
        for liga in LIGAS:
            url = f"https://www.football-data.co.uk/mmz4281/{t}/{liga}.csv"
            try:
                d = pd.read_csv(url, encoding="latin-1", on_bad_lines="skip")
            except Exception as error:
                print("No se pudo descargar", url, error)
                continue
            d["temporada"] = t
            d["liga"] = liga
            tablas.append(d)
    d = pd.concat(tablas, ignore_index=True)
    columnas = ["HomeTeam", "AwayTeam"] + [c for p in PARES for c in p] + CUOTAS
    d = d.dropna(subset=columnas)
    d = d[(d[CUOTAS] > 1).all(axis=1)].copy()   # quita cuotas erroneas
    d["Date"] = pd.to_datetime(d["Date"], dayfirst=True, format="mixed")
    return d.sort_values("Date")

def preparar(d):
    """Cada fila usa solo lo ocurrido ANTES de ese partido."""
    elo, forma, fecha, filas = {}, {}, {}, []
    for p in d.to_dict("records"):
        h, a = p["HomeTeam"], p["AwayTeam"]
        eh, ea = elo.get(h, 1500), elo.get(a, 1500)
        x = {"elo": eh - ea}
        for lado, equipo, sede in (("local", h, "casa"), ("visita", a, "fuera")):
            # forma reciente, larga y segun juegue en casa o fuera
            for tipo, clave in (("corta", equipo), ("larga", (equipo, "L")), ("sede", (equipo, sede))):
                for i, v in enumerate(forma.get(clave, [1.3] + [None] * 12)):
                    x[f"{lado}_{tipo}_{i}"] = float("nan") if v is None else v
            x[f"descanso_{lado}"] = min((p["Date"] - fecha[equipo]).days, 14) if equipo in fecha else 7
        inversas = [1 / p[c] for c in CUOTAS]
        for i, v in enumerate(inversas):
            x[f"cuota_{i}"] = v / sum(inversas)
        res = 0 if p["FTHG"] > p["FTAG"] else 1 if p["FTHG"] == p["FTAG"] else 2
        x.update(res=res, temporada=p["temporada"], liga=p["liga"])
        filas.append(x)

        real = [1, 0.5, 0][res]
        cambio = 20 * (real - 1 / (1 + 10 ** ((ea - eh - 60) / 400)))
        elo[h], elo[a] = eh + cambio, ea - cambio
        for equipo, yo, otro, sede, r in ((h, 0, 1, "casa", real), (a, 1, 0, "fuera", 1 - real)):
            valores = [3 if r == 1 else 1 if r == 0.5 else 0]
            for par in PARES:
                valores += [p[par[yo]], p[par[otro]]]
            for clave, peso in ((equipo, 0.2), ((equipo, "L"), 0.05), ((equipo, sede), 0.15)):
                antes = forma.get(clave)
                forma[clave] = valores if antes is None else [
                    (1 - peso) * b + peso * n for b, n in zip(antes, valores)]
            fecha[equipo] = p["Date"]
    return pd.DataFrame(filas)

def modelos():
    return {
        "lineal": make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000)),
        "arboles": HistGradientBoostingClassifier(
            learning_rate=0.02, max_iter=250, max_depth=3,
            min_samples_leaf=200, random_state=1),
    }

def informe(nombre, real, prob):
    print(f"{nombre:28s} aciertos {accuracy_score(real, prob.argmax(1)):.1%}"
          f"   error {log_loss(real, prob):.3f}")

datos = preparar(descargar()).fillna(1.3)
datos["grande"] = datos.pop("liga").isin(GRANDES)
prueba = datos[datos.temporada.isin(["2526", "2627"]) & datos.grande]
antes = datos[~datos.temporada.isin(["2526", "2627"])]
ajuste = antes[antes.temporada != "2425"]       # para elegir el modelo
control = antes[(antes.temporada == "2425") & antes.grande]
todas = [c for c in datos.columns if c not in ("res", "temporada", "grande")]

print(f"Entrenar: {len(antes)}  |  probar: {len(prueba)}")
guardar = {}
for version, cols in (("sin cuotas", [c for c in todas if not c.startswith("cuota")]),
                      ("con cuotas", todas)):
    notas = {n: log_loss(control.res, m.fit(ajuste[cols], ajuste.res).predict_proba(control[cols]))
             for n, m in modelos().items()}
    mejor = min(notas, key=notas.get)
    modelo = modelos()[mejor].fit(antes[cols], antes.res)
    informe(f"IA {version} ({mejor})", prueba.res, modelo.predict_proba(prueba[cols]))
    guardar[version] = (modelo, cols)
informe("Casa de apuestas", prueba.res, prueba[["cuota_0", "cuota_1", "cuota_2"]].values)
modelo, cols = guardar["con cuotas"]
prob = modelo.predict_proba(prueba[cols])
acierto = prob.argmax(1) == prueba.res.values
for minimo in (0.50, 0.60, 0.65, 0.70):
    s = prob.max(1) >= minimo
    print(f"Confianza desde {minimo:.0%}: {s.sum()} partidos, aciertos {acierto[s].mean():.1%}")
joblib.dump(guardar, "modelo3.joblib")
print("Modelos guardados en modelo3.joblib")
