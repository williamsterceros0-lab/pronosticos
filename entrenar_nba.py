"""IA para la NBA: descarga partidos de ESPN, entrena y mide aciertos."""
import joblib
import pandas as pd
import requests
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, log_loss

URL = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard"

def descargar():
    partidos = {}
    for mes in pd.period_range("2015-10", pd.Timestamp.now(), freq="M"):
        if mes.month in (8, 9):
            continue
        try:
            r = requests.get(URL, params={"dates": mes.strftime("%Y%m"), "limit": 500}, timeout=30)
            r.raise_for_status()
            eventos = r.json().get("events", [])
        except Exception as error:
            print("Fallo el mes", mes, error)
            continue
        for e in eventos:
            temporada = e.get("season", {})
            c = e["competitions"][0]
            if temporada.get("type") not in (2, 3, 5) or not c["status"]["type"]["completed"]:
                continue
            lados = {x["homeAway"]: x for x in c["competitors"]}
            partidos[e["id"]] = dict(
                fecha=pd.Timestamp(e["date"]), temporada=temporada["year"],
                local=lados["home"]["team"]["displayName"],
                visita=lados["away"]["team"]["displayName"],
                pl=int(lados["home"]["score"]), pv=int(lados["away"]["score"]))
    d = pd.DataFrame(partidos.values())
    # quita equipos de exhibicion (All-Star, etc.)
    veces = pd.concat([d.local, d.visita]).value_counts()
    reales = veces[veces > 100].index
    return d[d.local.isin(reales) & d.visita.isin(reales)].sort_values("fecha")

def preparar(d):
    """Cada fila usa solo lo ocurrido ANTES de ese partido."""
    elo, forma, fechas, filas = {}, {}, {}, []
    for p in d.itertuples():
        h, a = p.local, p.visita
        eh, ea = elo.get(h, 1500), elo.get(a, 1500)
        x = {"elo": eh - ea}
        for lado, eq in (("local", h), ("visita", a)):
            x[lado + "_favor"], x[lado + "_contra"], x[lado + "_ganados"] = forma.get(eq, (105, 105, 0.5))
            previas = fechas.get(eq, [])
            dias = (p.fecha - previas[-1]).days if previas else 3
            x[lado + "_descanso"] = min(dias, 7)
            x[lado + "_seguidos"] = sum((p.fecha - f).days <= 6 for f in previas[-5:])
        gana = int(p.pl > p.pv)
        x.update(gana=gana, temporada=p.temporada)
        filas.append(x)

        cambio = 20 * (gana - 1 / (1 + 10 ** ((ea - eh - 80) / 400)))
        elo[h], elo[a] = eh + cambio, ea - cambio
        for eq, favor, contra, g in ((h, p.pl, p.pv, gana), (a, p.pv, p.pl, 1 - gana)):
            f, c, w = forma.get(eq, (105, 105, 0.5))
            forma[eq] = (0.9 * f + 0.1 * favor, 0.9 * c + 0.1 * contra, 0.9 * w + 0.1 * g)
            fechas.setdefault(eq, []).append(p.fecha)
    return pd.DataFrame(filas)

datos = preparar(descargar())
ultimas = sorted(datos.temporada.unique())[-2:]
train = datos[~datos.temporada.isin(ultimas)]
test = datos[datos.temporada.isin(ultimas)]
columnas = [c for c in datos.columns if c not in ("gana", "temporada")]

modelo = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
modelo.fit(train[columnas], train.gana)
prob = modelo.predict_proba(test[columnas])

print(f"Entrenar: {len(train)}  |  probar: {len(test)}")
print(f"Aciertos de la IA:        {accuracy_score(test.gana, prob.argmax(1)):.1%}")
print(f"Aciertos 'gana el local': {test.gana.mean():.1%}")
print(f"Error de probabilidades:  {log_loss(test.gana, prob):.3f}")
acierto = prob.argmax(1) == test.gana.values
for minimo in (0.60, 0.65, 0.70, 0.75):
    s = prob.max(1) >= minimo
    print(f"Confianza desde {minimo:.0%}: {s.sum()} partidos, aciertos {acierto[s].mean():.1%}")
joblib.dump((modelo, columnas), "modelo_nba.joblib")
print("Modelo guardado en modelo_nba.joblib")
