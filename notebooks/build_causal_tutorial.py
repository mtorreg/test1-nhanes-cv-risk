"""Genera (y ejecuta) el notebook didáctico de inferencia causal.

Uso: .venv/bin/python notebooks/build_causal_tutorial.py
"""

from pathlib import Path

import nbformat as nbf
from nbclient import NotebookClient

HERE = Path(__file__).parent
OUT = HERE / "01_inferencia_causal_tutorial.ipynb"

cells: list = []


def md(text: str) -> None:
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text: str) -> None:
    cells.append(nbf.v4.new_code_cell(text.strip()))


# ---------------------------------------------------------------------------------------------
md("""
# Inferencia causal paso a paso: tratamiento hipolipemiante y muerte cardiovascular

Notebook guiado sobre **tus propios datos** (NHANES 2005–2014 con mortalidad enlazada). Cada sección
explica un concepto, lo calcula y termina con un **🧪 ejercicio** para que cambies algo y veas qué pasa.

**Pregunta causal:** en adultos a los que su médico **recomendó** tratamiento para el colesterol,
¿**tomarlo** reduce la muerte cardiovascular a 10 años?

| Sección | Concepto |
|---|---|
| 1 | Resultados potenciales: una simulación donde *conocemos* la verdad |
| 2 | Confusión por indicación en los datos reales |
| 3 | El DAG: qué ajustar y qué no |
| 4 | *Propensity score* y solapamiento |
| 5 | Ponderación (IPTW, *overlap weights*) |
| 6 | Balance (SMD, *love plot*) |
| 7 | Tiempo: censura y riesgos competitivos |
| 8 | El efecto, y cómo cambia según lo que ajustes |
| 9 | Incertidumbre (bootstrap) |
| 10 | Sensibilidad: E-value y control negativo |

> Requisitos: haber ejecutado `make cohort`. Selecciona el kernel **Python (nhanes-cv-risk)**.
""")

code("""
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Ejecutar desde la raíz del repositorio para que las rutas relativas funcionen
if Path.cwd().name == "notebooks":
    os.chdir("..")

from nhanes_cv_risk.causal.estimators import (
    e_value,
    iptw_weights,
    overlap_weights,
    prepare_covariates,
    propensity_scores,
    standardized_mean_differences,
    weighted_cumulative_incidence,
)
from nhanes_cv_risk.causal.run_tte import analysis_frame
from nhanes_cv_risk.config import load_config

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 110})
pd.set_option("display.float_format", "{:.3f}".format)

cfg = load_config("configs/causal_lipid_lowering.yaml")
P = cfg.params
HORIZON = int(P["horizon_months"])  # 120 meses = 10 años
print("Confusores por defecto:", P["confounders"])
""")

# ---------------------------------------------------------------------------------------------
md("""
## 1. Resultados potenciales: una simulación donde conocemos la verdad

Cada persona tiene dos resultados potenciales: **Y(1)** si toma el tratamiento y **Y(0)** si no.
En la vida real solo vemos uno. En una **simulación** podemos fabricar ambos y saber el efecto real.

Simulamos 20.000 personas con un riesgo basal `z`:
- quien tiene más riesgo **recibe más el tratamiento** (como hace un médico),
- quien tiene más riesgo **muere más**,
- y el tratamiento **reduce el riesgo en 5 puntos** (efecto real = −0,05).
""")

code("""
rng = np.random.default_rng(0)
n = 20_000
z = rng.normal(size=n)                                   # riesgo basal (confusor)
p_treat = 1 / (1 + np.exp(-1.5 * z))                     # más riesgo -> más probabilidad de tratar
t = (rng.random(n) < p_treat).astype(int)

risk0 = np.clip(0.15 + 0.08 * z, 0.01, 0.99)             # riesgo si NO se trata
risk1 = np.clip(risk0 - 0.05, 0.01, 0.99)                # riesgo si se trata: 5 puntos menos
y0 = (rng.random(n) < risk0).astype(int)                 # resultado potencial Y(0)
y1 = (rng.random(n) < risk1).astype(int)                 # resultado potencial Y(1)
y = np.where(t == 1, y1, y0)                             # lo que OBSERVAMOS: solo uno de los dos

true_ate = y1.mean() - y0.mean()
crude = y[t == 1].mean() - y[t == 0].mean()
print(f"Efecto real (lo sabemos porque fabricamos Y(1) e Y(0)): {true_ate:+.3f}")
print(f"Comparación ingenua tratados vs no tratados:          {crude:+.3f}  <- ¡signo contrario!")
""")

md("""
La comparación ingenua dice que el tratamiento **perjudica**, cuando en realidad **protege**.
Es la **confusión**: los tratados ya partían con más riesgo.

Ahora aplicamos lo que veremos en detalle en las secciones 4–5: estimar la probabilidad de recibir el
tratamiento (*propensity score*) y ponderar por su inversa (IPTW).
""")

code("""
x_sim = pd.DataFrame({"z": z})
ps_sim = propensity_scores(x_sim, t)
w_sim = iptw_weights(ps_sim, t)
iptw_sim = np.average(y[t == 1], weights=w_sim[t == 1]) - np.average(y[t == 0], weights=w_sim[t == 0])
print(f"Efecto real:  {true_ate:+.3f}")
print(f"Ingenuo:      {crude:+.3f}")
print(f"IPTW:         {iptw_sim:+.3f}  <- recupera la verdad")
""")

md("""
### 🧪 Ejercicio 1
Cambia `1.5` en `p_treat` por `0` (el tratamiento ya **no** depende del riesgo: como un ensayo
aleatorizado) y vuelve a ejecutar las dos celdas. ¿Qué le pasa a la comparación ingenua? ¿Y si pones `4`?

> 💡 Sin confusión, la comparación ingenua ya es correcta. Por eso los ensayos aleatorizados no
> necesitan nada de esto: **la aleatorización elimina la flecha confusor → tratamiento.**
""")

# ---------------------------------------------------------------------------------------------
md("""
## 2. Los datos reales: confusión por indicación

Cargamos la población elegible: participantes de 40–79 años sin enfermedad cardiovascular previa a los
que **el médico recomendó** tratamiento para el colesterol.
""")

code("""
df = analysis_frame(pd.read_parquet(cfg.data_path), P)
t_obs = df["treated"].to_numpy()
cvd_by_10y = (df["cause_cvd"] == 1) & (df["months_followup"] <= HORIZON)

print(f"Elegibles: {len(df):,}  |  toman tratamiento: {t_obs.sum():,}  |  no lo toman: {(1 - t_obs).sum():,}")
print(f"Muertes cardiovasculares en 10 años: {cvd_by_10y.sum()}")
df.groupby("treated")[["age", "hypertension_dx", "bp_medication", "diabetes", "current_smoker"]].mean().rename(
    index={0: "No toman", 1: "Toman"}
)
""")

md("""
Fíjate: quienes toman el tratamiento son **más mayores**, tienen **más hipertensión, más diabetes**
y toman más antihipertensivos, pero **fuman menos**. Están más "medicalizados". Son diferentes **antes**
de empezar el tratamiento, así que compararlos directamente no es justo.

### 🧪 Ejercicio 2
Añade `"poverty_income_ratio"` y `"bmi"` a la lista de columnas de la celda anterior.
¿En qué más se diferencian los dos grupos?
""")

# ---------------------------------------------------------------------------------------------
md("""
## 3. El DAG: qué ajustar y qué no

```
        Edad, HTA, diabetes, tabaco, renta…  (CONFUSORES)
              ↙                         ↘
     Tratamiento ──→ Colesterol bajo ──→ Muerte CV
                     (MEDIADOR)
```

- **Confusores** → se ajustan: causan el tratamiento **y** la muerte.
- **Mediador** (colesterol medido en el examen) → **no se ajusta**: es *cómo* actúa el tratamiento.
  Además, en los tratados se midió **después** de empezar a tomarlo.
- **Colisionador** (no lo hay aquí): consecuencia común de tratamiento y desenlace. Ajustarlo
  *crea* un sesgo.

Regla de oro: **ajusta lo que el DAG justifica, no todo lo que tengas.**
En la sección 8 verás qué pasa si ajustas el mediador por error.
""")

# ---------------------------------------------------------------------------------------------
md("""
## 4. *Propensity score*: la probabilidad de recibir el tratamiento

Regresión logística: tratamiento ~ confusores. Primero imputamos los valores que faltan con la
mediana y añadimos un indicador de "faltaba", para no perder participantes.
""")

code("""
x = prepare_covariates(df, P["confounders"])
ps = propensity_scores(x, t_obs)

fig, ax = plt.subplots(figsize=(7, 3.5))
bins = np.linspace(0, 1, 31)
ax.hist(ps[t_obs == 1], bins=bins, density=True, histtype="step", lw=2, color=BLUE, label="Toman")
ax.hist(ps[t_obs == 0], bins=bins, density=True, histtype="step", lw=2, color=ORANGE, label="No toman")
ax.set_xlabel("Propensity score (probabilidad estimada de tomar el tratamiento)")
ax.set_ylabel("Densidad")
ax.legend(frameon=False)
plt.show()
print(f"PS < 0.05: {(ps < 0.05).sum()}  |  PS > 0.95: {(ps > 0.95).sum()}")
""")

md("""
**Solapamiento (positividad).** Las dos curvas comparten la mayor parte del rango, pero en la zona
alta (PS > 0,95) hay ~220 personas casi "seguras" de tomar el tratamiento y muy pocas comparables que
no lo toman. Ahí el efecto sería casi una extrapolación, y sus pesos pueden dispararse. Por eso
truncamos los pesos y usamos *overlap weights* como análisis alternativo (sección 5).

### 🧪 Ejercicio 3
Calcula `pd.Series(ps).groupby(t_obs).describe()`. ¿Qué grupo tiene el PS medio más alto? ¿Tiene sentido?
""")

# ---------------------------------------------------------------------------------------------
md("""
## 5. Ponderación: fabricar una población "como si fuera aleatorizada"

**IPTW:** cada persona pesa 1 / P(recibir lo que recibió). Un **no tratado** con PS 0,9 era "raro"
(lo esperable era tratarlo), así que **representa a muchos** y pesa mucho.

- **Estabilizados:** se multiplican por la proporción de tratados, para que la suma de pesos se parezca al tamaño real.
- **Truncados** al percentil 99: evitan que unas pocas personas dominen el análisis.
- **Tamaño muestral efectivo (ESS):** el "precio" de ponderar.
""")

code("""
def ess(w):
    return w.sum() ** 2 / (w**2).sum()

w_raw = iptw_weights(ps, t_obs, stabilized=True, truncate=None)
w_iptw = iptw_weights(ps, t_obs, stabilized=True, truncate=99)
w_ow = overlap_weights(ps, t_obs)

pd.DataFrame(
    {
        "peso máximo": [w_raw.max(), w_iptw.max(), w_ow.max()],
        "ESS toman": [ess(w_raw[t_obs == 1]), ess(w_iptw[t_obs == 1]), ess(w_ow[t_obs == 1])],
        "ESS no toman": [ess(w_raw[t_obs == 0]), ess(w_iptw[t_obs == 0]), ess(w_ow[t_obs == 0])],
    },
    index=["IPTW sin truncar", "IPTW truncado p99", "Overlap weights"],
)
""")

md("""
Los 765 no tratados "valen" como ~470 tras ponderar: la información se concentra en los menos típicos.

**Overlap weights** (tratado: 1 − PS; no tratado: PS) dan más peso a quien está en **equilibrio
clínico** (PS cerca de 0,5). Son siempre estables, pero estiman el efecto en *esa* población, no en
toda: es otra pregunta (otro *estimando*).

### 🧪 Ejercicio 4
Prueba `iptw_weights(ps, t_obs, stabilized=False)`. ¿Cómo cambian el peso máximo y la suma de los pesos?
""")

# ---------------------------------------------------------------------------------------------
md("""
## 6. ¿Ha funcionado? Balance de covariables

**SMD (diferencia de medias estandarizada)** = diferencia de medias / desviación típica.
Por debajo de **0,1** se considera balanceado. **Si no hay balance, no se reporta el efecto.**
""")

code("""
balance = pd.DataFrame(
    {
        "sin ponderar": standardized_mean_differences(x, t_obs),
        "IPTW": standardized_mean_differences(x, t_obs, w_iptw),
        "overlap": standardized_mean_differences(x, t_obs, w_ow),
    }
)
main = balance[~balance.index.str.endswith("_missing")].abs().sort_values("sin ponderar")

fig, ax = plt.subplots(figsize=(7, 6))
yy = np.arange(len(main))
for col, color in [("sin ponderar", ORANGE), ("IPTW", BLUE), ("overlap", AQUA)]:
    ax.scatter(main[col], yy, color=color, s=30, label=col, zorder=3)
ax.axvline(0.1, ls="--", color=GREY, lw=1)
ax.set_yticks(yy, main.index)
ax.set_xlabel("|SMD|")
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.show()
balance.abs().max()
""")

md("""
Antes: varias variables por encima de 0,1 (antihipertensivos 0,66, edad 0,53…).
Después: todas por debajo de 0,1. **Los dos grupos ponderados son comparables en lo medido.**
Lo *no medido* no lo podemos comprobar: es el supuesto que discutiremos en la sección 10.
""")

# ---------------------------------------------------------------------------------------------
md("""
## 7. El tiempo: censura y riesgos competitivos

- **Censura:** los participantes de 2013 solo tienen ~6 años de seguimiento hasta 2019.
- **Riesgos competitivos:** quien muere de cáncer ya **no puede** morir de causa cardiovascular.

Si tratamos esas otras muertes como censura (Kaplan–Meier), suponemos que esas personas *podrían*
haber muerto de causa CV más tarde, y **sobreestimamos** el riesgo. Aalen–Johansen lo hace bien.
""")

code("""
grid = np.arange(0, HORIZON + 1, 3)
time = df["months_followup"].to_numpy()
cause = df["cause_cvd"].to_numpy()                # 1 = muerte CV, 2 = otra muerte, 0 = vivo
cause_km = np.where(cause == 2, 0, cause)         # "trampa": otras muertes como si fueran censura

aj = weighted_cumulative_incidence(time, cause, 1, np.ones(len(df)), grid)
km = weighted_cumulative_incidence(time, cause_km, 1, np.ones(len(df)), grid)

fig, ax = plt.subplots(figsize=(7, 3.5))
ax.step(grid / 12, km, where="post", color=ORANGE, lw=2, label="1 − Kaplan–Meier (otras muertes = censura)")
ax.step(grid / 12, aj, where="post", color=BLUE, lw=2, label="Aalen–Johansen (riesgos competitivos)")
ax.set_xlabel("Años desde el examen")
ax.set_ylabel("Riesgo acumulado de muerte CV")
ax.legend(frameon=False)
plt.show()
print(f"Riesgo a 10 años: Kaplan–Meier {km[-1]:.2%} vs Aalen–Johansen {aj[-1]:.2%}")
""")

md("""
### 🧪 Ejercicio 5
La diferencia es pequeña porque a 10 años, en 40–79 años, hay pocas muertes no cardiovasculares.
Cambia `HORIZON` a 179 meses (todo el seguimiento) en esta celda y compara. ¿Crece la diferencia?
""")

# ---------------------------------------------------------------------------------------------
md("""
## 8. El efecto, y cómo cambia según lo que ajustes

Función que hace todo el *pipeline* con un conjunto de confusores y un tipo de pesos, y devuelve el
riesgo a 10 años en cada grupo y el riesgo relativo (RR < 1 = el tratamiento protege).
""")

code("""
def estimate(confounders, weighting="iptw", data=df):
    t_ = data["treated"].to_numpy()
    if weighting == "crude" or not confounders:
        w = np.ones(len(data))
    else:
        x_ = prepare_covariates(data, confounders)
        ps_ = propensity_scores(x_, t_)
        w = overlap_weights(ps_, t_) if weighting == "overlap" else iptw_weights(ps_, t_, truncate=99)
    time_, cause_ = data["months_followup"].to_numpy(), data["cause_cvd"].to_numpy()
    r1 = weighted_cumulative_incidence(time_[t_ == 1], cause_[t_ == 1], 1, w[t_ == 1], [HORIZON])[0]
    r0 = weighted_cumulative_incidence(time_[t_ == 0], cause_[t_ == 0], 1, w[t_ == 0], [HORIZON])[0]
    return pd.Series({"riesgo toman": r1, "riesgo no toman": r0, "RR": r1 / r0})


C = P["confounders"]
pd.DataFrame(
    {
        "sin ajustar": estimate([], "crude"),
        "IPTW": estimate(C, "iptw"),
        "overlap weights": estimate(C, "overlap"),
    }
).T
""")

md("""
El ajuste **invierte** el resultado: de "perjudica" (RR > 1) a "protege" (RR ≈ 0,72).

### 🧪 Ejercicio 6: ajustar por un mediador (el error típico)
""")

code("""
with_mediators = C + ["total_chol", "hdl"]
pd.DataFrame(
    {"IPTW correcto": estimate(C), "IPTW + colesterol (¡mediador!)": estimate(with_mediators)}
).T
""")

md("""
El RR pasa de 0,72 a ~0,61: el tratamiento parece **más** protector. Al ajustar por el colesterol
medido *después* de tratar, comparas tratados y no tratados con el mismo colesterol "alcanzado": los no
tratados con ese colesterol son un grupo distinto (otro perfil de riesgo), y la comparación deja de
tener interpretación causal. El efecto se **distorsiona** (aquí exagerando el beneficio; en otros casos
podría ocultarlo). Por eso **no** se ajusta por mediadores ni por nada medido tras el tratamiento.

### 🧪 Ejercicio 7: ¿qué confusores importan más?
Quitamos uno a uno y vemos cuánto se mueve el RR. Los que más lo mueven son los confusores más fuertes.
""")

code("""
base_rr = estimate(C)["RR"]
drops = {c: estimate([v for v in C if v != c])["RR"] - base_rr for c in C}
pd.Series(drops, name="cambio en RR al quitarlo").sort_values(key=abs, ascending=False).head(8)
""")

md("""
Prueba también a **ajustar solo por la edad** (`estimate(["age"])`). ¿Cuánta confusión elimina un
único confusor? ¿Y `estimate(["age", "bp_medication", "hypertension_dx", "diabetes"])`?
""")

# ---------------------------------------------------------------------------------------------
md("""
## 9. Incertidumbre: bootstrap

Repetimos el análisis sobre remuestreos de las personas, **reajustando el *propensity score*
cada vez**. Así el intervalo incluye la incertidumbre de *todo* el proceso. (Aquí 200 réplicas para
ir rápido; el análisis oficial usa 500.)
""")

code("""
rng = np.random.default_rng(42)
boot = []
for _ in range(200):
    sample = df.sample(len(df), replace=True, random_state=int(rng.integers(1e9))).reset_index(drop=True)
    boot.append(estimate(C, "iptw", data=sample)["RR"])
boot = np.array(boot)
lo, hi = np.percentile(boot, [2.5, 97.5])

fig, ax = plt.subplots(figsize=(7, 3))
ax.hist(boot, bins=30, color=BLUE, alpha=0.8)
ax.axvline(1, ls="--", color=GREY)
ax.set_xlabel("RR en cada réplica bootstrap")
plt.show()
print(f"RR = {estimate(C)['RR']:.2f}  (IC95% bootstrap {lo:.2f}–{hi:.2f})")
""")

md("""
El intervalo **incluye el 1**: con ~120 eventos, los datos son **compatibles** tanto con un efecto
protector parecido al de los ensayos como con ningún efecto. Conclusión honesta: *no concluyente*.
""")

# ---------------------------------------------------------------------------------------------
md("""
## 10. Sensibilidad: ¿y si falta un confusor que no medimos?

Todo lo anterior supone **intercambiabilidad**: que no queda ningún confusor importante sin medir.
Eso **no se puede comprobar con los datos**. Dos herramientas para ponerlo a prueba:

**E-value:** la fuerza mínima (en escala de riesgo relativo) que debería tener un confusor no medido,
asociado **tanto** al tratamiento **como** a la muerte, para explicar todo el efecto observado.
""")

code("""
rr = estimate(C)["RR"]
ev_point, ev_ci = e_value(rr, hi if rr < 1 else lo)
print(f"RR {rr:.2f} -> E-value {ev_point:.2f}; para el límite del IC: {ev_ci:.2f}")
for r in [0.9, 0.72, 0.5, 0.3]:
    print(f"  un RR de {r:.2f} necesitaría un confusor oculto de fuerza {e_value(r)[0]:.2f}")
""")

md("""
Cuanto más lejos del 1 está el efecto, más fuerte tendría que ser el confusor oculto para explicarlo.
Como el IC incluye el 1, su E-value es 1: no hace falta ningún confusor para "explicar" un efecto que
ya podría ser nulo.

**Control negativo:** un desenlace que el tratamiento **no puede** cambiar (morir en un accidente).
Si saliera "protector", delataría que quienes toman el tratamiento son simplemente más cuidadosos
con su salud (**sesgo del usuario sano**).
""")

code("""
accidents = df["cause_nco"] == 1
print("Muertes por accidente por grupo:", accidents.groupby(df["treated"]).sum().to_dict())
""")

md("""
Con tan pocos eventos, cualquier estimación sería ruido: el control negativo aquí **no informa**.
Lo honesto es decirlo, no sacar conclusiones de él.

---

## ✅ Autoevaluación

1. ¿Por qué la comparación ingenua sale RR > 1 si el tratamiento protege?
2. ¿Por qué restringimos a personas a las que **se recomendó** el tratamiento?
3. ¿Qué es un mediador y por qué no se ajusta? Pon el ejemplo de este análisis.
4. ¿Qué te dice un SMD de 0,66? ¿Y uno de 0,08?
5. ¿Por qué usamos Aalen–Johansen y no Kaplan–Meier?
6. ¿Qué significa un E-value de 2,1?
7. ¿Qué es un usuario prevalente y por qué sesga hacia el beneficio?
8. Si tuvieras datos de **cuándo** empezó cada uno el tratamiento, ¿cómo cambiarías el diseño?

> Referencia principal: Hernán & Robins, *Causal Inference: What If* (libro gratuito en la web de
> Miguel Hernán). Diseño: Hernán & Robins (2016), *Am J Epidemiol*, "Using Big Data to Emulate a
> Target Trial When a Randomized Trial Is Not Available".
""")

nb = nbf.v4.new_notebook()
nb.cells = cells
nb.metadata["kernelspec"] = {
    "name": "nhanes-cv-risk",
    "display_name": "Python (nhanes-cv-risk)",
    "language": "python",
}
NotebookClient(
    nb, timeout=900, kernel_name="nhanes-cv-risk", resources={"metadata": {"path": str(HERE)}}
).execute()
nbf.write(nb, OUT)
print(f"Notebook written and executed: {OUT}")
