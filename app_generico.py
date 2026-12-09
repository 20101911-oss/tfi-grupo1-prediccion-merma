"""Interfaz genérica — PLAN B del ambiente de producción (GitHub Codespaces).

La interfaz principal del equipo es su propio app.py, generado con IA y probado en el notebook
TFI_Despliegue_del_modelo. Si ese app.py falla y no hay tiempo de corregirlo, este archivo arma una interfaz
básica a partir de config_app.json (que el notebook genera desde los datos de entrenamiento).

Sirve para las tres modalidades del trabajo final:
  clasificacion  → probabilidad + decisión con el umbral de negocio
  regresion      → valor estimado + intervalo
  segmentacion   → segmento asignado + acción sugerida

Uso:  python app_generico.py   →  puerto 7860 (hacerlo Público en la pestaña Ports)
"""
import csv, datetime, json, os, sys, time

import gradio as gr
import mlflow.pyfunc
import pandas as pd
import yaml

CARPETA_MODELO = "modelo"
CONFIG = "config_app.json"
REGISTRO = "inferencias.csv"
PLANTILLA_LOTE = "plantilla_lote.csv"

# --- 1. Verificaciones de producción -------------------------------------------------------------
if not os.path.exists(os.path.join(CARPETA_MODELO, "MLmodel")):
    sys.exit("No se encontró modelo/MLmodel. Suba la carpeta 'modelo' al repositorio (notebook TFI_Despliegue_del_modelo, Parte 6).")
if not os.path.exists(CONFIG):
    sys.exit("No se encontró config_app.json. Súbalo junto con la carpeta 'modelo' (notebook TFI_Despliegue_del_modelo, Parte 6).")

with open(CONFIG, encoding="utf-8") as f:
    cfg = json.load(f)

with open(os.path.join(CARPETA_MODELO, "python_env.yaml")) as f:
    py_modelo = str(yaml.safe_load(f)["python"])
py_actual = f"{sys.version_info.major}.{sys.version_info.minor}"
if not py_modelo.startswith(py_actual):
    print(f"⚠  El modelo se entrenó con Python {py_modelo} y producción usa {py_actual}. "
          "Ajuste la imagen en .devcontainer/devcontainer.json si la carga falla.")

modelo = mlflow.pyfunc.load_model(CARPETA_MODELO)
MODALIDAD = cfg["modalidad"]
CAMPOS = cfg["campos"]
COLS = [c["columna"] for c in CAMPOS]
print(f"✔ Modelo cargado desde {CARPETA_MODELO}/ · modalidad: {MODALIDAD} · {len(COLS)} variables de entrada")


# --- 2. Regla de negocio (lee sus parámetros de config_app.json) ---------------------------------
def a_tabla(filas):
    """Convierte filas crudas en un DataFrame con los tipos que espera la firma del modelo."""
    df = pd.DataFrame(filas, columns=COLS)
    for c in CAMPOS:
        if c["tipo"] == "numero":
            df[c["columna"]] = pd.to_numeric(df[c["columna"]], errors="raise").astype("float64")
        else:
            df[c["columna"]] = df[c["columna"]].astype(str).str.strip()
    return df


def categorias_no_vistas(df):
    """La firma valida columnas y tipos, no categorías: eso lo hace la app."""
    avisos = []
    for c in CAMPOS:
        if c["tipo"] == "categoria":
            nuevas = set(df[c["columna"]]) - set(c["opciones"])
            if nuevas:
                avisos.append(f"{c['etiqueta']}: {', '.join(sorted(nuevas)[:3])}")
    return avisos


def interpretar(salida):
    """Traduce la salida del modelo a (resultado, recomendación) según la modalidad."""
    if MODALIDAD == "clasificacion":
        k = cfg["clasificacion"]
        clases = k["clases"]
        probs = [float(p) for p in salida]
        if len(clases) == 2:
            p = probs[clases.index(k["clase_positiva"])]
            return round(p, 3), (k["accion_si"] if p >= k["umbral"] else k["accion_no"])
        i = max(range(len(probs)), key=probs.__getitem__)
        accion = k.get("acciones", {}).get(clases[i], "")
        return f"{clases[i]} ({probs[i]:.0%})", accion
    if MODALIDAD == "regresion":
        k = cfg["regresion"]
        v = float(salida)
        d = k.get("decimales", 2)
        inf, sup = v + k["residuo_inferior"], v + k["residuo_superior"]
        return round(v, d), f"Entre {inf:,.{d}f} y {sup:,.{d}f} {k.get('unidad', '')} ({k.get('nivel_intervalo', '80 %')})"
    # segmentación
    seg = cfg["segmentacion"]["segmentos"].get(str(int(salida)), {})
    return seg.get("nombre", f"Segmento {int(salida)}"), seg.get("accion", "")


def registrar(origen, fila, resultado, recomendacion, ms):
    nuevo = not os.path.exists(REGISTRO)
    with open(REGISTRO, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "origen"] + COLS + ["resultado", "recomendacion", "ms"])
        w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), origen] + list(fila)
                   + [resultado, recomendacion, round(ms, 1)])


# --- 3. Consulta individual (formulario) ---------------------------------------------------------
def predecir(*valores):
    try:
        df = a_tabla([list(valores)])
    except Exception:
        return None, "No se pudo evaluar: revise los datos ingresados", ""
    avisos = categorias_no_vistas(df)
    if avisos:
        return None, "Valor no conocido por el modelo → " + "; ".join(avisos), ""
    t0 = time.perf_counter()
    try:
        salida = modelo.predict(df)[0]
    except Exception as e:
        return None, f"El modelo rechazó la consulta: {str(e)[:200]}", ""
    ms = (time.perf_counter() - t0) * 1000
    resultado, recomendacion = interpretar(salida)
    registrar("formulario/API", df.iloc[0].tolist(), resultado, recomendacion, ms)
    return resultado, recomendacion, f"{ms:.0f} ms"


def control(c):
    etiqueta = c["etiqueta"]
    if c["tipo"] == "categoria":
        if c.get("control") == "texto":
            return gr.Textbox(value=c["valor"], label=etiqueta)
        return gr.Dropdown(c["opciones"], value=c["valor"], label=etiqueta, filterable=True)
    if c.get("control") == "casilla":
        return gr.Checkbox(value=bool(c["valor"]), label=etiqueta)
    if c.get("control") == "slider":
        return gr.Slider(c["min"], c["max"], value=c["valor"], step=c.get("paso", 1), label=etiqueta)
    return gr.Number(value=c["valor"], label=etiqueta)


ETIQUETA_RESULTADO = {
    "clasificacion": cfg.get("clasificacion", {}).get("etiqueta_resultado", "Probabilidad"),
    "regresion": f"Estimación ({cfg.get('regresion', {}).get('unidad', '')})".replace(" ()", ""),
    "segmentacion": "Segmento asignado",
}[MODALIDAD]
ETIQUETA_RECOMENDACION = {"clasificacion": "Recomendación", "regresion": "Intervalo",
                          "segmentacion": "Acción sugerida"}[MODALIDAD]
es_numero = MODALIDAD == "regresion" or (MODALIDAD == "clasificacion"
                                         and len(cfg["clasificacion"]["clases"]) == 2)

individual = gr.Interface(
    fn=predecir,
    inputs=[control(c) for c in CAMPOS],
    outputs=[gr.Number(label=ETIQUETA_RESULTADO) if es_numero else gr.Textbox(label=ETIQUETA_RESULTADO),
             gr.Textbox(label=ETIQUETA_RECOMENDACION),
             gr.Textbox(label="Tiempo de respuesta")],
    title=cfg["titulo"],
    description=cfg.get("descripcion", ""),
    api_name="predecir",
    flagging_mode="never",
)


# --- 4. Consulta en lote (archivo CSV) -----------------------------------------------------------
pd.DataFrame([[c["valor"] for c in CAMPOS]] * 3, columns=COLS).to_csv(PLANTILLA_LOTE, index=False)


def leer_csv(ruta):
    for cod in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(ruta, sep=None, engine="python", encoding=cod)   # detecta , o ;
        except UnicodeDecodeError:
            continue
    raise ValueError("No se pudo leer el archivo")


def predecir_lote(archivo):
    if archivo is None:
        return None, None, "Suba un archivo CSV con las columnas de la plantilla"
    df_in = leer_csv(archivo)
    faltan = [c for c in COLS if c not in df_in.columns]
    if faltan:
        return None, None, f"Faltan columnas: {', '.join(faltan)}. Use la plantilla."
    try:
        df = a_tabla(df_in[COLS].values.tolist())
    except Exception:
        return None, None, "Hay valores no numéricos en columnas numéricas"
    t0 = time.perf_counter()
    salidas = modelo.predict(df)
    ms = (time.perf_counter() - t0) * 1000
    pares = [interpretar(s) for s in salidas]
    out = df_in.copy()
    out[ETIQUETA_RESULTADO] = [p[0] for p in pares]
    out[ETIQUETA_RECOMENDACION] = [p[1] for p in pares]
    for i, fila in df.iterrows():
        registrar("lote", fila.tolist(), pares[i][0], pares[i][1], ms / len(df))
    ruta = "resultados_lote.csv"
    out.to_csv(ruta, index=False, encoding="utf-8-sig")
    avisos = categorias_no_vistas(df)
    resumen = f"{len(df)} registros evaluados en {ms:.0f} ms"
    if avisos:
        resumen += " · ⚠ categorías no vistas en entrenamiento (revise esas filas): " + "; ".join(avisos)
    return out.head(50), ruta, resumen


lote = gr.Interface(
    fn=predecir_lote,
    inputs=gr.File(label="Archivo CSV (mismas columnas que la plantilla)", file_types=[".csv"]),
    outputs=[gr.Dataframe(label="Vista previa (primeras 50 filas)"),
             gr.File(label="Descargar resultados"),
             gr.Textbox(label="Resumen")],
    title=cfg["titulo"] + " · lote",
    description="Para procesos en lote: suba un CSV y descargue el mismo archivo con el resultado y la "
                "recomendación de cada fila. El ejemplo de abajo es la plantilla con las columnas correctas.",
    examples=[[PLANTILLA_LOTE]],
    cache_examples=False,
    api_name="predecir_lote",
    flagging_mode="never",
)

app = gr.TabbedInterface([individual, lote], ["Consulta individual", "Lote (CSV)"], title=cfg["titulo"])

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
