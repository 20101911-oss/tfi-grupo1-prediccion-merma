"""TFI Grupo 1 | Sistema predictivo de merma y refile.

Despliegue de inferencia, no entrenamiento. Colocar junto a modelo/ (MLflow)
y config_app.json (exportados por S13). No usa ERP, Drive ni datos históricos.
API pública de Gradio: /predecir, 15 argumentos, porcentaje y recomendación.

Compatibilidad S13: fila_para_api() del notebook oficial convierte los
faltantes categóricos a "nan" (la app los normaliza a np.nan). En cambio,
float('nan') no es JSON válido y algunos clientes HTTP lo rechazan antes
de llegar a la app. Si la prueba oficial contiene faltantes numéricos,
serializar esos valores como None en fila_para_api, sin cambiar el orden
de entradas ni el DataFrame que se usa para la predicción directa.
Los ejemplos del test con categorías fuera del dominio de train o campos
críticos faltantes se rechazan por la regla operativa del prompt, aunque
el pipeline directo pueda generar un valor. No relajar esta validación.

Entorno del curso: Python 3.13, gradio==6.32.0, mlflow==3.18.0,
gradio_client==2.7.2 y versiones exactas de modelo/requirements.txt.
Adicionales: shap==0.54.1, scipy (versión compatible con el modelo),
google-genai (versión utilizada en etapa 6). Instalar fuera de este archivo.
SHAP y Gemini son opcionales en ejecución; nunca sustituyen el predictor.

Revisión 1.1: configuración definitiva V02 del notebook 03. Rangos, dominios,
intervalo y parámetros operativos/económicos provienen de config_app.json.
Se valida la coherencia con el contrato fijo de 15 predictores y la estrategia
combinada; no se aceptan silenciosamente políticas incompatibles.
DOBLADO es válido para el campeón; no está en el mapa externo V02. Se usa
la plantilla local con los factores disponibles, sin generalizar ni enviar a
Gemini. La adaptación no altera el protocolo histórico ni su evaluación.
Costo de intervención y proporción evitable son supuestos del análisis de
negocio, no filtros de elegibilidad ni criterios de ranking de la app.
No se crean categorías ni costos de respaldo. Si falta una referencia,
se conserva la predicción y se informa la limitación.
No publicar datos reales ni inferencias.csv en repositorios o demos públicos.
"""
from __future__ import annotations

import csv
import json
import math
import os
import re
import unicodedata
import tempfile
import shutil
import threading
import logging
from datetime import datetime, date
from pathlib import Path
from zoneinfo import ZoneInfo
from html import escape

import gradio as gr
import mlflow.pyfunc
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
MODEL_DIR = BASE / "modelo"
CONFIG_PATH = BASE / "config_app.json"
LOG_PATH = BASE / "inferencias.csv"
PREDICTORES = [
    "CANT_PEDIDO", "PRO_NOMBRE", "UND_PEDIDO", "ESTRUCTURA", "TP_ESTRUCT",
    "PLAN_MATERIAL", "PLAN_ANCHO", "PLAN_GRAMAJE", "CILINDRO", "COLORES",
    "MEDIDACORTE", "TIPO SELLO", "TIPO IMP", "MAQUINA", "TURNO",
]
NUM = ["CANT_PEDIDO", "PLAN_ANCHO", "PLAN_GRAMAJE", "CILINDRO", "MEDIDACORTE"]
CAT = [c for c in PREDICTORES if c not in NUM]
LIMA = ZoneInfo("America/Lima")
LOG_LOCK = threading.Lock()
MODEL_LOCK = threading.RLock()
LOGGER = logging.getLogger("tfi_grupo1")


def ahora():
    return datetime.now(LIMA).isoformat(timespec="seconds")


def nulo(v):
    # S13 fila_para_api transforma np.nan categórico en "nan". Deshacer esa
    # serialización, no introducir una categoría ni hacer imputación externa.
    if v is None or v is pd.NA:
        return True
    if isinstance(v, str):
        return v.strip() in {"", MARCADOR, "nan", "<NA>", "None", "NaN"}
    try:
        return bool(pd.isna(v))
    except (TypeError, ValueError):
        return False


def numero(v):
    if nulo(v) or isinstance(v, (bool, np.bool_)):
        return None
    try:
        f = float(v)
        return f if math.isfinite(f) else None
    except (ValueError, TypeError, OverflowError):
        return None


def normalizar_clave(v):
    return "" if nulo(v) else str(v).strip().upper()


def fecha_valida(v):
    if nulo(v):
        return None
    if isinstance(v, datetime):
        return v.date().isoformat()
    if isinstance(v, date):
        return v.isoformat()
    texto = str(v).strip()
    # Formato ISO o día/mes/año (Perú). Sin inferir meses/días de modo ambiguo.
    for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(texto, fmt).date().isoformat()
        except ValueError:
            pass
    return None


def cargar_configuracion():
    """Leer el JSON definitivo; fallar con diagnóstico ante contrato incompatible.

    La firma y la semántica de la estrategia son invariantes de despliegue;
    los valores numéricos y dominios se leen, nunca se recalibran aquí.
    """
    with CONFIG_PATH.open(encoding="utf-8-sig") as f:
        config = json.load(f)
    def exigir(condicion, campo):
        if not condicion:
            raise ValueError(f"config_app.json: {campo} ausente o incompatible con el contrato V02.")
    def real(valor, campo):
        exigir(type(valor) in (int, float) and math.isfinite(valor), campo)
        return float(valor)
    exigir(config.get("modalidad") == "regresion", "modalidad")
    campos = config.get("campos", [])
    exigir([c.get("columna") for c in campos] == PREDICTORES, "orden de los 15 campos")
    pol = config.get("politica_operativa", {})
    reg = config.get("regresion", {})
    eco = config.get("economia", {})
    criticos = pol.get("campos_criticos", [])
    exigir(isinstance(criticos, list) and set(criticos) == {"CANT_PEDIDO", "PRO_NOMBRE", "MAQUINA", "TURNO"}
           and len(criticos) == len(set(criticos)), "campos_criticos")
    exigir(isinstance(pol.get("marcador_faltante"), str) and bool(pol["marcador_faltante"].strip()), "marcador_faltante")
    for campo in ("cantidad_solicitada_positiva", "comparar_umbrales_sin_redondear", "requiere_revision_humana"):
        exigir(pol.get(campo) is True, campo)
    exigir(pol.get("priorizacion_individual_confirmada") is False, "priorizacion_individual_confirmada")
    exigir(pol.get("estrategia") == "Combinada", "estrategia")
    exigir(pol.get("criterio_ranking") == "Costo estimado de perdida descendente", "criterio_ranking")
    inferior = real(reg.get("limite_inferior"), "limite_inferior")
    superior = real(reg.get("limite_superior"), "limite_superior")
    umbral = real(pol.get("umbral_preventivo_pct"), "umbral_preventivo_pct")
    limite = real(pol.get("limite_empresarial_pct"), "limite_empresarial_pct")
    exigir(0 <= inferior <= umbral < limite <= superior <= 100, "límites y umbrales")
    ri = real(reg.get("residuo_inferior"), "residuo_inferior")
    rs = real(reg.get("residuo_superior"), "residuo_superior")
    exigir(ri <= rs, "orden de los residuos")
    exigir(0 < real(reg.get("cobertura_nominal"), "cobertura_nominal") < 1, "cobertura_nominal")
    exigir(reg.get("unidad") == "%" and reg.get("origen_calibracion") == "Validacion", "unidad/origen_calibracion")
    exigir(type(reg.get("decimales")) is int and 0 <= reg["decimales"] <= 10, "decimales")
    exigir(type(pol.get("capacidad_diaria")) is int and pol["capacidad_diaria"] > 0, "capacidad_diaria")
    exigir(eco.get("moneda") == "PEN" and eco.get("origen_referencias") == "Entrenamiento", "moneda/origen_referencias")
    exigir(type(eco.get("min_registros_segmento")) is int and eco["min_registros_segmento"] > 0, "min_registros_segmento")
    exigir(real(eco.get("costo_intervencion_s"), "costo_intervencion_s") >= 0, "costo_intervencion_s")
    exigir(0 <= real(eco.get("proporcion_evitable"), "proporcion_evitable") <= 1, "proporcion_evitable")
    aux = eco.get("campo_auxiliar", {})
    exigir(aux.get("columna") == "KG_BRUTOS_PLAN" and aux.get("es_predictor") is False
           and aux.get("tipo") == "numero" and aux.get("requiere_valor_positivo") is True
           and "valor_inicial" in aux and aux["valor_inicial"] is None, "campo_auxiliar")
    opciones = {}
    for c in campos:
        nombre = c["columna"]
        exigir(isinstance(c.get("etiqueta"), str) and bool(c["etiqueta"].strip()), f"etiqueta {nombre}")
        exigir(c.get("obligatorio") is (nombre in criticos) and c.get("permite_faltante") is (nombre not in criticos), f"obligatoriedad {nombre}")
        exigir("valor_inicial_app" in c and c["valor_inicial_app"] is None, f"valor_inicial_app {nombre}")
        if nombre in CAT:
            exigir(c.get("tipo") == "categoria" and isinstance(c.get("opciones"), list) and bool(c["opciones"])
                   and all(isinstance(v, str) and v.strip() for v in c["opciones"]), f"opciones {nombre}")
            exigir(len({v.strip() for v in c["opciones"]}) == len(c["opciones"]), f"opciones duplicadas {nombre}")
            opciones[nombre] = list(c["opciones"])
        else:
            exigir(c.get("tipo") == "numero" and c.get("rango_referencial") is True, f"tipo/rango {nombre}")
            exigir(real(c.get("min"), f"min {nombre}") <= real(c.get("max"), f"max {nombre}"), f"rango {nombre}")
    return config, opciones


CFG, OPCIONES = cargar_configuracion()
CAMPOS = {c["columna"]: c for c in CFG["campos"]}
POLITICA = CFG["politica_operativa"]
REGRESION = CFG["regresion"]
ECONOMIA = CFG["economia"]
AUXILIAR = ECONOMIA["campo_auxiliar"]
CRITICOS = set(POLITICA["campos_criticos"])
MARCADOR = POLITICA["marcador_faltante"]
CANTIDAD_POSITIVA = POLITICA["cantidad_solicitada_positiva"]
COLUMNAS_CSV = ["FECHA", "ORDEN", "ID_EJECUCION", *PREDICTORES, AUXILIAR["columna"]]
RANGOS = {c: (CAMPOS[c]["min"], CAMPOS[c]["max"]) for c in NUM}
ETIQUETAS = {c: CAMPOS[c]["etiqueta"] for c in PREDICTORES}
UMBRAL = float(POLITICA["umbral_preventivo_pct"])
LIMITE = float(POLITICA["limite_empresarial_pct"])
CAPACIDAD = POLITICA["capacidad_diaria"]
RESIDUO_P10 = float(REGRESION["residuo_inferior"])
RESIDUO_P90 = float(REGRESION["residuo_superior"])
LIMITE_INFERIOR = float(REGRESION["limite_inferior"])
LIMITE_SUPERIOR = float(REGRESION["limite_superior"])
COBERTURA_PCT = float(REGRESION["cobertura_nominal"]) * 100
DECIMALES = REGRESION["decimales"]
MIN_REGISTROS_SEGMENTO = ECONOMIA["min_registros_segmento"]
COSTO_INTERVENCION = float(ECONOMIA["costo_intervencion_s"])
PROPORCION_EVITABLE = float(ECONOMIA["proporcion_evitable"])
DOMINIOS = {c: {v.strip() for v in opciones if not nulo(v)} for c, opciones in OPCIONES.items()}


def cargar_referencias(config):
    """Adaptador de JSON para las referencias ya calculadas en train.

    Formato recomendado (dentro de economia o referencias_economicas):
      referencias_proceso_material: lista de objetos con PRO_NOMBRE,
        PLAN_MATERIAL y COSTO_MEDIANO; o mapa proceso -> material -> costo;
        o mapa con clave 'proceso|material'.
      referencias_proceso: mapa proceso -> costo; o lista de objetos.
      costo_global_referencial_s_kg: número positivo.
    También admite los nombres de las tablas originales del notebook y
    registros con COSTO_REFERENCIAL_KG/costo_s_kg. Si hay indicador de soporte
    se respeta; no se selecciona una referencia marcada como no utilizable.
    Ante referencias duplicadas contradictorias, se anula esa clave.
    """
    par, proc, globales = {}, {}, []
    avisos = []
    conflictos_par, conflictos_proc = set(), set()
    k_par = {"referencias_proceso_material", "costos_por_proceso_material", "costo_por_proceso_material",
             "por_proceso_material", "proceso_material", "costos_proceso_material",
             "referencias_por_proceso_material", "costo_proceso_material_s_kg"}
    k_proc = {"referencias_proceso", "costos_por_proceso", "costo_por_proceso", "por_proceso",
              "proceso", "costos_proceso", "referencias_por_proceso", "costo_proceso_s_kg"}
    k_global = {"costo_global_referencial_s_kg", "costo_global_kg", "costo_global", "global_s_kg",
                "costo_global_s_kg", "referencia_global", "global", "costo_global_referencial"}
    contenedores = {"economia", "economica", "economico", "estimacion_economica", "referencias_economicas",
                    "costos", "costos_referenciales", "referencias_costos", "costos_referenciales_kg",
                    "regla_negocio", "priorizacion", "referencias", "configuracion_campeon", "regresion"}

    def costo(v):
        if isinstance(v, dict):
            d = {str(k).lower(): x for k, x in v.items()}
            soporte = d.get("referencia_utilizable")
            if soporte is not None and str(soporte).strip().lower() not in {"true", "1", "si", "sí"}:
                return None
            # Las tablas originales solo admiten referencias segmentadas con el soporte mínimo configurado.
            if "n_registros" in d and (numero(d["n_registros"]) or 0) < MIN_REGISTROS_SEGMENTO:
                return None
            for k in ("costo_mediano", "costo_referencial_kg", "costo_s_kg", "costo_kg", "costo",
                      "mediana", "costo_referencial_s_kg", "valor", "costo_mediano_s_kg", "mediana_s_kg"):
                if k in d:
                    v = d[k]
                    break
            else:
                return None
        f = numero(v)
        return f if f is not None and f > 0 else None

    def insertar(tabla, conflictos, clave, valor):
        v = costo(valor)
        if not clave or (isinstance(clave, tuple) and not all(clave)) or v is None or clave in conflictos:
            return
        if clave in tabla and tabla[clave] != v:
            tabla.pop(clave)
            conflictos.add(clave)
            avisos.append("Referencias económicas contradictorias: clave descartada.")
        else:
            tabla[clave] = v

    def interpretar(valor, por_material):
        tabla, conflictos = (par, conflictos_par) if por_material else (proc, conflictos_proc)
        if isinstance(valor, list):
            for fila in valor:
                if not isinstance(fila, dict):
                    continue
                d = {str(k).lower(): x for k, x in fila.items()}
                p = normalizar_clave(d.get("pro_nombre", d.get("proceso")))
                m = normalizar_clave(d.get("plan_material", d.get("material")))
                insertar(tabla, conflictos, (p, m) if por_material else p, fila)
        elif isinstance(valor, dict):
            for k, v in valor.items():
                if not por_material:
                    insertar(tabla, conflictos, normalizar_clave(k), v)
                elif "|" in k:
                    partes = k.split("|")
                    if len(partes) == 2:
                        insertar(tabla, conflictos, tuple(normalizar_clave(x) for x in partes), v)
                elif isinstance(v, dict):
                    for material, cv in v.items():
                        insertar(tabla, conflictos, (normalizar_clave(k), normalizar_clave(material)), cv)

    def recorrer(nodo, contexto=False):
        if not isinstance(nodo, dict):
            return
        for clave, valor in nodo.items():
            k = str(clave).lower()
            # Los nombres cortos solo se interpretan dentro de una sección económica.
            if k in k_par and (contexto or k not in {"proceso_material", "por_proceso_material"}):
                interpretar(valor, True)
            elif k in k_proc and (contexto or k not in {"proceso", "por_proceso"}):
                interpretar(valor, False)
            elif k in k_global and (contexto or k not in {"global", "referencia_global"}):
                v = costo(valor)
                if v is not None:
                    globales.append(v)
            elif k in contenedores:
                recorrer(valor, True)

    recorrer(config)
    global_unico = globales[0] if globales and len(set(globales)) == 1 else None
    if len(set(globales)) > 1:
        avisos.append("Referencia global contradictoria: no se utilizará.")
    if not par:
        avisos.append("No se reconocieron referencias válidas de proceso y material.")
    if not proc:
        avisos.append("No se reconocieron referencias válidas por proceso.")
    if global_unico is None:
        avisos.append("No hay referencia global válida en config_app.json.")
    return par, proc, global_unico, list(dict.fromkeys(avisos))


REF_PAR, REF_PROC, REF_GLOBAL, AVISOS_CONFIG = cargar_referencias(CFG)


def asignar_costo_referencial(proceso, material):
    p, m = normalizar_clave(proceso), normalizar_clave(material)
    if (p, m) in REF_PAR:
        return REF_PAR[(p, m)], "Proceso y material"
    if p in REF_PROC:
        return REF_PROC[p], "Proceso"
    if REF_GLOBAL is not None:
        return REF_GLOBAL, "Global"
    return None, "No disponible"


# Carga única de inferencia. Usar ruta relativa a app.py, no al cwd del usuario.
# El mismo modelo/ es el que inspecciona revisar_contrato() del notebook S13.
try:
    modelo = mlflow.pyfunc.load_model(str(MODEL_DIR))
    MODELO_DISPONIBLE = True
except Exception as exc:
    modelo = None
    MODELO_DISPONIBLE = False
    LOGGER.warning("No se pudo cargar el modelo MLflow (%s).", type(exc).__name__)

pipeline_campeon = None
preprocesador_campeon = None
estimador_campeon = None
explainer_campeon = None
nombres_transformados = []
mapa_variables_shap = []
valor_base_shap = None
SHAP_DISPONIBLE = False


def identificar_variable_original(nombre):
    nombre_limpio = str(nombre).split("__", 1)[-1].removeprefix("missingindicator_")
    for variable in sorted(PREDICTORES, key=len, reverse=True):
        if nombre_limpio == variable or nombre_limpio.startswith(variable + "_"):
            return variable
    raise ValueError("No se pudo identificar una variable transformada.")


def inicializar_shap():
    global pipeline_campeon, preprocesador_campeon, estimador_campeon
    global nombres_transformados, mapa_variables_shap, explainer_campeon, valor_base_shap, SHAP_DISPONIBLE
    if not MODELO_DISPONIBLE:
        return
    try:
        import shap
        # MLflow sklearn ya deserializa el pipeline en su PyFunc. Recuperarlo
        # evita cargar una segunda copia. Si la versión no lo expone, utilizar
        # la carga sklearn oficial UNA sola vez sobre el mismo artefacto local.
        impl = getattr(modelo, "_model_impl", None)
        pipeline_campeon = getattr(impl, "sklearn_model", None)
        if pipeline_campeon is None:
            import mlflow.sklearn
            pipeline_campeon = mlflow.sklearn.load_model(str(MODEL_DIR))
        if list(pipeline_campeon.feature_names_in_) != PREDICTORES:
            raise ValueError("Firma del pipeline distinta del campeón.")
        preprocesador_campeon = pipeline_campeon[:-1]
        estimador_campeon = pipeline_campeon.steps[-1][1]
        if type(estimador_campeon).__name__ != "RandomForestRegressor":
            raise ValueError("El estimador exportado no es el Random Forest esperado.")
        nombres_transformados = preprocesador_campeon.get_feature_names_out()
        mapa_variables_shap = [identificar_variable_original(n) for n in nombres_transformados]
        explainer_campeon = shap.TreeExplainer(estimador_campeon, feature_perturbation="tree_path_dependent")
        base = np.asarray(explainer_campeon.expected_value).ravel()
        if base.size != 1 or not np.isfinite(base[0]):
            raise ValueError("Salida SHAP no escalar.")
        valor_base_shap = float(base[0])
        SHAP_DISPONIBLE = True
    except Exception as exc:
        LOGGER.warning("SHAP no disponible (%s).", type(exc).__name__)


inicializar_shap()


def dataframe_modelo(filas):
    X = pd.DataFrame(filas, columns=PREDICTORES)
    for c in NUM:
        X[c] = X[c].astype("float64")
    for c in CAT:
        # SimpleImputer del campeón usa np.nan y rellena el marcador internamente.
        X[c] = pd.Series([np.nan if nulo(v) else str(v) for v in X[c]], index=X.index, dtype=object)
    return X


def calcular_shap_agrupado(X, predicciones_pyfunc=None):
    if not SHAP_DISPONIBLE:
        raise RuntimeError("SHAP no disponible.")
    from scipy import sparse
    with MODEL_LOCK:
        X_t = preprocesador_campeon.transform(X)
        if sparse.issparse(X_t):
            X_t = X_t.toarray()
        valores = np.asarray(explainer_campeon.shap_values(X_t))
        if valores.ndim == 3 and valores.shape[-1] == 1:
            valores = valores[..., 0]
        if valores.shape != (len(X), len(nombres_transformados)) or not np.isfinite(valores).all():
            raise ValueError("Dimensión SHAP incompatible.")
        df = pd.DataFrame(valores, index=X.index, columns=mapa_variables_shap)
        agrupado = df.T.groupby(level=0, sort=False).sum().T.reindex(columns=PREDICTORES, fill_value=0.0)
        reconstruido = valor_base_shap + agrupado.sum(axis=1).to_numpy()
        np.testing.assert_allclose(reconstruido, pipeline_campeon.predict(X), rtol=1e-5, atol=1e-4)
        if predicciones_pyfunc is not None:
            np.testing.assert_allclose(reconstruido, predicciones_pyfunc, rtol=1e-5, atol=1e-4)
    return agrupado


# Protocolo V02 de la etapa 6: catálogo, prompt, plantilla y validación.

MODELO_API = "gemini-3.5-flash-lite"

acciones_permitidas = {
    "A01": {
        "accion": "Revisar las especificaciones tecnicas",
        "momento": "Antes de la produccion",
        "responsable": "Planeamiento y Produccion"
    },
    "A02": {
        "accion": "Verificar la calidad del material",
        "momento": "Antes de la produccion",
        "responsable": "Produccion y Calidad"
    },
    "A03": {
        "accion": "Verificar la idoneidad de la maquina asignada",
        "momento": "Durante la programacion",
        "responsable": "Planeamiento y Produccion"
    },
    "A04": {
        "accion": "Reforzar la supervision del arranque",
        "momento": "Antes y durante el arranque",
        "responsable": "Produccion"
    },
    "A05": {
        "accion": "Evaluar la conveniencia del turno diurno",
        "momento": "Durante la programacion, si es viable",
        "responsable": "Planeamiento y Produccion"
    }
}

restricciones_llm = [
    "No modificar las cifras proporcionadas por el modelo.",
    "No interpretar el porcentaje estimado como probabilidad.",
    "No inventar causas, datos ni acciones preventivas.",
    "No interpretar las contribuciones SHAP como causalidad.",
    "No ordenar paradas de maquina ni cambios automaticos.",
    "No atribuir responsabilidades a operarios.",
    "No garantizar ahorros economicos.",
    "No recomendar intervenciones si faltan datos criticos.",
    "Mantener la decision final bajo supervision humana."
]

MAX_PALABRAS_LLM = 80

estados_sin_intervencion = {
    "S01": "Mantener los controles habituales de produccion",
    "S02": "Solicitar la informacion necesaria antes de recomendar"
}

etiquetas_variables_llm = {
    "CANT_PEDIDO": "Cantidad solicitada",
    "PRO_NOMBRE": "Tipo de proceso",
    "UND_PEDIDO": "Unidad del pedido",
    "ESTRUCTURA": "Estructura del producto",
    "TP_ESTRUCT": "Tipo de estructura",
    "PLAN_MATERIAL": "Material planificado",
    "PLAN_ANCHO": "Ancho planificado",
    "PLAN_GRAMAJE": "Gramaje planificado",
    "CILINDRO": "Especificacion del cilindro",
    "COLORES": "Configuracion de colores",
    "MEDIDACORTE": "Medida de corte",
    "TIPO SELLO": "Tipo de sello",
    "TIPO IMP": "Tipo de impresion",
    "MAQUINA": "Maquina asignada",
    "TURNO": "Turno asignado"
}

TEMPERATURA_LLM = 0

sistema_llm = """
Eres un asistente especializado en gestion de operaciones
industriales y fabricacion de empaques flexibles.

Tu usuario es el responsable de Planeamiento y Produccion.

Tu finalidad es explicar las estimaciones de merma y refile
y recomendar acciones preventivas antes de la fabricacion.

No eres el modelo predictivo. No recalculas resultados ni
modificas las decisiones de priorizacion.

Explica los resultados con lenguaje profesional, claro,
breve y orientado a la toma de decisiones.

Las decisiones finales corresponden al personal responsable.
"""

catalogo_prompt_llm = "\n".join(
    f"{codigo}: {datos['accion']}. "
    f"Momento: {datos['momento']}."
    for codigo, datos in acciones_permitidas.items()
)

estados_prompt_llm = "\n".join(
    f"{codigo}: {descripcion}."
    for codigo, descripcion
    in estados_sin_intervencion.items()
)

restricciones_prompt_llm = "\n".join(
    f"- {restriccion}"
    for restriccion in restricciones_llm
)

def construir_prompt_llm(entrada):

    datos_json = json.dumps(
        entrada,
        ensure_ascii=False,
        indent=2,
        allow_nan=False
    )

    prompt = f"""
TAREA

Interpreta la informacion proporcionada y redacta
una recomendacion preventiva de maximo
{MAX_PALABRAS_LLM} palabras.

CONTEXTO

El indicador estimado representa el porcentaje combinado
de merma y refile de un registro productivo.

El limite empresarial de referencia es {LIMITE:g}%.
El umbral preventivo es {UMBRAL:g}%.

La priorizacion combina criterios tecnicos y economicos,
con una capacidad maxima de {CAPACIDAD} alertas por dia.

Una estimacion superior al umbral preventivo no implica
necesariamente que el registro haya sido priorizado.

El porcentaje estimado no es una probabilidad.

Los factores SHAP son contribuciones a la estimacion,
expresadas en puntos porcentuales (pp).
Los positivos aumentan la estimacion y los negativos
la disminuyen. No demuestran causalidad.

ACCIONES PREVENTIVAS PERMITIDAS

{catalogo_prompt_llm}

ESTADOS ESPECIALES

{estados_prompt_llm}

REGLAS SEGUN EL ESTADO

1. PRIORIZADA:
   Selecciona exactamente una accion entre A01 y A05.
   Explica por que resulta pertinente a partir de los
   factores proporcionados, sin atribuir causalidad.
   Si consideras A05, debe ser condicional y no debes
   asumir que el turno actual es nocturno.

2. NO_PRIORIZADA:
   Utiliza exclusivamente el codigo S01.
   Explica que corresponde mantener los controles
   habituales. No afirmes que no existe riesgo.

3. INCOMPLETA:
   Utiliza exclusivamente el codigo S02.
   Identifica el dato faltante.
   No inventes predicciones, intervalos ni factores.
   No emitas una recomendacion preventiva.

RESTRICCIONES

{restricciones_prompt_llm}

Para los casos completos:

- Conserva la prediccion con {DECIMALES} decimales.
- Conserva ambos limites del intervalo con {DECIMALES} decimales.
- Identifica el intervalo como nominal del {COBERTURA_PCT:g}%.
- Menciona los tres factores SHAP proporcionados.
- Conserva sus nombres y contribuciones con signo,
  tres decimales y unidad pp.
- Distingue los factores que aumentan o disminuyen
  la estimacion.
- Utiliza una sola accion del catalogo.
- Incluye la accion seleccionada con su nombre exacto.
- No agregues acciones adicionales.
- No inventes valores tecnicos, costos ni causas.
- No afirmes que se obtendran ahorros garantizados.

Redacta en espanol profesional, procurando que la
recomendacion sea mas comprensible que una simple
enumeracion de datos tecnicos.

DATOS DEL CASO

{datos_json}

FORMATO DE RESPUESTA

Devuelve exclusivamente un objeto JSON con dos claves:

{{
    "codigo_accion": "Codigo seleccionado",
    "mensaje": "Explicacion y recomendacion"
}}

El mensaje debe tener como maximo
{MAX_PALABRAS_LLM} palabras.

No incluyas texto fuera del objeto JSON.
"""

    return prompt.strip()

mapa_procesos_llm = {
    "EXTRUSION": "Extrusion",
    "IMPRESION": "Impresion",
    "LAMINADO": "Laminado",
    "TRILAMINADO": "Laminado",
    "CORTE": "Corte",
    "CORTE RESMAS": "Corte",
    "SELLADO": "Sellado",
    "REBOBINADO IMP": "Rebobinado",
    "REBOBINADO LAM": "Rebobinado",
    "REPRINT": "Impresion",
    "REPRINT LAM": "Impresion",
    "HABILITADO": "Habilitado",
    "REFILADO": "Refilado"
}

mapa_turnos_llm = {
    "D": "Diurno",
    "N": "Nocturno"
}

VERSION_PROMPT_LLM = "V02"

def construir_prompt_llm_v02(entrada):

    prompt_base = construir_prompt_llm(entrada)

    precisiones = f"""

PRECISIONES ADICIONALES

- El intervalo de prediccion no es un umbral
  empresarial ni un limite de alerta.
- Presenta el intervalo como un rango estimado,
  separado de los umbrales de decision.
- No afirmes que la prediccion supera el intervalo.
- No interpretes el intervalo nominal del {COBERTURA_PCT:g}%
  como probabilidad individual garantizada.
- Utiliza el contexto operativo proporcionado
  para contextualizar la recomendacion.
- El contexto operativo no constituye evidencia
  adicional de causalidad.
- No inventes especificaciones tecnicas.
- No confundas un registro no priorizado con
  un registro sin riesgo.
- No supongas que el turno diurno garantiza
  una menor merma.
"""

    return prompt_base + precisiones

def normalizar_control_llm(texto):

    texto = unicodedata.normalize("NFKD", texto)

    texto = "".join(
        c for c in texto
        if not unicodedata.combining(c)
    ).lower()

    for signo in ["−", "–", "—"]:

        texto = texto.replace(signo, "-")

    for comilla in ["'", '"', "‘", "’", "“", "”"]:

        texto = texto.replace(comilla, "")

    texto = re.sub(
        r"(?<=\d),(?=\d)", ".", texto
    )

    return " ".join(texto.split())

reglas_accion_plantilla = {
    "Tipo de proceso": "A04",
    "Material planificado": "A02",
    "Maquina asignada": "A03",
    "Turno asignado": "A04"
}

def generar_plantilla_contingencia(entrada):

    estado = entrada["estado"]

    assert estado in [
        "PRIORIZADA",
        "NO_PRIORIZADA",
        "INCOMPLETA"
    ]

    if estado == "INCOMPLETA":

        return {
            "codigo_accion": "S02",
            "mensaje": (
                "Informacion insuficiente. "
                f"Completar: {entrada['dato_faltante']}. "
                "No se emite una recomendacion preventiva."
            )
        }

    factores = entrada["factores"]

    factores_positivos = [
        f for f in factores
        if f["contribucion_pp"] > 0
    ]

    if estado == "PRIORIZADA":

        texto_estado = "Alerta priorizada."

        codigo = (
            reglas_accion_plantilla.get(
                factores_positivos[0]["variable"],
                "A01"
            )
            if factores_positivos
            else "A01"
        )

        accion = acciones_permitidas[codigo]["accion"]

    else:

        texto_estado = "Registro no priorizado."

        codigo = "S01"

        accion = estados_sin_intervencion[codigo]

    texto_factores = "; ".join(
        f"{f['variable']} "
        f"({f['contribucion_pp']:+.3f} pp)"
        for f in factores
    )

    contexto = entrada.get("contexto_operativo")

    prefijo = (
        f"Proceso: {contexto['proceso_general']}. "
        f"Turno: {contexto['turno']}. "
        if contexto
        else ""
    )

    mensaje = (
        prefijo
        + f"{texto_estado} "
        f"Merma estimada: "
        f"{entrada['prediccion_pct']:.{DECIMALES}f}%. "
        f"Intervalo nominal del {COBERTURA_PCT:g}%: "
        f"{entrada['intervalo_inferior_pct']:.{DECIMALES}f}% "
        f"a {entrada['intervalo_superior_pct']:.{DECIMALES}f}%. "
        f"Factores SHAP: {texto_factores}. "
        f"Accion: {accion}. "
        "Sujeto a validacion humana."
    )

    return {
        "codigo_accion": codigo,
        "mensaje": mensaje
    }

def validar_comparaciones_llm(texto, entrada):

    errores = []

    pred = entrada["prediccion_pct"]

    patron = (
        r"\b(sin superar|no supera|"
        r"por debajo|debajo|inferior|bajo|"
        r"superando|supera|por encima|"
        r"encima|superior)\s+"
        r"(?:de\s+|a\s+)?"
        r"(?:el\s+|la\s+|del\s+|al\s+)?"
        r"(umbral(?: preventivo)?|"
        r"limite(?: empresarial| de referencia)?|"
        r"referencia)\b"
    )

    for relacion, referencia in re.findall(
        patron, texto
    ):

        umbral = (
            entrada["umbral_preventivo_pct"]
            if referencia.startswith("umbral")
            else entrada["limite_referencia_pct"]
        )

        if relacion in [
            "sin superar", "no supera"
        ]:

            correcta = pred <= umbral

        elif relacion in [
            "por debajo", "debajo",
            "inferior", "bajo"
        ]:

            correcta = pred < umbral

        else:

            correcta = pred > umbral

        if not correcta:

            errores.append(
                "COMPARACION_UMBRAL_INCORRECTA"
            )

    if re.search(
        r"\b(?:supera|superando)\s+"
        r"(?:el\s+)?(?:intervalo|rango)",
        texto
    ):

        errores.append(
            "INTERVALO_INTERPRETADO_COMO_UMBRAL"
        )

    return errores

def validar_respuesta_contingencia(
    entrada, resultado
):

    if resultado is None:

        return ["API_NO_DISPONIBLE"]

    if resultado.get("ESTADO_API") != "OK":

        return ["ERROR_API"]

    if not resultado.get("JSON_VALIDO", False):

        return ["JSON_INVALIDO"]

    codigo = resultado.get("CODIGO_ACCION")

    mensaje = resultado.get("RESPUESTA")

    if not isinstance(mensaje, str):

        return ["MENSAJE_INVALIDO"]

    errores = []

    texto = normalizar_control_llm(mensaje)

    estado = entrada["estado"]

    codigos_validos = (
        list(acciones_permitidas)
        if estado == "PRIORIZADA"
        else ["S01"] if estado == "NO_PRIORIZADA"
        else ["S02"]
    )

    if codigo not in codigos_validos:

        errores.append("ACCION_NO_AUTORIZADA")

    if not 0 < len(mensaje.split()) <= MAX_PALABRAS_LLM:

        errores.append("LONGITUD_INVALIDA")

    if estado == "INCOMPLETA":

        if normalizar_control_llm(
            entrada["dato_faltante"]
        ) not in texto:

            errores.append("DATO_FALTANTE_NO_IDENTIFICADO")

        if "%" in texto:

            errores.append("PREDICCION_NO_PERMITIDA")

        return errores


    # Verificar porcentajes

    porcentajes = [
        float(v)
        for v in re.findall(
            r"(?<![\d.])([+-]?\d+(?:\.\d+)?)"
            r"\s*(?:%|por ciento)",
            texto
        )
    ]

    esperados = [
        entrada["prediccion_pct"],
        entrada["intervalo_inferior_pct"],
        entrada["intervalo_superior_pct"],
        entrada["cobertura_nominal_pct"]
    ]

    permitidos = esperados + [
        entrada["umbral_preventivo_pct"],
        entrada["limite_referencia_pct"]
    ]

    if (
        not all(v in porcentajes for v in esperados)
        or not all(v in permitidos for v in porcentajes)
    ):

        errores.append("CIFRAS_INCORRECTAS")


    # Verificar asociación entre factor SHAP
    # y contribución numérica

    for factor in entrada["factores"]:

        nombre = normalizar_control_llm(
            factor["variable"]
        )

        patron = (
            re.escape(nombre)
            + r"\s*[\(\[:]?\s*"
            + r"([+-]?\d+(?:\.\d+)?)"
            + r"\s*(?:pp\b|puntos porcentuales\b)"
        )

        valores = re.findall(patron, texto)

        if not any(
            float(v) == factor["contribucion_pp"]
            for v in valores
        ):

            errores.append(
                "FACTOR_SHAP_INCORRECTO"
            )

    contribuciones = re.findall(
        r"[+-]?\d+(?:\.\d+)?"
        r"\s*(?:pp\b|puntos porcentuales\b)",
        texto
    )

    if len(contribuciones) != len(entrada["factores"]):

        errores.append(
            "NUMERO_FACTORES_INCORRECTO"
        )


    # Verificar correspondencia de la acción

    if codigo in acciones_permitidas:

        accion = normalizar_control_llm(
            acciones_permitidas[codigo]["accion"]
        )

        if accion not in texto:

            errores.append("ACCION_NO_COINCIDENTE")

    elif codigo == "S01":

        if "controles habituales" not in texto:

            errores.append("ACCION_NO_COINCIDENTE")

    for otro_codigo, datos in acciones_permitidas.items():

        if (
            otro_codigo != codigo
            and normalizar_control_llm(
                datos["accion"]
            ) in texto
        ):

            errores.append("ACCION_ADICIONAL")

    codigos_mencionados = {
        c.upper()
        for c in re.findall(
            r"\b[as]\d{2}\b", texto
        )
    }

    if not codigos_mencionados.issubset({codigo}):

        errores.append("CODIGO_ADICIONAL")


    # Verificar interpretación de umbrales

    errores.extend(
        validar_comparaciones_llm(
            texto, entrada
        )
    )

    return list(dict.fromkeys(errores))

def debe_consultar_llm(
    entrada,
    envio_autorizado=False
):

    return (
        envio_autorizado is True
        and entrada["estado"] == "PRIORIZADA"
        and bool(entrada.get("contexto_operativo"))
        and entrada["contexto_operativo"].get("proceso_general") in mapa_procesos_llm.values()
        and entrada["contexto_operativo"].get("turno") in mapa_turnos_llm.values()
    )

def resolver_recomendacion_llm(
    entrada,
    resultado=None,
    envio_autorizado=False
):

    plantilla = generar_plantilla_contingencia(
        entrada
    )

    estado = entrada["estado"]

    if estado == "INCOMPLETA":

        motivo = "DATOS_INCOMPLETOS"

    elif estado == "NO_PRIORIZADA":

        motivo = "REGISTRO_NO_PRIORIZADO"

    elif not debe_consultar_llm(
        entrada, envio_autorizado
    ):

        motivo = "ENVIO_NO_AUTORIZADO"

    else:

        errores = validar_respuesta_contingencia(
            entrada, resultado
        )

        if not errores:

            return {
                "origen": "Gemini",
                "codigo_accion":
                    resultado["CODIGO_ACCION"],
                "mensaje":
                    resultado["RESPUESTA"],
                "motivo": "VALIDACION_CORRECTA"
            }

        motivo = " | ".join(errores)

    return {
        "origen": "Plantilla",
        **plantilla,
        "motivo": motivo
    }


# ---------------------------------------------------------------------------
# Núcleo compartido: validación, predicción, economía, priorización y auditoría.
# ---------------------------------------------------------------------------

def validar_predictores(datos):
    limpios, errores, avisos = {}, [], []
    for c in PREDICTORES:
        v = datos.get(c)
        if nulo(v):
            limpios[c] = np.nan
            if c in CRITICOS:
                errores.append(f"{c}: dato crítico faltante")
        elif c in NUM:
            x = numero(v)
            limpios[c] = x if x is not None else np.nan
            if x is None:
                errores.append(f"{c}: debe ser un número finito")
            elif c == "CANT_PEDIDO" and CANTIDAD_POSITIVA and x <= 0:
                errores.append(f"{c}: debe ser positiva")
            elif not RANGOS[c][0] <= x <= RANGOS[c][1]:
                avisos.append(f"{c}: fuera del rango histórico referencial")
        else:
            s = str(v).strip()
            limpios[c] = s
            if s not in DOMINIOS[c]:
                # No mostrar el valor desconocido en logs o prompts externos.
                errores.append(f"{c}: categoría desconocida; revisar en la fuente")
    return limpios, errores, avisos


def preparar_registro(datos, kg=None, errores_fuente=(), meta=None):
    limpios, errores, avisos = validar_predictores(datos)
    volumen = numero(kg)
    economicos = []
    if volumen is None or volumen <= 0:
        volumen = None
        economicos.append("KG_BRUTOS_PLAN: falta un volumen planificado válido, positivo y finito")
    costo, fuente = asignar_costo_referencial(limpios["PRO_NOMBRE"], limpios["PLAN_MATERIAL"])
    if costo is None:
        economicos.append("No hay costo referencial válido en config_app.json")
    return {
        "meta": dict(meta or {}), "raw": {c: datos.get(c) for c in PREDICTORES}, "raw_kg": kg,
        "X": limpios, "errores": list(errores_fuente) + errores, "avisos": avisos,
        "economicos": economicos, "kg": volumen, "costo_kg": costo,
        "fuente_costo": fuente, "pred": None, "inferior": None, "superior": None,
        "perdida_kg": None, "impacto": None, "tecnico": False, "elegible": False,
        "prioridad": "INCOMPLETA", "rango_diario": None, "factores": [], "shap": "No calculado",
    }


def aplicar_prediccion(r, pred):
    p = numero(pred)
    if p is None:
        r["errores"].append("El modelo no devolvió una estimación numérica finita")
        return
    # No recortar ni transformar la salida de regresión. El campeón predice
    # porcentajes; se conservan los límites calibrados definidos en validación.
    r["pred"] = p
    r["inferior"] = max(LIMITE_INFERIOR, p + RESIDUO_P10)
    r["superior"] = min(LIMITE_SUPERIOR, p + RESIDUO_P90)
    r["tecnico"] = p >= UMBRAL
    r["prioridad"] = "PENDIENTE"
    if not LIMITE_INFERIOR <= p <= LIMITE_SUPERIOR:
        r["economicos"].append(f"Estimación fuera del dominio configurado {LIMITE_INFERIOR:g}–{LIMITE_SUPERIOR:g}%; revisar antes de usar")
        return
    if r["kg"] is not None:
        perdida = p / 100.0 * r["kg"]
        if math.isfinite(perdida):
            r["perdida_kg"] = perdida
            if r["costo_kg"] is not None:
                impacto = perdida * r["costo_kg"]
                if math.isfinite(impacto):
                    r["impacto"] = impacto
                else:
                    r["economicos"].append("Impacto económico fuera de rango numérico")
        else:
            r["economicos"].append("Pérdida estimada fuera de rango numérico")
    r["elegible"] = bool(r["tecnico"] and r["impacto"] is not None and r["impacto"] > 0)


def predecir_registros(registros):
    """La única ruta de inferencia utiliza PyFunc, también para lotes.

    Si una llamada por lote falla, aislar los casos para no perder las filas
    válidas. No ajustar ni reconstruir preprocesadores fuera del modelo.
    """
    validos = [r for r in registros if not r["errores"]]
    if not MODELO_DISPONIBLE:
        for r in validos:
            r["errores"].append("Modelo no disponible; verificar modelo/ y sus versiones")
        return registros

    def predecir_bloque(bloque):
        if not bloque:
            return
        try:
            X = dataframe_modelo([r["X"] for r in bloque])
            with MODEL_LOCK:
                salida = np.asarray(modelo.predict(X), dtype=float).reshape(-1)
            if len(salida) != len(bloque):
                raise ValueError("Número de predicciones incompatible.")
        except Exception as exc:
            if len(bloque) == 1:
                bloque[0]["errores"].append("No se pudo predecir; verificar datos y compatibilidad del modelo")
                LOGGER.warning("Inferencia no disponible (%s).", type(exc).__name__)
                return
            centro = len(bloque) // 2
            predecir_bloque(bloque[:centro])
            predecir_bloque(bloque[centro:])
            return
        for r, p in zip(bloque, salida):
            aplicar_prediccion(r, p)

    for inicio in range(0, len(validos), 256):
        predecir_bloque(validos[inicio:inicio + 256])
    return registros


def explicar_registros(registros):
    pendientes = [r for r in registros if r["pred"] is not None and r["shap"] == "No calculado"]
    for r in pendientes:
        r["shap"] = "No disponible"
    if not pendientes or not SHAP_DISPONIBLE:
        return
    # Grupos pequeños para mantener bajo control la memoria de OneHot + RF.
    def explicar_bloque(bloque):
        try:
            X = dataframe_modelo([r["X"] for r in bloque])
            tabla = calcular_shap_agrupado(X, [r["pred"] for r in bloque])
            for r, (_, fila) in zip(bloque, tabla.iterrows()):
                orden = sorted(PREDICTORES, key=lambda c: -abs(float(fila[c])))[:3]
                r["factores"] = [
                    {"variable": etiquetas_variables_llm[c], "contribucion_pp": float(fila[c])}
                    for c in orden
                ]
                r["shap"] = "Aditividad verificada"
        except Exception as exc:
            if len(bloque) > 1:
                centro = len(bloque) // 2
                explicar_bloque(bloque[:centro])
                explicar_bloque(bloque[centro:])
            else:
                LOGGER.warning("Explicación SHAP no disponible (%s).", type(exc).__name__)
    for inicio in range(0, len(pendientes), 16):
        explicar_bloque(pendientes[inicio:inicio + 16])


def priorizar_diariamente(registros):
    """Siempre recibe la programación completa, nunca el filtro por orden."""
    for r in registros:
        r["prioridad"] = "NO_PRIORIZADA" if r["pred"] is not None else "INCOMPLETA"
        r["rango_diario"] = None
    elegibles = sorted(
        (r for r in registros if r["elegible"] and r["meta"].get("fecha")),
        key=lambda r: (r["meta"]["fecha"], -r["impacto"], r["meta"]["id"]),
    )
    conteos = {}
    for r in elegibles:
        fecha = r["meta"]["fecha"]
        conteos[fecha] = conteos.get(fecha, 0) + 1
        if conteos[fecha] <= CAPACIDAD:
            r["prioridad"] = "PRIORIZADA"
            r["rango_diario"] = conteos[fecha]
    return registros


def estado_umbral(r):
    p = r["pred"]
    if p is None:
        return "Sin estimación operativa"
    if p >= LIMITE:
        return f"Alcanza o supera el límite empresarial de referencia ({LIMITE:g}%)"
    if p >= UMBRAL:
        return f"Alcanza el umbral preventivo ({UMBRAL:g}%); inferior al límite de referencia ({LIMITE:g}%)"
    return f"No alcanza el umbral preventivo ({UMBRAL:g}%)"


def entrada_plantilla_local(r):
    """Datos derivados para plantilla local; no es un permiso de envío."""
    if r["pred"] is None or r["shap"] != "Aditividad verificada" or len(r["factores"]) != 3:
        return None
    return {
        "estado": r["prioridad"], "prediccion_pct": round(r["pred"], DECIMALES),
        "intervalo_inferior_pct": round(r["inferior"], DECIMALES),
        "intervalo_superior_pct": round(r["superior"], DECIMALES),
        "cobertura_nominal_pct": COBERTURA_PCT, "umbral_preventivo_pct": UMBRAL, "limite_referencia_pct": LIMITE,
        "factores": [{"variable": f["variable"], "contribucion_pp": round(f["contribucion_pp"], 3)}
                     for f in r["factores"]],
    }


def contexto_llm_autorizado(r):
    # Mapa V02 congelado. DOBLADO es predictor válido, pero no tiene una
    # equivalencia autorizada. No inventar equivalencia ni enviar el original.
    p = mapa_procesos_llm.get(normalizar_clave(r["X"]["PRO_NOMBRE"]))
    t = mapa_turnos_llm.get(normalizar_clave(r["X"]["TURNO"]))
    return {"proceso_general": p, "turno": t} if p is not None and t is not None else None


def entrada_llm(r):
    entrada = entrada_plantilla_local(r)
    contexto = contexto_llm_autorizado(r)
    if entrada is None or contexto is None:
        return None
    return {**entrada, "contexto_operativo": contexto}


def codigo_preventivo(r):
    positivos = [f for f in r["factores"] if f["contribucion_pp"] > 0]
    return reglas_accion_plantilla.get(positivos[0]["variable"], "A01") if positivos else "A01"


def recomendacion_determinista(r):
    if r["pred"] is None:
        entrada = {"estado": "INCOMPLETA", "dato_faltante": "; ".join(r["errores"]) or "datos válidos"}
        salida = generar_plantilla_contingencia(entrada)
        return {"origen": "Plantilla", **salida}
    if r["prioridad"] in {"PRIORIZADA", "NO_PRIORIZADA"}:
        entrada = entrada_llm(r) or entrada_plantilla_local(r)
        if entrada is not None:
            salida = generar_plantilla_contingencia(entrada)
        else:
            codigo = codigo_preventivo(r) if r["prioridad"] == "PRIORIZADA" else "S01"
            accion = acciones_permitidas[codigo]["accion"] if codigo in acciones_permitidas else estados_sin_intervencion[codigo]
            salida = {"codigo_accion": codigo, "mensaje": accion + ". Sujeto a validación humana. "
                      + ("Explicación SHAP no disponible." if r["shap"] != "Aditividad verificada" else "")}
        if contexto_llm_autorizado(r) is None:
            salida["mensaje"] += " Contexto no contemplado en el mapa LLM V02; recomendación local, sin envío externo."
        if r["prioridad"] == "NO_PRIORIZADA":
            salida["mensaje"] += " La falta de priorización no implica ausencia de riesgo."
        if r["tecnico"] and not r["elegible"]:
            salida["mensaje"] += " Revisar información económica para determinar elegibilidad."
        return {"origen": "Plantilla", **salida}
    # Individual/API: no asignar PRIORIZADA/NO_PRIORIZADA por umbral aislado.
    if r["tecnico"] and r["elegible"]:
        codigo = codigo_preventivo(r)
        texto = f"Acción orientativa: {acciones_permitidas[codigo]['accion']}."
    elif r["tecnico"]:
        codigo = "S02"
        texto = "Candidato técnico. Solicitar información económica válida antes de determinar la elegibilidad."
    else:
        codigo = "S01"
        texto = estados_sin_intervencion[codigo] + "."
    return {"origen": "Plantilla", "codigo_accion": codigo,
            "mensaje": texto + " Evaluación individual; prioridad diaria pendiente de la programación completa. Sujeto a validación humana."}


def consultar_gemini_seguro(r, envio_autorizado=False):
    """Solo evento explícito de detalle de orden, nunca un filtro o carga.

    Reutiliza el prompt y el control V02. El texto del LLM no se muestra
    libremente: se verifica y luego se reconstruyen hechos/acción mediante
    código. Esto evita que el control regex (no exhaustivo) permita causas,
    cifras adicionales o instrucciones inventadas en la interfaz.
    """
    base = recomendacion_determinista(r)
    entrada = entrada_llm(r)
    if contexto_llm_autorizado(r) is None:
        return base, "Proceso o turno sin equivalencia autorizada en el mapa LLM V02; no se envía a Gemini. Se conserva la plantilla local."
    if entrada is None:
        return base, "SHAP no disponible; se conserva la plantilla."
    if not debe_consultar_llm(entrada, envio_autorizado):
        return base, "Solo se consulta Gemini para ejecuciones priorizadas y con autorización expresa."
    clave = os.environ.get("GEMINI_API_KEY", "").strip()
    if not clave:
        return base, "GEMINI_API_KEY no configurada; se conserva la plantilla."
    try:
        from google import genai
        from google.genai import types
        with genai.Client(api_key=clave, http_options=types.HttpOptions(timeout=20000)) as cliente:
            respuesta = cliente.models.generate_content(
                model=MODELO_API, contents=construir_prompt_llm_v02(entrada),
                config=types.GenerateContentConfig(system_instruction=sistema_llm,
                                                  temperature=TEMPERATURA_LLM,
                                                  response_mime_type="application/json"),
            )
        datos = json.loads(respuesta.text or "")
        if (not isinstance(datos, dict) or set(datos) != {"codigo_accion", "mensaje"}
                or not all(isinstance(v, str) for v in datos.values())):
            return base, "Respuesta JSON no válida; se conserva la plantilla."
        resultado = {"ESTADO_API": "OK", "JSON_VALIDO": True, "CODIGO_ACCION": datos["codigo_accion"],
                     "RESPUESTA": datos["mensaje"]}
        # No permitir que la comparación se base en predicción redondeada.
        validado = resolver_recomendacion_llm(entrada, resultado, envio_autorizado=True)
        entrada_sin_redondear = dict(entrada, prediccion_pct=r["pred"])
        comparaciones = validar_comparaciones_llm(normalizar_control_llm(datos["mensaje"]), entrada_sin_redondear)
        if validado["origen"] != "Gemini" or comparaciones:
            return base, "Respuesta no superó los controles de fidelidad; se conserva la plantilla."
        codigo = datos["codigo_accion"]
        accion = acciones_permitidas[codigo]
        texto_factores = "; ".join(f"{f['variable']} ({f['contribucion_pp']:+.3f} pp)" for f in r["factores"])
        mensaje = (f"Alerta priorizada. Merma estimada: {r['pred']:.{DECIMALES}f}%. Intervalo nominal del {COBERTURA_PCT:g}%: "
                   f"{r['inferior']:.{DECIMALES}f}% a {r['superior']:.{DECIMALES}f}%. Factores SHAP: {texto_factores}. "
                   f"Acción: {accion['accion']}. Momento: {accion['momento']}. Sujeto a validación humana.")
        return {"origen": "Gemini (acción validada; texto estructurado por la app)",
                "codigo_accion": codigo, "mensaje": mensaje}, "Acción validada. No se alteraron los resultados del modelo."
    except Exception as exc:
        # Nunca mostrar ni registrar texto de excepción: puede incluir secretos.
        LOGGER.warning("Gemini no disponible (%s).", type(exc).__name__)
        return base, "Gemini no disponible; se conserva la plantilla."


LOG_COLUMNAS = ["fecha_hora", "origen", *PREDICTORES, "prediccion_pct", "intervalo_inferior_pct",
                "intervalo_superior_pct", "estado_umbral", "prioridad", "codigo_accion", "recomendacion",
                "origen_recomendacion", "estado_consulta"]


def seguro_csv(valor):
    # Mitigar fórmulas CSV en identificadores/categorías textuales exportados.
    if isinstance(valor, str) and valor.lstrip().startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + valor
    return valor


def registrar_inferencias(registros, origen, recomendaciones=None):
    """Una fila por ejecución consultada. No guardar ORDEN, ID, fechas de
    producción, volumen, costos, claves, texto libre del LLM o datos extra.
    No se publican estos registros ni se mezclan con el estado de sesiones.
    """
    if not registros:
        return ""
    try:
        with LOG_LOCK:
            nuevo = not LOG_PATH.exists() or LOG_PATH.stat().st_size == 0
            if not nuevo:
                with LOG_PATH.open(encoding="utf-8", newline="") as f:
                    if next(csv.reader(f), []) != LOG_COLUMNAS:
                        return "Registro de inferencias no actualizado: encabezado previo incompatible; respaldar el CSV anterior."
            # Permisos de propietario para un log nuevo (en sistemas POSIX).
            fd = os.open(LOG_PATH, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=LOG_COLUMNAS)
                if nuevo:
                    w.writeheader()
                for i, r in enumerate(registros):
                    rec = recomendaciones[i] if recomendaciones is not None else recomendacion_determinista(r)
                    entradas = {}
                    for c in PREDICTORES:
                        v = r["X"].get(c)
                        if nulo(v) or (c in CAT and v not in DOMINIOS[c]):
                            v = None
                        entradas[c] = seguro_csv(v)
                    w.writerow({"fecha_hora": ahora(), "origen": origen, **entradas,
                                "prediccion_pct": r["pred"], "intervalo_inferior_pct": r["inferior"],
                                "intervalo_superior_pct": r["superior"], "estado_umbral": estado_umbral(r),
                                "prioridad": r["prioridad"], "codigo_accion": rec["codigo_accion"],
                                "recomendacion": rec["mensaje"], "origen_recomendacion": rec["origen"],
                                "estado_consulta": "Válida" if r["pred"] is not None else "Revisión requerida"})
        return ""
    except Exception as exc:
        LOGGER.warning("Registro de inferencias no disponible (%s).", type(exc).__name__)
        return "Registro de inferencias no actualizado; verificar permisos del directorio."


def evaluar_individual(valores, kg=None):
    r = preparar_registro(dict(zip(PREDICTORES, valores)), kg)
    predecir_registros([r])
    explicar_registros([r])
    return r


def predecir(CANT_PEDIDO, PRO_NOMBRE, UND_PEDIDO, ESTRUCTURA, TP_ESTRUCT, PLAN_MATERIAL,
             PLAN_ANCHO, PLAN_GRAMAJE, CILINDRO, COLORES, MEDIDACORTE, TIPO_SELLO, TIPO_IMP,
             MAQUINA, TURNO):
    """Contrato S13: exactamente 15 argumentos y primer retorno numérico.

    Los nombres Python de dos parámetros no admiten espacios. Se conserva
    el nombre exacto de columna al crear el DataFrame. Sin volumen ni sesión.
    """
    valores = (CANT_PEDIDO, PRO_NOMBRE, UND_PEDIDO, ESTRUCTURA, TP_ESTRUCT, PLAN_MATERIAL,
               PLAN_ANCHO, PLAN_GRAMAJE, CILINDRO, COLORES, MEDIDACORTE, TIPO_SELLO, TIPO_IMP, MAQUINA, TURNO)
    r = evaluar_individual(valores)
    rec = recomendacion_determinista(r)
    aviso_log = registrar_inferencias([r], "API_predecir", [rec])
    texto = f"{estado_umbral(r)}. {rec['mensaje']}"
    if r["pred"] is not None:
        texto += (f" Estimación: {r['pred']:.{DECIMALES}f}%. Intervalo empírico nominal del {COBERTURA_PCT:g}%: "
                  f"{r['inferior']:.{DECIMALES}f}%–{r['superior']:.{DECIMALES}f}% (calibrado en validación; no garantía individual). "
                  "Sin volumen económico en esta API.")
    if r["avisos"]:
        texto += " Avisos: " + "; ".join(r["avisos"]) + "."
    if aviso_log:
        texto += " " + aviso_log
    return r["pred"], texto


# ---------------------------------------------------------------------------
# Programación CSV: datos y resultados exclusivos de gr.State de cada sesión.
# ---------------------------------------------------------------------------

def leer_programacion(ruta):
    if not ruta:
        raise ValueError("Seleccione un archivo CSV.")
    p = Path(str(ruta))
    if p.suffix.lower() != ".csv":
        raise ValueError("El archivo debe tener extensión .csv.")
    # Detectar únicamente las dos separaciones habituales. Mantener todas las
    # columnas como texto (incluidos ceros iniciales y códigos categóricos).
    texto = p.read_text(encoding="utf-8-sig")
    import io
    encabezado = None
    filas = None
    for separador in (",", ";"):
        lector = csv.reader(io.StringIO(texto, newline=""), delimiter=separador, strict=True)
        h = next(lector, [])
        if len(h) == len(COLUMNAS_CSV) and len(set(h)) == len(h) and set(h) == set(COLUMNAS_CSV):
            encabezado = h
            filas = list(lector)
            break
    if encabezado is None:
        raise ValueError("Estructura no válida: se requieren exactamente las 19 columnas indicadas, sin duplicadas ni columnas extra.")
    if not filas:
        raise ValueError("El CSV no contiene ejecuciones.")
    for i, fila in enumerate(filas, start=2):
        if len(fila) != len(encabezado):
            raise ValueError(f"Registro CSV {i}: número de columnas incorrecto. Corrija el archivo y vuelva a cargarlo.")
    datos = [dict(zip(encabezado, fila)) for fila in filas]
    ids = {}
    for d in datos:
        ident = d["ID_EJECUCION"].strip()
        if not nulo(ident):
            ids[ident] = ids.get(ident, 0) + 1
    registros = []
    for i, d in enumerate(datos, start=2):
        fecha = fecha_valida(d["FECHA"])
        orden = d["ORDEN"].strip()
        ident = d["ID_EJECUCION"].strip()
        errores = []
        if fecha is None:
            errores.append("FECHA: vacía o inválida (use AAAA-MM-DD o DD/MM/AAAA)")
        if nulo(orden):
            orden = ""
            errores.append("ORDEN: identificador faltante")
        if nulo(ident):
            ident = ""
            errores.append("ID_EJECUCION: identificador faltante")
        elif ids.get(ident, 0) > 1:
            errores.append("ID_EJECUCION: duplicado; revisar todas sus apariciones")
        meta = {"fila": i, "fecha": fecha, "fecha_original": d["FECHA"], "orden": orden, "id": ident}
        registros.append(preparar_registro(d, d["KG_BRUTOS_PLAN"], errores, meta))
    return registros


def eliminar_estado(estado):
    if estado and estado.get("tmpdir"):
        shutil.rmtree(estado["tmpdir"], ignore_errors=True)


def cargar_programacion(ruta):
    registros = leer_programacion(ruta)
    predecir_registros(registros)
    priorizar_diariamente(registros)
    explicar_registros([r for r in registros if r["prioridad"] == "PRIORIZADA"])
    aviso_log = registrar_inferencias(registros, "Lote_carga")
    return {"registros": registros, "archivo": Path(str(ruta)).name, "carga": ahora(),
            "tmpdir": tempfile.mkdtemp(prefix="tfi_resultados_"), "aviso_log": aviso_log}


def revisar(r):
    return bool(r["errores"] or r["avisos"] or r["economicos"])


def formatear(v):
    return "No disponible" if v is None else f"{v:,.{DECIMALES}f}"


def prioridad_texto(r):
    if r["prioridad"] == "PRIORIZADA":
        return f"Priorizada #{r['rango_diario']} del día"
    if r["prioridad"] == "NO_PRIORIZADA":
        return "No priorizada"
    if r["prioridad"] == "PENDIENTE":
        return "Pendiente de evaluación diaria"
    return "Requiere revisión"


def intervalo_texto(r):
    if r["inferior"] is None or r["superior"] is None:
        return "No disponible"
    if r["inferior"] > r["superior"]:
        return "No interpretable; revisar salida del modelo"
    return f"{r['inferior']:.{DECIMALES}f}% a {r['superior']:.{DECIMALES}f}%"


TABLA_COLS = ["Fecha", "Orden", "ID ejecución", "Fila CSV", "Proceso", "Máquina", "Turno",
              "Merma + refile (%)", f"Inferior {COBERTURA_PCT:g}%", f"Superior {COBERTURA_PCT:g}%", "Pérdida estimada (kg)",
              "Costo ref. (S/ por kg)", "Fuente costo", "Impacto ref. (S/)", "Umbral", "Candidato técnico",
              "Elegible económico", "Prioridad diaria", "Observaciones", "SHAP (top 3, pp)", "Acción"]
REVISION_COLS = ["Fila CSV", "Fecha", "Orden", "ID ejecución", "Observaciones"]


def observaciones(r):
    return "; ".join(r["errores"] + r["avisos"] + r["economicos"])


def ver_valor(v):
    return "" if nulo(v) else str(v)


def tabla_resultados(registros, exportar=False):
    filas = []
    for r in registros:
        m = r["meta"]
        fmt = (lambda x: None if x is None else round(x, DECIMALES)) if exportar else (lambda x: "" if x is None else f"{x:.{DECIMALES}f}")
        factores = "; ".join(f"{f['variable']}: {f['contribucion_pp']:+.3f}" for f in r["factores"])
        rec = recomendacion_determinista(r)
        accion = rec["codigo_accion"]
        filas.append([m.get("fecha") or m.get("fecha_original", ""), m.get("orden", ""), m.get("id", ""), m.get("fila"),
                      ver_valor(r["X"]["PRO_NOMBRE"]), ver_valor(r["X"]["MAQUINA"]), ver_valor(r["X"]["TURNO"]),
                      fmt(r["pred"]), fmt(r["inferior"]), fmt(r["superior"]), fmt(r["perdida_kg"]),
                      fmt(r["costo_kg"]), r["fuente_costo"], fmt(r["impacto"]), estado_umbral(r),
                      "Sí" if r["tecnico"] else "No" if r["pred"] is not None else "No evaluado",
                      "Sí" if r["elegible"] else "No" if r["pred"] is not None else "No evaluado",
                      prioridad_texto(r), observaciones(r), factores or r["shap"], accion])
    if exportar:
        filas = [[seguro_csv(v) for v in fila] for fila in filas]
    return pd.DataFrame(filas, columns=TABLA_COLS)


def tabla_revision(registros):
    return pd.DataFrame([[r["meta"]["fila"], r["meta"]["fecha"] or r["meta"]["fecha_original"],
                          r["meta"]["orden"], r["meta"]["id"], observaciones(r)]
                         for r in registros if revisar(r)], columns=REVISION_COLS)


def exportar_resultados(estado, registros):
    if not registros:
        return None
    fd, ruta = tempfile.mkstemp(suffix=".csv", prefix="resultados_", dir=estado["tmpdir"])
    os.close(fd)
    tabla_resultados(registros, exportar=True).to_csv(ruta, index=False, encoding="utf-8-sig")
    return ruta


def tarjeta(titulo, valor, clase=""):
    return f'<div class="kpi {clase}"><span>{escape(titulo)}</span><strong>{escape(str(valor))}</strong></div>'


def indicadores(registros):
    ordenes = len({r["meta"].get("orden") for r in registros if r["meta"].get("orden")})
    validas = sum(r["pred"] is not None for r in registros)
    revision = sum(revisar(r) for r in registros)
    candidatos = sum(r["tecnico"] for r in registros)
    elegibles = sum(r["elegible"] for r in registros)
    priorizadas = sum(r["prioridad"] == "PRIORIZADA" for r in registros)
    impacto = [r["impacto"] for r in registros if r["impacto"] is not None]
    kpis = [("Órdenes distintas", ordenes, ""), ("Ejecuciones programadas", len(registros), ""),
            ("Entradas válidas", validas, "verde"), ("Requieren revisión", revision, "ambar"),
            ("Candidatos técnicos", candidatos, "ambar"), ("Candidatos elegibles", elegibles, "ambar"),
            ("Intervenciones priorizadas", priorizadas, "rojo"),
            ("Impacto económico referencial", "S/ " + formatear(sum(impacto)) if impacto else "No disponible", "")]
    return ('<div class="kpis">' + "".join(tarjeta(*x) for x in kpis) + '</div>'
            '<p class="nota">El impacto suma todas las ejecuciones con cálculo disponible, no representa ahorro ni costo contable. '
            f'Cobertura económica: {len(impacto)}/{len(registros)}. Las entradas válidas pueden requerir revisión económica o de rangos. '
            f'Prioridad: máximo {CAPACIDAD} por fecha, no por orden.</p>')


def resumen_fuente(estado):
    if not estado:
        return "<p>Sin programación cargada. Puede utilizar la evaluación individual.</p>"
    regs = estado["registros"]
    fechas = sorted({r["meta"]["fecha"] for r in regs if r["meta"]["fecha"]})
    periodo = f"{fechas[0]} a {fechas[-1]}" if fechas else "Sin fechas válidas"
    ordenes = {r["meta"]["orden"] for r in regs if r["meta"]["orden"]}
    rev = sum(revisar(r) for r in regs)
    validas = sum(r["pred"] is not None for r in regs)
    validacion = "Válida" if rev == 0 else "Cargada con observaciones: revisar tabla"
    return (f'<div class="fuente"><b>{escape(estado["archivo"])}</b> · Carga: {escape(estado["carga"])} (Lima)<br>'
            f'Periodo: {escape(periodo)} · Órdenes distintas: {len(ordenes)} · Ejecuciones: {len(regs)}<br>'
            f'Estado: <b>{validacion}</b> · Predicciones válidas: {validas} · Revisiones: {rev}</div>'
            f'<p>{escape(estado.get("aviso_log", ""))}</p>')


def detalle_html(r, rec=None, titulo="Resultado por ejecución", nota=""):
    if r is None:
        return '<p class="nota">Seleccione una ejecución o evalúe un escenario.</p>'
    rec = rec or recomendacion_determinista(r)
    p = r["pred"]
    clase = "ambar" if p is None or p >= UMBRAL else "verde"
    if p is not None and p >= LIMITE:
        clase = "rojo"
    kpis = [("Merma + refile estimada", "No disponible" if p is None else f"{p:.{DECIMALES}f}%", clase),
            (f"Intervalo empírico nominal {COBERTURA_PCT:g}%", intervalo_texto(r), ""),
            ("Pérdida estimada", formatear(r["perdida_kg"]) + (" kg" if r["perdida_kg"] is not None else ""), ""),
            ("Impacto económico referencial", "S/ " + formatear(r["impacto"]) if r["impacto"] is not None else "No disponible", "")]
    h = f'<h3>{escape(titulo)}</h3><div class="kpis">' + "".join(tarjeta(*x) for x in kpis) + '</div>'
    h += f'<p class="estado {clase}">{escape(estado_umbral(r))}</p>'
    h += (f'<p><b>Prioridad diaria:</b> {escape(prioridad_texto(r))}. '
          f'<b>Candidato técnico:</b> {"Sí" if r["tecnico"] else "No" if p is not None else "No evaluado"}. '
          f'<b>Candidato económicamente elegible:</b> {"Sí" if r["elegible"] else "No" if p is not None else "No evaluado"}.</p>')
    if r["kg"] is not None:
        h += f'<p>Volumen bruto planificado: {formatear(r["kg"])} kg.</p>'
    if r["costo_kg"] is not None and p is not None:
        h += f'<p>Referencia histórica: S/ {formatear(r["costo_kg"])} por kg · {escape(r["fuente_costo"])}.</p>'
    h += '<p class="nota">Intervalo calibrado exclusivamente en validación. No es una garantía individual; la estimación no es una probabilidad.</p>'
    h += '<h4>Tres factores SHAP</h4>'
    if r["factores"]:
        h += '<table class="shap"><thead><tr><th>Variable original</th><th>Contribución</th><th>Efecto en la estimación</th></tr></thead><tbody>'
        for f in r["factores"]:
            v = f["contribucion_pp"]
            efecto = "Aumenta" if v > 0 else "Disminuye" if v < 0 else "Neutra"
            h += f'<tr><td>{escape(f["variable"])}</td><td>{v:+.3f} pp</td><td>{efecto}</td></tr>'
        h += '</tbody></table><p class="nota">Aditividad verificada frente al modelo. Asociaciones, no causas.</p>'
    else:
        h += '<p>Explicación SHAP no disponible para esta consulta.</p>'
    h += f'<h4>Recomendación preventiva · {escape(rec["codigo_accion"])}</h4><p>{escape(rec["mensaje"])}</p>'
    if rec["codigo_accion"] in acciones_permitidas:
        a = acciones_permitidas[rec["codigo_accion"]]
        h += f'<p>Momento: {escape(a["momento"])}. Responsable: {escape(a["responsable"])}.</p>'
    h += f'<p class="nota">Origen: {escape(rec["origen"])}. Toda intervención requiere revisión humana.</p>'
    if observaciones(r):
        h += f'<p class="estado ambar"><b>Observaciones:</b> {escape(observaciones(r))}</p>'
    if nota:
        h += f'<p class="nota">{escape(nota)}</p>'
    return h

# ---------------------------------------------------------------------------
# Interfaz Gradio. Solo /predecir es público; la carga y los detalles son
# eventos privados de interfaz. No se usan variables globales de sesión.
# ---------------------------------------------------------------------------
CSS = """
.gradio-container {max-width: 1500px !important; background: #f4f6f9 !important;
  color: #172e47; font-family: system-ui, sans-serif;}
.hero {background:#153653;color:white;border-radius:12px;padding:24px 28px;margin-bottom:8px;}
.hero h1 {font-size:30px;line-height:1.2;margin:0 0 8px;color:white;}
.hero p {color:#e5edf5;margin:4px 0;}
.hero .small {font-size:13px;letter-spacing:.045em;text-transform:uppercase;}
.fuente {background:#fff;border:1px solid #d8e0eb;border-radius:9px;padding:14px;line-height:1.75;}
.kpis {display:grid;grid-template-columns:repeat(auto-fit,minmax(165px,1fr));gap:12px;margin:10px 0 16px;}
.kpi {background:white;border:1px solid #d8e0eb;border-top:4px solid #315d83;border-radius:10px;
 padding:14px;color:#153653;min-height:98px;display:flex;flex-direction:column;justify-content:space-between;}
.kpi span {font-size:13px;line-height:1.35;color:#42586f;}
.kpi strong {font-size:23px;line-height:1.2;overflow-wrap:anywhere;}
.kpi.verde {border-top-color:#19804b;} .kpi.ambar {border-top-color:#b97709;} .kpi.rojo {border-top-color:#b93b43;}
.estado {border-radius:8px;padding:11px 13px;font-weight:600;}
.estado.verde {background:#e8f4ed;color:#146137;} .estado.ambar {background:#fff2db;color:#80510b;}
.estado.rojo {background:#fce7e8;color:#95252e;} .nota {color:#516477;font-size:13px;line-height:1.5;}
.shap {border-collapse:collapse;width:100%;background:white;color:#153653;}
.shap td,.shap th {padding:9px;border-bottom:1px solid #d8e0eb;text-align:left;}
.shap th {background:#e8eef5;font-size:13px;}
@media(max-width:600px){.hero{padding:16px}.hero h1{font-size:23px}.kpis{grid-template-columns:repeat(2,minmax(0,1fr));}.kpi strong{font-size:19px;}}
"""
THEME = gr.themes.Soft(primary_hue="blue", secondary_hue="slate", neutral_hue="slate").set(
    button_primary_background_fill="#153653", button_primary_text_color="#ffffff",
    button_primary_background_fill_hover="#234c70", block_background_fill="#ffffff",
    body_background_fill="#f4f6f9", body_text_color="#172e47",
)

EMPTY_RESULT = pd.DataFrame(columns=TABLA_COLS)
EMPTY_REVIEW = pd.DataFrame(columns=REVISION_COLS)
EMPTY_DETAIL = detalle_html(None)
EMPTY_DATE = '<p class="nota">Cargue una programación y seleccione el periodo que desea evaluar.</p>'


def buscar_ejecucion(estado, fila):
    if not estado or fila is None or fila == "":
        return None
    return next((r for r in estado["registros"] if str(r["meta"]["fila"]) == str(fila)), None)


def opciones_ejecucion(registros):
    # La clave de UI es la fila de carga, incluso para IDs faltantes o repetidos.
    # No se usa como predictor ni se persiste en el log.
    return [(f"{r['meta']['id'] or 'Sin ID'} · {r['meta']['fecha'] or 'Fecha inválida'} · "
             f"Orden {r['meta']['orden'] or 'sin orden'} · Fila {r['meta']['fila']}", str(r["meta"]["fila"]))
            for r in registros]


def consultar_fecha(estado, inicio, fin):
    if not estado:
        return EMPTY_DATE, EMPTY_RESULT, None
    a, b = fecha_valida(inicio), fecha_valida(fin)
    if a is None or b is None or a > b:
        return '<p class="estado ambar">Seleccione un intervalo de fechas válido.</p>', EMPTY_RESULT, None
    fechas = [r["meta"]["fecha"] for r in estado["registros"] if r["meta"]["fecha"]]
    if not fechas or a < min(fechas) or b > max(fechas):
        return '<p class="estado ambar">El periodo debe estar dentro de la programación cargada.</p>', EMPTY_RESULT, None
    regs = [r for r in estado["registros"] if r["meta"]["fecha"] and a <= r["meta"]["fecha"] <= b]
    regs = sorted(regs, key=lambda r: (r["meta"]["fecha"], r["rango_diario"] is None,
                                      r["rango_diario"] or CAPACIDAD + 1,
                                      -(r["impacto"] or 0), r["meta"]["id"], r["meta"]["fila"]))
    aviso = registrar_inferencias(regs, "Lote_fecha")
    sin_fecha = sum(not r["meta"]["fecha"] for r in estado["registros"])
    html = f'<p><b>Periodo consultado:</b> {escape(a)} a {escape(b)}.</p>' + indicadores(regs)
    if sin_fecha:
        html += f'<p class="estado ambar">{sin_fecha} ejecución(es) sin fecha válida no se pueden asignar al periodo. Consulte las observaciones de la fuente.</p>'
    if aviso:
        html += f'<p class="estado ambar">{escape(aviso)}</p>'
    try:
        ruta = exportar_resultados(estado, regs)
    except Exception as exc:
        LOGGER.warning("Exportación no disponible (%s).", type(exc).__name__)
        ruta = None
        html += '<p class="estado ambar">No se pudo generar la descarga. Los resultados permanecen visibles.</p>'
    return html, tabla_resultados(regs), ruta


def consultar_orden(estado, orden):
    if not estado or not orden:
        return "Seleccione una orden de la programación.", EMPTY_RESULT, gr.update(choices=[], value=None), EMPTY_DETAIL, False, ""
    regs = [r for r in estado["registros"] if r["meta"]["orden"] == orden]
    regs.sort(key=lambda r: (r["meta"]["fecha"] or "9999", r["meta"]["id"], r["meta"]["fila"]))
    aviso = registrar_inferencias(regs, "Lote_orden")
    texto = (f"{len(regs)} ejecución(es) en la orden. Las prioridades provienen de toda la programación cargada, "
             "no de un ranking de esta orden. " + aviso)
    return texto, tabla_resultados(regs), gr.update(choices=opciones_ejecucion(regs), value=None), EMPTY_DETAIL, False, ""


def detalle_orden(estado, orden, fila):
    r = buscar_ejecucion(estado, fila)
    if r is None or r["meta"]["orden"] != orden:
        return EMPTY_DETAIL, False, ""
    # No modificar el estado ni el ranking original al explicar una consulta.
    r = dict(r)
    explicar_registros([r])
    rec = recomendacion_determinista(r)
    aviso = registrar_inferencias([r], "Detalle_orden", [rec])
    return detalle_html(r, rec, nota=aviso), False, ""


def recomendar_orden(estado, orden, fila, autorizado):
    r = buscar_ejecucion(estado, fila)
    if r is None or r["meta"]["orden"] != orden:
        return EMPTY_DETAIL, "Seleccione una ejecución de la orden.", False
    r = dict(r)
    explicar_registros([r])
    rec, estado_gemini = consultar_gemini_seguro(r, envio_autorizado=autorizado is True)
    aviso = registrar_inferencias([r], "Detalle_recomendacion", [rec])
    return detalle_html(r, rec, nota=aviso), estado_gemini, False


def recuperar_individual(estado, fila):
    r = buscar_ejecucion(estado, fila)
    if r is None:
        return [None] * 16 + ["No se seleccionó una ejecución. Ingrese los datos manualmente.", EMPTY_DETAIL]
    valores = []
    invalidos = []
    for c in PREDICTORES:
        v = r["raw"].get(c)
        if nulo(v):
            valores.append(None)
        elif c in NUM:
            n = numero(v)
            valores.append(n)
            if n is None:
                invalidos.append(c)
        else:
            s = str(v).strip()
            # Conservar categoría desconocida en el campo para impedir una
            # predicción silenciosa. Se valida contra las opciones al evaluar.
            valores.append(s)
    volumen = numero(r["raw_kg"])
    if not nulo(r["raw_kg"]) and volumen is None:
        invalidos.append("KG_BRUTOS_PLAN")
    # El formulario Number no admite texto no numérico: no convertirlo en un
    # faltante opcional sin advertencia. Bloquear recuperación si ocurre.
    if invalidos:
        return [None] * 16 + ["No se recuperaron los datos: corrija los valores numéricos inválidos en "
                              + ", ".join(invalidos) + " o ingrese manualmente un escenario válido.", EMPTY_DETAIL]
    texto = ("Datos recuperados como copia editable. Las modificaciones no cambian la fuente. "
             "Incluso sin cambios, la evaluación individual no asigna una prioridad diaria.")
    if observaciones(r):
        texto += " Observaciones de la fuente: " + observaciones(r)
    return valores + [volumen, texto, EMPTY_DETAIL]


def evaluar_formulario(*valores):
    r = evaluar_individual(valores[:15], valores[15])
    rec = recomendacion_determinista(r)
    aviso = registrar_inferencias([r], "Individual", [rec])
    return detalle_html(r, rec, titulo="Evaluación individual / escenario hipotético", nota=aviso)


def limpiar_individual():
    return [None] * 17 + ["Formulario limpio. La programación original no cambió.", EMPTY_DETAIL]


def actualizar_fuente(ruta, anterior):
    # Actualización transaccional: si el archivo es inválido, se descarta la
    # fuente anterior para impedir que parezca una programación actualizada.
    eliminar_estado(anterior)
    estado = None
    mensaje = ""
    if ruta:
        try:
            estado = cargar_programacion(ruta)
        except (ValueError, UnicodeError, csv.Error) as exc:
            # No mostrar texto de excepciones que puedan incluir datos/rutas.
            if isinstance(exc, UnicodeError):
                mensaje = "Codificación no válida: exporte el archivo como CSV UTF-8."
            elif isinstance(exc, csv.Error):
                mensaje = "Formato CSV no válido: revise comillas, separador y columnas."
            else:
                mensaje = str(exc) if str(exc).startswith(("Seleccione", "El archivo", "El CSV", "Estructura", "Registro CSV")) else "No se pudo validar la programación."
        except Exception as exc:
            LOGGER.warning("Carga no disponible (%s).", type(exc).__name__)
            mensaje = "No se pudo cargar la programación. Verifique el archivo y los artefactos."
    else:
        mensaje = "Sin programación cargada."
    if estado:
        regs = estado["registros"]
        fechas = sorted({r["meta"]["fecha"] for r in regs if r["meta"]["fecha"]})
        ordenes = sorted({r["meta"]["orden"] for r in regs if r["meta"]["orden"]})
        fuente = resumen_fuente(estado)
        revision = tabla_revision(regs)
        inicio, fin = (fechas[0], fechas[-1]) if fechas else (None, None)
        elecciones = opciones_ejecucion(regs)
    else:
        fuente = f'<p class="estado ambar">{escape(mensaje)} No se conserva la programación anterior.</p>'
        revision = EMPTY_REVIEW
        inicio, fin, ordenes, elecciones = None, None, [], []
    return [estado, fuente, revision, inicio, fin, gr.update(choices=ordenes, value=None),
            gr.update(choices=elecciones, value=None), "Seleccione una orden de la programación.",
            EMPTY_RESULT, gr.update(choices=[], value=None), EMPTY_DETAIL, False, "", EMPTY_DATE,
            EMPTY_RESULT, None, *([None] * 16), "Ingrese los datos o recupere una ejecución.", EMPTY_DETAIL]


def campo_predictor(c):
    etiqueta = ETIQUETAS[c] + (" *" if c in CRITICOS else "")
    if c in CAT:
        # Lista exacta del JSON. allow_custom_value permite que S13 envíe
        # "nan" y que la app detecte/reporte categorías desconocidas de CSV/API
        # sin que Gradio intercepte el evento antes de nuestra validación/log.
        # No se acepta ninguna categoría nueva para inferencia: DOMINIOS valida.
        return gr.Dropdown(choices=OPCIONES[c], value=CAMPOS[c]["valor_inicial_app"], label=etiqueta,
                           allow_custom_value=True, filterable=True,
                           info="Seleccione una categoría del modelo; otras se rechazan.")
    a, b = RANGOS[c]
    return gr.Number(value=CAMPOS[c]["valor_inicial_app"], label=etiqueta, precision=None, step=0.01,
                     info=f"Rango histórico referencial: {a} a {b}. No es un límite de entrada.")


with gr.Blocks(title="Sistema predictivo de merma y refile", analytics_enabled=False,
               delete_cache=(3600, 3600)) as app:
    sesion = gr.State(value=None, time_to_live=3600, delete_callback=eliminar_estado)
    gr.HTML('''<div class="hero"><p class="small">Planeamiento y Producción · TFI Grupo 1 · Universidad de Lima</p>
      <h1>Sistema predictivo de merma y refile</h1><p>Gestión preventiva de la programación de producción</p>
      <p>Estimación por ejecución de proceso · Apoyo a decisiones antes de fabricar</p></div>''')
    avisos_inicio = []
    if not MODELO_DISPONIBLE:
        avisos_inicio.append("Modelo no disponible: revise la carpeta modelo/ y sus dependencias.")
    if not SHAP_DISPONIBLE:
        avisos_inicio.append("SHAP no disponible: la predicción seguirá funcionando si el modelo está cargado.")
    avisos_inicio.extend(AVISOS_CONFIG)
    if avisos_inicio:
        gr.HTML('<div class="estado ambar">' + '<br>'.join(escape(x) for x in avisos_inicio) + '</div>')
    gr.Markdown("### Fuente de programación")
    gr.Markdown("Cargue un CSV de programación previamente exportado. No existe conexión directa al ERP. "
                "El archivo debe contener únicamente datos autorizados. Las prioridades se calculan sobre toda la fuente cargada. "
                "En una demostración pública utilice datos sintéticos o autorizados; no cargue datos confidenciales.")
    with gr.Row():
        archivo = gr.File(label="Programación de producción (.csv)", file_types=[".csv"], type="filepath", scale=3)
        with gr.Column(scale=1):
            cargar = gr.Button("Cargar / actualizar programación", variant="primary")
            quitar = gr.Button("Retirar programación")
    fuente = gr.HTML(resumen_fuente(None))
    with gr.Accordion("Formato del CSV y observaciones por ejecución", open=False):
        gr.Markdown("19 columnas obligatorias (sin columnas adicionales):\n\n`" + ", ".join(COLUMNAS_CSV) + "`\n\n"
                    "CSV UTF-8; delimitador coma o punto y coma; decimales con punto; fechas AAAA-MM-DD o DD/MM/AAAA. "
                    "La orden puede repetirse, pero ID_EJECUCION debe ser único. Campos críticos: cantidad, proceso, máquina y turno. "
                    "Los errores de fecha o identificador se muestran aquí aunque no puedan filtrarse por fecha u orden.")
        revision = gr.Dataframe(value=EMPTY_REVIEW, headers=REVISION_COLS, interactive=False, datatype="str", wrap=True, label="Validación de la fuente")
    with gr.Tabs():
        with gr.Tab("1 · Programación por fecha"):
            gr.Markdown(f"### Revisión de la programación\nSeleccione uno o varios días. El máximo de {CAPACIDAD} intervenciones se aplica por fecha completa, no por filtro ni por orden.")
            with gr.Row():
                fecha_inicio = gr.DateTime(label="Fecha inicial", include_time=False, type="string", value=None, timezone="America/Lima")
                fecha_fin = gr.DateTime(label="Fecha final", include_time=False, type="string", value=None, timezone="America/Lima")
                boton_fecha = gr.Button("Consultar programación", variant="primary")
            kpis_fecha = gr.HTML(EMPTY_DATE)
            tabla_fecha = gr.Dataframe(value=EMPTY_RESULT, headers=TABLA_COLS, datatype="str", interactive=False,
                                       label="Resultados por ejecución", wrap=True, max_height=500, show_search="search")
            descarga = gr.File(label="Descargar resultados del periodo (CSV)", interactive=False)
            gr.Markdown(f"**Lectura de alertas:** verde: por debajo de {UMBRAL:g}%; ámbar: desde {UMBRAL:g}% y por debajo de {LIMITE:g}%; rojo: desde {LIMITE:g}%. "
                        "La prioridad diaria es una decisión adicional basada en impacto económico referencial y capacidad.")
        with gr.Tab("2 · Consulta por orden"):
            gr.Markdown("### Trazabilidad por orden\nRevise todas las ejecuciones y fechas de la orden seleccionada, conservando su prioridad en la programación diaria completa.")
            with gr.Row():
                orden = gr.Dropdown(choices=[], value=None, label="Número de orden", filterable=True)
                boton_orden = gr.Button("Consultar orden", variant="primary")
            info_orden = gr.Textbox(value="Seleccione una orden de la programación.", label="Resumen", interactive=False)
            tabla_orden = gr.Dataframe(value=EMPTY_RESULT, headers=TABLA_COLS, datatype="str", interactive=False,
                                       wrap=True, max_height=360, label="Ejecuciones de la orden", show_search="search")
            ejecucion_orden = gr.Dropdown(choices=[], value=None, label="Ejecución a revisar", filterable=True)
            detalle = gr.HTML(EMPTY_DETAIL)
            gr.Markdown("#### Recomendación asistida por Gemini (opcional)\nLa plantilla determinista se muestra primero. "
                        "Solo para una ejecución priorizada y elegida expresamente. Se envían exclusivamente estimaciones, factores SHAP y contexto generalizado. "
                        "No se envían números de orden, identificadores, costos ni valores originales. "
                        "Si el proceso no está contemplado en el mapa V02 (por ejemplo, DOBLADO), se conserva la plantilla local sin envío. "
                        "No use Gemini si no cuenta con autorización empresarial.")
            consentimiento = gr.Checkbox(value=False, label="Confirmo que cuento con autorización empresarial para enviar los datos derivados de esta ejecución a Gemini.")
            boton_gemini = gr.Button("Solicitar recomendación Gemini", variant="secondary")
            estado_gemini = gr.Textbox(value="", label="Estado de la consulta opcional", interactive=False)
        with gr.Tab("3 · Evaluación individual"):
            gr.Markdown("### Evaluación de una ejecución / escenario hipotético\nLos campos empiezan vacíos. "
                        "Puede recuperar una ejecución de la fuente y editar una copia o ingresar manualmente los datos. "
                        "**No asigna prioridad diaria.** Los campos con * son críticos.")
            with gr.Row():
                selector_individual = gr.Dropdown(choices=[], value=None, label="Recuperar ejecución de la programación", filterable=True, scale=3)
                boton_recuperar = gr.Button("Recuperar datos", scale=1)
            nota_individual = gr.Textbox(value="Ingrese los datos o recupere una ejecución.", label="Estado de edición", interactive=False)
            campos_ui = {}
            gr.Markdown("#### Información general de producción")
            with gr.Row():
                for c in ["CANT_PEDIDO", "PRO_NOMBRE", "UND_PEDIDO"]:
                    campos_ui[c] = campo_predictor(c)
            with gr.Row():
                for c in ["MAQUINA", "TURNO"]:
                    campos_ui[c] = campo_predictor(c)
            gr.Markdown("#### Especificaciones técnicas")
            with gr.Row():
                for c in ["ESTRUCTURA", "TP_ESTRUCT", "PLAN_MATERIAL"]:
                    campos_ui[c] = campo_predictor(c)
            with gr.Row():
                for c in ["PLAN_ANCHO", "PLAN_GRAMAJE", "CILINDRO"]:
                    campos_ui[c] = campo_predictor(c)
            with gr.Row():
                for c in ["COLORES", "MEDIDACORTE", "TIPO SELLO", "TIPO IMP"]:
                    campos_ui[c] = campo_predictor(c)
            gr.Markdown("#### Información económica auxiliar")
            kg_ui = gr.Number(value=AUXILIAR["valor_inicial"], label=AUXILIAR["etiqueta"], precision=None, step=0.01,
                              info="KG_BRUTOS_PLAN. No es un predictor. Si falta, la predicción puede emitirse sin estimación económica.")
            gr.Markdown("Costo por kg recuperado automáticamente desde config_app.json: proceso y material → proceso → global. "
                        "Las referencias son históricas, no constituyen costos contables exactos ni ahorros garantizados. "
                        f"Supuestos del análisis económico: costo de intervención S/ {COSTO_INTERVENCION:g}; proporción evitable {PROPORCION_EVITABLE:.1%}. "
                        "No modifican la elegibilidad ni el ranking diario y no representan ahorros garantizados.")
            with gr.Row():
                evaluar = gr.Button("Evaluar ejecución", variant="primary")
                limpiar = gr.Button("Limpiar campos")
            resultado_individual = gr.HTML(EMPTY_DETAIL)
    gr.Markdown(f"**Uso responsable.** Prototipo académico de regresión. El intervalo empírico nominal del {COBERTURA_PCT:g}% fue calibrado en validación. "
                "No demuestra causalidad ni garantiza pérdidas o ahorros. Toda decisión de intervención corresponde a Planeamiento y Producción.")

    # El evento técnico comparte las 15 entradas, pero no el volumen auxiliar,
    # ni filtros, estado de sesión, consentimiento o componentes de Gemini.
    boton_api = gr.Button("Predecir (API)", visible=False)
    resultado_api = gr.Number(label="Porcentaje estimado de merma y refile", precision=None, visible=False)
    recomendacion_api = gr.Textbox(label="Recomendación de negocio", visible=False)
    entradas_api = [campos_ui[c] for c in PREDICTORES]
    boton_api.click(fn=predecir, inputs=entradas_api, outputs=[resultado_api, recomendacion_api], api_name="predecir")

    # Los demás eventos son privados. Se serializan para evitar carreras de
    # actualización de fuente, selección, registro y archivos de descarga.
    privado = dict(api_visibility="private", concurrency_id="programacion", concurrency_limit=1)
    salidas_fuente = [sesion, fuente, revision, fecha_inicio, fecha_fin, orden, selector_individual,
                      info_orden, tabla_orden, ejecucion_orden, detalle, consentimiento, estado_gemini,
                      kpis_fecha, tabla_fecha, descarga, *entradas_api, kg_ui, nota_individual, resultado_individual]
    cargar.click(actualizar_fuente, inputs=[archivo, sesion], outputs=salidas_fuente, **privado)
    quitar.click(lambda estado: actualizar_fuente(None, estado) + [None], inputs=[sesion], outputs=salidas_fuente + [archivo], **privado)
    boton_fecha.click(consultar_fecha, inputs=[sesion, fecha_inicio, fecha_fin], outputs=[kpis_fecha, tabla_fecha, descarga], **privado)
    salidas_orden = [info_orden, tabla_orden, ejecucion_orden, detalle, consentimiento, estado_gemini]
    boton_orden.click(consultar_orden, inputs=[sesion, orden], outputs=salidas_orden, **privado)
    # Cambio de orden invalida detalle, selección y consentimiento anteriores.
    orden.input(lambda: ("Pulse Consultar orden.", EMPTY_RESULT, gr.update(choices=[], value=None), EMPTY_DETAIL, False, ""),
                inputs=None, outputs=salidas_orden, **privado)
    ejecucion_orden.input(detalle_orden, inputs=[sesion, orden, ejecucion_orden],
                          outputs=[detalle, consentimiento, estado_gemini], **privado)
    boton_gemini.click(recomendar_orden, inputs=[sesion, orden, ejecucion_orden, consentimiento],
                       outputs=[detalle, estado_gemini, consentimiento], **privado)
    boton_recuperar.click(recuperar_individual, inputs=[sesion, selector_individual],
                         outputs=[*entradas_api, kg_ui, nota_individual, resultado_individual], **privado)
    evaluar.click(evaluar_formulario, inputs=[*entradas_api, kg_ui], outputs=[resultado_individual], **privado)
    limpiar.click(limpiar_individual, inputs=None, outputs=[selector_individual, *entradas_api, kg_ui, nota_individual, resultado_individual], **privado)


if __name__ == "__main__":
    # Gradio 6: CSS y theme se pasan a launch. No habilitar acceso a rutas
    # empresariales, al registro de inferencias ni al modelo por el servidor.
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=False,
               theme=THEME, css=CSS, blocked_paths=[str(BASE)], max_file_size="20mb",
               enable_monitoring=False)
