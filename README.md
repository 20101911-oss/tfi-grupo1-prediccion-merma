# TFI · Producción — App del modelo del equipo

**Ciencia de Datos (660947) · Maestría en Gestión de la Innovación · Universidad de Lima**
Docente: Mg. Arnaldo Ramírez Fernández

Plantilla del **ambiente de producción** para el trabajo final. Sirve para **cualquier modelo de `scikit-learn`** de las
tres modalidades: clasificación, regresión y segmentación. Acompaña a la *Guía de despliegue del modelo* del TFI.

Cada equipo aporta tres piezas, que el notebook `TFI_Despliegue_del_modelo` empaqueta en `despliegue.zip`:

| Pieza | Qué contiene | De dónde sale |
|---|---|---|
| `modelo/` | El *pipeline* campeón exportado desde MLflow, con su firma y las versiones exactas de las librerías | Notebook, Parte 3 |
| `app.py` | **La interfaz Gradio del equipo**: su diseño, sus variables y su regla de negocio | Generada con IA a partir del *prompt* del notebook (Parte 4) y probada contra el modelo (Parte 5) |
| `config_app.json` | Variables, rangos, categorías y regla de negocio en formato de datos | Notebook, Partes 3 y 4 · lo usa el plan B |

```
 LABORATORIO (Colab)                                                   PRODUCCIÓN (este repositorio + Codespaces)
 datos → pipeline → MLflow → campeón → modelo/ ─┐
              diseño + regla → prompt → IA → app.py → prueba ─┴─► despliegue.zip ──►  python app.py
                                                                                       → https://…-7860.app.github.dev
                                                                          navegador / celular ▲   ▲ Colab (gradio_client)
```

---

## 1. Crear el repositorio del TFI

1. En esta página: **Use this template** → *Create a new repository* → nombre `tfi-<grupo>-<proyecto>` → **Public**.
2. *Settings* → *Collaborators* → *Add people*: agregue a sus compañeros y al docente.

## 2. Subir el modelo y la interfaz

1. Descomprima `despliegue.zip`: dentro hay **la carpeta `modelo`, `app.py` y `config_app.json`**.
2. **Add file** → **Upload files** → arrastre **las tres cosas juntas** → mensaje `Modelo e interfaz v1` → **Commit changes**.
3. Verifique: `modelo/MLmodel`, `modelo/model.pkl`, `app.py` y `config_app.json` en la raíz, al lado de `app_generico.py`.

> No suba el `.zip`: GitHub no lo descomprime.

## 3. Desplegar

1. **Code** → **Codespaces** → **Create codespace on main** (instala las versiones de `modelo/requirements.txt`).
2. En la terminal: `python app.py`
3. Pestaña **Ports** → clic derecho en **7860** → *Port Visibility* → **Public**.
4. Use la dirección `https://<codespace>-7860.app.github.dev` en el navegador, en el celular y en la Parte 7 del notebook.

Al terminar: **Ctrl + C** y ☰ → *Codespaces: Stop Current Codespace*.

**Plan B:** si `app.py` falla aquí y no hay tiempo de corregirlo, ejecute `python app_generico.py`. Arma una interfaz
básica (consulta individual y lote CSV) a partir de `config_app.json`, con la misma API (`/predecir`).

---

## Requisitos de `app.py` (los incluye el *prompt* del notebook)

| Requisito | Por qué |
|---|---|
| Carga el modelo con `mlflow.pyfunc.load_model("modelo")` | Producción usa el modelo exportado, con sus librerías |
| Arma un `DataFrame` con las columnas exactas de la firma; numéricas como `float`, categóricas como `str` | Si no, el modelo rechaza la consulta (`Failed to enforce schema`) |
| Categóricas solo con `gr.Dropdown` y las categorías del entrenamiento | La firma no valida categorías |
| Aplica la regla de negocio (umbral, unidad, nombre del segmento) | El modelo devuelve probabilidad, valor o número de segmento; la decisión es del negocio |
| `api_name="predecir"`, con las entradas en el orden de la lista de variables | Para consumirla desde Colab con `gradio_client` |
| Registra cada consulta en `inferencias.csv` | Base del plan de monitoreo |
| `launch(server_name="0.0.0.0", server_port=7860)` | Para que sea visible fuera del Codespace |
| Solo `gradio`, `mlflow`, `pandas`, `numpy` y la biblioteca estándar | El Codespace instala solo lo listado; otra librería debe agregarse a `requirements.txt` |

## Cambiar la interfaz

Edite `app.py` (en GitHub con el ícono del lápiz, o en el Codespace), pero **vuelva a probarlo en el notebook
(Parte 5)** antes de la demostración. En el Codespace: `git pull` y `python app.py`.

---

## Problemas frecuentes

| Síntoma | Solución |
|---|---|
| `No se encontró modelo/MLmodel` o `FileNotFoundError: modelo` | Falta subir la carpeta, o quedó dentro de otra carpeta. Si se subió **después** de crear el Codespace: `git pull` |
| `ModuleNotFoundError` al ejecutar `python app.py` | El Codespace se creó antes de subir el modelo: `git pull` y `bash scripts/instalar.sh`. Si falta otra librería, agréguela a `requirements.txt` |
| `Failed to enforce schema` | `app.py` no convierte las numéricas a `float` (o una casilla envía `True`/`False`). Corríjalo con la IA y vuelva a probar |
| `Cannot find a function with api_name` al consumir desde Colab | Falta `api_name="predecir"` en `app.py` |
| Aviso de versión de Python distinta | Cambie `python:3.13` en `.devcontainer/devcontainer.json` y reconstruya (☰ → *Codespaces: Rebuild Container*) |
| Colab no se conecta o el celular pide iniciar sesión en GitHub | El puerto 7860 sigue privado |
| `model.pkl` de más de 25 MB | Reduzca el modelo (menos árboles, menor profundidad) y vuelva a exportar |

---

## Contenido

```
.devcontainer/devcontainer.json   Entorno de producción (Python 3.13, igual que Colab; puerto 7860)
requirements.txt                  Librerías de la app (gradio)
scripts/instalar.sh               Instala modelo/requirements.txt + requirements.txt
app_generico.py                   Plan B: interfaz básica a partir de config_app.json
modelo/                           (lo sube el equipo)
app.py                            (lo sube el equipo: su interfaz)
config_app.json                   (lo sube el equipo)
```

`inferencias.csv` (se crea en el Codespace) guarda cada consulta: puede servir a futuro para crear un plan de monitoreo.
