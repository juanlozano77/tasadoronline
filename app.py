"""
Tasador online de viviendas · Zona Sur del GBA
Seminario final · Licenciatura en Ciencia de Datos · UNAB

Estima el precio de publicación (USD) con el modelo final LightGBM + Optuna (40 variables).
Interfaz responsiva con Bootstrap y resultado en pestañas (precio, SHAP, entorno, modelo).
Local:       python app.py            -> http://localhost:8080
Producción:  gunicorn app:server      (ver Dockerfile)
"""
import json, os, warnings
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
import lightgbm as lgb
from shapely.geometry import Point

warnings.filterwarnings("ignore")
BASE = Path(__file__).resolve().parent
DATA = BASE / "data"
CAPAS = DATA / "capas"
ASSETS = str(BASE / "assets")

with open(DATA / "meta_app.json", encoding="utf-8") as f:
    META = json.load(f)
CRS = META["crs_metrico"]                       # POSGAR 2007 faja 5 (metros), el mismo de los notebooks
MODELO = lgb.Booster(model_file=str(DATA / "modelo_final_lightgbm.txt"))
COLS = META["feature_cols"]
assert MODELO.num_feature() == len(COLS), "meta_app.json no corresponde a este modelo"


def puntos_csv(path, lat="latitud", lon="longitud"):
    t = pd.read_csv(path)
    return gpd.GeoDataFrame(t, geometry=gpd.points_from_xy(t[lon], t[lat]), crs="EPSG:4326").to_crs(CRS)


# Capas de entorno: las mismas fuentes y criterios que el Notebook 3
LINEAS = gpd.read_file(f"{CAPAS}/lineas_colectivos.geojson").to_crs(CRS)
ESCUELAS = puntos_csv(f"{CAPAS}/escuelas.csv")
SALUD = puntos_csv(f"{CAPAS}/salud.csv", lat="lat", lon="long")
TREN = puntos_csv(f"{CAPAS}/tren.csv")
COMISARIAS = puntos_csv(f"{CAPAS}/comisarias.csv")
RUTAS = gpd.read_file(f"{CAPAS}/ruta.geojson").to_crs(CRS)
BARRIOS_POP = gpd.read_file(f"{CAPAS}/barrios_populares.geojson").to_crs(CRS)
BARRIOS_POP["geometry"] = BARRIOS_POP.geometry.buffer(0)

# Localidades del modelo: el punto define la localidad (las coordenadas mandan, como en el Notebook 1)
LOCALIDADES = gpd.read_file(DATA / "localidades_zona_sur.geojson").to_crs(CRS)
LOCALIDADES = LOCALIDADES[LOCALIDADES["localidad"].isin(META["localidad_partido"])].reset_index(drop=True)
LOCALIDADES["partido"] = LOCALIDADES["localidad"].map(META["localidad_partido"])
SUB_LINEAS = {j: LINEAS[LINEAS["jurisdiccion"] == j] for j in ["nacional", "provincial", "municipal"]}
SUB_ESC = {"estatal": ESCUELAS[ESCUELAS["sector"] == "Estatal"], "privada": ESCUELAS[ESCUELAS["sector"] == "Privado"]}
print(f"Modelo: {len(COLS)} variables | localidades: {len(LOCALIDADES)} | tramos de colectivo: {len(LINEAS):,}")


def a_metros(lat, lon):
    return gpd.GeoSeries([Point(lon, lat)], crs="EPSG:4326").to_crs(CRS).iloc[0]


def ubicar_localidad(lat, lon):
    """Localidad y partido del polígono que contiene el punto (None si cae fuera del área de estudio)."""
    p = a_metros(lat, lon)
    dentro = LOCALIDADES[LOCALIDADES.contains(p)]
    if dentro.empty:
        return None, None
    return dentro.iloc[0]["localidad"], dentro.iloc[0]["partido"]


def variables_entorno(lat, lon):
    """Distancias mínimas y conteos en radio, con las mismas definiciones del Notebook 3."""
    p = a_metros(lat, lon)
    b500, b1000 = p.buffer(500), p.buffer(1000)
    f = {}
    for j, sub in SUB_LINEAS.items():
        f[f"dist_colectivo_{j}_m"] = float(sub.distance(p).min())
        f[f"lineas_{j}_500m"] = int(sub.loc[sub.intersects(b500), "LINEA"].nunique())
    for k, sub in SUB_ESC.items():
        f[f"dist_escuela_{k}_m"] = float(sub.distance(p).min())
        f[f"escuelas_{k}_1000m"] = int(sub.intersects(b1000).sum())
    f["dist_salud_m"] = float(SALUD.distance(p).min())
    f["salud_1000m"] = int(SALUD.intersects(b1000).sum())
    f["dist_tren_m"] = float(TREN.distance(p).min())
    f["dist_comisaria_m"] = float(COMISARIAS.distance(p).min())
    f["comisarias_1000m"] = int(COMISARIAS.intersects(b1000).sum())
    f["dist_ruta_m"] = float(RUTAS.distance(p).min())
    f["dist_barrio_popular_m"] = float(BARRIOS_POP.distance(p).min())
    f["en_barrio_popular"] = int(f["dist_barrio_popular_m"] == 0)
    return f


def armar_fila(lat, lon, localidad, vivienda, amenities):
    """Una fila con las columnas del modelo, en su orden y con las categorías del entrenamiento."""
    fila = {c: np.nan for c in COLS}
    fila.update({k: v for k, v in vivienda.items() if k in fila})
    fila.update({k: v for k, v in variables_entorno(lat, lon).items() if k in fila})
    for a in META["amenities"]:
        fila[a] = 1.0 if a in amenities else 0.0
    fila["latitud"], fila["longitud"], fila["localidad"] = lat, lon, localidad
    X = pd.DataFrame([fila])[COLS]
    for c, cats in META["categoricas"].items():
        X[c] = pd.Categorical(X[c], categories=cats)
    return X


def tasar(lat, lon, localidad, vivienda, amenities):
    """Precio predicho y aporte (SHAP de LightGBM) de cada variable, en dólares."""
    X = armar_fila(lat, lon, localidad, vivienda, amenities)
    precio = float(MODELO.predict(X)[0])
    contrib = MODELO.predict(X, pred_contrib=True)[0]          # aportes por variable + valor base al final
    aportes = pd.Series(contrib[:-1], index=COLS)
    return precio, float(contrib[-1]), aportes, X


import requests
from functools import lru_cache

GEOREF = "https://apis.datos.gob.ar/georef/api/v2.0"
NOMINATIM = "https://nominatim.openstreetmap.org/search"
HEADERS = {"User-Agent": "tasador-zona-sur-gba/1.0 (trabajo final UNAB)"}   # Nominatim pide identificarse
PARTIDOS = sorted(set(META["localidad_partido"].values()))


@lru_cache(maxsize=16)
def calles_del_partido(partido):
    """Calles oficiales del partido según Georef (INDEC/IGN). Lista vacía si el servicio no responde."""
    try:
        r = requests.get(f"{GEOREF}/calles", params={"departamento": partido, "provincia": "buenos aires",
                                                    "max": 5000, "campos": "nombre"}, headers=HEADERS, timeout=20)
        r.raise_for_status()
        nombres = {c["nombre"].strip().title() for c in r.json().get("calles", []) if c.get("nombre")}
        return sorted(nombres)
    except Exception as e:
        print(f"Georef no devolvió calles para {partido}: {e}")
        return []


def _en_area(lat, lon):
    return ubicar_localidad(lat, lon)[0] is not None


def geocodificar(calle, altura, partido, localidad):
    """Primero Georef (interpola la altura sobre las calles oficiales); si no, Nominatim (OpenStreetMap)."""
    texto = f"{calle} {int(altura)}" if altura else calle
    try:
        r = requests.get(f"{GEOREF}/direcciones", params={"direccion": texto, "departamento": partido,
                                                         "provincia": "buenos aires", "max": 1},
                         headers=HEADERS, timeout=20)
        r.raise_for_status()
        dirs = r.json().get("direcciones", [])
        if dirs and (dirs[0].get("ubicacion") or {}).get("lat") is not None:
            u = dirs[0]["ubicacion"]
            if _en_area(u["lat"], u["lon"]):
                return u["lat"], u["lon"], f"Georef · {dirs[0].get('nomenclatura', texto)}"
    except Exception as e:
        print(f"Georef falló: {e}")

    intentos = [{"city": localidad}, {}] if localidad else [{}]
    for extra in intentos:
        params = {"street": texto, "county": partido, "state": "Buenos Aires", "country": "Argentina",
                  "format": "jsonv2", "limit": 3, **extra}
        try:
            r = requests.get(NOMINATIM, params=params, headers=HEADERS, timeout=20)
            r.raise_for_status()
            for res in r.json():
                lat, lon = float(res["lat"]), float(res["lon"])
                if _en_area(lat, lon):
                    return lat, lon, f"OpenStreetMap · {res.get('display_name', texto)[:90]}"
        except Exception as e:
            print(f"Nominatim falló: {e}")
    return None


@lru_cache(maxsize=512)
def _reverso(lat_r, lon_r):
    r = requests.get("https://nominatim.openstreetmap.org/reverse",
                     params={"lat": lat_r, "lon": lon_r, "format": "jsonv2", "zoom": 18, "addressdetails": 1},
                     headers=HEADERS, timeout=15)
    r.raise_for_status()
    return r.json().get("address", {})


def direccion_del_punto(lat, lon):
    """Calle y altura más cercanas al punto según OpenStreetMap (Nominatim reverse).
    Devuelve (calle, altura); la altura es None si OSM no tiene numeración en esa cuadra."""
    try:
        a = _reverso(round(lat, 5), round(lon, 5))      # redondeo ~1 m: evita repetir pedidos iguales
    except Exception as e:
        print(f"Nominatim (reverso) falló: {e}")
        return None, None
    calle = a.get("road") or a.get("pedestrian") or a.get("residential")
    altura = a.get("house_number")
    try:
        altura = int(str(altura).split("-")[0].split(" ")[0]) if altura else None
    except ValueError:
        altura = None
    return calle, altura


from dash import Dash, dcc, html, Input, Output, State, ctx, no_update
import dash_bootstrap_components as dbc
import dash_leaflet as dl
from dash_extensions.javascript import assign
import plotly.graph_objects as go

# ---------- textos y paleta (colores de la presentación) ----------
AZUL, NAVY, VERDE, ROJO, GRIS, FONDO = "#084D7C", "#17375E", "#2A8C82", "#B83B5E", "#5A6478", "#F4F7F9"
TERRA = ROJO
ETIQUETAS = {
    "superficie_cubierta_m2": "Superficie cubierta", "superficie_total_m2": "Superficie total",
    "banos": "Baños", "toilettes": "Toilettes", "dormitorios": "Dormitorios", "ambientes": "Ambientes",
    "cocheras": "Cocheras", "antiguedad_anios": "Antigüedad", "property_type": "Tipo de vivienda",
    "localidad": "Localidad", "orientacion_cat": "Orientación",
    "dist_tren_m": "Distancia al tren", "dist_barrio_popular_m": "Distancia a barrio popular",
    "escuelas_privada_1000m": "Escuelas privadas a 1 km", "escuelas_estatal_1000m": "Escuelas estatales a 1 km",
    "dist_escuela_privada_m": "Distancia a escuela privada", "dist_escuela_estatal_m": "Distancia a escuela estatal",
    "dist_salud_m": "Distancia a centro de salud", "salud_1000m": "Centros de salud a 1 km",
    "dist_comisaria_m": "Distancia a comisaría", "dist_ruta_m": "Distancia a ruta",
    "am_suite": "Dormitorio en suite", "am_pileta": "Pileta", "am_vestidor": "Vestidor",
    "am_premium_lujo": "Categoría premium", "am_calefaccion": "Calefacción", "am_sum": "SUM",
    "am_patio": "Patio", "am_parrilla": "Parrilla", "am_balcon_terraza": "Balcón / terraza",
    "am_a_reciclar": "A reciclar", "am_jardin_parque": "Jardín / parque",
}
GRUPOS = {"latitud": "Coordenadas (zona puntual)", "longitud": "Coordenadas (zona puntual)"}
for c in COLS:
    if c.startswith(("dist_colectivo_", "lineas_")):
        GRUPOS[c] = "Colectivos cercanos"
AMENITIES = [(a, ETIQUETAS.get(a, a)) for a in META["amenities"]]
TIPOS = META["categoricas"]["property_type"]
ORIENT = META["categoricas"].get("orientacion_cat", ["No informado"])
M_TEST, M_ESP = META["metricas_test"], META["metricas_cv_espacial"]
PMIN, PMAX = META["precio_minimo_alcance"], META["precio_maximo_alcance"]

def usd(x):
    return "USD " + f"{x:,.0f}".replace(",", ".")

def num_es(x, dec=0):
    return f"{x:,.{dec}f}".replace(",", "X").replace(".", ",").replace("X", ".")

# Localidades simplificadas para dibujar en el mapa
LOC_GEOJSON = json.loads(LOCALIDADES.assign(geometry=LOCALIDADES.simplify(25))
                         .to_crs("EPSG:4326")[["localidad", "partido", "geometry"]].to_json())

# Al soltar el marcador, se actualiza su posición (dash-leaflet no lo hace por defecto)
AL_SOLTAR = assign("""function(e, ctx){
    const p = e.target.getLatLng();
    ctx.setProps({position: [p.lat, p.lng]});
}""")

PUNTO_INICIAL = (-34.7990, -58.3920)     # centro de Adrogué

# ---------- Mapa base ----------
# Clave de la cuenta de CARTO: se lee de la variable de entorno MAP_API_KEY (en DigitalOcean, como variable cifrada).
# Si no hay clave, igual quedan los mapas base públicos de CARTO y OpenStreetMap.
MAP_API_KEY = os.environ.get("MAP_API_KEY", "")
CAPAS_BASE = []
if MAP_API_KEY:
    CAPAS_BASE.append(("Calles (CARTO)",
                       "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png?key=" + MAP_API_KEY,
                       "© OpenStreetMap · © CARTO"))
CAPAS_BASE += [
    ("Claro (CARTO)", "https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png", "© OpenStreetMap · © CARTO"),
    ("OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png", "© OpenStreetMap"),
]
def mapa_base():
    return dl.LayersControl([dl.BaseLayer(dl.TileLayer(url=u, attribution=a, maxZoom=19), name=n, checked=(i == 0))
                             for i, (n, u, a) in enumerate(CAPAS_BASE)], position="topright")

# Estilos propios encima de Bootstrap (la grilla y los cortes responsivos los pone Bootstrap)
CSS = """
body{background:#F4F7F9;font-family:'Lato',Arial,sans-serif;color:#26323A}
h1,h2,h3,h4,.precio{font-family:'Montserrat',Arial,sans-serif}
.navbar-tasador{background:#084D7C!important}
.navbar-tasador .navbar-brand{font-family:'Montserrat',Arial,sans-serif;font-weight:700;color:#fff}
.navbar-tasador .navbar-brand small{display:block;font-family:'Lato',Arial,sans-serif;font-weight:400;font-size:.72rem;color:#9FD3CC;letter-spacing:.08em;text-transform:uppercase}
.navbar-tasador .nav-link{color:#D6E4EE;font-weight:700;border-radius:999px;padding:.45rem 1rem!important;margin:.15rem .2rem;cursor:pointer}
.navbar-tasador .nav-link.active{background:#fff;color:#084D7C}
.navbar-tasador .nav-link:hover{color:#fff;background:rgba(255,255,255,.12)}
.navbar-tasador .nav-link.active:hover{color:#084D7C;background:#fff}
.nro{display:inline-flex;align-items:center;justify-content:center;width:1.35rem;height:1.35rem;border-radius:50%;background:rgba(255,255,255,.18);font-size:.75rem;margin-right:.4rem}
.nav-link.active .nro{background:#084D7C;color:#fff}
.franja{background:#17375E;color:#fff;padding:.6rem 0;position:sticky;top:0;z-index:1020}
.franja b{font-family:'Montserrat',Arial,sans-serif;font-size:1.15rem}
.franja .sub{color:#9FD3CC;font-size:.85rem}
.pagina{padding-top:1.5rem;padding-bottom:1rem}
.hero{background:#084D7C;color:#fff;padding:2rem 0 4rem}
.hero h1{font-weight:700;font-size:clamp(1.6rem,4vw,2.6rem)}
.hero p{color:#D6E4EE;max-width:780px}
.eyebrow{font-size:.78rem;font-weight:700;letter-spacing:.18em;text-transform:uppercase;color:#9FD3CC}
.kpi{background:rgba(255,255,255,.1);border:1px solid rgba(255,255,255,.2);border-radius:999px;padding:.35rem .9rem;font-size:.9rem;display:inline-block;margin:.25rem .4rem 0 0}
.kpi b{color:#9FD3CC}
.contenido{margin-top:-2.5rem}
.card{border:none;border-radius:1rem;box-shadow:0 6px 24px rgba(23,55,94,.08)}
.card-title{font-weight:700;font-size:1.05rem;color:#17375E;display:flex;align-items:center;gap:.6rem}
.paso{background:#084D7C;color:#fff;border-radius:50%;width:1.7rem;height:1.7rem;display:inline-flex;align-items:center;justify-content:center;font-size:.85rem}
.form-label{font-size:.72rem;font-weight:700;color:#5A6478;text-transform:uppercase;letter-spacing:.04em;margin-bottom:.2rem}
.btn-primary{background:#084D7C;border-color:#084D7C}
.btn-primary:hover,.btn-primary:focus{background:#17375E;border-color:#17375E}
.btn-outline-primary{color:#084D7C;border-color:#B9CCDB}
.btn-check:checked+.btn-outline-primary{background:#084D7C;border-color:#084D7C;color:#fff}
.btn-outline-secondary{color:#26323A;border-color:#D5DCE3;background:#fff}
.btn-check:checked+.btn-outline-secondary{background:#E3F1EF;border-color:#2A8C82;color:#1D6660;font-weight:700}
.chips .form-check{padding-left:0;margin:0 .4rem .45rem 0}
#in-tipo .form-check{padding-left:0;margin:0 .4rem .4rem 0}
.mapa{height:520px}
@media(max-width:991px){.mapa{height:340px}}
.badge-loc{position:absolute;top:.8rem;left:3.4rem;z-index:1000;background:#17375E;color:#fff;border-radius:999px;padding:.4rem .9rem;font-size:.85rem;box-shadow:0 4px 14px rgba(0,0,0,.2)}
.badge-loc.fuera{background:#9B2C2C}
.precio{font-size:clamp(2rem,6vw,3.1rem);font-weight:700;color:#17375E;line-height:1.1}
.barra{position:relative;height:10px;background:#E3E8EE;border-radius:999px;margin:1rem 0 .3rem}
.barra-in{position:absolute;height:10px;background:linear-gradient(90deg,#9FD3CC,#2A8C82);border-radius:999px}
.barra-pt{position:absolute;top:-5px;width:4px;height:20px;background:#17375E;border-radius:2px}
.mini{background:#F4F7F9;border-radius:.75rem;padding:.6rem .9rem;font-size:.82rem;color:#5A6478;height:100%}
.mini b{display:block;font-family:'Montserrat',Arial,sans-serif;font-size:1.15rem;color:#17375E}
.aviso{background:#FBEAEF;border-left:4px solid #B83B5E;border-radius:.5rem;padding:.55rem .8rem;font-size:.85rem;margin-top:.7rem}
.nav-tabs .nav-link{color:#5A6478;font-weight:700}
.nav-tabs .nav-link.active{color:#084D7C}
.ayuda{font-size:.85rem;color:#5A6478}
.pie{font-size:.78rem;color:#5A6478}
"""

# Leaflet mide su caja una sola vez. Si la caja cambia de tamaño (CSS que llega tarde, cambio de pestaña,
# diseño responsivo), el mapa queda dibujado en un pedazo y el resto gris. Este script lo vigila y le avisa.
CARPETA_ASSETS = ASSETS if "ASSETS" in globals() else "assets"
os.makedirs(CARPETA_ASSETS, exist_ok=True)
with open(os.path.join(CARPETA_ASSETS, "mapa_resize.js"), "w", encoding="utf-8") as f:
    f.write("""(function () {
  function avisar() { window.dispatchEvent(new Event('resize')); }
  function vigilar() {
    document.querySelectorAll('.leaflet-container').forEach(function (el) {
      if (el._vigilado) return;
      el._vigilado = true;
      var espera;
      new ResizeObserver(function () { clearTimeout(espera); espera = setTimeout(avisar, 100); }).observe(el);
      avisar();
    });
  }
  setInterval(vigilar, 800);
})();
""")

app = Dash(__name__, assets_folder=CARPETA_ASSETS, external_stylesheets=[
    "https://fonts.googleapis.com/css2?family=Montserrat:wght@600;700&family=Lato:wght@400;700&display=swap",
    "https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"],
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}])
server = app.server          # lo que corre gunicorn en la nube
app.title = "Tasador · Zona Sur GBA"
app.index_string = app.index_string.replace("</head>", f"<style>{CSS}</style></head>")

def campo(etiqueta, comp, **col):
    return dbc.Col([dbc.Label(etiqueta), comp], **col)

def numero(id_, valor, minimo=0, paso=1):
    return dbc.Input(id=id_, type="number", value=valor, min=minimo, step=paso, debounce=True)

def tarjeta(paso, titulo, *hijos):
    return dbc.Card(dbc.CardBody([html.H3([html.Span(paso, className="paso"), titulo], className="card-title mb-3"), *hijos]),
                    className="mb-3")

tip = META["tipicos_por_tipo"]["Casas"]
PAGINAS = [("ubicacion", "1", "Ubicación"), ("vivienda", "2", "Datos de la vivienda"), ("resultado", "3", "Precio y SHAP"), ("modelo", "i", "El modelo")]

def mini(valor, texto):
    return html.Div([html.B(valor), texto], className="mini")

navbar = dbc.Navbar(dbc.Container([
    dbc.NavbarBrand(["Tasador · Zona Sur GBA", html.Small("Seminario final · UNAB")], className="me-4"),
    dbc.NavbarToggler(id="menu-toggle", className="border-0"),
    dbc.Collapse(dbc.Nav([dbc.NavItem(dbc.NavLink([html.Span(n, className="nro"), t], id=f"nav-{k}", active=(k == "ubicacion"), n_clicks=0))
                          for k, n, t in PAGINAS], navbar=True, className="ms-auto"), id="menu", navbar=True, is_open=False),
], fluid="xl"), dark=True, className="navbar-tasador py-2", expand="lg")

franja = html.Div(dbc.Container(dbc.Row([
    dbc.Col([html.Span("Precio estimado  ", className="sub"), html.B(id="franja-precio", children="—")], xs="auto"),
    dbc.Col(html.Span(id="franja-rango", className="sub"), xs="auto"),
    dbc.Col(html.Span(id="franja-loc", className="sub"), md=True, className="text-md-end d-none d-md-block"),
], className="g-1 align-items-center"), fluid="xl"), className="franja")

pag_ubicacion = dbc.Row([
    dbc.Col([
        tarjeta("1", "¿Dónde está la vivienda?",
            dbc.Row([
                campo("Partido", dcc.Dropdown(id="in-partido", options=PARTIDOS, value="Almirante Brown", clearable=False), xs=12, sm=6, lg=12),
                campo("Localidad", dcc.Dropdown(id="in-localidad", clearable=False), xs=12, sm=6, lg=12),
                campo("Calle", dcc.Dropdown(id="in-calle", placeholder="Buscá la calle…", searchable=True), xs=8),
                campo("Altura", numero("in-altura", None, 1), xs=4),
                campo("¿No aparece en la lista? Escribila", dbc.Input(id="in-calle-libre", type="text", placeholder="Ej.: Esteban Adrogué"), xs=12),
            ], className="g-2"),
            dbc.Button("Ubicar en el mapa", id="btn-ubicar", color="primary", className="mt-3 w-100"),
            html.Div(id="msg-ubicar", className="small mt-2"),
            html.P("También podés hacer clic en el mapa o arrastrar el marcador. La localidad sale del punto.", className="ayuda mt-2 mb-0"),
        ),
        dbc.Button("Siguiente: datos de la vivienda →", id="ir-vivienda", color="link", className="px-0 mb-3"),
    ], xs=12, lg=4, className="order-2 order-lg-1"),
    dbc.Col(dbc.Card([
        html.Div(id="badge-loc", className="badge-loc"),
        dl.Map(id="mapa", center=list(PUNTO_INICIAL), zoom=13, className="mapa", children=[
            mapa_base(),
            dl.GeoJSON(data=LOC_GEOJSON, interactive=False,
                       style={"color": NAVY, "weight": 1, "opacity": 0.5, "fillColor": NAVY, "fillOpacity": 0.03}),
            dl.Marker(id="marcador", position=list(PUNTO_INICIAL), draggable=True, eventHandlers={"dragend": AL_SOLTAR}),
        ]),
    ], className="mb-3 position-relative overflow-hidden"), xs=12, lg=8, className="order-1 order-lg-2"),
], className="g-4")

pag_vivienda = dbc.Row([
    dbc.Col(tarjeta("2", "La vivienda",
        dbc.RadioItems(id="in-tipo", options=TIPOS, value="Casas", inline=True, className="mb-2",
                       inputClassName="btn-check", labelClassName="btn btn-outline-primary btn-sm rounded-pill px-3",
                       labelCheckedClassName="active"),
        dbc.Row([
            campo("Sup. cubierta (m²)", numero("in-sc", tip["superficie_cubierta_m2"], 10), xs=6, md=3),
            campo("Sup. total (m²)", numero("in-st", tip["superficie_total_m2"], 10), xs=6, md=3),
            campo("Ambientes", numero("in-amb", tip["ambientes"], 1), xs=6, md=3),
            campo("Dormitorios", numero("in-dorm", tip["dormitorios"]), xs=6, md=3),
            campo("Baños", numero("in-banos", tip["banos"], 1), xs=6, md=3),
            campo("Toilettes", numero("in-toil", tip["toilettes"]), xs=6, md=3),
            campo("Cocheras", numero("in-coch", tip["cocheras"]), xs=6, md=3),
            campo("Antigüedad (años)", numero("in-ant", tip["antiguedad_anios"]), xs=6, md=3),
        ], className="g-2"),
        dbc.Checklist(id="in-ant-ni", options=[{"label": "Antigüedad no informada", "value": "ni"}], value=[], switch=True, className="mt-2"),
        dbc.Row([campo("Orientación", dcc.Dropdown(id="in-orient", options=ORIENT, value="No informado", clearable=False), xs=12, sm=7),
                 dbc.Col(dbc.Button("Valores típicos del tipo", id="btn-tipicos", color="link", size="sm", className="px-0"),
                         xs=12, sm=5, className="d-flex align-items-end")], className="g-2 mt-1"),
    ), xs=12, lg=7),
    dbc.Col([
        tarjeta("3", "Comodidades del aviso",
            dbc.Checklist(id="in-amen", options=[{"label": l, "value": a} for a, l in AMENITIES], value=[], inline=True,
                          className="chips", inputClassName="btn-check",
                          labelClassName="btn btn-outline-secondary btn-sm rounded-pill", labelCheckedClassName="active"),
        ),
        dbc.Button("Tasar vivienda", id="btn-tasar", color="primary", size="lg", className="w-100 mb-3"),
        html.P("Al tasar, se abre la pestaña Precio y SHAP.", className="ayuda text-center"),
    ], xs=12, lg=5),
], className="g-4")

pag_resultado = dbc.Row([
    dbc.Col([dbc.Card(dbc.CardBody(dcc.Loading(html.Div(id="tab-precio"), type="dot", color=AZUL)), className="mb-3"),
             dbc.Card(dbc.CardBody([html.H3("El entorno", className="card-title mb-3"), html.Div(id="tab-entorno")]), className="mb-3")],
            xs=12, lg=5),
    dbc.Col(dbc.Card(dbc.CardBody([html.H3("¿Qué suma y qué resta? (SHAP de esta casa)", className="card-title mb-2"),
                                   dcc.Loading(html.Div(id="tab-shap"), type="dot", color=AZUL)]), className="mb-3"),
            xs=12, lg=7),
], className="g-4")

pag_modelo = dbc.Row(dbc.Col(dbc.Card(dbc.CardBody([
    html.H3("Sobre el modelo", className="card-title mb-3"),
    dbc.Row([dbc.Col(mini(usd(M_TEST["MAE"]), "error medio (MAE)"), xs=6, md=3),
             dbc.Col(mini(num_es(M_TEST["R2"], 2), "R² en prueba"), xs=6, md=3),
             dbc.Col(mini(num_es(M_ESP["R2"], 2), "R² en zonas nuevas"), xs=6, md=3),
             dbc.Col(mini(f"{usd(PMIN)} – {usd(PMAX)}", "alcance del modelo"), xs=6, md=3)], className="g-2 mb-3"),
    html.P(["Un ", html.B("LightGBM"), " ajustado con Optuna y 40 variables: características del aviso, comodidades extraídas del "
            "texto y el entorno calculado con datos abiertos (colectivos, tren, escuelas, salud, comisarías, rutas y barrios populares)."]),
    html.P([html.B("SHAP"), " parte del precio promedio del modelo y reparte la diferencia entre las variables, como el aporte de "
            "cada jugador a un equipo."]),
    html.P(["El rango orientativo es ± el error medio de la validación espacial (", html.B(usd(M_ESP["MAE"])),
            "), la medida honesta del error en una zona sin vecinos conocidos."]),
    html.P("Estima el precio de publicación (lo que pide el vendedor), no el de venta. Seminario final · Licenciatura en Ciencia de Datos · UNAB.",
           className="mb-0 ayuda"),
])), xs=12, lg=10, xl=8), justify="center")

app.layout = html.Div([
    dcc.Store(id="punto", data={"lat": PUNTO_INICIAL[0], "lon": PUNTO_INICIAL[1]}),
    dcc.Store(id="pagina", data="ubicacion"), dcc.Store(id="resize"),
    navbar, franja,
    dbc.Container([
        html.Div(pag_ubicacion, id="pag-ubicacion", className="pagina"),
        html.Div(pag_vivienda, id="pag-vivienda", className="pagina", style={"display": "none"}),
        html.Div(pag_resultado, id="pag-resultado", className="pagina", style={"display": "none"}),
        html.Div(pag_modelo, id="pag-modelo", className="pagina", style={"display": "none"}),
    ], fluid="xl"),
])


# ---------- navegación del menú (las páginas se ocultan, no se borran: así no se pierde lo cargado) ----------
@app.callback(Output("pagina", "data"),
              Input("nav-ubicacion", "n_clicks"), Input("nav-vivienda", "n_clicks"), Input("nav-resultado", "n_clicks"),
              Input("nav-modelo", "n_clicks"), Input("ir-vivienda", "n_clicks"), Input("btn-tasar", "n_clicks"),
              prevent_initial_call=True)
def navegar(*_):
    d = ctx.triggered_id
    return {"ir-vivienda": "vivienda", "btn-tasar": "resultado"}.get(d, d.replace("nav-", ""))


@app.callback([Output(f"pag-{k}", "style") for k, _, _ in PAGINAS] + [Output(f"nav-{k}", "active") for k, _, _ in PAGINAS]
              + [Output("menu", "is_open")], Input("pagina", "data"), Input("menu-toggle", "n_clicks"), State("menu", "is_open"))
def mostrar_pagina(pagina, _, abierto):
    estilos = [{"display": "block" if k == pagina else "none"} for k, _, _ in PAGINAS]
    activos = [k == pagina for k, _, _ in PAGINAS]
    menu = (not abierto) if ctx.triggered_id == "menu-toggle" else False
    return estilos + activos + [menu]


# Al cambiar de pestaña: volver arriba y, si es el mapa, que Leaflet recalcule su tamaño
app.clientside_callback("function(p){ window.scrollTo(0, 0); if(p==='ubicacion'){ setTimeout(function(){ window.dispatchEvent(new Event('resize')); }, 150); } return window.dash_clientside.no_update; }",
                        Output("resize", "data"), Input("pagina", "data"))


@app.callback(Output("in-localidad", "options"), Output("in-localidad", "value", allow_duplicate=True),
              Output("in-calle", "options"),
              Input("in-partido", "value"), State("in-localidad", "value"), prevent_initial_call="initial_duplicate")
def al_cambiar_partido(partido, loc_actual):
    locs = sorted(l for l, p in META["localidad_partido"].items() if p == partido)
    valor = loc_actual if loc_actual in locs else (locs[0] if locs else None)
    return locs, valor, calles_del_partido(partido)


# Los valores típicos se cargan solo a pedido: cambiar el tipo ya no pisa lo que se escribió
@app.callback(Output("in-sc", "value"), Output("in-st", "value"), Output("in-amb", "value"),
              Output("in-dorm", "value"), Output("in-banos", "value"), Output("in-toil", "value"),
              Output("in-coch", "value"), Output("in-ant", "value"),
              Input("btn-tipicos", "n_clicks"), State("in-tipo", "value"), prevent_initial_call=True)
def valores_tipicos(_, tipo):
    t = META["tipicos_por_tipo"][tipo]
    return (t["superficie_cubierta_m2"], t["superficie_total_m2"], t["ambientes"], t["dormitorios"],
            t["banos"], t["toilettes"], t["cocheras"], t["antiguedad_anios"])


@app.callback(Output("punto", "data"), Output("marcador", "position"), Output("mapa", "viewport"),
              Output("msg-ubicar", "children"),
              Output("in-partido", "value"), Output("in-localidad", "value", allow_duplicate=True),
              Output("in-calle", "value"), Output("in-calle-libre", "value"), Output("in-altura", "value"),
              Input("btn-ubicar", "n_clicks"), Input("mapa", "clickData"), Input("marcador", "position"),
              State("in-calle", "value"), State("in-calle-libre", "value"), State("in-altura", "value"),
              State("in-partido", "value"), State("in-localidad", "value"), prevent_initial_call=True)
def mover_punto(_, click, pos_marcador, calle, calle_libre, altura, partido, localidad):
    disparo = ctx.triggered_id
    sin_cambios = (no_update,) * 9
    if disparo == "btn-ubicar":
        calle = (calle_libre or "").strip() or calle
        if not calle:
            return (*sin_cambios[:3], html.Span("Elegí o escribí una calle.", style={"color": ROJO}), *sin_cambios[4:])
        res = geocodificar(calle, altura, partido, localidad)
        if res is None:
            return (*sin_cambios[:3], html.Span("No encontré esa dirección dentro del área. Probá con otra altura "
                                                "o marcá el punto en el mapa.", style={"color": ROJO}), *sin_cambios[4:])
        lat, lon, fuente = res
        loc, par = ubicar_localidad(lat, lon)
        texto = f"{calle} {int(altura)}" if altura else calle
        return ({"lat": lat, "lon": lon, "direccion": texto}, [lat, lon],
                {"center": [lat, lon], "zoom": 16, "transition": "flyTo"},
                html.Span(f"✓ {fuente}", style={"color": "#2F6B3B"}),
                par or no_update, loc or no_update, no_update, no_update, no_update)

    if disparo == "mapa" and click:
        lat, lon = click["latlng"]["lat"], click["latlng"]["lng"]
    elif disparo == "marcador" and pos_marcador:
        lat, lon = pos_marcador
    else:
        return sin_cambios
    loc, par = ubicar_localidad(lat, lon)
    calle_osm, altura_osm = direccion_del_punto(lat, lon)
    if calle_osm:
        texto = f"{calle_osm} {altura_osm}" if altura_osm else f"{calle_osm} (sin altura en el mapa)"
        msg = html.Span(f"📍 {texto}", style={"color": NAVY, "fontWeight": 600})
    else:
        texto, msg = None, html.Span("📍 Punto marcado en el mapa (no se encontró la calle).", style={"color": GRIS})
    return ({"lat": lat, "lon": lon, "direccion": texto}, [lat, lon], no_update, msg,
            par or no_update, loc or no_update,
            None if calle_osm else no_update, calle_osm or no_update, altura_osm)


def grafico_aportes(base, aportes, precio):
    a = aportes.groupby(lambda c: GRUPOS.get(c, ETIQUETAS.get(c, c))).sum()
    fijas = [ETIQUETAS[c] for c in ["superficie_cubierta_m2", "superficie_total_m2", "banos", "localidad"]]
    orden = a.reindex(a.abs().sort_values(ascending=False).index)
    elegidas = [e for e in fijas if e in a.index]
    elegidas += [e for e in orden.index if e not in elegidas][:max(0, 9 - len(elegidas))]
    top = a[elegidas].reindex(a[elegidas].abs().sort_values(ascending=False).index)
    resto = a.drop(top.index).sum()
    if abs(resto) > 1:
        top[f"Otras {len(a) - len(top)} variables"] = resto
    top = top.iloc[::-1]
    colores = [ROJO if v > 0 else AZUL for v in top.values]
    textos = [("+" if v > 0 else "−") + usd(abs(v))[4:] for v in top.values]
    fig = go.Figure(go.Bar(x=top.values, y=list(range(len(top))), orientation="h", marker_color=colores, width=0.42,
                           text=textos, textposition="outside", cliponaxis=False, textfont=dict(size=12),
                           customdata=top.index, hovertemplate="%{customdata}: %{x:,.0f} USD<extra></extra>"))
    # nombre de cada variable arriba de su barra: se lee bien también en pantallas angostas
    for i, nombre in enumerate(top.index):
        fig.add_annotation(x=0, xref="paper", y=i, yref="y", yshift=15, text=nombre, showarrow=False,
                           xanchor="left", font=dict(size=12, color=NAVY))
    vmin, vmax = min(0, top.min()), max(0, top.max())
    ancho = vmax - vmin
    fig.update_layout(margin=dict(l=6, r=6, t=18, b=30), height=48 * len(top) + 70, autosize=True, separators=",.",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", bargap=0.5,
                      font=dict(family="Lato, Arial", size=12, color=NAVY),
                      xaxis=dict(title="dólares que suma o resta", zeroline=True, zerolinecolor="#9AA5B1",
                                 gridcolor="#EEF1F4", tickformat=",.0f", nticks=5,
                                 range=[vmin - 0.3 * ancho if vmin < 0 else -0.02 * ancho, vmax + 0.3 * ancho]),
                      yaxis=dict(showticklabels=False, range=[-0.6, len(top) - 0.3], fixedrange=True))
    return fig


@app.callback(Output("tab-precio", "children"), Output("tab-shap", "children"), Output("tab-entorno", "children"),
              Output("badge-loc", "children"), Output("badge-loc", "className"),
              Output("franja-precio", "children"), Output("franja-rango", "children"), Output("franja-loc", "children"),
              Input("btn-tasar", "n_clicks"), Input("punto", "data"),
              State("in-tipo", "value"), State("in-sc", "value"), State("in-st", "value"), State("in-amb", "value"),
              State("in-dorm", "value"), State("in-banos", "value"), State("in-toil", "value"),
              State("in-coch", "value"), State("in-ant", "value"), State("in-ant-ni", "value"),
              State("in-orient", "value"), State("in-amen", "value"))
def tasar_vivienda(_, punto, tipo, sc, st, amb, dorm, banos, toil, coch, ant, ant_ni, orient, amen):
    lat, lon = punto["lat"], punto["lon"]
    loc, par = ubicar_localidad(lat, lon)
    vacio = html.P("Sin estimación todavía.", className="ayuda")
    if loc is None:
        msg = html.Div([html.H4("Fuera del área del modelo", className="h5"),
                        html.P("El punto no cae en ninguna de las 51 localidades de los seis partidos estudiados. "
                               "Movelo dentro de la zona marcada en el mapa.", className="ayuda mb-0")])
        return msg, vacio, vacio, "Fuera del área de estudio", "badge-loc fuera", "—", "", "Punto fuera del área de estudio"
    if None in (sc, st, amb, dorm, banos, toil, coch):
        return html.P("Completá las características de la vivienda.", className="ayuda"), vacio, vacio, f"{loc} · {par}", "badge-loc", "—", "", f"{loc} · {par}"

    vivienda = {"property_type": tipo, "superficie_cubierta_m2": sc, "superficie_total_m2": st, "ambientes": amb,
                "dormitorios": dorm, "banos": banos, "toilettes": toil, "cocheras": coch,
                "antiguedad_anios": np.nan if ("ni" in (ant_ni or []) or ant is None) else ant,
                "orientacion_cat": orient}
    precio, base, aportes, X = tasar(lat, lon, loc, vivienda, amen or [])
    mae = M_ESP["MAE"]
    lo, hi = max(precio - mae, 0), precio + mae

    escala = lambda v: max(0, min(100, (v - PMIN) / (PMAX - PMIN) * 100))
    barra = html.Div([html.Div(className="barra-in", style={"left": f"{escala(lo)}%", "width": f"{escala(hi) - escala(lo)}%"}),
                      html.Div(className="barra-pt", style={"left": f"calc({escala(precio)}% - 2px)"})], className="barra")
    avisos = []
    if precio > 0.9 * PMAX or precio < 1.2 * PMIN:
        avisos.append("El valor está cerca del límite del alcance del modelo: tomalo con más cautela.")
    if sc > st:
        avisos.append("La superficie cubierta es mayor que la total: revisá los datos.")
    mape_loc = META["mape_por_localidad"].get(loc)
    confianza = (f"En {loc}, el modelo se equivoca en promedio un {num_es(mape_loc, 1)}% del precio."
                 if mape_loc else f"{loc} tiene pocos avisos: la estimación es menos confiable.")

    minis = [(usd(precio / sc), "por m² cubierto"), (loc, par)]
    if punto.get("direccion"):
        minis.append((punto["direccion"], "dirección"))
    tab_precio = html.Div([
        html.P("Precio de publicación estimado", className="eyebrow mb-1", style={"color": VERDE}),
        html.Div(usd(precio), className="precio"),
        html.Div(f"Rango orientativo: {usd(lo)} – {usd(hi)}", className="ayuda"),
        barra,
        html.Div([html.Span(usd(PMIN)), html.Span(usd(PMAX))], className="d-flex justify-content-between small text-muted"),
        dbc.Row([dbc.Col(html.Div([html.B(b), l], className="mini"), xs=12, sm=6) for b, l in minis], className="g-2 mt-2"),
        html.P(confianza, className="ayuda mt-3 mb-0"),
        *[html.Div(a, className="aviso") for a in avisos],
    ])
    tab_shap = html.Div([
        html.P(f"Parte del precio promedio del modelo ({usd(base)}) y cada barra muestra cuántos dólares suma (rojo) "
               f"o resta (azul) cada característica de esta vivienda.", className="ayuda"),
        dcc.Graph(figure=grafico_aportes(base, aportes, precio), config={"displayModeBar": False, "responsive": True},
                  style={"width": "100%"}),
    ])
    X0 = X.iloc[0]
    datos_entorno = [
        (f"{num_es(X0['dist_tren_m'] / 1000, 1)} km", "a la estación de tren"),
        (f"{num_es(X0['dist_barrio_popular_m'] / 1000, 1)} km", "al barrio popular más cercano"),
        (int(X0["escuelas_privada_1000m"]), "escuelas privadas a 1 km"),
        (int(X0["escuelas_estatal_1000m"]), "escuelas estatales a 1 km"),
        (int(X0["lineas_municipal_500m"] + X0["lineas_provincial_500m"] + X0["lineas_nacional_500m"]), "líneas de colectivo a 500 m"),
        (f"{num_es(X0['dist_salud_m'] / 1000, 1)} km", "al centro de salud más cercano"),
    ]
    tab_entorno = dbc.Row([dbc.Col(html.Div([html.B(b), l], className="mini"), xs=6) for b, l in datos_entorno], className="g-2")
    lugar = f"{punto['direccion']} · {loc}" if punto.get("direccion") else f"{loc} · {par}"
    return (tab_precio, tab_shap, tab_entorno, f"{loc} · {par}", "badge-loc",
            usd(precio), f"Rango {usd(lo)} – {usd(hi)}", lugar)



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8080)), debug=False)
