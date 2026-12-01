---
title: Tasador Zona Sur
emoji: 🏠
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8080
pinned: false
---

# Tasador online · Zona Sur del GBA

App web que estima el **precio de publicación** (USD) de una vivienda en Almirante Brown, Esteban Echeverría, Florencio Varela, Lomas de Zamora, Presidente Perón y Quilmes. Usa el modelo final del seminario (LightGBM + Optuna, 40 variables).

- Dirección → coordenadas con **Georef** (datos.gob.ar) y, si no la encuentra, **Nominatim** (OpenStreetMap).
- Clic o arrastre en el mapa → calle y altura con Nominatim (búsqueda inversa).
- La localidad sale del polígono que contiene el punto.
- Variables de entorno calculadas en el momento (colectivos, tren, escuelas, salud, comisarías, rutas, barrios populares).
- Resultado en pestañas: precio con rango orientativo (± MAE de la validación espacial), aporte de cada variable (SHAP), entorno y datos del modelo.
- Interfaz responsiva con Bootstrap (`dash-bootstrap-components`): se usa igual en computadora y en celular. La hoja de estilos de Bootstrap va incluida en `assets/`, así que no depende de internet.

Seminario final · Licenciatura en Ciencia de Datos · UNAB.

## Estructura

```
app.py                     la app (Dash)
requirements.txt
Dockerfile
assets/                    JS del marcador arrastrable (se regenera solo)
data/
  modelo_final_lightgbm.txt
  meta_app.json
  localidades_zona_sur.geojson
  capas/                   colectivos, escuelas, salud, tren, comisarías, rutas, barrios populares
```

## Correrla en tu computadora

```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py                    # abrir http://localhost:8080
```

## Subirla a GitHub

```bash
git init
git add .
git commit -m "Tasador online Zona Sur GBA"
git branch -M main
git remote add origin https://github.com/<tu-usuario>/tasador-zona-sur.git
git push -u origin main
```

## Publicarla en DigitalOcean App Platform

1. En DigitalOcean: **Create → App Platform**.
2. Elegí **GitHub**, autorizá el acceso y seleccioná el repo `tasador-zona-sur`, rama `main`. Dejá activado el deploy automático: cada `git push` vuelve a publicar.
3. DigitalOcean detecta el `Dockerfile`. Revisá que el **puerto HTTP** sea `8080`.
4. Plan: **1 GB de RAM**. La app usa unos 320 MB; el de 512 MB funciona pero queda justo.
5. **Create Resources**. El primer build tarda unos minutos. Al terminar te da una URL `https://<nombre>.ondigitalocean.app`.

Si algo falla, la pestaña **Runtime Logs** muestra el error.

## Actualizar el modelo

Si volvés a entrenar en el Notebook 4, reemplazá `data/modelo_final_lightgbm.txt` y `data/meta_app.json` con los del nuevo `tasador_app.zip` y hacé `git push`.

## Aclaraciones

- Es precio de **publicación**, no de venta, y vale entre USD 20.000 y 490.000.
- Georef y Nominatim son servicios públicos y gratuitos. Nominatim pide no superar un pedido por segundo: para uso masivo habría que usar un servidor propio.
