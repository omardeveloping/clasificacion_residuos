# Recicla en la sede

Aplicación web para identificar un residuo con una foto y consultar el contenedor sugerido en una sede educativa. Usa Streamlit, SigLIP2 con PyTorch en CPU y SQLite.

## Ejecutar con Docker Compose

Inicia Docker Desktop en modo de contenedores Linux. Abre PowerShell en la raíz del repositorio y ejecuta lo siguiente para construir y arrancar esta versión.

```powershell
docker compose up -d --build
```

Durante la construcción, Docker instala PyTorch para CPU e incorpora los pesos de SigLIP2 (372 MB) y sus dos archivos de configuración. La imagen construida contiene el modelo para clasificar fotos sin Internet. Streamlit lo carga al analizar la primera foto y lo reutiliza mientras el proceso sigue activo.

Abre [http://localhost:8501](http://localhost:8501). El volumen `datos` conserva el historial SQLite. Usa `docker compose logs -f app` para ver los registros y `docker compose stop` para detener la app.

Arranca con la imagen que ya tienes en Docker usando este comando.

```powershell
docker compose up -d --no-build --pull never
```

Si editas `config/sede.json` o el código, reconstruye con `docker compose up -d --build`.

### Usar una copia local del modelo

Guarda los [pesos de la revisión fijada](https://huggingface.co/prithivMLmods/Augmented-Waste-Classifier-SigLIP2/resolve/d203b52311f70ac3245d5fb8345d88344bec138e/model.safetensors) como `models/model.safetensors`. Selecciona el modo local en PowerShell.

```powershell
$env:RECICLA_SIGLIP2_SOURCE = 'local'
docker compose up -d --build
```

Docker verifica el SHA-256 y reutiliza los archivos válidos en `models/`. Si hace falta, obtiene `config.json` y `preprocessor_config.json` de la revisión fijada. En instalaciones sin una copia local, Compose puede descargar los tres archivos durante la construcción.

## Ejecutar con Python en Windows

Requiere Python 3.10 u 3.11 de 64 bits. Los pasos de instalación y descarga requieren conexión a Internet. Los archivos del modelo quedan en `models/`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m recicla.model_assets
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Usar desde el celular

Con Docker Compose, conecta el celular a la misma Wi-Fi que el computador, abre `http://IP_DEL_EQUIPO:8501` y usa **Subir foto**. Si ejecutas Streamlit directamente con Python, agrega `--server.address 0.0.0.0` al comando de arranque. Para usar la cámara desde el celular, abre la app mediante HTTPS y autoriza el acceso a la cámara en el navegador.

Edita `config/sede.json` con las indicaciones y los nombres aprobados por la sede piloto. La configuración inicial usa nombres genéricos.

## Modelo preentrenado

La app usa [Augmented Waste Classifier SigLIP2 de prithivMLmods](https://huggingface.co/prithivMLmods/Augmented-Waste-Classifier-SigLIP2/tree/d203b52311f70ac3245d5fb8345d88344bec138e) en la revisión `d203b52311f70ac3245d5fb8345d88344bec138e`. Su autor declara licencia Apache-2.0. La app verifica el tamaño y el SHA-256 de los tres archivos y carga los pesos con Safetensors.

| Etiquetas de SigLIP2 | Categoría en la app |
| --- | --- |
| Plastic | Plástico |
| Cardboard, Paper | Papel y cartón |
| Glass | Vidrio |
| Metal | Metal |
| Battery, Biological, Clothes, Shoes, Trash | No aceptado en la sede |

Para cada categoría, la app suma las probabilidades de sus etiquetas. Si la confianza de la categoría ganadora queda bajo el umbral inicial de 60 %, la app indica «No aceptado en la sede» como decisión de depósito y pide repetir la foto.

## Evaluar con fotos de la sede

Guarda las fotos etiquetadas en `.recicla/fotos-sede/validacion/` y `.recicla/fotos-sede/prueba/`. En cada conjunto, usa las carpetas `plastico`, `papel_carton`, `vidrio`, `metal` y `no_aceptado`. Usa objetos distintos entre los dos conjuntos y aplica los criterios de aceptación de la sede. Incluye fotos con condiciones de luz y fondos representativos de la demo.

Desde PowerShell, con la imagen de Docker ya construida, ejecuta lo siguiente.

```powershell
$fotos = (Resolve-Path .\.recicla\fotos-sede).Path
docker compose run --rm --no-deps -T --volume "${fotos}:/fotos:ro" app python evaluate.py --validacion /fotos/validacion --prueba /fotos/prueba
docker compose run --rm --no-deps -T app cat /app/.recicla/evaluacion-siglip2.json
```

El script calibra el umbral en validación con una cobertura mínima configurable de 70 % (`--min-coverage 0.70`). Usa ese umbral en prueba y registra la matriz de confusión, los rechazos y la latencia real desde la apertura de la foto hasta la predicción. La latencia se informa como media, mediana y percentil 95. El tiempo de carga y el calentamiento se guardan por separado. En la matriz con rechazos, la última columna representa las fotos que se deben repetir.

El informe se guarda en el volumen `datos`. Para aplicar el valor que imprima la evaluación, reemplaza `0.65` en este ejemplo por el umbral obtenido.

```powershell
$env:RECICLA_REJECT_THRESHOLD = '0.65'
docker compose up -d
```

`train.py` conserva el experimento anterior con TrashNet. Puedes ejecutarlo por separado en un entorno con TensorFlow 2.20.0, NumPy y Pillow. Sus resultados se guardan en `artifacts/`.

## Comprobar el flujo de la demo

1. Abre la app desde el celular y analiza una foto tomada con la cámara. Repite el flujo cargando una imagen guardada.
2. Comprueba que una foto ilegible o una predicción bajo el umbral permita tomar o subir otra.
3. Confirma una sugerencia y verifica que aparezca en **Historial** con el estado **Confirmado**.
4. Analiza otra foto, cambia la categoría y revisa la indicación de depósito. Comprueba el estado **Corregido** y la sugerencia original en el historial.
5. Reinicia Streamlit y verifica que el historial siga disponible.

El historial común de la sede guarda la fecha, la versión del modelo, la predicción, la confianza, la categoría final y la indicación. La foto se usa durante la consulta y no se guarda en SQLite.
