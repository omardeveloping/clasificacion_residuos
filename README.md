# Recicla en la sede

1. Inicia Docker Desktop en modo de contenedores Linux.
2. Abre PowerShell en la carpeta del proyecto que contiene `compose.yaml`.
3. Si ya tienes el modelo, colócalo en `models/model.safetensors`. Copia `config.json` y `preprocessor_config.json` a esa misma carpeta si los tienes. Para usar la copia local, ejecuta:

   ```powershell
   $env:RECICLA_SIGLIP2_SOURCE = 'local'
   ```

4. Arranca el proyecto:

   ```powershell
   docker compose up -d --build
   ```

5. Abre [http://localhost:8501](http://localhost:8501).
