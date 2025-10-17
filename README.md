### Es necesaria una API KEY de Groq para ejecutarlo.

Linux/macOS: 
```bash
export GROQ_API_KEY="sk_..."
```

Windows (PowerShell): 
```powershell
$env:GROQ_API_KEY="sk_..."
```

### Las siguientes librerias deben estar instaladas:

```bash
pip install requests
```
Ademas de python 3.9 o superior

--------------------------
### Ejemplos de Formato de Ejecucion
(Lo que se ejecuta en la consola de comandos)
```powershell
python promptgen_groq.py `
  --objective "Quiero un prompt para generar historias cortas de terror de 400-600 palabras con giro final, para público adulto." `
  --audience "lectores generales" `
  --tone "tenso y sugerente" `
  --output-pref "markdown con secciones: Premisa, Desarrollo, Giro, Cierre" `
  --save
```
### Ejemplos de salida

```json
{
  "role": "Generador de historias cortas de terror",
  "context": "Público adulto, terror, giro final",
  "task": "Crear una historia corta de terror de 400-600 palabras con un giro final inesperado",
  "constraints": [
    "La historia debe tener un giro final inesperado",
    "La historia debe ser de 400-600 palabras",
    "El tono debe ser tenso y sugerente",
    "El público objetivo es lectores generales"
  ],
  "output_format": "Markdown con secciones: Premisa, Desarrollo, Giro, Cierre",
  "quality_criteria": [
    "La historia debe ser coherente y lógica",
    "El giro final debe ser inesperado pero no imposible",
    "La historia debe tener un ritmo constante y emocionante",
    "El lenguaje debe ser claro y conciso"
  ],
  "prompt_final": "Crea una historia corta de terror de 400-600 palabras con un giro final inesperado para lectores adultos. Utiliza un tono tenso y sugerente. La historia debe tener secciones de Premisa, Desarrollo, Giro y Cierre en formato Markdown."
}
```
