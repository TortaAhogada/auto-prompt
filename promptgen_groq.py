#!/usr/bin/env python3
# -- coding: utf-8 --

"""
Generador de Prompts Inteligente (Groq)
---------------------------------------
Recibe un objetivo del usuario, llama a Groq con un rol de "ingeniero de prompts",
y devuelve una respuesta estructurada (JSON) con:
- role, context, task, constraints, output_format, quality_criteria, prompt_final
Además permite guardar el resultado en 'prompts.json'.

Requisitos:
  - Python 3.9+
  - requests (pip install requests)
  - Variable de entorno GROQ_API_KEY o usar --api-key en CLI

Uso CLI (ejemplos al final del archivo o con: python promptgen_groq.py --help)
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional

import requests

GROQ_DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "llama-3.1-8b-instant"
PROMPTS_DB = "prompts.json"

# ---- Mensaje de sistema (rol de Ingeniero de Prompts) ----
SYSTEM_PROMPT = """Eres un Ingeniero de Prompts senior para IA generativa.
Tu trabajo: transformar el OBJETIVO del usuario en una plantilla de prompt robusta y reutilizable.
RESPONDE EXCLUSIVAMENTE en JSON válido (sin texto adicional).
Esquema EXACTO a devolver:
{
  "role": "string (definición del rol que asumirá el modelo que usará este prompt)",
  "context": "string (breve contexto que sitúe el problema/área)",
  "task": "string (instrucciones de alto nivel sobre lo que debe hacer la IA)",
  "constraints": ["array de restricciones y límites claros"],
  "output_format": "string (cómo debe estructurar su salida el modelo objetivo)",
  "quality_criteria": ["array de criterios de calidad y verificación"],
  "prompt_final": "string (prompt listo para pegar; debe incluir el rol, formato y criterios)"
}
Requisitos de calidad:
- Sé conciso pero completo.
- Incluye criterios medibles (ej., límite de tokens/palabras, secciones obligatorias).
- Prefiere formatos estructurados (markdown o JSON).
- Evita ambigüedad; usa verbos de acción y define el público objetivo si aplica.
- Si el objetivo es técnico, incluye supuestos y entradas requeridas.
"""


def build_user_message(objective: str,
                       audience: Optional[str] = None,
                       tone: Optional[str] = None,
                       output_pref: Optional[str] = None,
                       language: str = "es") -> str:
    """
    Construye el mensaje de usuario que se envía al modelo
    reforzando el esquema y las preferencias.
    """
    parts = [
        f"OBJETIVO: {objective}",
        f"IDIOMA DE LA PLANTILLA: {language}",
        "ENTREGABLE: Plantilla de prompt lista para reutilizar (según el esquema)."
    ]
    if audience:
        parts.append(f"PÚBLICO OBJETIVO: {audience}")
    if tone:
        parts.append(f"TONO: {tone}")
    if output_pref:
        parts.append(f"PREFERENCIA DE FORMATO DE SALIDA: {output_pref}")

    parts.append(
        "NOTA: Debes devolver JSON EXACTO y válido. No agregues comentarios ni texto fuera del JSON."
    )
    return "\n".join(parts)


def call_groq_chat_completion(
    api_key: str,
    model: str,
    system_prompt: str,
    user_message: str,
    base_url: str = GROQ_DEFAULT_BASE_URL,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    timeout_sec: int = 60,
) -> Dict[str, Any]:
    """
    Llama al endpoint de Chat Completions compatible con OpenAI (Groq).
    Devuelve el diccionario JSON crudo de la API.
    """
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        # Consejo: si el modelo soporta response_format JSON, puedes activar:
        "response_format": {"type": "json_object"}
    }

    resp = requests.post(url, headers=headers, json=payload, timeout=timeout_sec)
    if resp.status_code >= 400:
        raise RuntimeError(
            f"Error {resp.status_code} al llamar Groq: {resp.text[:1000]}"
        )
    return resp.json()


def extract_json_content(api_response: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extrae el contenido del primer choice y lo parsea como JSON.
    Tolera respuestas con fences json ...  y también sin llaves exteriores.
    """
    try:
        content = api_response["choices"][0]["message"]["content"]
    except Exception as e:
        raise ValueError(f"No se pudo leer la respuesta del modelo: {e}")

    content_str = (content or "").strip()

    # 1) Si viene en fences ..., límpialos
    if content_str.startswith(""):
        lines = content_str.splitlines()
        # quita primera línea  o json
        if lines and lines[0].startswith(""):
            lines = lines[1:]
        # quita última línea 
        if lines and lines[-1].startswith(""):
            lines = lines[:-1]
        content_str = "\n".join(lines).strip()

    # 2) Primer intento: parsear tal cual
    try:
        return _validate_prompt_json(json.loads(content_str))
    except json.JSONDecodeError:
        pass  # probamos estrategias de rescate

    # 3) Si falta la llave exterior pero se ven claves tipo "role": ..., envuélvelo en {}
    stripped = content_str.lstrip()
    if stripped.startswith('"') and '":' in stripped.split("\n", 1)[0]:
        try:
            return _validate_prompt_json(json.loads("{" + content_str + "}"))
        except json.JSONDecodeError:
            pass

    # 4) Intento regex: extraer el mayor bloque {...} y parsearlo
    import re
    matches = list(re.finditer(r"\{.*\}", content_str, flags=re.DOTALL))
    if matches:
        # toma el bloque más largo
        block = max((m.group(0) for m in matches), key=len)
        try:
            return _validate_prompt_json(json.loads(block))
        except json.JSONDecodeError:
            pass

    # 5) Último recurso: error con muestra del contenido
    raise ValueError(
        "El modelo NO devolvió JSON válido. "
        "Asegúrate de activar JSON mode o de que el prompt fuerce JSON puro.\n"
        f"Contenido recibido (primeros 800 chars):\n{content_str[:800]}"
    )


def _validate_prompt_json(data: Dict[str, Any]) -> Dict[str, Any]:
    """Valida campos requeridos y tipos básicos."""
    required = [
        "role", "context", "task", "constraints",
        "output_format", "quality_criteria", "prompt_final"
    ]
    missing = [k for k in required if k not in data]
    if missing:
        raise ValueError(f"Faltan campos requeridos en la respuesta: {missing}")

    if not isinstance(data.get("constraints"), list):
        raise ValueError("El campo 'constraints' debe ser una lista.")
    if not isinstance(data.get("quality_criteria"), list):
        raise ValueError("El campo 'quality_criteria' debe ser una lista.")
    return data


def save_prompt_record(record: Dict[str, Any], db_path: str = PROMPTS_DB) -> None:
    """
    Agrega un registro al archivo JSON 'prompts.json'. Si no existe, lo crea.
    Se agrega un timestamp y un ID simple incremental.
    """
    record = dict(record)  # copia
    record["_saved_at"] = datetime.utcnow().isoformat() + "Z"

    if os.path.exists(db_path):
        with open(db_path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
                if not isinstance(data, list):
                    data = []
            except json.JSONDecodeError:
                data = []
    else:
        data = []

    record["_id"] = len(data) + 1
    data.append(record)

    with open(db_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def run_generator(objective: str,
                  audience: Optional[str],
                  tone: Optional[str],
                  output_pref: Optional[str],
                  model: str,
                  api_key: Optional[str],
                  base_url: str,
                  dry_run: bool,
                  save: bool,
                  language: str = "es") -> Dict[str, Any]:
    """
    Orquesta el flujo:
    - Construye el user message
    - (Opcional) imprime los prompts (dry-run)
    - Llama a Groq y parsea el JSON estructurado
    - (Opcional) guarda en prompts.json
    - Devuelve el diccionario con la plantilla
    """
    if not dry_run and not api_key:
        env_key = os.getenv("GROQ_API_KEY")
        api_key = api_key or env_key
        if not api_key:
            raise RuntimeError("No se proporcionó GROQ_API_KEY (argumento o variable de entorno).")

    user_msg = build_user_message(
        objective=objective,
        audience=audience,
        tone=tone,
        output_pref=output_pref,
        language=language
    )

    if dry_run:
        print("=== DRY RUN (sin llamada a API) ===")
        print("\n--- SYSTEM PROMPT ---\n", SYSTEM_PROMPT)
        print("\n--- USER MESSAGE ---\n", user_msg)
        return {
            "dry_run": True,
            "system_prompt": SYSTEM_PROMPT,
            "user_message": user_msg
        }

    raw = call_groq_chat_completion(
        api_key=api_key,
        model=model,
        system_prompt=SYSTEM_PROMPT,
        user_message=user_msg,
        base_url=base_url,
    )

    parsed = extract_json_content(raw)

    # enriquecemos con metadatos mínimos para persistir
    record = {
        "objective": objective,
        "audience": audience,
        "tone": tone,
        "output_pref": output_pref,
        "model": model,
        "template": parsed
    }

    if save:
        save_prompt_record(record, PROMPTS_DB)

    return record


def main():
    parser = argparse.ArgumentParser(
        description="Generador de Prompts Inteligente (Groq)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "--objective", "-o", required=True,
        help="Descripción del objetivo del usuario (qué prompt quieres generar)."
    )
    parser.add_argument(
        "--audience", help="Público objetivo (ej. principiantes, equipo backend, público general)."
    )
    parser.add_argument(
        "--tone", help="Tono deseado (ej. formal, pedagógico, directo)."
    )
    parser.add_argument(
        "--output-pref", help="Preferencia de formato de salida (markdown|json|secciones)."
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="Modelo a usar en Groq."
    )
    parser.add_argument(
        "--api-key", help="API key de Groq (sino, usa variable GROQ_API_KEY)."
    )
    parser.add_argument(
        "--base-url", default=GROQ_DEFAULT_BASE_URL,
        help="Base URL compatible OpenAI de Groq."
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Muestra los prompts enviados al modelo sin llamar a la API."
    )
    parser.add_argument(
        "--save", action="store_true",
        help=f"Guardar el resultado en {PROMPTS_DB}."
    )
    parser.add_argument(
        "--language", default="es",
        help="Idioma del prompt generado (es|en, etc.)."
    )

    args = parser.parse_args()

    try:
        result = run_generator(
            objective=args.objective,
            audience=args.audience,
            tone=args.tone,
            output_pref=args.output_pref,
            model=args.model,
            api_key=args.api_key,
            base_url=args.base_url,
            dry_run=args.dry_run,
            save=args.save,
            language=args.language
        )
    except Exception as e:
        print(f"[ERROR] {e}", file=sys.stderr)
        sys.exit(1)

    # Imprime resultado legible
    print("\n=== RESULTADO ===")
    if result.get("dry_run"):
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        # Solo mostrar la plantilla, más compacta
        print(json.dumps(result.get("template", result), ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()