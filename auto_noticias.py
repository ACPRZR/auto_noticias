#!/usr/bin/env python3
"""
auto_noticias.py

Automatiza el flujo: titular -> buscar fuente -> extraer texto -> reescribir
(Gemini) -> crear draft en Google Docs.

Requiere variables de entorno (ponlas en un archivo .env):
    SERPAPI_KEY         -> API key de serpapi.com
    GEMINI_API_KEY      -> API key de Google AI Studio (Gemini)
    GOOGLE_DRIVE_FOLDER_ID -> (opcional) ID de carpeta de Drive donde guardar los docs

Requiere además:
    credentials.json    -> OAuth 2.0 Desktop App, descargado de Google Cloud Console
                           (APIs habilitadas: Google Docs API, Google Drive API)

El primer arranque abre el navegador para autorizar. Luego guarda token.json
para ejecuciones siguientes sin interacción.

Input:  titulares.txt  — un titular por línea
Output: un Google Doc por titular, con el artículo listo para revisar
"""

import os
import sys
import time
import logging
import re
import requests
from google import genai
from google.genai import types
from dotenv import load_dotenv

from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request as GoogleAuthRequest
from googleapiclient.discovery import build

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("auto_noticias.log"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config desde .env
# ---------------------------------------------------------------------------
SERPAPI_KEY    = os.environ["SERPAPI_KEY"]
GEMINI_API_KEY = os.environ["GEMINI_API_KEY"]
DRIVE_FOLDER   = os.environ.get("GOOGLE_DRIVE_FOLDER_ID", "")  # opcional

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
MODEL = "gemini-2.5-flash"

HEADLINES_FILE   = "titulares.txt"
CREDENTIALS_FILE = "credentials.json"
TOKEN_FILE       = "token.json"
MAX_RETRIES      = 3

# Scopes necesarios para crear Docs y moverlos en Drive
SCOPES = [
    "https://www.googleapis.com/auth/documents",
    "https://www.googleapis.com/auth/drive",
]


# ---------------------------------------------------------------------------
# Autenticación Google OAuth 2.0
# ---------------------------------------------------------------------------
def get_google_services():
    """
    Devuelve (docs_service, drive_service) autenticados.
    La primera vez abre el browser; las siguientes usa token.json cacheado.
    """
    creds = None

    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(GoogleAuthRequest())
        else:
            if not os.path.exists(CREDENTIALS_FILE):
                log.error(
                    f"No se encontró '{CREDENTIALS_FILE}'. "
                    "Descárgalo de Google Cloud Console (OAuth 2.0 > Desktop App)."
                )
                sys.exit(1)
            flow = InstalledAppFlow.from_client_secrets_file(CREDENTIALS_FILE, SCOPES)
            creds = flow.run_local_server(port=0)

        with open(TOKEN_FILE, "w") as f:
            f.write(creds.to_json())
        log.info("Token OAuth guardado en token.json")

    docs_service  = build("docs",  "v1", credentials=creds)
    drive_service = build("drive", "v3", credentials=creds)
    return docs_service, drive_service


# ---------------------------------------------------------------------------
# SerpAPI
# ---------------------------------------------------------------------------
def buscar_fuente(titular: str) -> str | None:
    """Busca el titular en Google (vía SerpAPI) y devuelve la primera URL orgánica."""
    params = {
        "q": titular,
        "api_key": SERPAPI_KEY,
        "engine": "google",
        "num": 5,
        "hl": "es",
    }
    resp = requests.get("https://serpapi.com/search", params=params, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    for result in data.get("organic_results", []):
        url = result.get("link")
        if url:
            log.info(f"Fuente encontrada para '{titular}': {url}")
            return url

    log.warning(f"No se encontró fuente para: {titular}")
    return None


# ---------------------------------------------------------------------------
# Jina Reader
# ---------------------------------------------------------------------------
def extraer_articulo(url: str) -> str | None:
    """Extrae el texto limpio de la URL usando Jina Reader (gratuito, sin API key)."""
    reader_url = f"https://r.jina.ai/{url}"
    try:
        resp = requests.get(reader_url, timeout=30)
        resp.raise_for_status()
        texto = resp.text.strip()
        if len(texto) < 200:
            log.warning(f"Texto extraído demasiado corto de {url}")
            return None
        return texto
    except requests.RequestException as e:
        log.error(f"Error extrayendo {url}: {e}")
        return None


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------
def reescribir_con_gemini(titular: str, texto_fuente: str) -> tuple[str, str] | None:
    """
    Manda el texto fuente a Gemini y devuelve (titulo_final, html_articulo).
    600-700 palabras, H2s, optimizado SEO, parafraseado.
    """
    prompt = f"""
Eres un redactor de noticias en español. A partir del siguiente texto fuente
(que puede estar en inglés o español), escribe un artículo periodístico
ORIGINAL sobre el tema del titular "{titular}".

Reglas obligatorias:
- Entre 600 y 700 palabras.
- Completamente parafraseado con tus propias palabras y estructura de párrafos
  distinta a la fuente (no sigas el mismo orden de datos que el original).
- Usa subtítulos H2 (formato HTML: <h2>...</h2>) para estructurar el artículo.
- Optimizado para SEO: incluye la keyword principal en el primer párrafo,
  en al menos un H2, y de forma natural a lo largo del texto (densidad ~1-1.5%).
- Tono informativo, no literario.
- Oraciones cortas: ninguna oración debe superar las 15 palabras. Si una idea
  necesita más, divídela en dos oraciones separadas.
- Usa abundantes conectores de transición al inicio de las frases para lograr
  semáforo verde en Yoast SEO. Ejemplos: "Además,", "Sin embargo,", "Por otro
  lado,", "En consecuencia,", "De esta manera,", "Por su parte,", "Asimismo,",
  "No obstante,", "En primer lugar,", "Finalmente,", "Por ejemplo,",
  "En definitiva,", "A su vez,", "Cabe destacar que", "En este sentido,".
  Al menos el 30% de las frases debe comenzar con un conector de transición.
- Añade al final un párrafo breve de contexto o dato adicional que NO esté
  explícito en el texto fuente (verificable, no inventado).
- Responde ÚNICAMENTE en este formato, sin nada más:

TITULO: <título final optimizado, distinto literalmente al titular original>
---
<cuerpo del artículo en HTML con <h2> y <p>>

Texto fuente:
{texto_fuente[:6000]}
"""
    respuesta = gemini_client.models.generate_content(
        model=MODEL,
        contents=prompt,
    )
    contenido = respuesta.text.strip()

    if "TITULO:" not in contenido or "---" not in contenido:
        log.error("Respuesta de Gemini no vino en el formato esperado.")
        return None

    titulo_parte, cuerpo = contenido.split("---", 1)
    titulo_final = titulo_parte.replace("TITULO:", "").strip()
    return titulo_final, cuerpo.strip()


# ---------------------------------------------------------------------------
# HTML → Google Docs requests
# ---------------------------------------------------------------------------
def html_a_gdocs_requests(html: str) -> list[dict]:
    """
    Convierte HTML simple (<h2>, <p>) a una lista de batchUpdate requests
    para la Google Docs API.

    Estrategia:
      1. Insertar todo el texto plano de una vez (insertText).
      2. Aplicar estilo HEADING_2 a las líneas que eran <h2>.
    """
    # Extraer bloques en orden: (tipo, texto)
    bloques = []
    for tag, text in re.findall(r"<(h2|p)[^>]*>(.*?)</\1>", html, re.DOTALL | re.IGNORECASE):
        texto_limpio = re.sub(r"<[^>]+>", "", text).strip()
        if texto_limpio:
            bloques.append((tag.lower(), texto_limpio))

    if not bloques:
        # Fallback: insertar el HTML como texto plano sin etiquetas
        plain = re.sub(r"<[^>]+>", "", html).strip()
        bloques = [("p", plain)]

    # Construir texto completo con saltos de línea
    # Google Docs: cada párrafo termina con "\n"
    lineas = []
    for _, texto in bloques:
        lineas.append(texto + "\n")
    texto_completo = "\n".join(lineas)  # párrafos separados por línea en blanco

    gdocs_requests = []

    # 1. Insertar todo el texto al final del doc (índice 1 = después del título)
    gdocs_requests.append({
        "insertText": {
            "location": {"index": 1},
            "text": texto_completo,
        }
    })

    # 2. Aplicar HEADING_2 a las líneas correspondientes
    cursor = 1  # índice actual en el doc
    for tipo, texto in bloques:
        start = cursor
        end   = cursor + len(texto)  # sin el "\n"
        if tipo == "h2":
            gdocs_requests.append({
                "updateParagraphStyle": {
                    "range": {"startIndex": start, "endIndex": end + 1},
                    "paragraphStyle": {"namedStyleType": "HEADING_2"},
                    "fields": "namedStyleType",
                }
            })
        cursor += len(texto) + 2  # texto + "\n" + "\n" (línea en blanco entre bloques)

    return gdocs_requests


# ---------------------------------------------------------------------------
# Google Docs
# ---------------------------------------------------------------------------
def crear_draft_google_docs(
    titulo: str,
    contenido_html: str,
    docs_service,
    drive_service,
) -> str | None:
    """
    Crea un Google Doc con el título y el contenido.
    Si GOOGLE_DRIVE_FOLDER_ID está definido, mueve el doc a esa carpeta.
    Devuelve la URL del documento.
    """
    # 1. Crear el documento vacío con el título
    doc = docs_service.documents().create(body={"title": titulo}).execute()
    doc_id = doc["documentId"]
    doc_url = f"https://docs.google.com/document/d/{doc_id}/edit"
    log.info(f"Doc creado: {doc_url}")

    # 2. Insertar el contenido con batchUpdate
    reqs = html_a_gdocs_requests(contenido_html)
    if reqs:
        docs_service.documents().batchUpdate(
            documentId=doc_id,
            body={"requests": reqs},
        ).execute()

    # 3. Mover a la carpeta de Drive si está configurada
    if DRIVE_FOLDER:
        # Obtener los parents actuales para removerlos
        file_meta = drive_service.files().get(
            fileId=doc_id, fields="parents"
        ).execute()
        previous_parents = ",".join(file_meta.get("parents", []))

        drive_service.files().update(
            fileId=doc_id,
            addParents=DRIVE_FOLDER,
            removeParents=previous_parents,
            fields="id, parents",
        ).execute()
        log.info(f"Doc movido a carpeta {DRIVE_FOLDER}")

    return doc_url


# ---------------------------------------------------------------------------
# Procesar un titular
# ---------------------------------------------------------------------------
def procesar_titular(titular: str, docs_service, drive_service) -> None:
    for intento in range(1, MAX_RETRIES + 1):
        try:
            url_fuente = buscar_fuente(titular)
            if not url_fuente:
                return

            texto = extraer_articulo(url_fuente)
            if not texto:
                return

            resultado = reescribir_con_gemini(titular, texto)
            if not resultado:
                return
            titulo_final, html = resultado

            crear_draft_google_docs(titulo_final, html, docs_service, drive_service)
            return  # éxito

        except Exception as e:
            log.error(f"Intento {intento}/{MAX_RETRIES} falló para '{titular}': {e}")
            time.sleep(5)

    log.error(f"'{titular}' falló después de {MAX_RETRIES} intentos.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    if not os.path.exists(HEADLINES_FILE):
        log.error(f"No existe {HEADLINES_FILE}. Crea el archivo con un titular por línea.")
        sys.exit(1)

    with open(HEADLINES_FILE, encoding="utf-8") as f:
        titulares = [line.strip() for line in f if line.strip()]

    if not titulares:
        log.error("El archivo de titulares está vacío.")
        sys.exit(1)

    log.info("Autenticando con Google...")
    docs_service, drive_service = get_google_services()

    log.info(f"Procesando {len(titulares)} titulares...")
    for titular in titulares:
        procesar_titular(titular, docs_service, drive_service)
        time.sleep(3)

    log.info("Proceso terminado.")


if __name__ == "__main__":
    main()
