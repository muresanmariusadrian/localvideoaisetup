"""
Google Photos Picker API + Library API (photoslibrary.appendonly) integration.

Designed so raw clips/photos stay in Google Photos:
  1. User picks 2-3 items in the official Google Photos Picker UI.
  2. Studio downloads only those selected items into a temporary workspace cache
     (D:\\VideoAIEditingLocal\\models\\photos_temp) without polluting inputs/.
  3. After rendering the final MP4/cover, Studio uploads them back to Google Photos
     using photoslibrary.appendonly (optional "Editorial Studio Exports" album)
     and can automatically delete the temporary local copies.
"""

import base64
import hashlib
import json
import mimetypes
import os
import secrets
import shutil
import time
import urllib.parse
import uuid

import requests

ROOT_DIR = r"D:\VideoAIEditingLocal"
CREDENTIALS_DIR = os.path.join(ROOT_DIR, "credentials")
CLIENT_SECRETS_PATH = os.path.join(CREDENTIALS_DIR, "google_photos_client_secrets.json")
TOKEN_PATH = os.path.join(CREDENTIALS_DIR, "google_photos_token.json")
TEMP_CACHE_DIR = os.path.join(ROOT_DIR, "models", "photos_temp")

GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
PICKER_API_BASE = "https://photospicker.googleapis.com/v1"
LIBRARY_API_BASE = "https://photoslibrary.googleapis.com/v1"

SCOPES = [
    "https://www.googleapis.com/auth/photospicker.mediaitems.readonly",
    "https://www.googleapis.com/auth/photoslibrary.appendonly",
]

# Active in-memory PKCE OAuth states: {state_str: {code_verifier, redirect_uri, created_at}}
PENDING_OAUTH_STATES = {}


def _safe_project_slug(project_name):
    return "".join(c for c in (project_name or "default") if c.isalnum() or c in ("-", "_")) or "default"


def get_project_temp_dir(project_name="default"):
    _ensure_dirs()
    dest = os.path.join(TEMP_CACHE_DIR, _safe_project_slug(project_name))
    os.makedirs(dest, exist_ok=True)
    return dest


def _ensure_dirs():
    os.makedirs(CREDENTIALS_DIR, exist_ok=True)
    os.makedirs(TEMP_CACHE_DIR, exist_ok=True)


def find_downloads_client_secrets():
    dl_dir = os.path.join(os.path.expanduser("~"), "Downloads")
    if not os.path.exists(dl_dir):
        return []
    matches = []
    for fn in sorted(os.listdir(dl_dir)):
        low = fn.lower()
        if low.endswith(".json") and ("client_secret" in low or "google_photos" in low or "oauth" in low):
            fp = os.path.join(dl_dir, fn)
            if os.path.isfile(fp):
                matches.append({"filename": fn, "path": fp.replace("\\", "/")})
    return matches


def _load_client_config():
    if not os.path.exists(CLIENT_SECRETS_PATH):
        raise FileNotFoundError(
            "Lipsește google_photos_client_secrets.json în D:\\VideoAIEditingLocal\\credentials\\. "
            "Configurează-l din modalul Google Photos."
        )
    with open(CLIENT_SECRETS_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)
    cfg = raw.get("installed") or raw.get("web") or raw
    if not cfg.get("client_id") or not cfg.get("client_secret"):
        raise ValueError("Fișierul client_secrets nu conține client_id / client_secret valide.")
    return cfg


def save_client_secrets(raw_json_str):
    _ensure_dirs()
    parsed = json.loads(raw_json_str) if isinstance(raw_json_str, str) else raw_json_str
    cfg = parsed.get("installed") or parsed.get("web") or parsed
    if not isinstance(cfg, dict) or not cfg.get("client_id") or not cfg.get("client_secret"):
        raise ValueError("JSON invalid: trebuie să fie fișier OAuth Desktop (conținând client_id și client_secret).")
    with open(CLIENT_SECRETS_PATH, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2)
    return CLIENT_SECRETS_PATH


def _load_token():
    if not os.path.exists(TOKEN_PATH):
        return {}
    try:
        with open(TOKEN_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_token(data):
    _ensure_dirs()
    with open(TOKEN_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def get_status():
    _ensure_dirs()
    has_secrets = False
    secrets_err = None
    if os.path.exists(CLIENT_SECRETS_PATH):
        try:
            _load_client_config()
            has_secrets = True
        except Exception as exc:
            secrets_err = str(exc)

    tok = _load_token()
    authenticated = bool(tok.get("refresh_token") or (tok.get("access_token") and tok.get("expires_at", 0) > time.time()))
    temp_files = list_temp_files()
    return {
        "has_client_secrets": has_secrets,
        "client_secrets_path": CLIENT_SECRETS_PATH.replace("\\", "/"),
        "secrets_error": secrets_err,
        "downloads_secrets_candidates": find_downloads_client_secrets() if not has_secrets else [],
        "authenticated": authenticated,
        "album_title": tok.get("album_title", "Editorial Studio Exports"),
        "temp_cache_dir": TEMP_CACHE_DIR.replace("\\", "/"),
        "temp_files_count": len(temp_files),
        "temp_files": temp_files,
        "scopes": SCOPES,
    }


def start_oauth_flow(redirect_uri):
    cfg = _load_client_config()
    code_verifier = secrets.token_urlsafe(48)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    state = secrets.token_urlsafe(24)

    PENDING_OAUTH_STATES[state] = {
        "code_verifier": code_verifier,
        "redirect_uri": redirect_uri,
        "created_at": time.time(),
    }
    params = {
        "client_id": cfg["client_id"],
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(SCOPES),
        "access_type": "offline",
        "prompt": "consent",
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "state": state,
    }
    return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}", state


def complete_oauth_callback(code, state, http_post=None):
    post_fn = http_post or requests.post
    pending = PENDING_OAUTH_STATES.pop(state, None)
    if not pending:
        raise ValueError("Stare OAuth expirată sau invalidă. Reîncearcă conectarea.")
    cfg = _load_client_config()
    resp = post_fn(
        GOOGLE_TOKEN_URL,
        data={
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "code": code,
            "code_verifier": pending["code_verifier"],
            "grant_type": "authorization_code",
            "redirect_uri": pending["redirect_uri"],
        },
        timeout=20,
    )
    if resp.status_code != 200:
        raise RuntimeError(f"Eroare OAuth token ({resp.status_code}): {resp.text}")
    payload = resp.json()
    existing = _load_token()
    token_data = {
        "access_token": payload["access_token"],
        "refresh_token": payload.get("refresh_token") or existing.get("refresh_token"),
        "expires_at": time.time() + int(payload.get("expires_in", 3600)),
        "scope": payload.get("scope", " ".join(SCOPES)),
        "album_id": existing.get("album_id"),
        "album_title": existing.get("album_title", "Editorial Studio Exports"),
    }
    _save_token(token_data)
    return token_data


def get_valid_access_token(http_post=None):
    post_fn = http_post or requests.post
    tok = _load_token()
    if not tok:
        raise PermissionError("Contul Google Photos nu este conectat. Apasă 'Conectează Google Photos'.")
    if tok.get("access_token") and tok.get("expires_at", 0) > time.time() + 60:
        return tok["access_token"]
    refresh_token = tok.get("refresh_token")
    if not refresh_token:
        raise PermissionError("Token Google Photos expirat fără refresh_token. Reconectează contul.")
    cfg = _load_client_config()
    resp = post_fn(
        GOOGLE_TOKEN_URL,
        data={
            "client_id": cfg["client_id"],
            "client_secret": cfg["client_secret"],
            "refresh_token": refresh_token,
            "grant_type": "refresh_token",
        },
        timeout=20,
    )
    if resp.status_code != 200:
        raise PermissionError(f"Reîmprospătarea tokenului Google Photos a eșuat ({resp.status_code}): {resp.text}")
    payload = resp.json()
    tok["access_token"] = payload["access_token"]
    tok["expires_at"] = time.time() + int(payload.get("expires_in", 3600))
    _save_token(tok)
    return tok["access_token"]


def _auth_headers(token, extra=None):
    hdrs = {"Authorization": f"Bearer {token}"}
    if extra:
        hdrs.update(extra)
    return hdrs


def create_picker_session(api_base=PICKER_API_BASE, http_post=None, token=None):
    post_fn = http_post or requests.post
    tok = token or get_valid_access_token()
    resp = post_fn(f"{api_base}/sessions", headers=_auth_headers(tok, {"Content-Type": "application/json"}), json={}, timeout=20)
    if resp.status_code not in (200, 201):
        raise RuntimeError(f"Eroare Picker create session ({resp.status_code}): {resp.text}")
    data = resp.json()
    return {
        "session_id": data["id"],
        "picker_uri": data["pickerUri"],
        "polling_config": data.get("pollingConfig", {}),
        "expire_time": data.get("expireTime"),
    }


def get_picker_session(session_id, api_base=PICKER_API_BASE, http_get=None, token=None):
    get_fn = http_get or requests.get
    tok = token or get_valid_access_token()
    resp = get_fn(f"{api_base}/sessions/{urllib.parse.quote(session_id)}", headers=_auth_headers(tok), timeout=20)
    if resp.status_code != 200:
        raise RuntimeError(f"Eroare Picker status ({resp.status_code}): {resp.text}")
    return resp.json()


def _safe_filename(name, fallback_ext=".mp4"):
    cleaned = "".join(c for c in os.path.basename(name or "") if c.isalnum() or c in ("-", "_", ".", " ")).strip()
    if not cleaned:
        cleaned = f"gphoto_{uuid.uuid4().hex[:8]}{fallback_ext}"
    return cleaned


def import_picker_session_items(
    session_id,
    project_name="default",
    api_base=PICKER_API_BASE,
    http_get=None,
    token=None,
):
    """Downloads user-selected Picker items into TEMP_CACHE_DIR/<project_name>/ (leaving inputs/ untouched)."""
    _ensure_dirs()
    get_fn = http_get or requests.get
    tok = token or get_valid_access_token()

    safe_proj = "".join(c for c in (project_name or "default") if c.isalnum() or c in ("-", "_")) or "default"
    dest_dir = os.path.join(TEMP_CACHE_DIR, safe_proj)
    os.makedirs(dest_dir, exist_ok=True)

    items = []
    page_token = None
    while True:
        params = {"sessionId": session_id, "pageSize": 100}
        if page_token:
            params["pageToken"] = page_token
        resp = get_fn(f"{api_base}/mediaItems", headers=_auth_headers(tok), params=params, timeout=30)
        if resp.status_code != 200:
            raise RuntimeError(f"Eroare Picker mediaItems ({resp.status_code}): {resp.text}")
        payload = resp.json()
        items.extend(payload.get("mediaItems", []))
        page_token = payload.get("nextPageToken")
        if not page_token:
            break

    downloaded = []
    for item in items:
        mf = item.get("mediaFile") or {}
        base_url = mf.get("baseUrl")
        if not base_url:
            continue
        mime = str(mf.get("mimeType", "")).lower()
        is_video = str(item.get("type", "")).upper() == "VIDEO" or mime.startswith("video/")
        fallback_ext = ".mp4" if is_video else ".jpg"
        fname = _safe_filename(mf.get("filename"), fallback_ext=fallback_ext)
        dl_url = f"{base_url}{'=dv' if is_video else '=d'}"

        out_path = os.path.join(dest_dir, fname)
        if os.path.exists(out_path):
            stem, ext = os.path.splitext(fname)
            out_path = os.path.join(dest_dir, f"{stem}_{uuid.uuid4().hex[:4]}{ext}")

        dl_resp = get_fn(dl_url, headers=_auth_headers(tok), stream=True, timeout=120)
        if dl_resp.status_code != 200:
            raise RuntimeError(f"Descărcarea '{fname}' din Google Photos a eșuat ({dl_resp.status_code}).")
        with open(out_path, "wb") as f:
            for chunk in dl_resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)

        downloaded.append({
            "id": item.get("id"),
            "type": "video" if is_video else "photo",
            "filename": os.path.basename(out_path),
            "path": out_path.replace("\\", "/"),
            "mime_type": mime,
            "size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 2),
        })

    return downloaded


def list_temp_files(project_name=None):
    _ensure_dirs()
    out = []
    for root, _, files in os.walk(TEMP_CACHE_DIR):
        rel_dir = os.path.relpath(root, TEMP_CACHE_DIR)
        if project_name:
            safe_proj = "".join(c for c in project_name if c.isalnum() or c in ("-", "_")) or "default"
            if rel_dir != safe_proj:
                continue
        for fn in sorted(files):
            fp = os.path.join(root, fn)
            out.append({
                "filename": fn,
                "path": fp.replace("\\", "/"),
                "project": "" if rel_dir == "." else rel_dir,
                "size_mb": round(os.path.getsize(fp) / (1024 * 1024), 2),
            })
    return out


def cleanup_temp_files(project_name=None):
    _ensure_dirs()
    removed = 0
    if project_name:
        safe_proj = "".join(c for c in project_name if c.isalnum() or c in ("-", "_")) or "default"
        target = os.path.join(TEMP_CACHE_DIR, safe_proj)
        if os.path.exists(target):
            for _, _, files in os.walk(target):
                removed += len(files)
            shutil.rmtree(target, ignore_errors=True)
    else:
        for entry in os.listdir(TEMP_CACHE_DIR):
            ep = os.path.join(TEMP_CACHE_DIR, entry)
            if os.path.isdir(ep):
                for _, _, files in os.walk(ep):
                    removed += len(files)
                shutil.rmtree(ep, ignore_errors=True)
            else:
                os.remove(ep)
                removed += 1
    return {"removed_count": removed}


def _ensure_export_album(token, album_title="Editorial Studio Exports", api_base=LIBRARY_API_BASE, http_post=None):
    post_fn = http_post or requests.post
    tok = _load_token()
    if tok.get("album_id") and tok.get("album_title") == album_title:
        return tok["album_id"]
    if not album_title:
        return None
    resp = post_fn(
        f"{api_base}/albums",
        headers=_auth_headers(token, {"Content-Type": "application/json"}),
        json={"album": {"title": album_title}},
        timeout=20,
    )
    if resp.status_code == 200:
        album_id = resp.json().get("id")
        if album_id:
            tok["album_id"] = album_id
            tok["album_title"] = album_title
            _save_token(tok)
            return album_id
    return None


def upload_media_to_google_photos(
    file_path,
    description="Exported from Local AI Video Studio",
    album_title="Editorial Studio Exports",
    api_base=LIBRARY_API_BASE,
    http_post=None,
    token=None,
):
    """Two-step upload to Google Photos via photoslibrary.appendonly:
    1) POST /v1/uploads (raw binary -> uploadToken)
    2) POST /v1/mediaItems:batchCreate (attach optional albumId & description)
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Fișierul pentru upload nu există: {file_path}")

    post_fn = http_post or requests.post
    tok = token or get_valid_access_token(http_post=post_fn)
    fname = os.path.basename(file_path)
    guessed_mime, _ = mimetypes.guess_type(fname)
    mime_type = guessed_mime or ("video/mp4" if fname.lower().endswith(".mp4") else "image/jpeg")

    with open(file_path, "rb") as f:
        raw_bytes = f.read()

    # Step 1: Upload raw binary bytes to get uploadToken
    up_headers = _auth_headers(tok, {
        "Content-Type": "application/octet-stream",
        "X-Goog-Upload-Content-Type": mime_type,
        "X-Goog-Upload-Protocol": "raw",
    })
    up_resp = post_fn(f"{api_base}/uploads", headers=up_headers, data=raw_bytes, timeout=300)
    if up_resp.status_code != 200 or not up_resp.text.strip():
        raise RuntimeError(f"Upload raw Google Photos eșuat ({up_resp.status_code}): {up_resp.text}")
    upload_token = up_resp.text.strip()

    # Step 2: Create mediaItem (optionally inside app-created album)
    album_id = _ensure_export_album(tok, album_title=album_title, api_base=api_base, http_post=post_fn)
    body = {
        "newMediaItems": [
            {
                "description": description,
                "simpleMediaItem": {
                    "uploadToken": upload_token,
                    "fileName": fname,
                },
            }
        ]
    }
    if album_id:
        body["albumId"] = album_id

    cr_resp = post_fn(
        f"{api_base}/mediaItems:batchCreate",
        headers=_auth_headers(tok, {"Content-Type": "application/json"}),
        json=body,
        timeout=30,
    )
    if cr_resp.status_code != 200:
        raise RuntimeError(f"Creare element Google Photos eșuată ({cr_resp.status_code}): {cr_resp.text}")

    res_json = cr_resp.json()
    results = res_json.get("newMediaItemResults", [])
    first = results[0] if results else {}
    status_obj = first.get("status", {})
    if status_obj.get("code", 0) not in (0, None):
        raise RuntimeError(f"Google Photos a respins fișierul: {status_obj.get('message', status_obj)}")

    media_item = first.get("mediaItem", {})
    return {
        "status": "ok",
        "filename": fname,
        "album_title": album_title if album_id else None,
        "media_item_id": media_item.get("id"),
        "product_url": media_item.get("productUrl"),
    }
