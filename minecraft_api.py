"""Minecraft account login + skin upload (official APIs).

Flow: Microsoft device-code OAuth -> Xbox Live token -> XSTS token ->
Minecraft services token -> profile check -> skin upload
(POST https://api.minecraftservices.com/minecraft/profile/skins?model=classic)

Requires a Java Edition account that owns Minecraft (license). Works for
both the modern 64x64 layout and classic model; our skins are 64x64 classic.
"""
import json
import time
import urllib.error
import urllib.parse
import urllib.request

CLIENT_ID = "00000000402b5328"  # Xbox Live / Minecraft launcher public client id
SCOPE = "XboxLive.signin offline_access"

UA = {"User-Agent": "MinecraftSkinAI/1.0"}


def _req(method, url, data=None, headers=None, timeout=30):
    body = None
    hdrs = dict(UA)
    if headers:
        hdrs.update(headers)
    if data is not None:
        if isinstance(data, dict):
            body = urllib.parse.urlencode(data).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/x-www-form-urlencoded")
        elif isinstance(data, (bytes, bytearray)):
            body = bytes(data)
        else:
            body = str(data).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
            return resp.status, text
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")


def start_device_login():
    """Returns the Microsoft device-login page URL to open in a browser."""
    status, text = _req("POST", "https://login.microsoftonline.com/consumers/oauth2/v2.0/devicecode",
                        data={"client_id": CLIENT_ID, "scope": SCOPE})
    if status != 200:
        raise RuntimeError("Microsoft не выдал код входа (HTTP %s): %s" % (status, text[:200]))
    data = json.loads(text)
    # stash for wait_for_token
    start_device_login._pending = data
    return data.get("verification_uri", "https://www.microsoft.com/link")


def wait_for_token(timeout_s=600):
    data = getattr(start_device_login, "_pending", None)
    if not data:
        raise RuntimeError("Сначала вызови start_device_login")
    device_code = data["device_code"]
    interval = int(data.get("interval", 5))
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        status, text = _req(
            "POST",
            "https://login.microsoftonline.com/consumers/oauth2/v2.0/token",
            data={
                "grant_type": "urn:ietf:params:oauth:grant-type:device_code",
                "client_id": CLIENT_ID,
                "device_code": device_code,
            },
        )
        if status == 200:
            tok = json.loads(text)
            return _microsoft_to_minecraft(tok["access_token"])
        try:
            err = json.loads(text)
        except Exception:
            err = {}
        code = err.get("error", "")
        if code in ("authorization_pending", "slow_down"):
            time.sleep(interval + (1 if code == "slow_down" else 0))
            continue
        if code == "expired_token":
            raise RuntimeError("Код входа истёк. Нажми «Войти в Microsoft» ещё раз.")
        if code == "authorization_declined":
            raise RuntimeError("Вход отменён пользователем.")
        raise RuntimeError("Ошибка входа Microsoft (%s): %s" % (code, text[:200]))
    raise RuntimeError("Время ожидания входа истекло. Попробуй ещё раз.")


def _microsoft_to_minecraft(ms_access_token):
    # 1) Xbox Live
    status, text = _req(
        "POST",
        "https://user.auth.xboxlive.com/user/authenticate",
        data=json.dumps({
            "Properties": {
                "AuthMethod": "RPS",
                "SiteName": "user.auth.xboxlive.com",
                "RpsTicket": "d=%s" % ms_access_token,
            },
            "RelyingParty": "http://auth.xboxlive.com",
            "TokenType": "JWT",
        }),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    if status != 200:
        raise RuntimeError("Xbox Live отклонил вход (HTTP %s): %s" % (status, text[:300]))
    xbl = json.loads(text)
    xbl_token = xbl["Token"]
    uhash = xbl["DisplayClaims"]["xui"][0]["uhs"]

    # 2) XSTS
    status, text = _req(
        "POST",
        "https://xsts.auth.xboxlive.com/xsts/authorize",
        data=json.dumps({
            "Properties": {"SandboxId": "RETAIL", "UserTokens": [xbl_token]},
            "RelyingParty": "rp://api.minecraftservices.com/",
            "TokenType": "JWT",
        }),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    if status != 200:
        raise RuntimeError("XSTS отклонил вход (HTTP %s): %s" % (status, text[:300]))
    xsts = json.loads(text)["Token"]

    # 3) Minecraft services
    status, text = _req(
        "POST",
        "https://api.minecraftservices.com/authentication/login_with_xbox",
        data=json.dumps({"identityToken": "XBL3.0 x=%s;%s" % (uhash, xsts)}),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
    )
    if status != 200:
        raise RuntimeError("Minecraft отклонил вход (HTTP %s): %s" % (status, text[:300]))
    return json.loads(text)["access_token"]


def get_profile_name(mc_token):
    status, text = _req(
        "GET",
        "https://api.minecraftservices.com/minecraft/profile",
        headers={"Authorization": "Bearer %s" % mc_token},
    )
    if status != 200:
        raise RuntimeError("Аккаунт без Minecraft-профиля или нет лицензии Java (HTTP %s): %s" % (status, text[:200]))
    return json.loads(text).get("name", "?")


def upload_skin(mc_token, png_path, model="classic"):
    with open(png_path, "rb") as fh:
        data = fh.read()
    boundary = "----MinecraftSkinAIFormBoundary7MA4YWxkTrZu0gW"
    body = (
        ("--" + boundary + "\r\n"
         'Content-Disposition: form-data; name="file"; filename="skin.png"\r\n'
         "Content-Type: image/png\r\n\r\n").encode("utf-8")
        + data
        + ("\r\n--" + boundary + "--\r\n").encode("utf-8")
    )
    status, text = _req(
        "POST",
        "https://api.minecraftservices.com/minecraft/profile/skins?model=%s" % model,
        data=body,
        headers={
            "Authorization": "Bearer %s" % mc_token,
            "Content-Type": "multipart/form-data; boundary=%s" % boundary,
        },
    )
    if status not in (200, 204):
        raise RuntimeError("Minecraft отклонил скин (HTTP %s): %s" % (status, text[:300]))
    return True
