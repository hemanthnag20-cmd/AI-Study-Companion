"""Passwords (PBKDF2) and signed expiring tokens, using only the standard library."""
import base64
import hashlib
import hmac
import json
import os
import time

from . import config


def hash_password(password, salt=None):
    salt = salt or os.urandom(16).hex()
    h = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()
    return f"{salt}${h}"


def verify_password(password, stored):
    salt, h = stored.split("$")
    return hmac.compare_digest(hash_password(password, salt).split("$")[1], h)


def _secret():
    if config.SECRET_KEY:
        return config.SECRET_KEY.encode()
    path = os.path.join(config.DATA_DIR, "secret.key")
    os.makedirs(config.DATA_DIR, exist_ok=True)
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(os.urandom(32).hex())
    return open(path).read().encode()


def _b64(b):
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def _sign(payload, secret):
    return _b64(hmac.new(secret, payload.encode(), hashlib.sha256).digest())


def make_token(user_id, role, ttl=7 * 86400, now=None, secret=None):
    secret = secret or _secret()
    exp = (now if now is not None else time.time()) + ttl
    payload = _b64(json.dumps({"uid": user_id, "role": role, "exp": exp}).encode())
    return payload + "." + _sign(payload, secret)


def read_token(token, now=None, secret=None):
    try:
        secret = secret or _secret()
        payload, sig = token.split(".")
        if not hmac.compare_digest(sig, _sign(payload, secret)):
            return None
        data = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if data["exp"] < (now if now is not None else time.time()):
            return None
        return data
    except Exception:
        return None
