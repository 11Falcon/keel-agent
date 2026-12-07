"""Module 0x07 — bring your own model: each user picks their model (and key) in a settings page.

    settings page --> UserModels.save(user, {"provider", "model", "base_url", "api_key"})
                         |-- key   --> KeyVault (encrypted on disk)
                         `-- choice -> kept per user
    chat          --> UserModels.gateway_for(user) --> the 0x02 Gateway, built from THAT user's choice

Because every provider speaks our types (0x01), switching model changes ONE dict, not your agent.

Write your code ONLY where it says  # YOUR CODE HERE  (delete the `raise` line below it).
"""
from __future__ import annotations

import ipaddress
import json
import os
import re
import socket
import threading
from urllib.parse import urlsplit

from llm_kit import HttpTransport
from keel.adapters import ADAPTERS
from keel.gateway import Gateway, Provider
from cryptography.fernet import Fernet
# provider kind -> needs an API key?  default server URL
KINDS = {
    "openai": {"needs_key": True, "default_url": "https://api.openai.com"},
    "anthropic": {"needs_key": True, "default_url": "https://api.anthropic.com"},
    "ollama": {"needs_key": False, "default_url": "http://localhost:11434"},
}


class SettingsError(ValueError):
    """Invalid settings. .errors lists EVERY problem so the page can show them all."""

    def __init__(self, errors):
        super().__init__("; ".join(errors))
        self.errors = list(errors)


def resolve(host):
    """Given: DNS. host -> list of IP strings. The checks replace it with a fake one."""
    return [info[4][0] for info in socket.getaddrinfo(host, None)]


# =====================================================================================================
# TASK 1 — reasoning models (Qwen3, DeepSeek-R1) think out loud
#
# split_thinking(text) -> (answer, reasoning)       both .strip()-ed
#   "<think>I should greet.</think>\n\nHello!"   -> ("Hello!", "I should greet.")
#   several <think>...</think> blocks            -> reasoning = their contents joined with "\n"
#   "Hi <think>cut by max_tokens"  (never closed) -> ("Hi", "cut by max_tokens")
#   no tags                                      -> (text.strip(), "")
#   The user sees only the answer.
# =====================================================================================================

def split_thinking(text):
    answer, reasoning = "", ""
    start = text.find("<think>")
    end = 0
    if start < 0:
        return (text.strip(), "")
    if start > 0:
        answer += text[: start].strip() + " "
    while start >= 0:
        end = text.find("</think>", start)
        if end < 0:
            reasoning += text[start + len("<think>"): ]
            return (answer.strip(), reasoning.strip())
        reasoning += text[start + len("<think>"): end].strip() + "\n"
        start = text.find("<think>", start + len("<think>"))
        if start > end:
            answer += text[end + len("</think>"): start].strip() + " "
    answer += text[end + len("</think>"): ].strip()

    return (answer.strip(), reasoning.strip())


# =====================================================================================================
# TASK 2 — the users' keys, encrypted on disk
#
# KeyVault(master_key, path=None)
#   master_key: a Fernet key (from cryptography.fernet import Fernet; Fernet.generate_key()). It comes from an
#               environment variable, NEVER from the vault file.
#   path:       a JSON file holding {"<user>": {"<provider>": "<encrypted token>"}}, or None = memory only.
#               Load it in __init__ if it exists; rewrite it after every put().
#   put(user, provider, api_key)      encrypt with Fernet(master_key).encrypt(...) and store
#   get(user, provider) -> the key (str) or None
#   masked(user, provider) -> "****" + the last 4 characters, or None   (what the page shows: never the key)
# =====================================================================================================

class KeyVault:
    def __init__(self, master_key, path=None):
        self.fernet = Fernet(master_key)
        self.path = path
        if path is not None and os.path.exists(path):
            with open(path, encoding='utf-8') as f:
                self.data = json.load(f)
        else:
            self.data = {}

    def put(self, user, provider, api_key):
        encrypt = self.fernet.encrypt(api_key.encode()).decode()
        u = self.data.get(user)
        if not u:
            self.data[user] = {}
        
        self.data[user][provider] = encrypt
        if self.path is not None:
            with open(self.path, "w", encoding='utf-8') as f:
                json.dump(self.data, f)

    def get(self, user, provider):
        u = self.data.get(user, {}).get(provider)
        if u is None :
            return None
        return self.fernet.decrypt(u.encode()).decode()

    def masked(self, user, provider):
        key = self.get(user, provider)
        if key:
            return "****" + key[-4:]
        else:
            return None

# =====================================================================================================
# TASK 3 — never let a user point your server at your own network (SSRF)
#
# validate_endpoint(url, hosted, resolve=resolve) -> "scheme://host[:port]"  (host lower-case, no trailing "/")
#   raise ValueError when:
#     - the scheme isn't http or https, or there's no host
#     - the URL has a user:password@ part, a path other than "" or "/", or a ?query
#   and when hosted is True (YOUR server makes the call, from inside YOUR network):
#     - the scheme isn't https (the key would travel unencrypted)
#     - the host doesn't resolve, or ANY of resolve(host) is not a public address:
#       ipaddress.ip_address(ip).is_global must be True. This blocks localhost, 10.x, 192.168.x and
#       169.254.169.254 (the cloud "metadata" address that gives out the server's own credentials)
#   hosted False = the app runs on the user's own machine next to their Ollama: only the URL-shape rules apply.
# =====================================================================================================

def validate_endpoint(url, hosted, resolve=resolve):
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()

    if scheme not in ("http", "https"):
        raise ValueError(f"scheme must be http or https, got {scheme !r}")

    host = parts.hostname
    if not host:
        raise ValueError("URL has no host")

    if parts.username is not None or parts.password is not None or "@" in parts.netloc:
        raise ValueError("credentials (user:password@) are not allowed in the URL")

    if parts.path not in ("", "/"):
        raise ValueError(f"path not allowed: {parts.path!r} ")
    if parts.query or "?" in url:
        raise ValueError("query string not allowed")

    port = parts.port

    if hosted:
        if scheme != "https":
            raise ValueError("hosted endpoints must use https")
        try:
            ips = list(resolve(host))
        except Exception as e:
            raise ValueError(f"host {host!r} does not resolve") from e
        if not ips:
            raise ValueError(f"host {host !r} does not resolve")
        for ip in ips:
            try:
                addr = ipaddress.ip_address(ip)
            except ValueError:
                raise ValueError(f"resolver returned an invalid address: {ip!r}")
            if not addr.is_global:
                raise ValueError(f"host {host !r} resolve to non-public address {ip}")

    shown_host = f"[{host}]" if ":" in host else host
    return f"{scheme}://{shown_host}" + (f":{port}" if port is not None else "")

# =====================================================================================================
# TASK 4 — each user's model
#
# UserModels(vault, clock, hosted=False, resolve=resolve, transport_factory=HttpTransport)
#
# save(user, settings) -> view(user)
#   settings: {"provider": "openai"|"anthropic"|"ollama", "model": "...", "base_url": "..." (optional),
#              "api_key": "..." (optional)}
#   collect EVERY problem, then raise SettingsError(errors) once (nothing is saved):
#     - provider not in KINDS                      -> "provider: ..."
#     - model missing or empty                     -> "model: ..."
#     - base_url (default: KINDS[provider]["default_url"]) fails validate_endpoint(url, hosted, resolve) -> "base_url: ..."
#     - the provider needs a key, none is given AND none is in the vault for (user, provider) -> "api_key: ..."
#   when valid: store the key in the vault if one was given, and remember
#               {"provider", "model", "base_url": <the validated url>} for this user.
# view(user) -> {"provider", "model", "base_url", "api_key": vault.masked(user, provider)}, or None
# gateway_for(user) -> (Gateway, "default")
#   providers = {"byom": Provider("byom", ADAPTERS[provider](), vault.get(user, provider))}
#   routes    = {"default": [("byom", model)]}
#   transport = transport_factory({"byom": base_url});  Gateway(providers, routes, transport, clock, max_attempts=2)
#   no settings saved for this user -> raise LookupError("choose a model in the settings first")
# =====================================================================================================

class UserModels:
    def __init__(self, vault, clock, hosted=False, resolve=resolve, transport_factory=HttpTransport):
        self.vault, self.clock, self.hosted, self.resolve = vault, clock, hosted, resolve
        self.transport_factory = transport_factory
        self.choices = {}    # user -> {"provider", "model", "base_url"}

    def save(self, user, settings):
        errors = []

        provider = settings.get("provider", None)
        if provider not in KINDS:
            errors.append(f"provider: Unsupported provider {provider!r}")

        model = settings.get("model") 
        if not model:
            errors.append(f"model: a model name is required")

        api_key = settings.get("api_key") or None
        url = None

        if provider in KINDS:
            base_url = settings.get("base_url", None) or KINDS[provider]["default_url"]
            try:
                url = validate_endpoint(base_url, self.hosted, self.resolve)
            except Exception as e:
                errors.append(f"base_url: {e}")

            needs_key = KINDS[provider].get("needs_key", False)

            if needs_key and not api_key and not self.vault.get(user, provider):
                errors.append("api_key: This provider needs an API key")

        if errors:
            raise SettingsError(errors)

        if api_key:
            self.vault.put(user, provider, api_key)
        self.choices[user] = {
            "provider": provider,
            "model": model,
            "base_url": url,
        }
        return self.view(user)

    def view(self, user):  
        """view(user) -> {"provider", "model", "base_url", "api_key": vault.masked(user, provider)}, or None"""
        info = self.choices.get(user)
        if info is not None:
            return {
                **info,
                "api_key": self.vault.masked(user, info["provider"])
            }
        return None


    def gateway_for(self, user): 
        settings = self.choices.get(user)
        if settings is None:
            raise LookupError("choose a model in the settings first")
        provider = settings.get("provider")
        model = settings.get("model")
        base_url = settings.get("base_url")
        vault = self.vault.get(user, provider)
        providers = {"byom": Provider("byom", ADAPTERS[provider](), vault)}
        routes    = {"default": [("byom", model)]}
        transport = self.transport_factory({"byom": base_url});  
        return (Gateway(providers, routes, transport, self.clock, max_attempts=2), 'default')
