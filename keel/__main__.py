"""Run the final service (module 0x09):  python -m keel

Environment variables:
  KEEL_MASTER_KEY  a Fernet key that encrypts users' API keys. Make one:
                   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
  KEEL_USERS       who may log in: "apikey:user:tenant,apikey:user:tenant"   e.g. "my-secret-key:alice:acme"
  KEEL_VAULT       where the encrypted keys are stored (default keel-vault.json)
  KEEL_HOSTED      "1" if the app runs on a shared server (strict URL rules), else it runs next to your Ollama
  PORT             default 8080
"""
import os
import threading

import platform_kit as P
from course_kit import RealClock
from keel.api import KeyStore, RateLimiter, hash_key
from keel.byom import KeyVault, UserModels
from keel.observability import Metrics
from keel.rag import Index
from keel.service import Assistant, Service


def main():
    users = [u.split(":") for u in os.environ["KEEL_USERS"].split(",") if u]
    clock = RealClock()
    models = UserModels(KeyVault(os.environ["KEEL_MASTER_KEY"], os.environ.get("KEEL_VAULT", "keel-vault.json")),
                        clock, hosted=os.environ.get("KEEL_HOSTED") == "1")
    assistant = Assistant(models, Index(P.DOCS), P.Backends(), {user: tenant for _, user, tenant in users})
    service = Service(assistant, models, KeyStore({hash_key(k): user for k, user, _ in users}),
                      RateLimiter(1.0, 10, clock), Metrics())
    print("keel on", service.serve("0.0.0.0", int(os.environ.get("PORT", "8080"))), flush=True)
    threading.Event().wait()


main()
