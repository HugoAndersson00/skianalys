"""Opt-in Windows Credential Manager storage; never fall back to plaintext."""

from __future__ import annotations

SERVICE = "Skianalys OpenAI"
ACCOUNT = "api-key"


def _vault():
    from keyring.backends.Windows import WinVaultKeyring

    return WinVaultKeyring()


def load_key() -> str:
    return _vault().get_password(SERVICE, ACCOUNT) or ""


def save_key(value: str) -> None:
    if value:
        _vault().set_password(SERVICE, ACCOUNT, value)
    else:
        vault = _vault()
        if vault.get_password(SERVICE, ACCOUNT):
            vault.delete_password(SERVICE, ACCOUNT)
