"""Dhan credentials, sandbox/live mode selection, and access-token lifecycle.

Dhan access tokens are JWTs valid for 24 hours. This module reads the token from
the environment, decodes its ``exp`` claim to know when it dies, and renews it
via Dhan's RenewToken endpoint before it does.

Two facts worth knowing before you change anything here:

1. **Sandbox and live are different hosts.** Sandbox is ``sandbox.dhan.co``;
   ``api.dhan.co`` is the real exchange. Pointing "sandbox mode" at api.dhan.co
   would route simulated orders to the live market. The mode flag picks the host.

2. **RenewToken only works for live, web-generated tokens.** It lives on
   ``api.dhan.co`` (there is no sandbox equivalent), it only renews tokens that
   are still active, and it rejects tokens minted by the OAuth/partner flow.
   Sandbox tokens therefore cannot be auto-renewed — on expiry you must mint a
   new one at developer.dhanhq.co. We detect and warn rather than pretend.
"""

from __future__ import annotations

import base64
import binascii
import json
import logging
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

from dotenv import load_dotenv

from config.settings import ROOT_DIR

logger = logging.getLogger(__name__)

load_dotenv()

ENV_PATH: Final[Path] = ROOT_DIR / ".env"

#: Mock environment. Orders are simulated, never routed to the exchange.
SANDBOX_BASE_URL: Final[str] = "https://sandbox.dhan.co/v2"
#: Real money. Orders placed here hit the live market.
LIVE_BASE_URL: Final[str] = "https://api.dhan.co/v2"

#: RenewToken is only hosted on the live API host, for live web-generated tokens.
RENEW_TOKEN_URL: Final[str] = f"{LIVE_BASE_URL}/RenewToken"

#: Refresh once the token has less than this long to live.
REFRESH_BUFFER: Final[timedelta] = timedelta(hours=2)

MODE_SANDBOX: Final[str] = "sandbox"
MODE_LIVE: Final[str] = "live"


class DhanConfigError(Exception):
    """Raised when Dhan configuration is missing, malformed, or unusable."""


class TokenExpiredError(DhanConfigError):
    """Raised when the access token has expired and cannot be renewed automatically."""


def _decode_jwt_payload(token: str) -> dict[str, Any]:
    """Decode a JWT's payload without verifying its signature.

    We only need the ``exp`` claim to schedule renewal. Dhan verifies the
    signature server-side; we are not making a trust decision here.

    Args:
        token: The raw JWT string.

    Returns:
        The decoded payload as a dict.

    Raises:
        DhanConfigError: If the token is not a decodable JWT.
    """
    parts = token.split(".")
    if len(parts) != 3:
        raise DhanConfigError("Access token is not a JWT (expected 3 dot-separated parts).")

    payload = parts[1]
    payload += "=" * (-len(payload) % 4)  # restore base64 padding
    try:
        return json.loads(base64.urlsafe_b64decode(payload))
    except (binascii.Error, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise DhanConfigError(f"Could not decode access token payload: {exc}") from exc


@dataclass
class DhanConfig:
    """Resolved Dhan credentials and connection settings for one mode.

    Attributes:
        mode: Either ``"sandbox"`` or ``"live"``.
        client_id: The Dhan client ID for this mode.
        access_token: The JWT access token for this mode.
        base_url: The API host this mode talks to.
    """

    mode: str
    client_id: str
    access_token: str
    base_url: str

    _lock: threading.Lock = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    # --- Mode ----------------------------------------------------------------

    @property
    def is_sandbox(self) -> bool:
        """True when this config points at the mock sandbox environment."""
        return self.mode == MODE_SANDBOX

    # --- Token lifecycle -----------------------------------------------------

    @property
    def token_expiry(self) -> datetime:
        """The token's expiry as a timezone-aware UTC datetime.

        Raises:
            DhanConfigError: If the token has no usable ``exp`` claim.
        """
        payload = _decode_jwt_payload(self.access_token)
        exp = payload.get("exp")
        if not isinstance(exp, (int, float)):
            raise DhanConfigError("Access token has no numeric 'exp' claim.")
        return datetime.fromtimestamp(exp, tz=timezone.utc)

    @property
    def time_to_expiry(self) -> timedelta:
        """How long until the token expires (negative if already expired)."""
        return self.token_expiry - datetime.now(timezone.utc)

    @property
    def is_expired(self) -> bool:
        """True if the access token has already expired."""
        return self.time_to_expiry <= timedelta(0)

    def needs_refresh(self, buffer: timedelta = REFRESH_BUFFER) -> bool:
        """True if the token expires within ``buffer`` and should be renewed."""
        return self.time_to_expiry <= buffer

    def can_auto_refresh(self) -> bool:
        """True if this token is eligible for Dhan's RenewToken endpoint.

        Only live tokens generated from Dhan Web qualify. Sandbox tokens and
        OAuth/partner-issued tokens must be regenerated by hand.
        """
        if self.is_sandbox:
            return False
        try:
            payload = _decode_jwt_payload(self.access_token)
        except DhanConfigError:
            return False
        return payload.get("tokenConsumerType") == "SELF"

    def refresh_token(self, persist: bool = True) -> str:
        """Renew the access token via Dhan's RenewToken endpoint.

        Every attempt is logged, successful or not.

        Args:
            persist: Write the new token back to .env so it survives a restart.

        Returns:
            The new access token.

        Raises:
            TokenExpiredError: If the token is already expired (unrenewable) or
                this token type cannot be auto-renewed.
            DhanConfigError: If Dhan rejects the renewal.
        """
        with self._lock:
            logger.info(
                "Token refresh attempt | mode=%s | client=%s | expires=%s (in %s)",
                self.mode,
                self.client_id,
                self.token_expiry.isoformat(),
                self.time_to_expiry,
            )

            if not self.can_auto_refresh():
                reason = (
                    "sandbox tokens cannot be renewed via RenewToken; regenerate at "
                    "developer.dhanhq.co"
                    if self.is_sandbox
                    else "only tokens generated from Dhan Web (tokenConsumerType=SELF) are renewable"
                )
                logger.error("Token refresh unavailable | mode=%s | %s", self.mode, reason)
                raise TokenExpiredError(f"Cannot auto-refresh this token: {reason}")

            if self.is_expired:
                logger.error(
                    "Token refresh aborted | token already expired at %s | "
                    "RenewToken only renews active tokens",
                    self.token_expiry.isoformat(),
                )
                raise TokenExpiredError(
                    "Access token has already expired. RenewToken only renews active "
                    "tokens — generate a new one at web.dhan.co > My Profile > DhanHQ APIs."
                )

            # Imported lazily so that merely importing this module does not require
            # the SDK (tests and the cost model have no need for it).
            from dhanhq import DhanContext

            try:
                context = DhanContext(client_id=self.client_id, access_token=self.access_token)
                response = context.dhan_login.renew_token(self.access_token)
            except Exception as exc:
                logger.exception("Token refresh failed | mode=%s | error=%s", self.mode, exc)
                raise DhanConfigError(f"RenewToken request failed: {exc}") from exc

            new_token = _extract_token(response)
            if not new_token:
                logger.error("Token refresh rejected | response=%s", response)
                raise DhanConfigError(f"RenewToken returned no access token: {response}")

            self.access_token = new_token
            logger.info(
                "Token refresh succeeded | mode=%s | new expiry=%s",
                self.mode,
                self.token_expiry.isoformat(),
            )

            if persist:
                self._persist_token(new_token)
            return new_token

    def ensure_fresh_token(self, buffer: timedelta = REFRESH_BUFFER) -> str:
        """Refresh the token if it is close to expiry, then return it.

        Never raises when the token is still healthy. If the token is near expiry
        but cannot be auto-renewed, logs a warning and returns the current token
        so callers can keep working until it actually dies.

        Args:
            buffer: Refresh when less than this much life remains.

        Returns:
            A token that is valid now (though possibly close to expiry).

        Raises:
            TokenExpiredError: If the token is already expired and unrenewable.
        """
        if not self.needs_refresh(buffer):
            return self.access_token

        if not self.can_auto_refresh():
            if self.is_expired:
                raise TokenExpiredError(
                    f"{self.mode} access token expired at {self.token_expiry.isoformat()} "
                    "and cannot be auto-renewed. Generate a new one and update .env."
                )
            logger.warning(
                "Access token expires in %s and cannot be auto-renewed (mode=%s). "
                "Generate a new token before it lapses.",
                self.time_to_expiry,
                self.mode,
            )
            return self.access_token

        return self.refresh_token()

    def _persist_token(self, token: str) -> None:
        """Rewrite the token's line in .env, leaving the rest of the file intact."""
        var = "DHAN_SANDBOX_TOKEN" if self.is_sandbox else "DHAN_API_SECRET"
        if not ENV_PATH.exists():
            logger.warning("No .env at %s; new token not persisted.", ENV_PATH)
            return

        original = ENV_PATH.read_text(encoding="utf-8")
        updated, count = re.subn(
            rf"^{var}=.*$", f"{var}={token}", original, count=1, flags=re.MULTILINE
        )
        if count == 0:
            logger.warning("%s not found in .env; new token not persisted.", var)
            return

        ENV_PATH.write_text(updated, encoding="utf-8")
        os.environ[var] = token
        logger.info("Persisted refreshed token to .env (%s).", var)

    # --- Client construction -------------------------------------------------

    def build_context(self) -> Any:
        """Build an authenticated DhanContext pointed at this mode's host.

        The dhanhq SDK hardcodes the live host, so for sandbox we retarget the
        HTTP layer's base_url on the instance.

        Returns:
            dhanhq.DhanContext: Ready to hand to ``dhanhq(context)``.
        """
        from dhanhq import DhanContext

        token = self.ensure_fresh_token()
        context = DhanContext(client_id=self.client_id, access_token=token)

        if self.base_url != LIVE_BASE_URL:
            context.dhan_http.base_url = self.base_url
            logger.info("Dhan client retargeted to %s (mode=%s).", self.base_url, self.mode)
        else:
            logger.warning(
                "Dhan client is pointed at the LIVE API (%s). Orders placed here are real.",
                self.base_url,
            )
        return context


def _extract_token(response: Any) -> str | None:
    """Pull the access token out of a RenewToken response, whatever it's called."""
    if not isinstance(response, dict):
        return None
    for container in (response, response.get("data") if isinstance(response.get("data"), dict) else {}):
        for key in ("accessToken", "access_token", "token"):
            value = container.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def load_dhan_config(mode: str | None = None) -> DhanConfig:
    """Build a :class:`DhanConfig` from the environment.

    Args:
        mode: ``"sandbox"`` or ``"live"``. Defaults to ``$DHAN_MODE``, which
            itself defaults to ``"sandbox"`` — you must opt in to live.

    Returns:
        The resolved configuration.

    Raises:
        DhanConfigError: If the mode is unknown or its credentials are missing.
    """
    load_dotenv(override=False)
    mode = (mode or os.getenv("DHAN_MODE") or MODE_SANDBOX).strip().lower()

    if mode not in (MODE_SANDBOX, MODE_LIVE):
        raise DhanConfigError(f"Unknown DHAN_MODE '{mode}'. Use '{MODE_SANDBOX}' or '{MODE_LIVE}'.")

    if mode == MODE_SANDBOX:
        client_id = os.getenv("DHAN_SANDBOX_CLIENT_ID")
        token = os.getenv("DHAN_SANDBOX_TOKEN")
        missing = "DHAN_SANDBOX_CLIENT_ID / DHAN_SANDBOX_TOKEN"
        base_url = SANDBOX_BASE_URL
    else:
        client_id = os.getenv("DHAN_CLIENT_ID") or os.getenv("DHAN_API_KEY")
        token = os.getenv("DHAN_API_SECRET")
        missing = "DHAN_CLIENT_ID / DHAN_API_SECRET"
        base_url = LIVE_BASE_URL

    if not client_id or not token:
        raise DhanConfigError(f"Missing {missing} in .env for mode '{mode}'.")

    config = DhanConfig(mode=mode, client_id=client_id, access_token=token, base_url=base_url)

    try:
        logger.info(
            "Loaded Dhan config | mode=%s | host=%s | token expires %s (in %s)",
            config.mode,
            config.base_url,
            config.token_expiry.isoformat(),
            config.time_to_expiry,
        )
    except DhanConfigError as exc:
        logger.warning("Loaded Dhan config (mode=%s) but token is unreadable: %s", config.mode, exc)

    return config
