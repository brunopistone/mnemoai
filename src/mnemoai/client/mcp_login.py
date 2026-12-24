"""Explicit loopback browser login using the MCP SDK's authorization-code flow."""

import asyncio
import hashlib
import json
import time
import webbrowser
from contextlib import asynccontextmanager
from urllib.parse import parse_qs, urlsplit

from mcp.client.auth import OAuthClientProvider
from mcp.shared.auth import OAuthClientInformationFull, OAuthClientMetadata, OAuthToken
from pydantic import AnyUrl

from mnemoai.utils.atomic_write import atomic_write_json
from mnemoai.utils.paths import profile_dir


class StoredOAuth:
    def __init__(self, remote):
        import os

        self.issuer = remote.issuer
        client_id = os.environ[remote.client_id_env] if remote.client_id_env else ""
        identity = [
            remote.url,
            remote.issuer,
            remote.scopes,
            client_id,
            remote.redirect_port,
        ]
        digest = hashlib.sha256(json.dumps(identity).encode()).hexdigest()
        self.directory = profile_dir() / "mcp-auth" / digest
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.client_id = client_id
        self.redirect = f"http://127.0.0.1:{remote.redirect_port}/callback"

    def read(self, name):
        try:
            return json.loads((self.directory / name).read_text())
        except FileNotFoundError:
            return None

    async def get_tokens(self):
        record = self.read("tokens.json")
        if record:
            fields = record["tokens"]
            if fields.get("expires_in") is not None:
                fields["expires_in"] = max(
                    0, int(fields["expires_in"] - (time.time() - record["saved"]))
                )
            return OAuthToken.model_validate(fields)
        return None

    async def set_tokens(self, tokens: OAuthToken) -> None:
        atomic_write_json(
            str(self.directory / "tokens.json"),
            {"tokens": tokens.model_dump(mode="json"), "saved": time.time()},
        )

    async def get_client_info(self):
        stored = self.read("client.json")
        if stored:
            return OAuthClientInformationFull.model_validate(stored)
        if self.client_id:
            return OAuthClientInformationFull(
                client_id=self.client_id,
                redirect_uris=[AnyUrl(self.redirect)],
                token_endpoint_auth_method="none",
                issuer=self.issuer,
            )
        return None

    async def set_client_info(self, client_info: OAuthClientInformationFull) -> None:
        atomic_write_json(
            str(self.directory / "client.json"), client_info.model_dump(mode="json")
        )


@asynccontextmanager
async def browser_auth(remote, interactive):
    storage = StoredOAuth(remote)
    callback = asyncio.get_running_loop().create_future()
    listener: asyncio.AbstractServer | None = None
    expected_state = None

    async def accept(reader, writer):
        try:
            request = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            method, path, _ = request.split(b"\r\n", 1)[0].decode("ascii").split(" ", 2)
            parts = urlsplit(path)
            args = parse_qs(parts.query)
            valid = (
                method == "GET"
                and parts.path == "/callback"
                and expected_state
                and args.get("state") == [expected_state]
                and not callback.done()
            )
            if valid and len(args.get("code", [])) == 1:
                callback.set_result((args["code"][0], expected_state))
                body = b"Sign-in received. Return to MnemoAI."
            elif valid and "error" in args:
                callback.set_result((None, expected_state))
                body = b"Sign-in declined."
            else:
                body = b"Invalid sign-in callback."
            writer.write(
                b"HTTP/1.1 200 OK\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n"
                + body
            )
            await writer.drain()
        except (
            ValueError,
            OSError,
            asyncio.IncompleteReadError,
            asyncio.LimitOverrunError,
            TimeoutError,
        ):
            pass
        finally:
            writer.close()

    async def redirect(url):
        nonlocal listener, expected_state
        if not interactive:
            raise PermissionError("Sign-in required. Use /mcp login SERVER.")
        parts = urlsplit(url)
        issuer = urlsplit(remote.issuer)
        if (parts.scheme, parts.netloc) != (issuer.scheme, issuer.netloc):
            raise ValueError(
                "Authorization page is outside the configured issuer origin"
            )
        states = parse_qs(parts.query).get("state", [])
        if len(states) != 1 or not states[0]:
            raise ValueError("Authorization request has no state")
        expected_state = states[0]
        listener = await asyncio.start_server(
            accept, "127.0.0.1", remote.redirect_port, limit=8192
        )
        if not await asyncio.to_thread(webbrowser.open, url):
            raise RuntimeError("Could not open the sign-in page in a browser")

    async def result():
        code, state = await asyncio.wait_for(callback, 180)
        if not code:
            raise PermissionError("Sign-in declined")
        return code, state

    class PinnedIssuer(OAuthClientProvider):
        def _expected_issuer(self):
            return remote.issuer

        def _select_authorization_server(self, advertised):
            from mcp.client.auth.utils import issuers_match

            if not any(
                issuers_match(str(value), remote.issuer) for value in advertised
            ):
                raise ValueError(
                    "MCP server did not advertise the configured OAuth issuer"
                )
            return remote.issuer

    async def close_listener():
        if listener is not None:
            listener.close()
            await listener.wait_closed()

    try:
        yield PinnedIssuer(
            remote.url,
            OAuthClientMetadata(
                client_name="MnemoAI",
                redirect_uris=[AnyUrl(storage.redirect)],
                scope=remote.scopes or None,
                token_endpoint_auth_method="none",
            ),
            storage,
            redirect,
            result,
        )
    finally:
        await close_listener()
