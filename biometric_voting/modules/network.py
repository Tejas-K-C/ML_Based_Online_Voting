"""Local-network discovery and optional Cloudflare tunnel management."""

from __future__ import annotations

import os
import re
import socket
import subprocess
import threading
from typing import List, Optional

_TUNNEL_URL_RE = re.compile(r"(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
_IPV4_RE = re.compile(r"IPv4 Address[ .]+:\s*([\d\.]+)")

_public_tunnel_url: Optional[str] = None
_tunnel_lock = threading.Lock()


def get_all_ipv4_addresses() -> List[str]:
    """Returns physical IPv4 addresses, excluding virtual/disconnected adapters."""
    addresses: List[str] = []
    try:
        output = subprocess.check_output("ipconfig", text=True)
        for block in output.split("\n\n"):
            if any(
                marker in block
                for marker in ("VMware", "VirtualBox", "vEthernet", "disconnected")
            ):
                continue
            match = _IPV4_RE.search(block)
            if match and not match.group(1).startswith("127."):
                addresses.append(match.group(1).strip())
    except Exception:
        pass
    return addresses


def get_local_ip() -> str:
    """Returns the machine's preferred LAN IP address."""
    addresses = get_all_ipv4_addresses()
    if addresses:
        return addresses[0]

    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.connect(("8.8.8.8", 80))
        address = sock.getsockname()[0]
        sock.close()
        return address
    except Exception:
        return "127.0.0.1"


def get_public_tunnel_url() -> Optional[str]:
    return _public_tunnel_url


def _set_public_tunnel_url(url: str) -> None:
    global _public_tunnel_url
    with _tunnel_lock:
        _public_tunnel_url = url


def start_cloudflared_tunnel(port: int = 5000) -> None:
    """Starts a Cloudflare quick tunnel if ``cloudflared.exe`` is present."""
    executable = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "cloudflared.exe")
    executable = os.path.abspath(executable)
    if not os.path.exists(executable):
        return

    try:
        process = subprocess.Popen(
            [executable, "tunnel", "--url", f"http://127.0.0.1:{port}"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        for line in iter(process.stdout.readline, ""):
            match = _TUNNEL_URL_RE.search(line)
            if match and "api.trycloudflare.com" not in match.group(1):
                _set_public_tunnel_url(match.group(1))
                print(
                    "\n" + "=" * 60
                    + "\n>>> MOBILE FINGERPRINT PUBLIC HTTPS URL:\n>>> "
                    + match.group(1)
                    + "\n" + "=" * 60 + "\n"
                )
                break
    except Exception as error:
        print(f"[TUNNEL WARN] {error}")


def start_tunnel_in_background(port: int = 5000) -> None:
    threading.Thread(
        target=start_cloudflared_tunnel, args=(port,), daemon=True
    ).start()
