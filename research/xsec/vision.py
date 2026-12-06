"""Read-only inventory of the Binance Vision archive.

The archive keeps monthly files for symbols that no longer trade, so listing it is the
only survivorship-free way to reconstruct which symbols existed at a past timestamp.
Nothing here reads a payload; it lists keys and common prefixes.
"""

import xml.etree.ElementTree as ET
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BUCKET = "https://s3-ap-northeast-1.amazonaws.com/data.binance.vision"
NS = "{http://s3.amazonaws.com/doc/2006-03-01/}"
TIMEOUT = (5, 60)


def session():
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        status=5,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        raise_on_status=False,
    )
    http = requests.Session()
    http.mount("https://", HTTPAdapter(max_retries=retry, pool_maxsize=32))
    return http


def _pages(prefix, delimiter, http):
    marker = ""
    while True:
        url = f"{BUCKET}?prefix={quote(prefix)}&max-keys=1000"
        if delimiter:
            url += f"&delimiter={quote(delimiter)}"
        if marker:
            url += f"&marker={quote(marker)}"
        response = http.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        root = ET.fromstring(response.content)
        yield root
        if root.findtext(f"{NS}IsTruncated") != "true":
            return
        marker = root.findtext(f"{NS}NextMarker") or ""
        if not marker:
            keys = [e.text for e in root.iter(f"{NS}Key")]
            if not keys:
                return
            marker = keys[-1]


def list_prefixes(prefix, http=None):
    """Immediate child prefixes, e.g. every symbol directory under a klines path."""
    http = http or session()
    out = []
    for root in _pages(prefix, "/", http):
        for node in root.iter(f"{NS}CommonPrefixes"):
            child = node.findtext(f"{NS}Prefix")
            out.append(child[len(prefix) :].rstrip("/"))
    return out


def list_files(prefix, http=None):
    """Object keys under a prefix, excluding the .CHECKSUM companions."""
    http = http or session()
    out = []
    for root in _pages(prefix, "", http):
        for node in root.iter(f"{NS}Contents"):
            key = node.findtext(f"{NS}Key")
            if key.endswith(".CHECKSUM") or key.endswith("/"):
                continue
            out.append(dict(key=key, size=int(node.findtext(f"{NS}Size"))))
    return out
