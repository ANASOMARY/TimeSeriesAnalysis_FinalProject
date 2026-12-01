"""Which country an IP address belongs to, from a table kept on this server.

Nothing about a visitor is sent anywhere. About once a month the server downloads a public table
of address ranges (DB-IP's free "IP to Country Lite", licensed CC BY 4.0, https://db-ip.com) and
answers every question from its own copy. Without the table the rest of the app works as before;
the country is simply left blank.

A country found this way is where the address is registered and normally used. A VPN, a company
network or mobile roaming can put a person somewhere else, so it is a clue, not proof.
"""
from __future__ import annotations

import csv
import gzip
import ipaddress
import json
import logging
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from pathlib import Path

from flask import current_app, has_app_context

log = logging.getLogger("chaptervault.geo")

CREDIT = ("IP Geolocation by DB-IP", "https://db-ip.com")
MAX_DOWNLOAD = 64 * 1024 * 1024      # the real file is under 5 MB; anything far larger is not it
MIN_RANGES = 100_000                  # the real table has several hundred thousand ranges
CHECK_EVERY = 12 * 3600               # seconds between looks for a newer table

NAMES = {
    "AD": "Andorra", "AE": "United Arab Emirates", "AF": "Afghanistan", "AG": "Antigua and Barbuda", "AI": "Anguilla",
    "AL": "Albania", "AM": "Armenia", "AO": "Angola", "AQ": "Antarctica", "AR": "Argentina", "AS": "American Samoa",
    "AT": "Austria", "AU": "Australia", "AW": "Aruba", "AX": "Åland Islands", "AZ": "Azerbaijan",
    "BA": "Bosnia and Herzegovina", "BB": "Barbados", "BD": "Bangladesh", "BE": "Belgium", "BF": "Burkina Faso",
    "BG": "Bulgaria", "BH": "Bahrain", "BI": "Burundi", "BJ": "Benin", "BL": "Saint Barthélemy", "BM": "Bermuda",
    "BN": "Brunei", "BO": "Bolivia", "BQ": "Caribbean Netherlands", "BR": "Brazil", "BS": "Bahamas", "BT": "Bhutan",
    "BV": "Bouvet Island", "BW": "Botswana", "BY": "Belarus", "BZ": "Belize", "CA": "Canada", "CC": "Cocos (Keeling) Islands",
    "CD": "DR Congo", "CF": "Central African Republic", "CG": "Republic of the Congo", "CH": "Switzerland",
    "CI": "Côte d'Ivoire", "CK": "Cook Islands", "CL": "Chile", "CM": "Cameroon", "CN": "China", "CO": "Colombia",
    "CR": "Costa Rica", "CU": "Cuba", "CV": "Cape Verde", "CW": "Curaçao", "CX": "Christmas Island", "CY": "Cyprus",
    "CZ": "Czechia", "DE": "Germany", "DJ": "Djibouti", "DK": "Denmark", "DM": "Dominica", "DO": "Dominican Republic",
    "DZ": "Algeria", "EC": "Ecuador", "EE": "Estonia", "EG": "Egypt", "EH": "Western Sahara", "ER": "Eritrea",
    "ES": "Spain", "ET": "Ethiopia", "FI": "Finland", "FJ": "Fiji", "FK": "Falkland Islands", "FM": "Micronesia",
    "FO": "Faroe Islands", "FR": "France", "GA": "Gabon", "GB": "United Kingdom", "GD": "Grenada", "GE": "Georgia",
    "GF": "French Guiana", "GG": "Guernsey", "GH": "Ghana", "GI": "Gibraltar", "GL": "Greenland", "GM": "Gambia",
    "GN": "Guinea", "GP": "Guadeloupe", "GQ": "Equatorial Guinea", "GR": "Greece",
    "GS": "South Georgia and the South Sandwich Islands", "GT": "Guatemala", "GU": "Guam", "GW": "Guinea-Bissau",
    "GY": "Guyana", "HK": "Hong Kong", "HM": "Heard Island and McDonald Islands", "HN": "Honduras", "HR": "Croatia",
    "HT": "Haiti", "HU": "Hungary", "ID": "Indonesia", "IE": "Ireland", "IL": "Israel", "IM": "Isle of Man", "IN": "India",
    "IO": "British Indian Ocean Territory", "IQ": "Iraq", "IR": "Iran", "IS": "Iceland", "IT": "Italy", "JE": "Jersey",
    "JM": "Jamaica", "JO": "Jordan", "JP": "Japan", "KE": "Kenya", "KG": "Kyrgyzstan", "KH": "Cambodia", "KI": "Kiribati",
    "KM": "Comoros", "KN": "Saint Kitts and Nevis", "KP": "North Korea", "KR": "South Korea", "KW": "Kuwait",
    "KY": "Cayman Islands", "KZ": "Kazakhstan", "LA": "Laos", "LB": "Lebanon", "LC": "Saint Lucia", "LI": "Liechtenstein",
    "LK": "Sri Lanka", "LR": "Liberia", "LS": "Lesotho", "LT": "Lithuania", "LU": "Luxembourg", "LV": "Latvia",
    "LY": "Libya", "MA": "Morocco", "MC": "Monaco", "MD": "Moldova", "ME": "Montenegro", "MF": "Saint Martin",
    "MG": "Madagascar", "MH": "Marshall Islands", "MK": "North Macedonia", "ML": "Mali", "MM": "Myanmar", "MN": "Mongolia",
    "MO": "Macao", "MP": "Northern Mariana Islands", "MQ": "Martinique", "MR": "Mauritania", "MS": "Montserrat",
    "MT": "Malta", "MU": "Mauritius", "MV": "Maldives", "MW": "Malawi", "MX": "Mexico", "MY": "Malaysia",
    "MZ": "Mozambique", "NA": "Namibia", "NC": "New Caledonia", "NE": "Niger", "NF": "Norfolk Island", "NG": "Nigeria",
    "NI": "Nicaragua", "NL": "Netherlands", "NO": "Norway", "NP": "Nepal", "NR": "Nauru", "NU": "Niue",
    "NZ": "New Zealand", "OM": "Oman", "PA": "Panama", "PE": "Peru", "PF": "French Polynesia", "PG": "Papua New Guinea",
    "PH": "Philippines", "PK": "Pakistan", "PL": "Poland", "PM": "Saint Pierre and Miquelon", "PN": "Pitcairn Islands",
    "PR": "Puerto Rico", "PS": "Palestine", "PT": "Portugal", "PW": "Palau", "PY": "Paraguay", "QA": "Qatar",
    "RE": "Réunion", "RO": "Romania", "RS": "Serbia", "RU": "Russia", "RW": "Rwanda", "SA": "Saudi Arabia",
    "SB": "Solomon Islands", "SC": "Seychelles", "SD": "Sudan", "SE": "Sweden", "SG": "Singapore", "SH": "Saint Helena",
    "SI": "Slovenia", "SJ": "Svalbard and Jan Mayen", "SK": "Slovakia", "SL": "Sierra Leone", "SM": "San Marino",
    "SN": "Senegal", "SO": "Somalia", "SR": "Suriname", "SS": "South Sudan", "ST": "São Tomé and Príncipe",
    "SV": "El Salvador", "SX": "Sint Maarten", "SY": "Syria", "SZ": "Eswatini", "TC": "Turks and Caicos Islands",
    "TD": "Chad", "TF": "French Southern Territories", "TG": "Togo", "TH": "Thailand", "TJ": "Tajikistan", "TK": "Tokelau",
    "TL": "Timor-Leste", "TM": "Turkmenistan", "TN": "Tunisia", "TO": "Tonga", "TR": "Türkiye",
    "TT": "Trinidad and Tobago", "TV": "Tuvalu", "TW": "Taiwan", "TZ": "Tanzania", "UA": "Ukraine", "UG": "Uganda",
    "UM": "U.S. Outlying Islands", "US": "United States", "UY": "Uruguay", "UZ": "Uzbekistan", "VA": "Vatican City",
    "VC": "Saint Vincent and the Grenadines", "VE": "Venezuela", "VG": "British Virgin Islands",
    "VI": "U.S. Virgin Islands", "VN": "Vietnam", "VU": "Vanuatu", "WF": "Wallis and Futuna", "WS": "Samoa",
    "XK": "Kosovo", "YE": "Yemen", "YT": "Mayotte", "ZA": "South Africa", "ZM": "Zambia", "ZW": "Zimbabwe",
}


def name(code: str | None) -> str:
    """The country's name in English, or the code itself for one this list does not know."""
    return NAMES.get(code or "", code or "")


# ----------------------------------------------------------------- the table

def table_path(cfg) -> Path:
    return cfg.data_dir / "geo" / "countries.db"


def _note_path(cfg) -> Path:
    return cfg.data_dir / "geo" / "status.json"


def _address(text: str):
    try:
        address = ipaddress.ip_address((text or "").strip())
    except ValueError:
        return None
    if address.version == 6 and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _key(address) -> bytes:
    """Sorts by family, then numerically: a blob comparison is a byte-by-byte comparison."""
    return bytes([address.version]) + address.packed


def internal(text: str) -> bool:
    """An address that is not on the public internet: this machine, or a private network."""
    address = _address(text)
    return address is not None and not address.is_global


def build(source: Path, target: Path, month: str = "", min_ranges: int = MIN_RANGES) -> int:
    """Turn the downloaded table (gzip-compressed CSV: first address, last address, country code)
    into the small database lookups are made from. The old one is replaced only when the new one
    is complete, so a broken download never leaves the server without a table."""
    target.parent.mkdir(parents=True, exist_ok=True)
    scratch = target.with_suffix(".building")
    scratch.unlink(missing_ok=True)
    conn = sqlite3.connect(scratch)
    try:
        conn.execute("PRAGMA journal_mode = OFF")
        conn.execute("PRAGMA synchronous = OFF")
        conn.execute("CREATE TABLE ranges (first BLOB PRIMARY KEY, last BLOB NOT NULL, code TEXT NOT NULL) WITHOUT ROWID")
        conn.execute("CREATE TABLE about (key TEXT PRIMARY KEY, value TEXT NOT NULL)")

        def rows():
            with gzip.open(source, "rt", encoding="utf-8", newline="") as handle:
                for record in csv.reader(handle):
                    if len(record) != 3:
                        continue
                    first, last, code = _address(record[0]), _address(record[1]), record[2].strip().upper()
                    if (first is None or last is None or first.version != last.version or first > last
                            or len(code) != 2 or not code.isalpha()):
                        continue
                    yield _key(first), _key(last), code

        conn.executemany("INSERT OR REPLACE INTO ranges VALUES (?,?,?)", rows())
        count = conn.execute("SELECT COUNT(*) FROM ranges").fetchone()[0]
        if count < min_ranges:
            raise ValueError(f"the table has only {count} address ranges; it does not look complete")
        conn.executemany("INSERT INTO about VALUES (?,?)", [
            ("month", month), ("ranges", str(count)),
            ("built", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))])
        conn.commit()
    except BaseException:
        conn.close()
        scratch.unlink(missing_ok=True)
        raise
    conn.close()
    os.replace(scratch, target)
    _find.cache_clear()
    return count


_local = threading.local()


def _connection(path: Path):
    """One read-only connection per thread, reopened when a newer table has replaced the file."""
    try:
        stamp = path.stat().st_mtime_ns
    except OSError:
        return None, 0
    held = getattr(_local, "held", {}).get(str(path))
    if held is None or held[1] != stamp:
        if held is not None:
            held[0].close()
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        if not hasattr(_local, "held"):
            _local.held = {}
        _local.held[str(path)] = held = (conn, stamp)
    return held


@lru_cache(maxsize=4096)
def _find(path: str, stamp: int, key: bytes) -> str | None:
    conn, _ = _connection(Path(path))
    row = conn.execute("SELECT last, code FROM ranges WHERE first <= ? AND first >= ? ORDER BY first DESC LIMIT 1",
                       (key, key[:1])).fetchone()
    if row is None or key > row[0] or row[1] == "ZZ":     # ZZ: a range nobody has been given
        return None
    return row[1]


def lookup(ip: str, cfg=None) -> str | None:
    """The two-letter code of the country an address belongs to, or None when it is not a public
    address, is not in the table, or there is no table yet."""
    if cfg is None:
        if not has_app_context():
            return None
        cfg = current_app.config["VAULT"]
    address = _address(ip)
    if address is None or not address.is_global:
        return None
    path = table_path(cfg)
    try:
        conn, stamp = _connection(path)
        if conn is None:
            return None
        return _find(str(path), stamp, _key(address))
    except sqlite3.Error:
        log.exception("The country table could not be read")
        return None


def place(ip: str, code: str | None = None) -> str:
    """What to show beside an address: the country, or a word for an address that has none."""
    code = code or lookup(ip)
    if code:
        return name(code)
    return "internal address" if internal(ip) else ""


def status(cfg) -> dict:
    """What the Settings page says about the table: which month's it is, or why there is none."""
    info: dict = {"enabled": bool(cfg.geo_url), "month": "", "ranges": 0, "built": "", "error": ""}
    conn, _ = _connection(table_path(cfg))
    if conn is not None:
        try:
            about = dict(conn.execute("SELECT key, value FROM about").fetchall())
            info.update(month=about.get("month", ""), ranges=int(about.get("ranges", "0") or 0), built=about.get("built", ""))
        except (sqlite3.Error, ValueError):
            pass
    try:
        info["error"] = json.loads(_note_path(cfg).read_text()).get("error", "")
    except (OSError, ValueError):
        pass
    return info


# ----------------------------------------------------------- keeping it fresh

def _months(now: datetime) -> list[str]:
    """This month's table, then last month's: a new month's file can appear a little late."""
    first = now.replace(day=1)
    return [first.strftime("%Y-%m"), (first - timedelta(days=1)).strftime("%Y-%m")]


def _download(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "ChapterVault"})
    with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as out:
        received = 0
        while True:
            chunk = response.read(256 * 1024)
            if not chunk:
                break
            received += len(chunk)
            if received > MAX_DOWNLOAD:
                raise ValueError("the download is far larger than the table should be")
            out.write(chunk)


def refresh(cfg, now: datetime | None = None, min_ranges: int = MIN_RANGES) -> str | None:
    """Fetch a newer table if there is one. Returns the month now loaded when it changed."""
    if not cfg.geo_url:
        return None
    have = status(cfg)["month"]
    months = _months(now or datetime.now(timezone.utc))
    if have == months[0]:
        return None
    folder = table_path(cfg).parent
    folder.mkdir(parents=True, exist_ok=True)
    problem = ""
    for month in months:
        if month == have:
            break                      # last month's is what we already have: nothing newer yet
        download = folder / "download.csv.gz"
        try:
            _download(cfg.geo_url.format(month=month), download)
            build(download, table_path(cfg), month, min_ranges)
        except urllib.error.HTTPError as exc:
            problem = f"the {month} table could not be downloaded (the server answered {exc.code})"
            continue
        except (OSError, ValueError, EOFError, sqlite3.Error) as exc:
            problem = f"the {month} table could not be loaded: {exc}"
            continue
        finally:
            download.unlink(missing_ok=True)
        _note_path(cfg).write_text(json.dumps({"error": ""}))
        log.info("Country table for %s loaded", month)
        return month
    if problem:
        log.warning("Country lookup: %s", problem)
        _note_path(cfg).write_text(json.dumps({"error": problem}))
    return None


def backfill() -> int:
    """Give a country to events recorded before the table arrived. Needs an app context."""
    from . import db
    filled = 0
    for row in db.all("SELECT DISTINCT ip FROM events WHERE country IS NULL AND ip != ''"):
        code = lookup(row["ip"])
        if code:
            filled += db.run("UPDATE events SET country = ? WHERE country IS NULL AND ip = ?", code, row["ip"]).rowcount
    return filled


def keep_fresh(app) -> threading.Thread | None:
    """Start the background check that downloads the table and keeps it current."""
    cfg = app.config["VAULT"]
    if not cfg.geo_url:
        return None

    def work():
        while True:
            try:
                changed = refresh(cfg)
                with app.app_context():
                    if changed or table_path(cfg).exists():
                        backfill()
            except Exception:       # a lookup table must never take the server down
                log.exception("Country lookup: the table could not be refreshed")
            time.sleep(CHECK_EVERY)

    thread = threading.Thread(target=work, name="chaptervault-geo", daemon=True)
    thread.start()
    return thread


__all__ = ["CREDIT", "backfill", "build", "internal", "keep_fresh", "lookup", "name", "place", "refresh", "status"]
