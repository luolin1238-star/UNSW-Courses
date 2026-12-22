"""COMP9321 Assignment 2 API, Requirements 1 through 5."""

import csv
import io
import json
import math
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import date, timedelta

from flask import Flask, Response, request
from flask_jwt_extended import (
    JWTManager,
    create_access_token,
    get_jwt_identity,
    jwt_required,
)
from flask_jwt_extended.exceptions import JWTExtendedException, NoAuthorizationError
from flask_restx import Api, Namespace, Resource, abort, fields
from jwt.exceptions import ExpiredSignatureError, InvalidTokenError
from matplotlib import dates as plot_dates
from matplotlib import font_manager
from matplotlib.figure import Figure
from werkzeug.datastructures import FileStorage
from werkzeug.security import check_password_hash, generate_password_hash

DATABASE = "assignment2.sqlite3"
USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9_]{1,64}$")
MAX_SQLITE_ID = (1 << 63) - 1
AIRPORT_COLUMNS = (
    "airport_id",
    "name",
    "city",
    "country",
    "iata_code",
    "icao_code",
    "latitude",
    "longitude",
    "altitude",
    "timezone",
)
AIRLINE_COLUMNS = ("airline_id", "name", "iata_code", "icao_code", "country")
ROUTE_COLUMNS = (
    "route_id",
    "airline_id",
    "airline_iata",
    "origin_airport_id",
    "origin_iata",
    "destination_airport_id",
    "destination_iata",
    "codeshare",
    "stops",
    "equipment",
)
DATASETS = {
    "airports": (AIRPORT_COLUMNS, "airport_id"),
    "airlines": (AIRLINE_COLUMNS, "airline_id"),
    "routes": (ROUTE_COLUMNS, "route_id"),
}
INTEGER_COLUMNS = {
    "airport_id",
    "airline_id",
    "route_id",
    "origin_airport_id",
    "destination_airport_id",
    "altitude",
    "stops",
}
FLOAT_COLUMNS = {"latitude", "longitude"}


@contextmanager
def database():
    """Open one SQLite transaction and always close its connection."""
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialise_database():
    """Create tables and seed accounts once; preserve later changes on restart."""
    with database() as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS accounts (
                id INTEGER PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('Admin', 'User')),
                active INTEGER NOT NULL DEFAULT 1 CHECK (active IN (0, 1))
            )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS app_metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS airports (
                airport_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                city TEXT NOT NULL,
                country TEXT NOT NULL,
                iata_code TEXT NOT NULL,
                icao_code TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                altitude INTEGER NOT NULL,
                timezone TEXT NOT NULL
            )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS airlines (
                airline_id INTEGER PRIMARY KEY,
                name TEXT NOT NULL,
                iata_code TEXT NOT NULL,
                icao_code TEXT NOT NULL,
                country TEXT NOT NULL
            )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS routes (
                route_id INTEGER PRIMARY KEY,
                airline_id INTEGER NOT NULL REFERENCES airlines(airline_id),
                airline_iata TEXT NOT NULL,
                origin_airport_id INTEGER NOT NULL REFERENCES airports(airport_id),
                origin_iata TEXT NOT NULL,
                destination_airport_id INTEGER NOT NULL REFERENCES airports(airport_id),
                destination_iata TEXT NOT NULL,
                codeshare TEXT,
                stops INTEGER NOT NULL,
                equipment TEXT NOT NULL
            )""")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_routes_origin ON routes(origin_airport_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_routes_airline ON routes(airline_id)"
        )
        connection.execute("""CREATE TABLE IF NOT EXISTS travel_plans (
                plan_id INTEGER PRIMARY KEY,
                owner_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
                name TEXT NOT NULL,
                departure_date TEXT NOT NULL,
                return_date TEXT NOT NULL,
                CHECK (return_date >= departure_date)
            )""")
        connection.execute("""CREATE TABLE IF NOT EXISTS plan_routes (
                plan_id INTEGER NOT NULL REFERENCES travel_plans(plan_id) ON DELETE CASCADE,
                route_id INTEGER NOT NULL REFERENCES routes(route_id) ON DELETE RESTRICT,
                PRIMARY KEY (plan_id, route_id)
            )""")
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_plans_owner_date "
            "ON travel_plans(owner_id, departure_date, plan_id)"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_plan_routes_route ON plan_routes(route_id)"
        )
        seeded = connection.execute(
            "SELECT value FROM app_metadata WHERE key = 'accounts_seeded'"
        ).fetchone()
        if seeded is None:
            connection.executemany(
                "INSERT INTO accounts (username, password_hash, role, active) VALUES (?, ?, ?, 1)",
                [
                    ("admin", generate_password_hash("admin"), "Admin"),
                    ("user", generate_password_hash("user"), "User"),
                ],
            )
            connection.execute(
                "INSERT INTO app_metadata (key, value) VALUES ('accounts_seeded', '1')"
            )
        secret = connection.execute(
            "SELECT value FROM app_metadata WHERE key = 'jwt_secret'"
        ).fetchone()
        if secret is None:
            secret_value = secrets.token_hex(32)
            connection.execute(
                "INSERT INTO app_metadata (key, value) VALUES ('jwt_secret', ?)",
                (secret_value,),
            )
        else:
            secret_value = secret["value"]
    return secret_value


def public_account(row):
    return {
        "id": row["id"],
        "username": row["username"],
        "role": row["role"],
        "active": bool(row["active"]),
    }


def require_account(admin_only=False):
    """Check current database state even when the JWT itself is still valid."""
    account_id = get_jwt_identity()
    with database() as connection:
        account = connection.execute(
            "SELECT id, username, role, active FROM accounts WHERE id = ?",
            (account_id,),
        ).fetchone()
    if account is None:
        abort(401, "Account no longer exists.")
    if not account["active"]:
        abort(403, "Account is deactivated.")
    if admin_only and account["role"] != "Admin":
        abort(403, "Administrator access is required.")
    return account


def json_object(allowed_fields, required_fields=()):
    value = request.get_json(silent=True)
    if not isinstance(value, dict):
        abort(400, "A JSON object is required.")
    extra = set(value) - set(allowed_fields)
    if extra:
        abort(400, "Unknown field(s): " + ", ".join(sorted(extra)) + ".")
    missing = set(required_fields) - set(value)
    if missing:
        abort(400, "Missing field(s): " + ", ".join(sorted(missing)) + ".")
    return value


def parse_dataset(file, dataset):
    """Parse and validate one complete uploaded CSV before touching SQLite rows."""
    columns, identifier = DATASETS[dataset]
    try:
        content = file.read().decode("utf-8-sig")
        if "\x00" in content:
            raise ValueError("NUL bytes are not allowed")
        reader = csv.reader(io.StringIO(content, newline=""), strict=True)
        header = next(reader, None)
        if header is None:
            raise ValueError("the file is empty")
        if len(header) != len(columns) or set(header) != set(columns):
            raise ValueError("column names do not match the expected schema")
        parsed = []
        seen_ids = set()
        seen_codes = {"iata_code": set(), "icao_code": set()}
        for row_number, cells in enumerate(reader, start=2):
            if len(cells) != len(columns):
                raise ValueError(f"row {row_number} has the wrong number of columns")
            raw = dict(zip(header, cells))
            record = {}
            for column in columns:
                value = raw[column].strip()
                if column == "codeshare" and not value:
                    record[column] = None
                elif not value:
                    raise ValueError(f"row {row_number}: {column} is required")
                elif column in INTEGER_COLUMNS:
                    if not re.fullmatch(r"[+-]?\d+", value):
                        raise ValueError(
                            f"row {row_number}: {column} must be an integer"
                        )
                    number = int(value)
                    if not -(1 << 63) <= number <= MAX_SQLITE_ID:
                        raise ValueError(
                            f"row {row_number}: {column} is outside SQLite integer range"
                        )
                    record[column] = number
                elif column in FLOAT_COLUMNS:
                    try:
                        number = float(value)
                    except ValueError as error:
                        raise ValueError(
                            f"row {row_number}: {column} must be a number"
                        ) from error
                    if not math.isfinite(number):
                        raise ValueError(f"row {row_number}: {column} must be finite")
                    record[column] = number
                else:
                    record[column] = value
            if record[identifier] <= 0:
                raise ValueError(f"row {row_number}: {identifier} must be positive")
            if record[identifier] in seen_ids:
                raise ValueError(f"row {row_number}: duplicate {identifier}")
            seen_ids.add(record[identifier])
            if dataset == "airports":
                if not -90 <= record["latitude"] <= 90:
                    raise ValueError(f"row {row_number}: latitude is out of range")
                if not -180 <= record["longitude"] <= 180:
                    raise ValueError(f"row {row_number}: longitude is out of range")
            if dataset == "routes" and record["stops"] < 0:
                raise ValueError(f"row {row_number}: stops cannot be negative")
            if dataset in ("airports", "airlines"):
                for code in seen_codes:
                    if record[code] in seen_codes[code]:
                        raise ValueError(f"row {row_number}: duplicate {code}")
                    seen_codes[code].add(record[code])
            parsed.append(record)
        if not parsed:
            raise ValueError("the file has no data rows")
        return parsed
    except (UnicodeError, csv.Error) as error:
        raise ValueError("invalid CSV encoding or syntax") from error


def stored_dataset(connection, dataset):
    columns, _identifier = DATASETS[dataset]
    rows = connection.execute(f"SELECT {', '.join(columns)} FROM {dataset}").fetchall()
    return [dict(row) for row in rows]


def validate_related_data(candidate):
    """Check the complete post-import view, including untouched datasets."""
    airports = {row["airport_id"]: row for row in candidate["airports"]}
    airlines = {row["airline_id"]: row for row in candidate["airlines"]}
    for route in candidate["routes"]:
        route_id = route["route_id"]
        airline = airlines.get(route["airline_id"])
        if airline is None:
            raise ValueError(f"route {route_id} references a missing airline")
        if route["airline_iata"] != airline["iata_code"]:
            raise ValueError(f"route {route_id} airline_id and airline_iata disagree")
        for side in ("origin", "destination"):
            airport = airports.get(route[f"{side}_airport_id"])
            if airport is None:
                raise ValueError(
                    f"route {route_id} references a missing {side} airport"
                )
            if route[f"{side}_iata"] != airport["iata_code"]:
                raise ValueError(
                    f"route {route_id} {side}_airport_id and {side}_iata disagree"
                )


def validate_plan_references(connection, candidate_routes):
    """Reject imports that would leave an existing plan route dangling."""
    candidate_ids = {row["route_id"] for row in candidate_routes}
    referenced_ids = {
        row[0]
        for row in connection.execute("SELECT DISTINCT route_id FROM plan_routes")
    }
    if not referenced_ids <= candidate_ids:
        raise ValueError("the import would remove routes used by travel plans")


def upsert_dataset(connection, dataset, new_rows):
    """Insert or update uploaded rows without disrupting stable referenced IDs."""
    columns, identifier = DATASETS[dataset]
    columns_sql = ", ".join(columns)
    placeholders = ", ".join("?" for _ in columns)
    updates = ", ".join(
        f"{column} = excluded.{column}" for column in columns if column != identifier
    )
    statement = (
        f"INSERT INTO {dataset} ({columns_sql}) VALUES ({placeholders}) "
        f"ON CONFLICT({identifier}) DO UPDATE SET {updates}"
    )
    connection.executemany(
        statement, ([row[column] for column in columns] for row in new_rows)
    )


def delete_missing_rows(connection, dataset, old_rows, new_rows):
    _, identifier = DATASETS[dataset]
    new_ids = {row[identifier] for row in new_rows}
    removed_ids = {row[identifier] for row in old_rows} - new_ids
    connection.executemany(
        f"DELETE FROM {dataset} WHERE {identifier} = ?",
        ((item,) for item in removed_ids),
    )


def browse_query(column_map, code_lengths=None):
    """Validate filters and pagination; SQL column names come only from constants."""
    code_lengths = code_lengths or {}
    allowed = set(column_map) | {"limit", "offset"}
    unknown = set(request.args) - allowed
    if unknown:
        abort(400, "Unknown query parameter(s): " + ", ".join(sorted(unknown)) + ".")
    if any(len(request.args.getlist(name)) != 1 for name in request.args):
        abort(400, "Query parameters may not be repeated.")

    def integer_value(name, default, minimum, maximum=None):
        raw = request.args.get(name)
        if raw is None:
            return default
        if not re.fullmatch(r"\d+", raw):
            abort(400, f"{name} must be an integer.")
        value = int(raw)
        if value < minimum or (maximum is not None and value > maximum):
            abort(400, f"{name} must be between {minimum} and {maximum}.")
        return value

    limit = integer_value("limit", 50, 1, 100)
    offset = integer_value("offset", 0, 0, MAX_SQLITE_ID)
    conditions = []
    values = []
    for name, column in column_map.items():
        raw = request.args.get(name)
        if raw is None:
            continue
        if name in code_lengths:
            length = code_lengths[name]
            if not re.fullmatch(rf"[A-Za-z0-9]{{{length}}}", raw):
                abort(400, f"{name} must be a {length}-character code.")
            conditions.append(f"UPPER({column}) = ?")
            values.append(raw.upper())
        else:
            if not re.fullmatch(r"\d+", raw) or not 0 < int(raw) <= MAX_SQLITE_ID:
                abort(400, f"{name} must be a positive integer.")
            conditions.append(f"{column} = ?")
            values.append(int(raw))
    where = " WHERE " + " AND ".join(conditions) if conditions else ""
    return where, values, limit, offset


def positive_path_id(identifier, name):
    if not 0 < identifier <= MAX_SQLITE_ID:
        abort(400, f"{name} must be a positive integer.")


def paged_rows(connection, select_sql, count_sql, where, values, order, limit, offset):
    total = connection.execute(count_sql + where, values).fetchone()[0]
    rows = connection.execute(
        select_sql + where + f" ORDER BY {order} LIMIT ? OFFSET ?",
        [*values, limit, offset],
    ).fetchall()
    return rows, total


def page_response(rows, total, limit, offset, formatter):
    items = [formatter(row) for row in rows]
    return {
        "items": items,
        "count": len(items),
        "total": total,
        "limit": limit,
        "offset": offset,
    }


def airport_response(row):
    airport = {column: row[column] for column in AIRPORT_COLUMNS}
    airport_id = airport["airport_id"]
    airport["links"] = {
        "self": f"/airports/{airport_id}",
        "departing_routes": f"/airports/{airport_id}/routes",
        "operating_airlines": f"/airports/{airport_id}/airlines",
    }
    return airport


def airline_response(row):
    airline = {column: row[column] for column in AIRLINE_COLUMNS}
    airline_id = airline["airline_id"]
    airline["links"] = {
        "self": f"/airlines/{airline_id}",
        "routes": f"/airlines/{airline_id}/routes",
    }
    return airline


ROUTE_JOIN = """FROM routes AS r
    JOIN airlines AS al ON al.airline_id = r.airline_id
    JOIN airports AS origin ON origin.airport_id = r.origin_airport_id
    JOIN airports AS destination ON destination.airport_id = r.destination_airport_id"""
ROUTE_SELECT = """SELECT r.*,
    al.name AS airline_name, al.icao_code AS airline_icao, al.country AS airline_country,
    origin.name AS origin_name, origin.city AS origin_city,
    origin.country AS origin_country, origin.icao_code AS origin_icao,
    destination.name AS destination_name, destination.city AS destination_city,
    destination.country AS destination_country, destination.icao_code AS destination_icao
    """ + ROUTE_JOIN


def route_response(row):
    route = {column: row[column] for column in ROUTE_COLUMNS}
    route["airline"] = {
        "airline_id": row["airline_id"],
        "name": row["airline_name"],
        "iata_code": row["airline_iata"],
        "icao_code": row["airline_icao"],
        "country": row["airline_country"],
        "url": f"/airlines/{row['airline_id']}",
    }
    for side in ("origin", "destination"):
        airport_id = row[f"{side}_airport_id"]
        route[f"{side}_airport"] = {
            "airport_id": airport_id,
            "name": row[f"{side}_name"],
            "city": row[f"{side}_city"],
            "country": row[f"{side}_country"],
            "iata_code": row[f"{side}_iata"],
            "icao_code": row[f"{side}_icao"],
            "url": f"/airports/{airport_id}",
        }
    route["links"] = {"self": f"/routes/{row['route_id']}"}
    return route


def get_airport(connection, airport_id):
    row = connection.execute(
        "SELECT * FROM airports WHERE airport_id = ?", (airport_id,)
    ).fetchone()
    if row is None:
        abort(404, "Airport not found.")
    return row


def get_airline(connection, airline_id):
    row = connection.execute(
        "SELECT * FROM airlines WHERE airline_id = ?", (airline_id,)
    ).fetchone()
    if row is None:
        abort(404, "Airline not found.")
    return row


def get_owned_plan(connection, plan_id, owner_id):
    """Use the owner condition in SQL so guessed plan IDs reveal no other plans."""
    row = connection.execute(
        "SELECT plan_id, name, departure_date, return_date "
        "FROM travel_plans WHERE plan_id = ? AND owner_id = ?",
        (plan_id, owner_id),
    ).fetchone()
    if row is None:
        abort(404, "Travel plan not found.")
    return row


def validate_plan_data(data, current=None):
    """Validate a complete plan after applying a create or partial update body."""
    result = {
        field: data.get(field, current[field] if current is not None else None)
        for field in ("name", "departure_date", "return_date")
    }
    name = result["name"]
    if not isinstance(name, str) or not 1 <= len(name.strip()) <= 200:
        abort(400, "Name must contain 1-200 non-blank characters.")
    result["name"] = name.strip()
    parsed_dates = {}
    for field in ("departure_date", "return_date"):
        value = result[field]
        if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            abort(400, f"{field} must be a valid date in YYYY-MM-DD format.")
        try:
            parsed_dates[field] = date.fromisoformat(value)
        except ValueError:
            abort(400, f"{field} must be a valid date in YYYY-MM-DD format.")
    if parsed_dates["return_date"] < parsed_dates["departure_date"]:
        abort(400, "return_date cannot be earlier than departure_date.")
    return result


def plan_response(connection, row):
    route_ids = connection.execute(
        "SELECT route_id FROM plan_routes WHERE plan_id = ? ORDER BY route_id",
        (row["plan_id"],),
    ).fetchall()
    return {
        "plan_id": row["plan_id"],
        "name": row["name"],
        "departure_date": row["departure_date"],
        "return_date": row["return_date"],
        "routes": [
            {"route_id": item["route_id"], "url": f"/routes/{item['route_id']}"}
            for item in route_ids
        ],
        "links": {"self": f"/plans/{row['plan_id']}"},
    }


EXPORT_ROUTE_COLUMNS = ", ".join(
    [f"al.{column} AS airline_{column}" for column in AIRLINE_COLUMNS]
    + [
        f"{side}.{column} AS {side}_{column}"
        for side in ("origin", "destination")
        for column in AIRPORT_COLUMNS
    ]
)


def export_plans(connection, owner_id, future_only=False):
    """Read owner-scoped plans and complete related records in one ordered query."""
    future_clause = "AND departure_date > ?" if future_only else ""
    limit_clause = "LIMIT 5" if future_only else ""
    parameters = (owner_id, date.today().isoformat()) if future_only else (owner_id,)
    rows = connection.execute(
        f"""WITH selected AS (
            SELECT plan_id, name, departure_date, return_date
            FROM travel_plans
            WHERE owner_id = ? {future_clause}
            ORDER BY departure_date, plan_id {limit_clause}
        )
        SELECT selected.*, r.*, {EXPORT_ROUTE_COLUMNS}
        FROM selected
        LEFT JOIN plan_routes AS pr ON pr.plan_id = selected.plan_id
        LEFT JOIN routes AS r ON r.route_id = pr.route_id
        LEFT JOIN airlines AS al ON al.airline_id = r.airline_id
        LEFT JOIN airports AS origin ON origin.airport_id = r.origin_airport_id
        LEFT JOIN airports AS destination ON destination.airport_id = r.destination_airport_id
        ORDER BY selected.departure_date, selected.plan_id, r.route_id""",
        parameters,
    ).fetchall()
    plans = []
    for row in rows:
        if not plans or plans[-1]["plan_id"] != row["plan_id"]:
            plans.append(
                {
                    "plan_id": row["plan_id"],
                    "name": row["name"],
                    "departure_date": row["departure_date"],
                    "return_date": row["return_date"],
                    "routes": [],
                }
            )
        if row["route_id"] is not None:
            route = {column: row[column] for column in ROUTE_COLUMNS}
            route["airline"] = {
                column: row[f"airline_{column}"] for column in AIRLINE_COLUMNS
            }
            for side in ("origin", "destination"):
                route[f"{side}_airport"] = {
                    column: row[f"{side}_{column}"] for column in AIRPORT_COLUMNS
                }
            plans[-1]["routes"].append(route)
    return plans


def image_font():
    """Use a CJK-capable installed font when available for Unicode plan names."""
    preferred = ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
    for family in preferred:
        if any(font.name == family for font in font_manager.fontManager.ttflist):
            return family
    return "DejaVu Sans"


def render_future_plans(plans):
    """Create a readable PNG timeline entirely in memory."""
    figure = Figure(figsize=(12, max(3.5, 1.4 * len(plans) + 1.5)))
    axis = figure.subplots()
    starts = [date.fromisoformat(plan["departure_date"]) for plan in plans]
    ends = [date.fromisoformat(plan["return_date"]) for plan in plans]
    font = image_font()
    labels = []
    for index, plan in enumerate(plans):
        route_labels = [
            f"{route['origin_iata']} → {route['destination_iata']} "
            f"({route['airline_iata']})"
            for route in plan["routes"][:3]
        ]
        if len(plan["routes"]) > 3:
            route_labels.append(f"+{len(plan['routes']) - 3} more")
        labels.append(
            f"{plan['name']}\n{plan['departure_date']} – {plan['return_date']}\n"
            + (", ".join(route_labels) if route_labels else "No routes")
        )
        axis.barh(
            index,
            max(1, (ends[index] - starts[index]).days + 1),
            left=plot_dates.date2num(starts[index]),
            height=0.42,
            color="#2374AB",
        )
    axis.set_yticks(range(len(plans)), labels, fontfamily=font, fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(
        plot_dates.date2num(min(starts)) - 1,
        plot_dates.date2num(max(ends)) + 2,
    )
    axis.xaxis_date()
    axis.xaxis.set_major_locator(plot_dates.AutoDateLocator())
    axis.xaxis.set_major_formatter(
        plot_dates.ConciseDateFormatter(axis.xaxis.get_major_locator())
    )
    axis.grid(axis="x", alpha=0.3)
    axis.set_axisbelow(True)
    axis.set_title("Upcoming travel plans", fontfamily=font, fontsize=16, pad=18)
    axis.set_xlabel("Travel dates", fontfamily=font)
    figure.subplots_adjust(left=0.43, right=0.97, top=0.87, bottom=0.16)
    output = io.BytesIO()
    figure.savefig(output, format="png", dpi=120)
    return output.getvalue()


app = Flask(__name__)
app.config["ERROR_404_HELP"] = False
app.config["JWT_SECRET_KEY"] = initialise_database()
app.config["JWT_ACCESS_TOKEN_EXPIRES"] = timedelta(hours=1)
jwt = JWTManager(app)

api = Api(
    app,
    version="1.0",
    title="COMP9321 Assignment 2 API",
    description=(
        "Requirements 1–5: account management, CSV import, data browsing, "
        "private travel plans, and personal plan exports. "
        "Sign in to obtain a Bearer token, then use Authorize. "
        "Only active accounts can use protected endpoints. "
        "Administrators manage User accounts; personal plans and exports "
        "remain private to their owners, including the administrator."
    ),
    doc="/",
    authorizations={
        "Bearer": {
            "type": "apiKey",
            "in": "header",
            "name": "Authorization",
            "description": "Enter: Bearer <access_token>",
        }
    },
)

auth_ns = Namespace("auth", description="Authentication for active accounts")
accounts_ns = Namespace("accounts", description="Administrator-only account management")
imports_ns = Namespace("imports", description="Administrator-only atomic CSV imports")
airports_ns = Namespace(
    "airports", description="Airport details and departing operations"
)
airlines_ns = Namespace("airlines", description="Airline details and operated routes")
routes_ns = Namespace("routes", description="Route details and filtering")
plans_ns = Namespace(
    "plans", description="Private travel plans for the current account"
)
api.add_namespace(auth_ns)
api.add_namespace(accounts_ns)
api.add_namespace(imports_ns)
api.add_namespace(airports_ns)
api.add_namespace(airlines_ns)
api.add_namespace(routes_ns)
api.add_namespace(plans_ns)

error_model = api.model(
    "Error", {"message": fields.String(description="Error explanation")}
)
login_model = api.model(
    "LoginRequest",
    {
        "username": fields.String(required=True, description="Account username"),
        "password": fields.String(required=True, description="Account password"),
    },
)
token_model = api.model(
    "LoginResponse",
    {
        "access_token": fields.String(description="JWT valid for one hour"),
        "token_type": fields.String(description="Bearer"),
        "expires_in": fields.Integer(description="Lifetime in seconds"),
    },
)
account_model = api.model(
    "Account",
    {
        "id": fields.Integer(description="Stable account identifier"),
        "username": fields.String(description="Unique, case-insensitive username"),
        "role": fields.String(enum=["Admin", "User"]),
        "active": fields.Boolean(description="Whether API access is allowed"),
    },
)
account_list_model = api.model(
    "AccountList",
    {
        "accounts": fields.List(fields.Nested(account_model)),
        "count": fields.Integer,
    },
)
create_account_model = api.model(
    "CreateUserRequest",
    {
        "username": fields.String(
            required=True,
            description="1–64 ASCII letters, digits or underscores; unique ignoring case",
        ),
        "password": fields.String(
            required=True, description="Nonempty password, at most 256 characters"
        ),
    },
)
active_model = api.model(
    "SetActiveRequest",
    {
        "active": fields.Boolean(
            required=True, description="Enable or disable the User account"
        )
    },
)
dataset_counts_model = api.model(
    "DatasetCounts",
    {
        dataset: fields.Integer(description=f"Number of {dataset} records")
        for dataset in DATASETS
    },
)
import_result_model = api.model(
    "ImportResult",
    {
        "imported": fields.Nested(
            dataset_counts_model,
            description="Counts for datasets uploaded in this request",
        ),
        "totals": fields.Nested(
            dataset_counts_model, description="Counts stored after the request"
        ),
    },
)
upload_parser = api.parser()
for dataset in DATASETS:
    upload_parser.add_argument(
        dataset,
        location="files",
        type=FileStorage,
        required=False,
        help=f"Optional {dataset}.csv file; upload at least one dataset",
    )

airport_links_model = api.model(
    "AirportLinks",
    {
        "self": fields.String,
        "departing_routes": fields.String,
        "operating_airlines": fields.String,
    },
)
airline_links_model = api.model(
    "AirlineLinks", {"self": fields.String, "routes": fields.String}
)
route_links_model = api.model("RouteLinks", {"self": fields.String})
airport_model = api.model(
    "Airport",
    {
        "airport_id": fields.Integer,
        "name": fields.String,
        "city": fields.String,
        "country": fields.String,
        "iata_code": fields.String,
        "icao_code": fields.String,
        "latitude": fields.Float,
        "longitude": fields.Float,
        "altitude": fields.Integer,
        "timezone": fields.String,
        "links": fields.Nested(airport_links_model),
    },
)
airline_model = api.model(
    "Airline",
    {
        "airline_id": fields.Integer,
        "name": fields.String,
        "iata_code": fields.String,
        "icao_code": fields.String,
        "country": fields.String,
        "links": fields.Nested(airline_links_model),
    },
)
airport_summary_model = api.model(
    "AirportSummary",
    {
        "airport_id": fields.Integer,
        "name": fields.String,
        "city": fields.String,
        "country": fields.String,
        "iata_code": fields.String,
        "icao_code": fields.String,
        "url": fields.String,
    },
)
airline_summary_model = api.model(
    "AirlineSummary",
    {
        "airline_id": fields.Integer,
        "name": fields.String,
        "iata_code": fields.String,
        "icao_code": fields.String,
        "country": fields.String,
        "url": fields.String,
    },
)
route_model = api.model(
    "Route",
    {
        "route_id": fields.Integer,
        "airline_id": fields.Integer,
        "airline_iata": fields.String,
        "origin_airport_id": fields.Integer,
        "origin_iata": fields.String,
        "destination_airport_id": fields.Integer,
        "destination_iata": fields.String,
        "codeshare": fields.String(description="Codeshare marker or null"),
        "stops": fields.Integer,
        "equipment": fields.String(
            description="Text, including numeric-looking equipment"
        ),
        "airline": fields.Nested(airline_summary_model),
        "origin_airport": fields.Nested(airport_summary_model),
        "destination_airport": fields.Nested(airport_summary_model),
        "links": fields.Nested(route_links_model),
    },
)


def make_page_model(name, item_model):
    return api.model(
        name,
        {
            "items": fields.List(fields.Nested(item_model)),
            "count": fields.Integer(description="Number of items in this page"),
            "total": fields.Integer(description="Number of matching records"),
            "limit": fields.Integer,
            "offset": fields.Integer,
        },
    )


airport_page_model = make_page_model("AirportPage", airport_model)
airline_page_model = make_page_model("AirlinePage", airline_model)
route_page_model = make_page_model("RoutePage", route_model)
plan_route_reference_model = api.model(
    "PlanRouteReference",
    {
        "route_id": fields.Integer(description="Existing route ID"),
        "url": fields.String(
            description="Link to full route, airline and airport details"
        ),
    },
)
plan_model = api.model(
    "TravelPlan",
    {
        "plan_id": fields.Integer,
        "name": fields.String,
        "departure_date": fields.Date(description="Travel departure date, YYYY-MM-DD"),
        "return_date": fields.Date(description="Travel return date, YYYY-MM-DD"),
        "routes": fields.List(
            fields.Nested(plan_route_reference_model),
            description="Set of routes ordered by route_id; may be empty",
        ),
        "links": fields.Nested(route_links_model),
    },
)
plan_page_model = make_page_model("TravelPlanPage", plan_model)
plan_create_model = api.model(
    "CreateTravelPlanRequest",
    {
        "name": fields.String(
            required=True, description="Non-blank plan name, at most 200 characters"
        ),
        "departure_date": fields.Date(required=True, description="YYYY-MM-DD"),
        "return_date": fields.Date(
            required=True, description="YYYY-MM-DD; not before departure"
        ),
    },
)
plan_update_model = api.model(
    "UpdateTravelPlanRequest",
    {
        "name": fields.String(description="New non-blank plan name"),
        "departure_date": fields.Date(description="New departure date, YYYY-MM-DD"),
        "return_date": fields.Date(description="New return date, YYYY-MM-DD"),
    },
)
export_airport_model = api.model(
    "ExportAirport",
    {column: airport_model[column] for column in AIRPORT_COLUMNS},
)
export_airline_model = api.model(
    "ExportAirline",
    {column: airline_model[column] for column in AIRLINE_COLUMNS},
)
export_route_model = api.model(
    "ExportRoute",
    {
        **{column: route_model[column] for column in ROUTE_COLUMNS},
        "airline": fields.Nested(export_airline_model),
        "origin_airport": fields.Nested(export_airport_model),
        "destination_airport": fields.Nested(export_airport_model),
    },
)
export_plan_model = api.model(
    "ExportTravelPlan",
    {
        "plan_id": fields.Integer,
        "name": fields.String,
        "departure_date": fields.Date,
        "return_date": fields.Date,
        "routes": fields.List(fields.Nested(export_route_model)),
    },
)
export_document_model = api.model(
    "TravelPlanExport",
    {
        "count": fields.Integer(description="Number of exported plans"),
        "plans": fields.List(fields.Nested(export_plan_model)),
    },
)


class PngFile(fields.Raw):
    """OpenAPI 2 file response for the in-memory PNG export."""

    __schema_type__ = "file"


def add_page_arguments(parser):
    parser.add_argument(
        "limit",
        type=int,
        location="args",
        required=False,
        help="Page size, 1–100; default 50",
    )
    parser.add_argument(
        "offset",
        type=int,
        location="args",
        required=False,
        help="Non-negative row offset; default 0",
    )
    return parser


page_parser = add_page_arguments(api.parser())
airport_query_parser = add_page_arguments(api.parser())
airport_query_parser.add_argument(
    "iata_code",
    type=str,
    location="args",
    required=False,
    help="Exact three-character IATA code, case-insensitive",
)
airport_query_parser.add_argument(
    "icao_code",
    type=str,
    location="args",
    required=False,
    help="Exact four-character ICAO code, case-insensitive",
)
airline_query_parser = add_page_arguments(api.parser())
airline_query_parser.add_argument(
    "iata_code",
    type=str,
    location="args",
    required=False,
    help="Exact two-character IATA code, case-insensitive",
)
airline_query_parser.add_argument(
    "icao_code",
    type=str,
    location="args",
    required=False,
    help="Exact three-character ICAO code, case-insensitive",
)
route_query_parser = add_page_arguments(api.parser())
for name in ("airline_id", "origin_airport_id", "destination_airport_id"):
    route_query_parser.add_argument(
        name,
        type=int,
        location="args",
        required=False,
        help="Positive resource ID; combined filters use AND",
    )


@jwt.unauthorized_loader
def missing_token(message):
    return {"message": "Bearer token is required: " + message}, 401


@jwt.invalid_token_loader
def invalid_token(message):
    return {"message": "Invalid Bearer token: " + message}, 401


@jwt.expired_token_loader
def expired_token(_header, _payload):
    return {"message": "Bearer token has expired."}, 401


# Flask-RESTX handles exceptions raised inside Resource methods before Flask's
# JWT callbacks can see them, so register the same authentication errors here.
@api.errorhandler(NoAuthorizationError)
def restx_missing_token(error):
    return {"message": "Bearer token is required: " + str(error)}, 401


@api.errorhandler(ExpiredSignatureError)
def restx_expired_token(_error):
    return {"message": "Bearer token has expired."}, 401


@api.errorhandler(InvalidTokenError)
def restx_invalid_token(error):
    return {"message": "Invalid Bearer token: " + str(error)}, 401


@api.errorhandler(JWTExtendedException)
def restx_jwt_error(error):
    return {"message": "Invalid Bearer token: " + str(error)}, 401


@auth_ns.route("/login")
class Login(Resource):
    @auth_ns.doc(
        summary="Sign in",
        description=(
            "Exchange an active account's credentials for a one-hour Bearer JWT. "
            "No token is required."
        ),
        security=[],
    )
    @auth_ns.expect(login_model, validate=False)
    @auth_ns.response(200, "Authentication succeeded", token_model)
    @auth_ns.response(400, "Malformed or incomplete JSON", error_model)
    @auth_ns.response(401, "Incorrect username or password", error_model)
    @auth_ns.response(403, "Account is deactivated", error_model)
    def post(self):
        """Sign in."""
        data = json_object({"username", "password"}, {"username", "password"})
        if not isinstance(data["username"], str) or not isinstance(
            data["password"], str
        ):
            abort(400, "Username and password must be strings.")
        with database() as connection:
            account = connection.execute(
                "SELECT id, password_hash, active FROM accounts WHERE username = ?",
                (data["username"],),
            ).fetchone()
        if account is None or not check_password_hash(
            account["password_hash"], data["password"]
        ):
            abort(401, "Incorrect username or password.")
        if not account["active"]:
            abort(403, "Account is deactivated.")
        token = create_access_token(identity=str(account["id"]))
        return {"access_token": token, "token_type": "Bearer", "expires_in": 3600}


@accounts_ns.route("")
class AccountCollection(Resource):
    @accounts_ns.doc(
        summary="List all accounts",
        description=(
            "Administrator only. Includes account IDs, roles and active states; "
            "never credentials."
        ),
        security="Bearer",
    )
    @accounts_ns.response(200, "Account list", account_list_model)
    @accounts_ns.response(401, "Missing, invalid or deleted-account token", error_model)
    @accounts_ns.response(403, "Deactivated account or non-administrator", error_model)
    @jwt_required()
    def get(self):
        """List all accounts."""
        require_account(admin_only=True)
        with database() as connection:
            rows = connection.execute(
                "SELECT id, username, role, active FROM accounts ORDER BY id"
            ).fetchall()
        accounts = [public_account(row) for row in rows]
        return {"accounts": accounts, "count": len(accounts)}

    @accounts_ns.doc(
        summary="Create a User account",
        description=(
            "Administrator only. The role is always User; callers cannot supply or modify a role. "
            "Username matching is case-insensitive."
        ),
        security="Bearer",
    )
    @accounts_ns.expect(create_account_model, validate=False)
    @accounts_ns.response(201, "User account created", account_model)
    @accounts_ns.response(400, "Invalid JSON or field value", error_model)
    @accounts_ns.response(401, "Missing or invalid token", error_model)
    @accounts_ns.response(403, "Deactivated account or non-administrator", error_model)
    @accounts_ns.response(409, "Username already exists", error_model)
    @jwt_required()
    def post(self):
        """Create a User account."""
        require_account(admin_only=True)
        data = json_object({"username", "password"}, {"username", "password"})
        username = data["username"]
        password = data["password"]
        if not isinstance(username, str) or not USERNAME_PATTERN.fullmatch(username):
            abort(400, "Username must contain 1–64 letters, digits or underscores.")
        if not isinstance(password, str) or not 1 <= len(password) <= 256:
            abort(400, "Password must contain 1–256 characters.")
        try:
            with database() as connection:
                cursor = connection.execute(
                    "INSERT INTO accounts (username, password_hash, role, active) "
                    "VALUES (?, ?, 'User', 1)",
                    (username, generate_password_hash(password)),
                )
                account_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            abort(409, "Username already exists.")
        return {
            "id": account_id,
            "username": username,
            "role": "User",
            "active": True,
        }, 201


@accounts_ns.route("/<string:username>")
@accounts_ns.param("username", "Account username (case-insensitive)")
class AccountItem(Resource):
    @accounts_ns.doc(
        summary="Get account details",
        description="Administrator only. Credentials are never included.",
        security="Bearer",
    )
    @accounts_ns.response(200, "Account details", account_model)
    @accounts_ns.response(401, "Missing or invalid token", error_model)
    @accounts_ns.response(403, "Deactivated account or non-administrator", error_model)
    @accounts_ns.response(404, "Account not found", error_model)
    @jwt_required()
    def get(self, username):
        """Get account details."""
        require_account(admin_only=True)
        with database() as connection:
            account = connection.execute(
                "SELECT id, username, role, active FROM accounts WHERE username = ?",
                (username,),
            ).fetchone()
        if account is None:
            abort(404, "Account not found.")
        return public_account(account)

    @accounts_ns.doc(
        summary="Enable or disable a User account",
        description=(
            "Administrator only. Only the active boolean is accepted. Disabling an account "
            "immediately blocks its existing JWT. The dedicated admin cannot be disabled."
        ),
        security="Bearer",
    )
    @accounts_ns.expect(active_model, validate=False)
    @accounts_ns.response(200, "Updated account", account_model)
    @accounts_ns.response(400, "Invalid JSON or attempted role change", error_model)
    @accounts_ns.response(401, "Missing or invalid token", error_model)
    @accounts_ns.response(
        403, "Deactivated account, non-administrator or protected admin", error_model
    )
    @accounts_ns.response(404, "Account not found", error_model)
    @jwt_required()
    def patch(self, username):
        """Enable or disable a User account."""
        require_account(admin_only=True)
        data = json_object({"active"}, {"active"})
        if not isinstance(data["active"], bool):
            abort(400, "Active must be a boolean.")
        with database() as connection:
            account = connection.execute(
                "SELECT id, username, role, active FROM accounts WHERE username = ?",
                (username,),
            ).fetchone()
            if account is None:
                abort(404, "Account not found.")
            if account["role"] == "Admin":
                abort(403, "The admin account cannot be deactivated or modified.")
            connection.execute(
                "UPDATE accounts SET active = ? WHERE id = ?",
                (int(data["active"]), account["id"]),
            )
        return {**public_account(account), "active": data["active"]}

    @accounts_ns.doc(
        summary="Delete a User account",
        description="Administrator only. The dedicated admin account cannot be deleted.",
        security="Bearer",
    )
    @accounts_ns.response(204, "User account deleted")
    @accounts_ns.response(401, "Missing or invalid token", error_model)
    @accounts_ns.response(
        403, "Deactivated account, non-administrator or protected admin", error_model
    )
    @accounts_ns.response(404, "Account not found", error_model)
    @jwt_required()
    def delete(self, username):
        """Delete a User account."""
        require_account(admin_only=True)
        with database() as connection:
            account = connection.execute(
                "SELECT id, role FROM accounts WHERE username = ?", (username,)
            ).fetchone()
            if account is None:
                abort(404, "Account not found.")
            if account["role"] == "Admin":
                abort(403, "The admin account cannot be deleted.")
            connection.execute("DELETE FROM accounts WHERE id = ?", (account["id"],))
        return "", 204


@imports_ns.route("")
class DataImport(Resource):
    @imports_ns.doc(
        summary="Import one or more CSV datasets",
        description=(
            "Administrator only. Upload airports, airlines and/or routes as multipart/form-data "
            "file fields. At least one file is required; each uploaded dataset replaces its "
            "stored records. Omitted datasets remain unchanged. Files are validated before "
            "database changes; the complete request commits in one SQLite transaction. "
            "Routes are checked against the combined result of all uploaded and unchanged "
            "datasets. If a future travel plan refers to a route that would be removed, "
            "the entire import is rejected with 409 Conflict. Blank codeshare values are "
            "stored as NULL; equipment remains text even when it contains only digits."
        ),
        security="Bearer",
    )
    @imports_ns.expect(upload_parser)
    @imports_ns.response(200, "Datasets replaced successfully", import_result_model)
    @imports_ns.response(400, "Missing, malformed or schema-invalid CSV", error_model)
    @imports_ns.response(401, "Missing or invalid Bearer token", error_model)
    @imports_ns.response(403, "Deactivated account or non-administrator", error_model)
    @imports_ns.response(
        409, "Referential integrity or travel-plan conflict", error_model
    )
    @imports_ns.response(415, "Content-Type must be multipart/form-data", error_model)
    @jwt_required()
    def post(self):
        """Import one or more CSV datasets."""
        require_account(admin_only=True)
        if request.mimetype != "multipart/form-data":
            abort(415, "Content-Type must be multipart/form-data.")
        extra_fields = (set(request.files) | set(request.form)) - set(DATASETS)
        if extra_fields:
            abort(
                400, "Unknown upload field(s): " + ", ".join(sorted(extra_fields)) + "."
            )
        if request.form:
            abort(400, "Upload fields must contain file attachments.")
        uploaded = {}
        for dataset in DATASETS:
            parts = request.files.getlist(dataset)
            if len(parts) > 1:
                abort(400, f"Only one {dataset} file may be uploaded per request.")
            if parts:
                try:
                    uploaded[dataset] = parse_dataset(parts[0], dataset)
                except ValueError as error:
                    abort(400, f"{dataset}.csv: {error}.")
        if not uploaded:
            abort(400, "Upload at least one CSV file.")

        try:
            with database() as connection:
                connection.execute("BEGIN IMMEDIATE")
                previous = {
                    dataset: stored_dataset(connection, dataset) for dataset in DATASETS
                }
                candidate = {**previous, **uploaded}
                try:
                    validate_related_data(candidate)
                    validate_plan_references(connection, candidate["routes"])
                except ValueError as error:
                    abort(409, str(error) + ".")

                for dataset in ("airports", "airlines", "routes"):
                    if dataset in uploaded:
                        upsert_dataset(connection, dataset, uploaded[dataset])
                for dataset in ("routes", "airports", "airlines"):
                    if dataset in uploaded:
                        delete_missing_rows(
                            connection, dataset, previous[dataset], uploaded[dataset]
                        )
                totals = {dataset: len(candidate[dataset]) for dataset in DATASETS}
        except sqlite3.IntegrityError as error:
            abort(409, "Import violates database referential integrity: " + str(error))
        return {
            "imported": {dataset: len(rows) for dataset, rows in uploaded.items()},
            "totals": totals,
        }


@airports_ns.route("")
class AirportCollection(Resource):
    @airports_ns.doc(
        description=(
            "Active Users and Admins can browse airports. IATA and ICAO filters are exact, "
            "case-insensitive code matches and may be combined. Results are ordered by "
            "airport_id. No matches, including an empty database, return an empty page."
        ),
        security="Bearer",
    )
    @airports_ns.expect(airport_query_parser)
    @airports_ns.response(200, "Paginated airport list", airport_page_model)
    @airports_ns.response(400, "Invalid or unknown query parameter", error_model)
    @airports_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airports_ns.response(403, "Account is deactivated", error_model)
    @jwt_required()
    def get(self):
        """Browse airports and filter by airport code."""
        require_account()
        where, values, limit, offset = browse_query(
            {"iata_code": "ap.iata_code", "icao_code": "ap.icao_code"},
            {"iata_code": 3, "icao_code": 4},
        )
        with database() as connection:
            rows, total = paged_rows(
                connection,
                "SELECT ap.* FROM airports AS ap",
                "SELECT COUNT(*) FROM airports AS ap",
                where,
                values,
                "ap.airport_id",
                limit,
                offset,
            )
        return page_response(rows, total, limit, offset, airport_response)


@airports_ns.route("/<int:airport_id>")
@airports_ns.param("airport_id", "Positive airport ID")
class AirportItem(Resource):
    @airports_ns.doc(
        description=(
            "Active Users and Admins can retrieve full airport details and links "
            "to related resources."
        ),
        security="Bearer",
    )
    @airports_ns.response(200, "Airport details", airport_model)
    @airports_ns.response(400, "Airport ID must be positive", error_model)
    @airports_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airports_ns.response(403, "Account is deactivated", error_model)
    @airports_ns.response(404, "Airport not found", error_model)
    @jwt_required()
    def get(self, airport_id):
        """Retrieve an airport by ID."""
        require_account()
        positive_path_id(airport_id, "airport_id")
        with database() as connection:
            row = get_airport(connection, airport_id)
        return airport_response(row)


@airports_ns.route("/<int:airport_id>/airlines")
@airports_ns.param("airport_id", "Positive departure airport ID")
class AirportAirlines(Resource):
    @airports_ns.doc(
        description=(
            "Active Users and Admins can list distinct airlines with routes departing "
            "from this airport. Ordered by airline_id; an airport with no departures "
            "returns an empty page, while a missing airport returns 404."
        ),
        security="Bearer",
    )
    @airports_ns.expect(page_parser)
    @airports_ns.response(200, "Paginated operating-airline list", airline_page_model)
    @airports_ns.response(400, "Invalid ID or pagination parameter", error_model)
    @airports_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airports_ns.response(403, "Account is deactivated", error_model)
    @airports_ns.response(404, "Airport not found", error_model)
    @jwt_required()
    def get(self, airport_id):
        """List airlines operating from an airport."""
        require_account()
        positive_path_id(airport_id, "airport_id")
        _, _, limit, offset = browse_query({})
        source = (
            " FROM airlines AS al JOIN routes AS r "
            "ON r.airline_id = al.airline_id WHERE r.origin_airport_id = ?"
        )
        with database() as connection:
            get_airport(connection, airport_id)
            rows, total = paged_rows(
                connection,
                "SELECT DISTINCT al.*" + source,
                "SELECT COUNT(DISTINCT al.airline_id)" + source,
                "",
                [airport_id],
                "al.airline_id",
                limit,
                offset,
            )
        return page_response(rows, total, limit, offset, airline_response)


@airports_ns.route("/<int:airport_id>/routes")
@airports_ns.param("airport_id", "Positive departure airport ID")
class AirportRoutes(Resource):
    @airports_ns.doc(
        description=(
            "Active Users and Admins can list routes departing from this airport. "
            "Ordered by route_id. An airport with no departures returns an empty page."
        ),
        security="Bearer",
    )
    @airports_ns.expect(page_parser)
    @airports_ns.response(200, "Paginated departing-route list", route_page_model)
    @airports_ns.response(400, "Invalid ID or pagination parameter", error_model)
    @airports_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airports_ns.response(403, "Account is deactivated", error_model)
    @airports_ns.response(404, "Airport not found", error_model)
    @jwt_required()
    def get(self, airport_id):
        """List routes departing from an airport."""
        require_account()
        positive_path_id(airport_id, "airport_id")
        _, _, limit, offset = browse_query({})
        where = " WHERE r.origin_airport_id = ?"
        with database() as connection:
            get_airport(connection, airport_id)
            rows, total = paged_rows(
                connection,
                ROUTE_SELECT,
                "SELECT COUNT(*) FROM routes AS r",
                where,
                [airport_id],
                "r.route_id",
                limit,
                offset,
            )
        return page_response(rows, total, limit, offset, route_response)


@airlines_ns.route("")
class AirlineCollection(Resource):
    @airlines_ns.doc(
        description=(
            "Active Users and Admins can browse airlines. IATA and ICAO filters are "
            "exact, case-insensitive code matches. Results are ordered by airline_id; "
            "no matches return an empty page."
        ),
        security="Bearer",
    )
    @airlines_ns.expect(airline_query_parser)
    @airlines_ns.response(200, "Paginated airline list", airline_page_model)
    @airlines_ns.response(400, "Invalid or unknown query parameter", error_model)
    @airlines_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airlines_ns.response(403, "Account is deactivated", error_model)
    @jwt_required()
    def get(self):
        """Browse airlines and filter by airline code."""
        require_account()
        where, values, limit, offset = browse_query(
            {"iata_code": "al.iata_code", "icao_code": "al.icao_code"},
            {"iata_code": 2, "icao_code": 3},
        )
        with database() as connection:
            rows, total = paged_rows(
                connection,
                "SELECT al.* FROM airlines AS al",
                "SELECT COUNT(*) FROM airlines AS al",
                where,
                values,
                "al.airline_id",
                limit,
                offset,
            )
        return page_response(rows, total, limit, offset, airline_response)


@airlines_ns.route("/<int:airline_id>")
@airlines_ns.param("airline_id", "Positive airline ID")
class AirlineItem(Resource):
    @airlines_ns.doc(
        description=(
            "Active Users and Admins can retrieve full airline details and a link "
            "to its routes."
        ),
        security="Bearer",
    )
    @airlines_ns.response(200, "Airline details", airline_model)
    @airlines_ns.response(400, "Airline ID must be positive", error_model)
    @airlines_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airlines_ns.response(403, "Account is deactivated", error_model)
    @airlines_ns.response(404, "Airline not found", error_model)
    @jwt_required()
    def get(self, airline_id):
        """Retrieve an airline by ID."""
        require_account()
        positive_path_id(airline_id, "airline_id")
        with database() as connection:
            row = get_airline(connection, airline_id)
        return airline_response(row)


@airlines_ns.route("/<int:airline_id>/routes")
@airlines_ns.param("airline_id", "Positive airline ID")
class AirlineRoutes(Resource):
    @airlines_ns.doc(
        description=(
            "Active Users and Admins can list this airline's routes, ordered by route_id. "
            "An airline with no routes returns an empty page; an unknown airline returns 404."
        ),
        security="Bearer",
    )
    @airlines_ns.expect(page_parser)
    @airlines_ns.response(200, "Paginated airline-route list", route_page_model)
    @airlines_ns.response(400, "Invalid ID or pagination parameter", error_model)
    @airlines_ns.response(401, "Missing or invalid Bearer token", error_model)
    @airlines_ns.response(403, "Account is deactivated", error_model)
    @airlines_ns.response(404, "Airline not found", error_model)
    @jwt_required()
    def get(self, airline_id):
        """List routes operated by an airline."""
        require_account()
        positive_path_id(airline_id, "airline_id")
        _, _, limit, offset = browse_query({})
        where = " WHERE r.airline_id = ?"
        with database() as connection:
            get_airline(connection, airline_id)
            rows, total = paged_rows(
                connection,
                ROUTE_SELECT,
                "SELECT COUNT(*) FROM routes AS r",
                where,
                [airline_id],
                "r.route_id",
                limit,
                offset,
            )
        return page_response(rows, total, limit, offset, route_response)


@routes_ns.route("")
class RouteCollection(Resource):
    @routes_ns.doc(
        description=(
            "Active Users and Admins can browse routes and combine airline, origin "
            "and destination ID filters with AND. Routes include related airline and "
            "airport summaries with links to their full details. Ordered by route_id; "
            "no matches return an empty page."
        ),
        security="Bearer",
    )
    @routes_ns.expect(route_query_parser)
    @routes_ns.response(200, "Paginated route list", route_page_model)
    @routes_ns.response(400, "Invalid or unknown query parameter", error_model)
    @routes_ns.response(401, "Missing or invalid Bearer token", error_model)
    @routes_ns.response(403, "Account is deactivated", error_model)
    @jwt_required()
    def get(self):
        """Browse and filter routes."""
        require_account()
        where, values, limit, offset = browse_query(
            {
                "airline_id": "r.airline_id",
                "origin_airport_id": "r.origin_airport_id",
                "destination_airport_id": "r.destination_airport_id",
            }
        )
        with database() as connection:
            rows, total = paged_rows(
                connection,
                ROUTE_SELECT,
                "SELECT COUNT(*) FROM routes AS r",
                where,
                values,
                "r.route_id",
                limit,
                offset,
            )
        return page_response(rows, total, limit, offset, route_response)


@routes_ns.route("/<int:route_id>")
@routes_ns.param("route_id", "Positive route ID")
class RouteItem(Resource):
    @routes_ns.doc(
        description=(
            "Active Users and Admins can retrieve full route fields plus the related "
            "airline and airport summaries and their resource URLs."
        ),
        security="Bearer",
    )
    @routes_ns.response(200, "Route details", route_model)
    @routes_ns.response(400, "Route ID must be positive", error_model)
    @routes_ns.response(401, "Missing or invalid Bearer token", error_model)
    @routes_ns.response(403, "Account is deactivated", error_model)
    @routes_ns.response(404, "Route not found", error_model)
    @jwt_required()
    def get(self, route_id):
        """Retrieve a route by ID."""
        require_account()
        positive_path_id(route_id, "route_id")
        with database() as connection:
            row = connection.execute(
                ROUTE_SELECT + " WHERE r.route_id = ?", (route_id,)
            ).fetchone()
        if row is None:
            abort(404, "Route not found.")
        return route_response(row)


@plans_ns.route("/export/json")
class PlanJsonExport(Resource):
    @plans_ns.doc(
        description=(
            "Active Users and Admins download only their own plans as a self-contained "
            "JSON file. Plans are ordered by departure_date, then plan_id; routes are "
            "ordered by route_id. Every route embeds all airline and airport fields. "
            "An account with no plans receives a valid file with an empty plans array. "
            "Response Content-Type is application/json and Content-Disposition is attachment."
        ),
        security="Bearer",
        produces=["application/json"],
    )
    @plans_ns.response(200, "Downloadable JSON export", export_document_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @jwt_required()
    def get(self):
        """Download my travel plans as JSON."""
        account = require_account()
        with database() as connection:
            plans = export_plans(connection, account["id"])
        return Response(
            json.dumps({"count": len(plans), "plans": plans}, ensure_ascii=False),
            mimetype="application/json",
            headers={"Content-Disposition": 'attachment; filename="travel-plans.json"'},
        )


@plans_ns.route("/export/image")
class PlanImageExport(Resource):
    @plans_ns.doc(
        description=(
            "Active Users and Admins view a PNG timeline of only their own next five "
            "plans. Future means departure_date is later than the server's current "
            "date. Plans are ordered by departure_date, then plan_id. The image labels "
            "plan name, departure and return dates, and route airport/airline codes. "
            "Response Content-Type is image/png and Content-Disposition is inline. "
            "If there are no future plans, a JSON 404 error explains why."
        ),
        security="Bearer",
        produces=["image/png", "application/json"],
    )
    @plans_ns.response(200, "Browser-viewable PNG image", PngFile)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @plans_ns.response(404, "No future travel plans", error_model)
    @jwt_required()
    def get(self):
        """View my next five future plans as a PNG timeline."""
        account = require_account()
        with database() as connection:
            plans = export_plans(connection, account["id"], future_only=True)
        if not plans:
            abort(404, "No future travel plans are available.")
        return Response(
            render_future_plans(plans),
            mimetype="image/png",
            headers={
                "Content-Disposition": 'inline; filename="future-travel-plans.png"'
            },
        )


@plans_ns.route("")
class PlanCollection(Resource):
    @plans_ns.doc(
        description=(
            "Active Users and Admins see only their own travel plans. Plans are sorted "
            "by departure_date then plan_id and paginated; an account with no plans "
            "receives an empty page. Route references link to R3 details."
        ),
        security="Bearer",
    )
    @plans_ns.expect(page_parser)
    @plans_ns.response(200, "Current account's travel plans", plan_page_model)
    @plans_ns.response(400, "Invalid pagination parameter", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @jwt_required()
    def get(self):
        """List my travel plans."""
        account = require_account()
        _, _, limit, offset = browse_query({})
        with database() as connection:
            total = connection.execute(
                "SELECT COUNT(*) FROM travel_plans WHERE owner_id = ?",
                (account["id"],),
            ).fetchone()[0]
            rows = connection.execute(
                "SELECT plan_id, name, departure_date, return_date FROM travel_plans "
                "WHERE owner_id = ? ORDER BY departure_date, plan_id LIMIT ? OFFSET ?",
                (account["id"], limit, offset),
            ).fetchall()
            items = [plan_response(connection, row) for row in rows]
        return {
            "items": items,
            "count": len(items),
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @plans_ns.doc(
        description=(
            "Active Users and Admins create a private plan for themselves. The plan "
            "starts with an empty route set; add existing routes through the nested route "
            "endpoint. Names need not be unique. Dates use YYYY-MM-DD, and return_date "
            "may equal but cannot precede departure_date. Owner ID is taken from the JWT."
        ),
        security="Bearer",
    )
    @plans_ns.expect(plan_create_model, validate=False)
    @plans_ns.response(201, "Travel plan created", plan_model)
    @plans_ns.response(400, "Invalid JSON, name or dates", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @jwt_required()
    def post(self):
        """Create my travel plan."""
        account = require_account()
        data = json_object(
            {"name", "departure_date", "return_date"},
            {"name", "departure_date", "return_date"},
        )
        plan = validate_plan_data(data)
        with database() as connection:
            cursor = connection.execute(
                "INSERT INTO travel_plans (owner_id, name, departure_date, return_date) "
                "VALUES (?, ?, ?, ?)",
                (
                    account["id"],
                    plan["name"],
                    plan["departure_date"],
                    plan["return_date"],
                ),
            )
            plan_id = cursor.lastrowid
            row = get_owned_plan(connection, plan_id, account["id"])
            result = plan_response(connection, row)
        return result, 201, {"Location": f"/plans/{plan_id}"}


@plans_ns.route("/<int:plan_id>")
@plans_ns.param("plan_id", "Positive travel plan ID owned by the current account")
class PlanItem(Resource):
    @plans_ns.doc(
        description=(
            "Only the plan owner can retrieve it, whether a User or Admin. An unknown or "
            "other account's plan returns the same 404 response. Route URLs lead "
            "to full route, airline and airport details."
        ),
        security="Bearer",
    )
    @plans_ns.response(200, "Travel plan details", plan_model)
    @plans_ns.response(400, "Plan ID must be positive", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @plans_ns.response(404, "Travel plan not found or not owned", error_model)
    @jwt_required()
    def get(self, plan_id):
        """Retrieve my travel plan."""
        account = require_account()
        positive_path_id(plan_id, "plan_id")
        with database() as connection:
            row = get_owned_plan(connection, plan_id, account["id"])
            return plan_response(connection, row)

    @plans_ns.doc(
        description=(
            "Active Users and Admins partially update only their own plan. Accepted "
            "fields are name, departure_date and return_date. The resulting date range "
            "must remain valid. Route membership is changed through its nested endpoint."
        ),
        security="Bearer",
    )
    @plans_ns.expect(plan_update_model, validate=False)
    @plans_ns.response(200, "Updated travel plan", plan_model)
    @plans_ns.response(400, "Invalid body, name, dates or plan ID", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @plans_ns.response(404, "Travel plan not found or not owned", error_model)
    @jwt_required()
    def patch(self, plan_id):
        """Modify my travel plan."""
        account = require_account()
        positive_path_id(plan_id, "plan_id")
        data = json_object({"name", "departure_date", "return_date"})
        if not data:
            abort(400, "At least one plan field is required.")
        with database() as connection:
            row = get_owned_plan(connection, plan_id, account["id"])
            plan = validate_plan_data(data, row)
            connection.execute(
                "UPDATE travel_plans SET name = ?, departure_date = ?, return_date = ? "
                "WHERE plan_id = ? AND owner_id = ?",
                (
                    plan["name"],
                    plan["departure_date"],
                    plan["return_date"],
                    plan_id,
                    account["id"],
                ),
            )
            updated = get_owned_plan(connection, plan_id, account["id"])
            result = plan_response(connection, updated)
        return result

    @plans_ns.doc(
        description=(
            "Active Users and Admins delete only their own plan. Associated route "
            "memberships are removed with the plan; the shared routes remain."
        ),
        security="Bearer",
    )
    @plans_ns.response(204, "Travel plan deleted")
    @plans_ns.response(400, "Plan ID must be positive", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @plans_ns.response(404, "Travel plan not found or not owned", error_model)
    @jwt_required()
    def delete(self, plan_id):
        """Delete my travel plan."""
        account = require_account()
        positive_path_id(plan_id, "plan_id")
        with database() as connection:
            cursor = connection.execute(
                "DELETE FROM travel_plans WHERE plan_id = ? AND owner_id = ?",
                (plan_id, account["id"]),
            )
            if cursor.rowcount == 0:
                abort(404, "Travel plan not found.")
        return "", 204


@plans_ns.route("/<int:plan_id>/routes/<int:route_id>")
@plans_ns.param("plan_id", "Positive travel plan ID owned by the current account")
@plans_ns.param("route_id", "Positive existing route ID")
class PlanRouteItem(Resource):
    @plans_ns.doc(
        description=(
            "Active Users and Admins add an existing route to their own plan. First "
            "addition returns 201; repeating the same PUT is idempotent and returns 200. "
            "The response links to R3 route details. An unknown or unowned plan returns 404."
        ),
        security="Bearer",
    )
    @plans_ns.response(201, "Route added to travel plan", plan_model)
    @plans_ns.response(200, "Route was already in the plan", plan_model)
    @plans_ns.response(400, "Plan or route ID must be positive", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @plans_ns.response(404, "Plan not owned or route does not exist", error_model)
    @jwt_required()
    def put(self, plan_id, route_id):
        """Add a route to my travel plan."""
        account = require_account()
        positive_path_id(plan_id, "plan_id")
        positive_path_id(route_id, "route_id")
        with database() as connection:
            connection.execute("BEGIN IMMEDIATE")
            plan = get_owned_plan(connection, plan_id, account["id"])
            route = connection.execute(
                "SELECT 1 FROM routes WHERE route_id = ?", (route_id,)
            ).fetchone()
            if route is None:
                abort(404, "Route not found.")
            existing = connection.execute(
                "SELECT 1 FROM plan_routes WHERE plan_id = ? AND route_id = ?",
                (plan_id, route_id),
            ).fetchone()
            if existing is None:
                connection.execute(
                    "INSERT INTO plan_routes (plan_id, route_id) VALUES (?, ?)",
                    (plan_id, route_id),
                )
            result = plan_response(connection, plan)
        return result, 200 if existing else 201

    @plans_ns.doc(
        description=(
            "Active Users and Admins remove a route membership only from their own "
            "plan. The route record itself remains. A route not in the plan returns 404."
        ),
        security="Bearer",
    )
    @plans_ns.response(204, "Route removed from travel plan")
    @plans_ns.response(400, "Plan or route ID must be positive", error_model)
    @plans_ns.response(401, "Missing or invalid Bearer token", error_model)
    @plans_ns.response(403, "Account is deactivated", error_model)
    @plans_ns.response(404, "Plan not owned or route not in plan", error_model)
    @jwt_required()
    def delete(self, plan_id, route_id):
        """Remove a route from my travel plan."""
        account = require_account()
        positive_path_id(plan_id, "plan_id")
        positive_path_id(route_id, "route_id")
        with database() as connection:
            get_owned_plan(connection, plan_id, account["id"])
            cursor = connection.execute(
                "DELETE FROM plan_routes WHERE plan_id = ? AND route_id = ?",
                (plan_id, route_id),
            )
            if cursor.rowcount == 0:
                abort(404, "Route is not in this travel plan.")
        return "", 204


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
