import os
import csv
import io
import sqlite3
from datetime import datetime, date, timedelta

from flask import Flask, render_template, request, jsonify, Response
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge

app = Flask(__name__)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "ppn_brondong.db")


# ─────────────────────────────────────────────
# KONEKSI DATABASE SQLITE (Langsung baca ppn_brondong.db)
# ─────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


# ─────────────────────────────────────────────
# ENGINE MACHINE LEARNING — Forecasting & Trip Estimator
# ─────────────────────────────────────────────
def jalankan_prediksi_harian(horizon_hari=7):
    db = get_db()
    rows = db.execute("""
        SELECT t.tanggal,
               COUNT(DISTINCT t.id_trip) AS jml_trip,
               SUM(pr.volume_kg) AS total_volume,
               SUM(pr.nilai_produksi) AS total_nilai
        FROM trip t
        JOIN produksi pr ON t.id_trip = pr.id_trip
        GROUP BY t.tanggal
        ORDER BY t.tanggal ASC
    """).fetchall()
    db.close()

    if not rows:
        return {"historis": [], "forecast": [], "metrics": {}}

    tanggal_list = [datetime.strptime(str(r["tanggal"])[:10], "%Y-%m-%d").date() for r in rows]
    vol_list = [float(r["total_volume"] or 0) for r in rows]
    nilai_list = [float(r["total_nilai"] or 0) for r in rows]
    trip_list = [int(r["jml_trip"] or 0) for r in rows]

    n = len(rows)
    X = []
    for i, tgl in enumerate(tanggal_list):
        dow = tgl.weekday()
        lag1 = vol_list[i - 1] if i > 0 else vol_list[0]
        X.append([i, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), lag1])

    X = np.array(X, dtype=float)
    y_vol = np.array(vol_list, dtype=float)

    gbr = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.08, random_state=42)
    ridge = Ridge(alpha=1.0)
    gbr.fit(X, y_vol)
    ridge.fit(X, y_vol)

    pred_train = 0.65 * gbr.predict(X) + 0.35 * ridge.predict(X)
    mae = float(np.mean(np.abs(y_vol - pred_train)))
    mape = float(np.mean(np.abs((y_vol - pred_train) / np.maximum(y_vol, 1))) * 100)
    std_err = float(np.std(y_vol - pred_train)) if n > 1 else float(np.mean(y_vol) * 0.1)

    avg_harga_per_kg = sum(nilai_list) / max(sum(vol_list), 1)
    avg_vol_per_trip = sum(vol_list) / max(sum(trip_list), 1)

    last_date = tanggal_list[-1]
    forecast = []
    prev_vol = vol_list[-1]
    nama_hari_id = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

    for step in range(1, horizon_hari + 1):
        next_date = last_date + timedelta(days=step)
        idx = n - 1 + step
        dow = next_date.weekday()
        x_next = np.array([[idx, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7), prev_vol]], dtype=float)

        raw_pred = float(0.65 * gbr.predict(x_next)[0] + 0.35 * ridge.predict(x_next)[0])
        pred_vol = float(np.clip(raw_pred, min(vol_list) * 0.6, max(vol_list) * 1.4))

        margin = max(std_err * 1.28, pred_vol * 0.08)
        pred_nilai = pred_vol * avg_harga_per_kg
        est_trip = max(1, round(pred_vol / max(avg_vol_per_trip, 1)))

        forecast.append({
            "tanggal": next_date.strftime("%Y-%m-%d"),
            "label": next_date.strftime("%d %b"),
            "hari": nama_hari_id[dow],
            "pred_volume": round(pred_vol, 1),
            "lower_volume": round(max(0, pred_vol - margin), 1),
            "upper_volume": round(pred_vol + margin, 1),
            "pred_nilai": round(pred_nilai, 0),
            "est_trip": est_trip
        })
        prev_vol = pred_vol

    historis = [
        {
            "tanggal": tgl.strftime("%Y-%m-%d"),
            "label": tgl.strftime("%d %b"),
            "volume": round(vol_list[i], 1),
            "nilai": round(nilai_list[i], 0),
            "trip": trip_list[i]
        }
        for i, tgl in enumerate(tanggal_list[-14:])
    ]

    return {
        "historis": historis,
        "forecast": forecast,
        "metrics": {
            "model_name": "Hybrid Gradient Boosting + Ridge",
            "mae": round(mae, 1),
            "mape": round(mape, 2),
            "avg_harga_kg": round(avg_harga_per_kg, 0),
            "total_pred_vol": round(sum(f["pred_volume"] for f in forecast), 1),
            "total_pred_nilai": round(sum(f["pred_nilai"] for f in forecast), 0)
        }
    }


def latih_model_trip():
    db = get_db()
    rows = db.execute("""
        SELECT t.id_kapal,
               COALESCE(t.id_alat, 0) AS id_alat,
               COALESCE(t.hari_operasi, 1) AS hari_operasi,
               COALESCE(t.jumlah_abk, 5) AS jumlah_abk,
               SUM(pr.volume_kg) AS total_vol,
               SUM(pr.nilai_produksi) AS total_nilai
        FROM trip t
        JOIN produksi pr ON t.id_trip = pr.id_trip
        GROUP BY t.id_trip, t.id_kapal, t.id_alat, t.hari_operasi, t.jumlah_abk
    """).fetchall()

    kapal_list = [dict(r) for r in db.execute("SELECT id_kapal, nama_kapal FROM kapal ORDER BY nama_kapal").fetchall()]
    alat_raw = [dict(r) for r in db.execute("SELECT * FROM alat_tangkap").fetchall()]
    alat_list = []
    for a in alat_raw:
        nama_alat = next((v for k, v in a.items() if k != "id_alat" and isinstance(v, str)), f"Alat #{a['id_alat']}")
        alat_list.append({"id_alat": a["id_alat"], "nama_alat": nama_alat})
    db.close()

    if len(rows) < 5:
        return None, kapal_list, alat_list, 15000.0

    X = np.array([[r["id_kapal"], r["id_alat"], r["hari_operasi"], r["jumlah_abk"]] for r in rows], dtype=float)
    y = np.array([float(r["total_vol"] or 0) for r in rows], dtype=float)
    avg_harga = sum(float(r["total_nilai"] or 0) for r in rows) / max(sum(y), 1)

    rf = RandomForestRegressor(n_estimators=60, max_depth=8, random_state=42)
    rf.fit(X, y)
    return rf, kapal_list, alat_list, avg_harga


# ─────────────────────────────────────────────
# HALAMAN UTAMA — Dashboard Pendaratan
# ─────────────────────────────────────────────
@app.route("/")
def index():
    db = get_db()
    tanggal_dari = request.args.get("dari", "")
    tanggal_sampai = request.args.get("sampai", "")
    kapal_filter = request.args.get("kapal", "")

    query = """
        SELECT t.tanggal, k.nama_kapal,
               SUM(pr.volume_kg) as volume,
               SUM(pr.nilai_produksi) as nilai
        FROM trip t
        JOIN kapal k ON t.id_kapal = k.id_kapal
        JOIN produksi pr ON t.id_trip = pr.id_trip
        WHERE 1=1
    """
    params = []
    if tanggal_dari:
        query += " AND t.tanggal >= ?"
        params.append(tanggal_dari)
    if tanggal_sampai:
        query += " AND t.tanggal <= ?"
        params.append(tanggal_sampai)
    if kapal_filter:
        query += " AND k.nama_kapal LIKE ?"
        params.append(f"%{kapal_filter}%")

    query += " GROUP BY t.id_trip, t.tanggal, k.nama_kapal ORDER BY t.tanggal DESC"
    raw_data = db.execute(query, params).fetchall()

    data = []
    for r in raw_data:
        d = dict(r)
        if d.get("tanggal"):
            d["tanggal"] = datetime.strptime(str(d["tanggal"])[:10], "%Y-%m-%d").date()
        data.append(d)

    total_volume = sum(float(d["volume"] or 0) for d in data) if data else 0
    total_nilai = sum(float(d["nilai"] or 0) for d in data) if data else 0
    total_trip = len(data)

    daftar_kapal = [row["nama_kapal"] for row in db.execute("SELECT nama_kapal FROM kapal ORDER BY nama_kapal").fetchall()]
    db.close()

    return render_template(
        "index.html",
        data=data,
        total_volume=total_volume,
        total_nilai=total_nilai,
        total_trip=total_trip,
        daftar_kapal=daftar_kapal,
        filter_dari=tanggal_dari,
        filter_sampai=tanggal_sampai,
        filter_kapal=kapal_filter
    )


# ─────────────────────────────────────────────
# HALAMAN STATISTIK — Top 10 Ikan & Tren Harian
# ─────────────────────────────────────────────
@app.route("/statistik")
def statistik():
    db = get_db()
    data = [
        {"nama_ikan": r["nama_ikan"], "total": float(r["total"] or 0)}
        for r in db.execute("""
            SELECT i.nama_lokal as nama_ikan, SUM(pr.volume_kg) as total
            FROM produksi pr
            JOIN ikan i ON pr.id_ikan = i.id_ikan
            GROUP BY i.nama_lokal
            ORDER BY total DESC LIMIT 10
        """).fetchall()
    ]

    tren_raw = db.execute("""
        SELECT t.tanggal as tgl_urut,
               SUM(pr.volume_kg) as total_volume,
               SUM(pr.nilai_produksi) as total_nilai
        FROM trip t
        JOIN produksi pr ON t.id_trip = pr.id_trip
        GROUP BY t.tanggal
        ORDER BY t.tanggal DESC LIMIT 12
    """).fetchall()
    db.close()

    tren = []
    for r in reversed(tren_raw):
        tgl_obj = datetime.strptime(str(r["tgl_urut"])[:10], "%Y-%m-%d")
        tren.append({
            "bulan": tgl_obj.strftime("%d %b"),
            "total_volume": float(r["total_volume"] or 0),
            "total_nilai": float(r["total_nilai"] or 0)
        })

    return render_template("statistik.html", data=data, tren=tren)


# ─────────────────────────────────────────────
# HALAMAN PREDIKSI ML — Forecasting & Simulasi Trip
# ─────────────────────────────────────────────
@app.route("/prediksi")
def prediksi():
    horizon = max(3, min(request.args.get("horizon", 7, type=int), 14))
    hasil = jalankan_prediksi_harian(horizon_hari=horizon)
    _, kapal_list, alat_list, _ = latih_model_trip()

    return render_template(
        "prediksi.html",
        historis=hasil["historis"],
        forecast=hasil["forecast"],
        metrics=hasil["metrics"],
        horizon=horizon,
        kapal_list=kapal_list,
        alat_list=alat_list
    )


@app.route("/api/prediksi/trip", methods=["POST"])
def api_prediksi_trip():
    payload = request.get_json(silent=True) or {}
    id_kapal = int(payload.get("id_kapal", 1))
    id_alat = int(payload.get("id_alat", 1))
    hari_operasi = int(payload.get("hari_operasi", 3))
    jumlah_abk = int(payload.get("jumlah_abk", 8))

    model, _, _, avg_harga = latih_model_trip()
    if model is None:
        pred_vol = hari_operasi * 450.0
    else:
        pred_vol = float(model.predict(np.array([[id_kapal, id_alat, hari_operasi, jumlah_abk]], dtype=float))[0])

    return jsonify({
        "status": "ok",
        "pred_volume": round(pred_vol, 1),
        "pred_nilai": round(pred_vol * avg_harga, 0),
        "harga_rata_kg": round(avg_harga, 0)
    })


# ─────────────────────────────────────────────
# REST API & EXPORT CSV
# ─────────────────────────────────────────────
@app.route("/api/pendaratan")
def api_pendaratan():
    db = get_db()
    limit = request.args.get("limit", 100, type=int)
    offset = request.args.get("offset", 0, type=int)

    rows = db.execute("""
        SELECT t.id_trip as id_pendaratan, t.tanggal, k.nama_kapal,
               SUM(pr.volume_kg) as volume,
               SUM(pr.nilai_produksi) as nilai
        FROM trip t
        JOIN kapal k ON t.id_kapal = k.id_kapal
        JOIN produksi pr ON t.id_trip = pr.id_trip
        GROUP BY t.id_trip, t.tanggal, k.nama_kapal
        ORDER BY t.tanggal DESC
        LIMIT ? OFFSET ?
    """, (limit, offset)).fetchall()

    data = [
        {
            "id_pendaratan": r["id_pendaratan"],
            "tanggal": str(r["tanggal"])[:10],
            "nama_kapal": r["nama_kapal"],
            "volume": float(r["volume"] or 0),
            "nilai": float(r["nilai"] or 0)
        }
        for r in rows
    ]
    total = db.execute("SELECT COUNT(DISTINCT t.id_trip) as total FROM trip t JOIN produksi pr ON t.id_trip = pr.id_trip").fetchone()["total"]
    db.close()
    return jsonify({"status": "ok", "total": total, "limit": limit, "offset": offset, "data": data})


@app.route("/export/csv")
def export_csv():
    db = get_db()
    tanggal_dari = request.args.get("dari", "")
    tanggal_sampai = request.args.get("sampai", "")

    query = """
        SELECT t.tanggal, k.nama_kapal,
               SUM(pr.volume_kg) as volume_kg,
               SUM(pr.nilai_produksi) as nilai_produksi
        FROM trip t
        JOIN kapal k ON t.id_kapal = k.id_kapal
        JOIN produksi pr ON t.id_trip = pr.id_trip
        WHERE 1=1
    """
    params = []
    if tanggal_dari:
        query += " AND t.tanggal >= ?"
        params.append(tanggal_dari)
    if tanggal_sampai:
        query += " AND t.tanggal <= ?"
        params.append(tanggal_sampai)
    query += " GROUP BY t.id_trip, t.tanggal, k.nama_kapal ORDER BY t.tanggal"

    rows = db.execute(query, params).fetchall()
    db.close()

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["tanggal", "nama_kapal", "volume_kg", "nilai_produksi"])
    writer.writeheader()
    for r in rows:
        writer.writerow({
            "tanggal": str(r["tanggal"])[:10],
            "nama_kapal": r["nama_kapal"],
            "volume_kg": r["volume_kg"],
            "nilai_produksi": r["nilai_produksi"]
        })

    filename = f"pendaratan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"}
    )


if __name__ == "__main__":
    app.run(debug=True)