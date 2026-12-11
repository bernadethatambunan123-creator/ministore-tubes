import os
import re
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from modules.calculations import (
    calculate_discount,
    calculate_final_total,
    calculate_subtotal,
    calculate_total,
)
from modules.charts import create_product_chart, create_sales_chart
from modules.products import load_products
from modules.statistics import analyze_transactions

# ==========================================
# KONFIGURASI
# ==========================================

st.set_page_config(
    page_title="MiniStore",
    page_icon="🛍️",
    layout="wide",
)

ASSETS_DIR = "assets"
PRODUCT_FILE = "data/products.csv"
ORDER_FILE = "data/orders.csv"
DETAIL_FILE = "data/order_details.csv"

ORDER_COLUMNS = [
    "id_pesanan",
    "tanggal",
    "username_nasabah",
    "nama_pelanggan",
    "alamat",
    "no_hp",
    "metode_pembayaran",
    "total_belanja",
    "diskon",
    "total_pembayaran",
    "status",
]

DETAIL_COLUMNS = [
    "id_pesanan",
    "id_produk",
    "nama_produk",
    "harga",
    "jumlah",
    "subtotal",
]

IMAGE_NAMES = {
    "Buku Tulis": "buku_tulis.jpg",
    "Pulpen": "pulpen.jpg",
    "Stabilo": "stabilo.jpg",
    "Tempat Pensil": "tempat_pensil.jpg",
    "Kalkulator": "kalkulator.jpg",
    "Map Dokumen": "map_dokumen.jpg",
    "Penggaris": "penggaris.jpg",
    "Spidol": "spidol.jpg",
    "Sticky Notes": "sticky_notes.jpg",
    "Flashdisk 32GB": "flashdisk.jpg",
}


# ==========================================
# HELPER FORMAT, GAMBAR & DATA
# ==========================================

def format_rupiah(amount, with_prefix=True):
    try:
        val = float(amount)
        if np.isnan(val) or np.isinf(val):
            val = 0.0
    except (TypeError, ValueError):
        val = 0.0
    formatted = f"{val:,.0f}".replace(",", ".")
    return f"Rp{formatted}" if with_prefix else formatted


def normalize_customer_key(name):
    return " ".join(str(name or "").strip().lower().split())


def is_valid_customer_password(password):
    pwd = str(password or "")
    return pwd.startswith("cust") and len(pwd) > len("cust")


def slugify_filename(text):
    clean = re.sub(r"[^a-zA-Z0-9]+", "_", str(text or "").strip().lower()).strip("_")
    return clean or "produk"


def save_uploaded_product_image(uploaded_file, product_name, product_id):
    if uploaded_file is None:
        return ""

    os.makedirs(ASSETS_DIR, exist_ok=True)
    _, ext = os.path.splitext(uploaded_file.name or "")
    ext = ext.lower() if ext else ".jpg"
    if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
        ext = ".jpg"

    base_name = slugify_filename(product_name)
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    filename = f"{base_name}_{int(product_id)}_{timestamp}{ext}"
    save_path = os.path.join(ASSETS_DIR, filename)

    with open(save_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return filename


def resolve_product_image_path(product_row):
    gambar_col = str(product_row.get("gambar", "") or "").strip()
    if gambar_col:
        candidate = os.path.join(ASSETS_DIR, os.path.basename(gambar_col))
        if os.path.exists(candidate):
            return candidate

    product_name = str(product_row.get("nama", "") or "").strip()
    mapped_file = IMAGE_NAMES.get(product_name)
    if mapped_file:
        candidate = os.path.join(ASSETS_DIR, mapped_file)
        if os.path.exists(candidate):
            return candidate

    return None


def prepare_data():
    os.makedirs("data", exist_ok=True)
    os.makedirs(ASSETS_DIR, exist_ok=True)

    if not os.path.exists(ORDER_FILE):
        pd.DataFrame(columns=ORDER_COLUMNS).to_csv(ORDER_FILE, index=False)

    if not os.path.exists(DETAIL_FILE):
        pd.DataFrame(columns=DETAIL_COLUMNS).to_csv(DETAIL_FILE, index=False)


def read_csv_safe(file_path, columns):
    try:
        df = pd.read_csv(file_path)
        for col in columns:
            if col not in df.columns:
                df[col] = ""
        return df[columns] if all(col in df.columns for col in columns) else df
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return pd.DataFrame(columns=columns)


def get_products_clean():
    df = load_products()
    if df.empty:
        return pd.DataFrame(columns=["id", "nama", "harga", "stok", "kategori", "gambar"])

    cleaned = df.copy()
    cleaned["id"] = pd.to_numeric(cleaned["id"], errors="coerce")
    cleaned = cleaned.dropna(subset=["id"])
    cleaned["id"] = cleaned["id"].astype(int)
    cleaned["nama"] = cleaned["nama"].astype(str).str.strip()
    cleaned["harga"] = pd.to_numeric(cleaned["harga"], errors="coerce").fillna(0).astype(float)
    cleaned["stok"] = pd.to_numeric(cleaned["stok"], errors="coerce").fillna(0).astype(int)

    if "kategori" not in cleaned.columns:
        cleaned["kategori"] = "Perlengkapan"
    else:
        cleaned["kategori"] = cleaned["kategori"].fillna("Perlengkapan").astype(str).str.strip()

    if "gambar" not in cleaned.columns:
        cleaned["gambar"] = ""
    else:
        cleaned["gambar"] = cleaned["gambar"].fillna("").astype(str).str.strip()

    return cleaned.reset_index(drop=True)


def get_orders_clean():
    df = read_csv_safe(ORDER_FILE, ORDER_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=ORDER_COLUMNS)

    cleaned = df.copy()
    cleaned["id_pesanan"] = cleaned["id_pesanan"].astype(str).str.strip()
    cleaned["username_nasabah"] = cleaned["username_nasabah"].astype(str).str.strip().str.lower()
    cleaned["nama_pelanggan"] = cleaned["nama_pelanggan"].astype(str).str.strip()
    cleaned["alamat"] = cleaned["alamat"].astype(str).str.strip()
    cleaned["no_hp"] = cleaned["no_hp"].astype(str).str.strip()
    cleaned["metode_pembayaran"] = cleaned["metode_pembayaran"].astype(str).str.strip()
    cleaned["status"] = cleaned["status"].fillna("Diproses").astype(str).str.strip()
    for col in ["total_belanja", "diskon", "total_pembayaran"]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(0.0).astype(float)
    return cleaned


def get_details_clean():
    df = read_csv_safe(DETAIL_FILE, DETAIL_COLUMNS)
    if df.empty:
        return pd.DataFrame(columns=DETAIL_COLUMNS)

    cleaned = df.copy()
    cleaned["id_pesanan"] = cleaned["id_pesanan"].astype(str).str.strip()
    cleaned["id_produk"] = pd.to_numeric(cleaned["id_produk"], errors="coerce").fillna(0).astype(int)
    cleaned["nama_produk"] = cleaned["nama_produk"].astype(str).str.strip()
    cleaned["harga"] = pd.to_numeric(cleaned["harga"], errors="coerce").fillna(0.0).astype(float)
    cleaned["jumlah"] = pd.to_numeric(cleaned["jumlah"], errors="coerce").fillna(0).astype(int)
    cleaned["subtotal"] = pd.to_numeric(cleaned["subtotal"], errors="coerce").fillna(0.0).astype(float)
    return cleaned


def get_sold_items_count(orders_df, details_df):
    if details_df.empty or "jumlah" not in details_df.columns:
        return 0

    active_details = details_df.copy()

    if not orders_df.empty and "status" in orders_df.columns:
        valid_orders = orders_df[orders_df["status"] != "Dibatalkan"]
        if "id_pesanan" in active_details.columns and "id_pesanan" in valid_orders.columns:
            active_details = active_details[
                active_details["id_pesanan"].astype(str).isin(valid_orders["id_pesanan"].astype(str))
            ]

    return int(
        pd.to_numeric(active_details["jumlah"], errors="coerce")
        .fillna(0)
        .sum()
    )


def build_cart_summary(cart_dict, products_df):
    rows = []
    subtotals = []

    for product_id, quantity in cart_dict.items():
        matched = products_df[products_df["id"] == int(product_id)]
        if matched.empty:
            continue

        item = matched.iloc[0]
        harga = float(item["harga"])
        qty = int(quantity)
        subtotal = float(calculate_subtotal(harga, qty))

        subtotals.append(subtotal)
        rows.append({
            "id_produk": int(product_id),
            "nama_produk": str(item["nama"]),
            "harga": harga,
            "jumlah": qty,
            "subtotal": subtotal,
        })

    total = float(calculate_total(subtotals))
    discount = float(calculate_discount(total))
    final_total = float(calculate_final_total(total))

    return rows, total, discount, final_total


def sync_stock_on_status_change(order_id, old_status, new_status, products_df, details_df):
    old_s = str(old_status).strip()
    new_s = str(new_status).strip()

    if old_s == new_s:
        return products_df

    order_items = details_df[details_df["id_pesanan"].astype(str) == str(order_id)]
    if order_items.empty:
        return products_df

    updated_products = products_df.copy()

    # Dari aktif ke Dibatalkan -> kembalikan stok
    if old_s != "Dibatalkan" and new_s == "Dibatalkan":
        for _, item in order_items.iterrows():
            pid = int(item["id_produk"])
            qty = int(item["jumlah"])
            mask = updated_products["id"] == pid
            if mask.any():
                updated_products.loc[mask, "stok"] = (
                    updated_products.loc[mask, "stok"].astype(int) + qty
                )
            else:
                new_row = pd.DataFrame([{
                    "id": pid,
                    "nama": str(item["nama_produk"]),
                    "harga": float(item["harga"]),
                    "stok": qty,
                    "kategori": "Perlengkapan",
                    "gambar": "",
                }])
                updated_products = pd.concat([updated_products, new_row], ignore_index=True)

    # Dari Dibatalkan kembali ke aktif -> kurangi stok lagi
    elif old_s == "Dibatalkan" and new_s != "Dibatalkan":
        for _, item in order_items.iterrows():
            pid = int(item["id_produk"])
            qty = int(item["jumlah"])
            mask = updated_products["id"] == pid
            if mask.any():
                current_stock = int(updated_products.loc[mask, "stok"].iloc[0])
                updated_products.loc[mask, "stok"] = max(0, current_stock - qty)

    updated_products.to_csv(PRODUCT_FILE, index=False)
    return updated_products


def add_to_cart(product_id, stock):
    current = int(st.session_state.cart.get(int(product_id), 0))
    if current < int(stock):
        st.session_state.cart[int(product_id)] = current + 1
        st.toast("Produk berhasil ditambahkan ke keranjang!")
    else:
        st.toast("Stok produk tidak mencukupi!")


# ==========================================
# INISIALISASI & SESSION STATE
# ==========================================

prepare_data()

if "cart" not in st.session_state:
    st.session_state.cart = {}

if "last_order" not in st.session_state:
    st.session_state.last_order = None

if "show_order_celebration" not in st.session_state:
    st.session_state.show_order_celebration = False

if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False

if "customer_session" not in st.session_state:
    st.session_state.customer_session = None


# ==========================================
# JUDUL & SIDEBAR
# ==========================================

st.title("🛍️ MiniStore")
st.subheader("Sistem Pemesanan Perlengkapan Mahasiswa")

with st.sidebar:
    # --- LOGIN NASABAH (TANPA FILE BARU) ---
    st.subheader("👤 Login Nasabah")

    if st.session_state.customer_session is None:
        with st.form("login_nasabah_form"):
            cust_name_input = st.text_input("Nama / Username Nasabah")
            cust_pass_input = st.text_input("Password Nasabah", type="password")
            login_cust_btn = st.form_submit_button("Masuk Nasabah")

            if login_cust_btn:
                clean_display_name = " ".join(cust_name_input.strip().split())
                normalized_key = normalize_customer_key(cust_name_input)

                if not normalized_key:
                    st.error("Nama / username nasabah wajib diisi.")
                elif not is_valid_customer_password(cust_pass_input):
                    st.error("Password nasabah wajib diawali 'cust' (contoh: cust123).")
                else:
                    st.session_state.customer_session = {
                        "key": normalized_key,
                        "display_name": clean_display_name,
                    }
                    st.success(f"Selamat datang, {clean_display_name}!")
                    st.rerun()

        st.caption("Nama bebas (disamakan huruf kecil), password wajib diawali `cust` (misal: `cust123`).")

    else:
        cust = st.session_state.customer_session
        st.success(f"Login sebagai: **{cust['display_name']}**")
        st.caption(f"ID Riwayat: `{cust['key']}`")
        if st.button("Logout Nasabah"):
            st.session_state.customer_session = None
            st.rerun()

    st.divider()

    # --- LOGIN ADMIN ---
    st.subheader("🔐 Login Admin")

    if not st.session_state.admin_logged_in:
        with st.form("login_admin_form"):
            admin_user = st.text_input("Username")
            admin_pass = st.text_input("Password", type="password")
            login_admin_btn = st.form_submit_button("Login")

            if login_admin_btn:
                if admin_user.strip() == "admin" and admin_pass == "ministore123":
                    st.session_state.admin_logged_in = True
                    st.success("Login berhasil!")
                    st.rerun()
                else:
                    st.error("Username atau password salah.")
    else:
        st.success("Admin sudah login.")
        if st.button("Logout Admin"):
            st.session_state.admin_logged_in = False
            st.rerun()

    st.divider()

    menu_options = ["Beranda", "Katalog Produk", "Keranjang"]

    if st.session_state.customer_session is not None:
        menu_options.append("Riwayat Pesanan Saya")

    if st.session_state.admin_logged_in:
        menu_options.append("Admin")

    menu = st.selectbox("Pilih Menu", menu_options)

products = get_products_clean()
orders = get_orders_clean()
details = get_details_clean()


# ==========================================
# BERANDA
# ==========================================

if menu == "Beranda":
    st.header("Selamat Datang di MiniStore!")
    st.write("Temukan berbagai perlengkapan mahasiswa dengan harga terjangkau.")

    sold_items_count = get_sold_items_count(orders, details)

    col1, col2, col3 = st.columns(3)
    col1.metric("Jumlah Produk", len(products))
    col2.metric("Jumlah Pesanan", len(orders))
    col3.metric("Produk Terjual", f"{sold_items_count} item")

    st.info("Kunjungi Katalog Produk untuk mulai berbelanja!")


# ==========================================
# KATALOG PRODUK + RESUME BELANJA
# ==========================================

elif menu == "Katalog Produk":
    st.header("🛒 Katalog Produk")

    if not products.empty and st.session_state.cart:
        valid_ids = set(products["id"].astype(int).tolist())
        st.session_state.cart = {
            int(pid): int(qty)
            for pid, qty in st.session_state.cart.items()
            if int(pid) in valid_ids and int(qty) > 0
        }

    cart_rows, cart_total, cart_discount, cart_final = build_cart_summary(
        st.session_state.cart, products
    )

    with st.expander(
        f"🧾 Resume Belanja Sementara ({sum(r['jumlah'] for r in cart_rows)} item)",
        expanded=bool(cart_rows),
    ):
        if not cart_rows:
            st.caption(
                "Belum ada produk di keranjang. Klik **Tambah ke Keranjang** "
                "pada produk di bawah untuk melihat ringkasan belanja."
            )
        else:
            resume_df = pd.DataFrame([
                {
                    "Produk": r["nama_produk"],
                    "Harga Satuan": format_rupiah(r["harga"]),
                    "Jumlah": r["jumlah"],
                    "Subtotal": format_rupiah(r["subtotal"]),
                }
                for r in cart_rows
            ])
            st.dataframe(resume_df, use_container_width=True, hide_index=True)

            r_col1, r_col2, r_col3 = st.columns(3)
            r_col1.metric("Total Belanja", format_rupiah(cart_total))
            r_col2.metric("Potongan / Voucher", format_rupiah(cart_discount))
            r_col3.metric("Estimasi Bayar", format_rupiah(cart_final))

    st.divider()

    filter_col1, filter_col2, filter_col3 = st.columns([2.5, 1.5, 1])

    with filter_col1:
        search = st.text_input("🔍 Cari nama produk")

    with filter_col2:
        categories = ["Semua Kategori"]
        if not products.empty and "kategori" in products.columns:
            existing_cats = sorted(
                c for c in products["kategori"].dropna().astype(str).unique() if c.strip()
            )
            categories.extend(existing_cats)
        selected_category = st.selectbox("Kategori", categories)

    with filter_col3:
        num_cols = st.selectbox(
            "Jumlah Kolom",
            options=[2, 3, 4],
            index=1,
            format_func=lambda x: f"{x} Kolom",
        )

    filtered_products = products.copy()

    if search and not filtered_products.empty:
        filtered_products = filtered_products[
            filtered_products["nama"].str.contains(search, case=False, na=False)
        ]

    if selected_category != "Semua Kategori" and not filtered_products.empty:
        filtered_products = filtered_products[
            filtered_products["kategori"] == selected_category
        ]

    if filtered_products.empty:
        st.warning("Produk tidak ditemukan.")
    else:
        for i in range(0, len(filtered_products), num_cols):
            cols = st.columns(num_cols)

            for j, col in enumerate(cols):
                index = i + j
                if index < len(filtered_products):
                    product = filtered_products.iloc[index]
                    pid = int(product["id"])
                    stock = int(product["stok"])

                    with col:
                        image_path = resolve_product_image_path(product)

                        if image_path:
                            st.image(image_path, use_container_width=True)
                        else:
                            st.caption("Gambar belum tersedia.")

                        st.markdown(f"**{product['nama']}**")
                        st.caption(f"Kategori: {product['kategori']}")
                        st.caption(f"Harga: {format_rupiah(product['harga'])}")
                        st.caption(f"Stok: {stock}")

                        in_cart = int(st.session_state.cart.get(pid, 0))
                        if in_cart > 0:
                            st.caption(f"Di keranjang: {in_cart} item")

                        st.button(
                            "Tambah ke Keranjang",
                            key=f"produk_{pid}",
                            disabled=stock <= 0 or in_cart >= stock,
                            on_click=add_to_cart,
                            args=(pid, stock),
                            use_container_width=True,
                        )

                        st.divider()


# ==========================================
# KERANJANG BELANJA & CHECKOUT
# ==========================================

elif menu == "Keranjang":
    st.header("🛍️ Keranjang Belanja")

    if st.session_state.show_order_celebration:
        st.balloons()
        st.toast("🎉 Selamat, pesanan Anda berhasil!", icon="✅")
        st.session_state.show_order_celebration = False

    if st.session_state.last_order is not None:
        last_ord = st.session_state.last_order
        st.success(
            f"🎉 **Selamat, pesanan Anda berhasil!** "
            f"Terima kasih **{last_ord['nama_pelanggan']}**, "
            f"pesanan dengan ID **`{last_ord['id_pesanan']}`** telah diproses."
        )

        with st.expander("🧾 Bukti & Rincian Pesanan Terakhir", expanded=True):
            st.write(f"**Tanggal Pesanan:** {last_ord['tanggal']}")
            st.write(f"**Nama Pemesan:** {last_ord['nama_pelanggan']}")
            st.write(f"**Alamat Pengiriman:** {last_ord['alamat']}")
            st.write(f"**No. yang Bisa Dihubungi:** {last_ord['no_hp']}")
            st.write(f"**Metode Pembayaran:** {last_ord['metode_pembayaran']}")
            st.write(f"**Status:** {last_ord['status']}")
            st.dataframe(
                pd.DataFrame(last_ord["items"]),
                use_container_width=True,
                hide_index=True,
            )
            st.write(f"**Total Belanja:** {format_rupiah(last_ord['total_belanja'])}")
            st.write(f"**Potongan / Voucher:** {format_rupiah(last_ord['diskon'])}")
            st.write(f"**Total Pembayaran:** {format_rupiah(last_ord['total_pembayaran'])}")

        if st.button("Tutup Notifikasi Pesanan"):
            st.session_state.last_order = None
            st.rerun()

        st.divider()

    cart = st.session_state.cart

    if not cart:
        st.info("Keranjang belanja masih kosong.")
    else:
        top_action_col1, top_action_col2 = st.columns([3, 1])
        with top_action_col1:
            st.subheader("Atur Jumlah Item di Keranjang")
        with top_action_col2:
            if st.button("Kosongkan Keranjang", use_container_width=True):
                st.session_state.cart = {}
                st.rerun()

        for product_id in list(cart.keys()):
            pid = int(product_id)
            matched = products[products["id"] == pid]

            if matched.empty:
                del st.session_state.cart[product_id]
                continue

            product = matched.iloc[0]
            actual_stock = int(product["stok"])
            if actual_stock <= 0:
                st.warning(f"Stok **{product['nama']}** sudah habis dan dihapus dari keranjang.")
                del st.session_state.cart[product_id]
                continue

            current_qty = min(int(cart[product_id]), actual_stock)

            col1, col2, col3, col4 = st.columns([3, 2, 2, 1])

            with col1:
                st.write(f"**{product['nama']}**")
                st.caption(f"Sisa stok: {actual_stock}")

            with col2:
                st.write("Harga Satuan")
                st.write(f"**{format_rupiah(product['harga'])}**")

            with col3:
                quantity = st.number_input(
                    "Jumlah",
                    min_value=1,
                    max_value=actual_stock,
                    value=current_qty,
                    key=f"jumlah_{pid}",
                )
                st.session_state.cart[product_id] = int(quantity)

            with col4:
                st.write("")
                if st.button("Hapus", key=f"hapus_{pid}"):
                    del st.session_state.cart[product_id]
                    st.rerun()

        cart_rows, total, discount, final_total = build_cart_summary(
            st.session_state.cart, products
        )

        st.divider()
        st.subheader("Rincian Item & Pembayaran")

        if cart_rows:
            detail_table = pd.DataFrame([
                {
                    "Nama Produk": r["nama_produk"],
                    "Harga Satuan": format_rupiah(r["harga"]),
                    "Jumlah": r["jumlah"],
                    "Subtotal": format_rupiah(r["subtotal"]),
                }
                for r in cart_rows
            ])
            st.dataframe(detail_table, use_container_width=True, hide_index=True)

        rate = (discount / total) if total > 0 else 0.0

        sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
        sum_col1.metric("Total Item", sum(r["jumlah"] for r in cart_rows))
        sum_col2.metric("Total Belanja", format_rupiah(total))
        sum_col3.metric(f"Voucher ({rate * 100:.0f}%)", f"-{format_rupiah(discount)}")
        sum_col4.metric("Total Pembayaran", format_rupiah(final_total))

        st.success(f"Total yang harus dibayarkan: **{format_rupiah(final_total)}**")

        # --- FORM CHECKOUT ---
        st.divider()
        st.subheader("Konfirmasi & Checkout")

        cust_session = st.session_state.customer_session
        default_nama = cust_session["display_name"] if cust_session else ""

        with st.form("checkout_form"):
            customer = st.text_input("Nama Pemesan", value=default_nama)
            alamat = st.text_area("Alamat Pengiriman", height=80)
            no_hp = st.text_input("Nomor yang Bisa Dihubungi (HP / WhatsApp)")
            metode_pembayaran = st.radio(
                "Metode Pembayaran",
                options=["Transfer Langsung", "COD"],
                horizontal=True,
            )
            yakin_beli = st.checkbox(
                "Saya sudah memeriksa rincian produk, jumlah, dan total harga, "
                "serta sudah yakin untuk membeli produk-produk ini."
            )

            checkout = st.form_submit_button("Buat Pesanan")

            if checkout:
                clean_customer = " ".join(customer.strip().split())
                clean_alamat = alamat.strip()
                clean_hp = no_hp.strip()

                if not clean_customer:
                    st.error("Nama pemesan harus diisi terlebih dahulu.")
                elif not clean_alamat:
                    st.error("Alamat pengiriman harus diisi terlebih dahulu.")
                elif not clean_hp:
                    st.error("Nomor yang bisa dihubungi harus diisi terlebih dahulu.")
                elif not yakin_beli:
                    st.warning(
                        "Silakan centang kotak konfirmasi terlebih dahulu "
                        "untuk menyatakan bahwa Anda sudah yakin membeli produk ini."
                    )
                else:
                    current_products = get_products_clean()
                    valid = True

                    for product_id, quantity in st.session_state.cart.items():
                        pid = int(product_id)
                        qty = int(quantity)
                        matched = current_products[current_products["id"] == pid]
                        if matched.empty or int(matched.iloc[0]["stok"]) < qty:
                            valid = False
                            break

                    if not valid:
                        st.error(
                            "Stok tidak mencukupi. "
                            "Silakan periksa kembali jumlah item di keranjang."
                        )
                    else:
                        final_rows, final_sub, final_disc, final_pay = build_cart_summary(
                            st.session_state.cart, current_products
                        )

                        order_id = datetime.now().strftime("ORD%Y%m%d%H%M%S%f")
                        order_date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        recorded_key = (
                            cust_session["key"]
                            if cust_session is not None
                            else normalize_customer_key(clean_customer) or "tamu"
                        )

                        new_order = {
                            "id_pesanan": order_id,
                            "tanggal": order_date,
                            "username_nasabah": recorded_key,
                            "nama_pelanggan": clean_customer,
                            "alamat": clean_alamat,
                            "no_hp": clean_hp,
                            "metode_pembayaran": metode_pembayaran,
                            "total_belanja": final_sub,
                            "diskon": final_disc,
                            "total_pembayaran": final_pay,
                            "status": "Diproses",
                        }

                        updated_orders = pd.concat(
                            [orders, pd.DataFrame([new_order])],
                            ignore_index=True,
                        )
                        updated_orders.to_csv(ORDER_FILE, index=False)

                        new_details = []
                        for r in final_rows:
                            pid = int(r["id_produk"])
                            qty = int(r["jumlah"])
                            new_details.append({
                                "id_pesanan": order_id,
                                "id_produk": pid,
                                "nama_produk": r["nama_produk"],
                                "harga": float(r["harga"]),
                                "jumlah": qty,
                                "subtotal": float(r["subtotal"]),
                            })
                            current_products.loc[
                                current_products["id"] == pid, "stok"
                            ] = (
                                current_products.loc[current_products["id"] == pid, "stok"].astype(int)
                                - qty
                            )

                        current_products.to_csv(PRODUCT_FILE, index=False)

                        updated_details = pd.concat(
                            [details, pd.DataFrame(new_details)],
                            ignore_index=True,
                        )
                        updated_details.to_csv(DETAIL_FILE, index=False)

                        st.session_state.last_order = {
                            "id_pesanan": order_id,
                            "tanggal": order_date,
                            "nama_pelanggan": clean_customer,
                            "alamat": clean_alamat,
                            "no_hp": clean_hp,
                            "metode_pembayaran": metode_pembayaran,
                            "status": "Diproses",
                            "total_belanja": final_sub,
                            "diskon": final_disc,
                            "total_pembayaran": final_pay,
                            "items": [
                                {
                                    "Produk": d["nama_produk"],
                                    "Harga Satuan": format_rupiah(d["harga"]),
                                    "Jumlah": d["jumlah"],
                                    "Subtotal": format_rupiah(d["subtotal"]),
                                }
                                for d in new_details
                            ],
                        }
                        st.session_state.show_order_celebration = True
                        st.session_state.cart = {}
                        st.rerun()


# ==========================================
# RIWAYAT PESANAN NASABAH
# ==========================================

elif menu == "Riwayat Pesanan Saya":
    st.header("📦 Riwayat Pesanan Saya")

    if st.session_state.customer_session is None:
        st.warning("Silakan login sebagai nasabah terlebih dahulu di sidebar.")
    else:
        cust_key = st.session_state.customer_session["key"]
        my_orders = orders[orders["username_nasabah"] == cust_key].copy()

        if my_orders.empty:
            st.info("Anda belum memiliki riwayat pesanan.")
        else:
            display_my_orders = my_orders[[
                "id_pesanan",
                "tanggal",
                "nama_pelanggan",
                "alamat",
                "no_hp",
                "metode_pembayaran",
                "total_belanja",
                "diskon",
                "total_pembayaran",
                "status",
            ]].copy()

            for col in ["total_belanja", "diskon", "total_pembayaran"]:
                display_my_orders[col] = display_my_orders[col].apply(format_rupiah)

            st.dataframe(display_my_orders, use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("Rincian Barang per Pesanan")

            order_ids = my_orders["id_pesanan"].tolist()
            selected_my_order = st.selectbox("Pilih ID Pesanan", order_ids)

            order_items = details[details["id_pesanan"] == str(selected_my_order)].copy()

            if order_items.empty:
                st.caption("Rincian item tidak ditemukan untuk pesanan ini.")
            else:
                display_items = order_items[["nama_produk", "harga", "jumlah", "subtotal"]].copy()
                display_items["harga"] = display_items["harga"].apply(format_rupiah)
                display_items["subtotal"] = display_items["subtotal"].apply(format_rupiah)
                display_items.columns = ["Nama Produk", "Harga Satuan", "Jumlah", "Subtotal"]
                st.dataframe(display_items, use_container_width=True, hide_index=True)


# ==========================================
# DASHBOARD ADMIN
# ==========================================

elif menu == "Admin":
    if not st.session_state.admin_logged_in:
        st.warning("Silakan login sebagai admin terlebih dahulu di sidebar.")
    else:
        st.header("📊 Dashboard Admin")

        active_orders = (
            orders[orders["status"] != "Dibatalkan"]
            if not orders.empty and "status" in orders.columns
            else orders
        )

        total_sales = (
            pd.to_numeric(active_orders["total_pembayaran"], errors="coerce").fillna(0).sum()
            if not active_orders.empty
            else 0.0
        )

        sold_items_count = get_sold_items_count(orders, details)

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Jumlah Produk", len(products))
        col2.metric("Jumlah Pesanan", len(orders))
        col3.metric("Produk Terjual", f"{sold_items_count} item")
        col4.metric("Total Penjualan", format_rupiah(total_sales))

        st.divider()

        # --- KELOLA PRODUK ---
        st.subheader("📦 Kelola Produk")

        with st.expander("Tambah Produk Baru"):
            with st.form("add_product_form"):
                nama = st.text_input("Nama Produk")
                harga = st.number_input("Harga", min_value=0, step=1000)
                stok = st.number_input("Stok", min_value=0, step=1)
                kategori = st.selectbox(
                    "Kategori",
                    ["Alat Tulis", "Aksesoris", "Elektronik", "Perlengkapan"],
                )
                gambar_upload = st.file_uploader(
                    "Upload Gambar Produk (Opsional)",
                    type=["jpg", "jpeg", "png", "webp"],
                )
                submit = st.form_submit_button("Simpan Produk")

                if submit:
                    clean_nama = " ".join(nama.strip().split())
                    existing_names = (
                        products["nama"].astype(str).str.strip().str.lower().tolist()
                        if not products.empty
                        else []
                    )

                    if not clean_nama:
                        st.error("Nama produk harus diisi.")
                    elif clean_nama.lower() in existing_names:
                        st.error("Nama produk sudah tersedia.")
                    else:
                        new_id = int(products["id"].max()) + 1 if not products.empty else 1
                        saved_filename = save_uploaded_product_image(
                            gambar_upload, clean_nama, new_id
                        )

                        new_product = pd.DataFrame([{
                            "id": new_id,
                            "nama": clean_nama,
                            "harga": float(harga),
                            "stok": int(stok),
                            "kategori": kategori,
                            "gambar": saved_filename,
                        }])
                        updated_products = pd.concat([products, new_product], ignore_index=True)
                        updated_products.to_csv(PRODUCT_FILE, index=False)
                        st.success("Produk berhasil ditambahkan!")
                        st.rerun()

        with st.expander("Edit Harga dan Stok Produk"):
            if not products.empty:
                selected = st.selectbox("Pilih Produk", products["nama"].tolist(), key="edit_prod_sel")
                item = products[products["nama"] == selected].iloc[0]

                with st.form("edit_product_form"):
                    new_price = st.number_input(
                        "Harga Baru",
                        min_value=0,
                        value=int(float(item["harga"])),
                        step=1000,
                    )
                    new_stock = st.number_input(
                        "Stok Baru",
                        min_value=0,
                        value=int(item["stok"]),
                        step=1,
                    )
                    update = st.form_submit_button("Perbarui Produk")

                    if update:
                        updated_products = products.copy()
                        updated_products.loc[updated_products["nama"] == selected, "harga"] = float(new_price)
                        updated_products.loc[updated_products["nama"] == selected, "stok"] = int(new_stock)
                        updated_products.to_csv(PRODUCT_FILE, index=False)
                        st.success("Produk berhasil diperbarui!")
                        st.rerun()
            else:
                st.caption("Belum ada produk untuk diedit.")

        with st.expander("Hapus Produk"):
            if not products.empty:
                selected_delete = st.selectbox(
                    "Pilih produk yang ingin dihapus",
                    products["nama"].tolist(),
                    key="delete_product",
                )
                if st.button("Hapus Produk Ini"):
                    updated_products = products[products["nama"] != selected_delete].copy()
                    updated_products.to_csv(PRODUCT_FILE, index=False)
                    st.success("Produk berhasil dihapus!")
                    st.rerun()
            else:
                st.caption("Belum ada produk untuk dihapus.")

        st.subheader("Daftar Produk")
        display_products = products.copy()
        if not display_products.empty:
            display_products["harga"] = display_products["harga"].apply(format_rupiah)
        st.dataframe(display_products, use_container_width=True, hide_index=True)

        st.divider()

        # --- DAFTAR PESANAN & PENGEMBALIAN STOK ---
        st.subheader("📋 Daftar Pesanan")

        if orders.empty:
            st.info("Belum ada pesanan.")
        else:
            display_orders = orders.copy()
            for col in ["total_belanja", "diskon", "total_pembayaran"]:
                display_orders[col] = display_orders[col].apply(format_rupiah)

            st.dataframe(display_orders, use_container_width=True, hide_index=True)

            st.markdown("#### Ubah Status Pesanan")
            order_id_list = orders["id_pesanan"].tolist()
            selected_order = st.selectbox("Pilih Nomor Pesanan", order_id_list)

            current_order_row = orders[orders["id_pesanan"] == selected_order].iloc[0]
            current_status = str(current_order_row["status"])
            status_options = ["Diproses", "Dikirim", "Selesai", "Dibatalkan"]
            default_status_idx = (
                status_options.index(current_status)
                if current_status in status_options
                else 0
            )

            selected_status = st.selectbox(
                "Ubah Status Pesanan",
                status_options,
                index=default_status_idx,
            )

            if st.button("Simpan Status"):
                updated_orders = orders.copy()
                updated_orders.loc[
                    updated_orders["id_pesanan"] == selected_order, "status"
                ] = selected_status
                updated_orders.to_csv(ORDER_FILE, index=False)

                sync_stock_on_status_change(
                    order_id=selected_order,
                    old_status=current_status,
                    new_status=selected_status,
                    products_df=products,
                    details_df=details,
                )

                st.success("Status pesanan diperbarui dan stok telah disinkronkan!")
                st.rerun()

            st.markdown("#### Rincian Barang Pesanan Terpilih")
            selected_order_items = details[details["id_pesanan"] == str(selected_order)].copy()
            if selected_order_items.empty:
                st.caption("Tidak ada rincian item untuk pesanan ini.")
            else:
                disp_items = selected_order_items[["nama_produk", "harga", "jumlah", "subtotal"]].copy()
                disp_items["harga"] = disp_items["harga"].apply(format_rupiah)
                disp_items["subtotal"] = disp_items["subtotal"].apply(format_rupiah)
                st.dataframe(disp_items, use_container_width=True, hide_index=True)

        st.divider()

        # --- GRAFIK DAN STATISTIK ---
        st.subheader("📈 Laporan Penjualan")

        if not active_orders.empty:
            sales_data = active_orders.copy()
            sales_data["tanggal"] = pd.to_datetime(sales_data["tanggal"], errors="coerce")
            sales_data = sales_data.dropna(subset=["tanggal"])

            if not sales_data.empty:
                daily_sales = (
                    sales_data.groupby(sales_data["tanggal"].dt.date)["total_pembayaran"]
                    .sum()
                    .reset_index()
                )

                chart = create_sales_chart(
                    daily_sales["tanggal"].astype(str).tolist(),
                    daily_sales["total_pembayaran"].tolist(),
                )
                st.pyplot(chart)

            if not details.empty:
                valid_details = details[
                    details["id_pesanan"].isin(active_orders["id_pesanan"])
                ]

                if not valid_details.empty:
                    best_products = (
                        valid_details.groupby("nama_produk")["jumlah"]
                        .sum()
                        .sort_values(ascending=False)
                    )

                    product_chart = create_product_chart(
                        best_products.index.tolist(),
                        best_products.values.tolist(),
                    )
                    st.pyplot(product_chart)

            st.subheader("Analisis Statistik Transaksi")
            amounts = (
                pd.to_numeric(sales_data["total_pembayaran"], errors="coerce")
                .dropna()
                .astype(float)
                .tolist()
            )
            analysis = analyze_transactions(amounts)

            if analysis:
                s_col1, s_col2 = st.columns(2)
                s_col1.metric("Rata-rata Transaksi", format_rupiah(analysis["rata_rata"]))
                s_col2.metric("Jumlah Transaksi", analysis["jumlah_transaksi"])

                st.write(f"Transaksi Terendah: {format_rupiah(analysis['transaksi_terendah'])}")
                st.write(f"Transaksi Tertinggi: {format_rupiah(analysis['transaksi_tertinggi'])}")
        else:
            st.info("Grafik dan analisis akan muncul setelah ada transaksi.")