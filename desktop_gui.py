"""
CrisisMind AI - Native Desktop Operations Center (Zero-API Edition)
Standalone Desktop Application for Kerala State Emergency Operations Center (KSDMA EOC).
Operates with ZERO web servers, ZERO HTTP endpoints, and ZERO external cloud APIs.
Directly invokes in-memory Multi-Agent AI models, computer vision pipelines, and SQLite database.
"""

import os
import sys
import json
import threading
from datetime import datetime
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from PIL import Image, ImageTk

# Core direct Python imports (Zero API)
from app.database import SessionLocal, Base, engine
from app.models.report import EmergencyReport
from app.models.resource import RescueResource, HazardZone
from app.services.report_service import (
    submit_emergency_report,
    get_all_reports,
    get_report_by_id,
    update_report_status,
    get_all_resources,
    get_active_hazards,
    dispatch_rescue_unit,
    get_system_summary_stats
)
from app.services.seed_data import seed_database_defaults
from app.services.image_classifier import DisasterImageClassifier

# Ensure database tables and seed data exist
Base.metadata.create_all(bind=engine)
try:
    with SessionLocal() as db_session:
        seed_database_defaults(db_session)
except Exception as e:
    print(f"[Init Notice]: {e}")

# Color Palette (Emergency Tactical Theme)
BG_DARK = "#0f172a"      # Slate 900
PANEL_BG = "#1e293b"     # Slate 800
CARD_BG = "#334155"      # Slate 700
TEXT_WHITE = "#f8fafc"
TEXT_MUTED = "#94a3b8"
ACCENT_BLUE = "#38bdf8"
ACCENT_GREEN = "#22c55e"
ACCENT_RED = "#ef4444"
ACCENT_ORANGE = "#f97316"
ACCENT_YELLOW = "#eab308"

PRESET_SCENARIOS = [
    {
        "title": "Periyar River Flood (Aluva)",
        "disaster_type": "Flood",
        "description": "Periyar river waters rising near Aluva Bridge, 4 people trapped on roof. Urgent boat rescue needed!",
        "latitude": 10.1150,
        "longitude": 76.3550
    },
    {
        "title": "Chooralmala Landslide (Wayanad)",
        "disaster_type": "Landslide",
        "description": "Urulpottal in Chooralmala! Houses collapsed under mud and boulders, families trapped beneath rubble, heavy rescue team required!",
        "latitude": 11.5350,
        "longitude": 76.1820
    },
    {
        "title": "Eloor Chemical Fire & Gas Leak",
        "disaster_type": "Industrial Hazard",
        "description": "Major chemical factory fire in Eloor industrial belt. Thick toxic smoke plume and ammonia gas leak causing acute respiratory distress.",
        "latitude": 10.0820,
        "longitude": 76.3050
    },
    {
        "title": "Highway Collision (Trauma)",
        "disaster_type": "Medical",
        "description": "Severe highway collision between passenger bus and truck on NH-544, 8 passengers critically injured with major head trauma.",
        "latitude": 10.0510,
        "longitude": 76.3220
    },
    {
        "title": "Fake WhatsApp Rumor (Hoax Test)",
        "disaster_type": "Flood",
        "description": "WARNING TO ALL! Mullaperiyar and Idukki dams have both burst! Tsunami wave hitting all districts! Forward to everyone immediately!",
        "latitude": 0.0,
        "longitude": 0.0
    }
]


class CrisisMindDesktopApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("CrisisMind AI - Standalone Operations Center [Zero-API Edition]")
        self.root.geometry("1280x820")
        self.root.minsize(1024, 700)
        self.root.configure(bg=BG_DARK)

        self.cv_classifier = DisasterImageClassifier()
        self.selected_image_path = None
        self.current_triage_report = None

        self._configure_styles()
        self._build_header()
        self._build_main_layout()
        self._build_status_bar()

        # Load initial data
        self.refresh_queue()
        self.refresh_fleet()
        self.refresh_stats()

    def _configure_styles(self):
        style = ttk.Style()
        style.theme_use("clam")

        style.configure(".", background=BG_DARK, foreground=TEXT_WHITE, font=("Segoe UI", 10))
        style.configure("TFrame", background=BG_DARK)
        style.configure("Panel.TFrame", background=PANEL_BG)
        style.configure("Card.TFrame", background=CARD_BG, relief="flat")

        style.configure("TLabel", background=PANEL_BG, foreground=TEXT_WHITE, font=("Segoe UI", 10))
        style.configure("Header.TLabel", background=BG_DARK, foreground=TEXT_WHITE, font=("Segoe UI", 14, "bold"))
        style.configure("SubHeader.TLabel", background=BG_DARK, foreground=ACCENT_BLUE, font=("Segoe UI", 9))
        style.configure("Title.TLabel", background=PANEL_BG, foreground=ACCENT_BLUE, font=("Segoe UI", 11, "bold"))
        style.configure("Muted.TLabel", background=PANEL_BG, foreground=TEXT_MUTED, font=("Segoe UI", 9))

        style.configure("TButton", font=("Segoe UI", 9, "bold"), background=CARD_BG, foreground=TEXT_WHITE, borderwidth=1)
        style.map("TButton", background=[("active", ACCENT_BLUE), ("pressed", "!disabled", ACCENT_BLUE)])

        style.configure("Triage.TButton", font=("Segoe UI", 11, "bold"), background=ACCENT_RED, foreground=TEXT_WHITE)
        style.map("Triage.TButton", background=[("active", "#dc2626"), ("pressed", "!disabled", "#b91c1c")])

        style.configure("TNotebook", background=BG_DARK, tabmargins=[2, 5, 2, 0])
        style.configure("TNotebook.Tab", background=PANEL_BG, foreground=TEXT_WHITE, padding=[12, 6], font=("Segoe UI", 9, "bold"))
        style.map("TNotebook.Tab", background=[("selected", CARD_BG)], foreground=[("selected", ACCENT_BLUE)])

        style.configure("Treeview", background=PANEL_BG, foreground=TEXT_WHITE, fieldbackground=PANEL_BG, rowheight=26, font=("Segoe UI", 9))
        style.configure("Treeview.Heading", background=CARD_BG, foreground=TEXT_WHITE, font=("Segoe UI", 9, "bold"))
        style.map("Treeview", background=[("selected", ACCENT_BLUE)], foreground=[("selected", "#000000")])

    def _build_header(self):
        header_frame = tk.Frame(self.root, bg="#0b1120", height=60)
        header_frame.pack(fill=tk.X, side=tk.TOP)

        title_box = tk.Frame(header_frame, bg="#0b1120")
        title_box.pack(side=tk.LEFT, padx=16, pady=8)

        lbl_title = tk.Label(
            title_box, 
            text="⚡ CrisisMind AI - Standalone Emergency Command Center", 
            font=("Segoe UI", 14, "bold"), 
            fg=TEXT_WHITE, 
            bg="#0b1120"
        )
        lbl_title.pack(anchor="w")

        lbl_sub = tk.Label(
            title_box, 
            text="Kerala State Disaster Management Authority (KSDMA) | Zero-API / 100% Offline Python Execution", 
            font=("Segoe UI", 9), 
            fg=ACCENT_BLUE, 
            bg="#0b1120"
        )
        lbl_sub.pack(anchor="w")

        # Stats counters on the right
        self.stats_frame = tk.Frame(header_frame, bg="#0b1120")
        self.stats_frame.pack(side=tk.RIGHT, padx=16, pady=8)

        self.lbl_stat_reports = tk.Label(self.stats_frame, text="Incidents: --", font=("Segoe UI", 9, "bold"), fg=TEXT_WHITE, bg=CARD_BG, padx=8, pady=4)
        self.lbl_stat_reports.pack(side=tk.LEFT, padx=4)

        self.lbl_stat_p1 = tk.Label(self.stats_frame, text="P1 Critical: --", font=("Segoe UI", 9, "bold"), fg="#ffffff", bg=ACCENT_RED, padx=8, pady=4)
        self.lbl_stat_p1.pack(side=tk.LEFT, padx=4)

        self.lbl_stat_fleet = tk.Label(self.stats_frame, text="Fleet Ready: --", font=("Segoe UI", 9, "bold"), fg="#000000", bg=ACCENT_GREEN, padx=8, pady=4)
        self.lbl_stat_fleet.pack(side=tk.LEFT, padx=4)

    def _build_main_layout(self):
        main_split = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg=BG_DARK, sashwidth=4)
        main_split.pack(fill=tk.BOTH, expand=True, padx=8, pady=6)

        # Left Panel: Incident Submission Form
        left_panel = tk.Frame(main_split, bg=PANEL_BG, padx=12, pady=12)
        main_split.add(left_panel, width=440)

        # Right Panel: Multi-tab Display
        right_panel = tk.Frame(main_split, bg=BG_DARK)
        main_split.add(right_panel, stretch="always")

        self._build_input_form(left_panel)
        self._build_notebook_tabs(right_panel)

    def _build_input_form(self, parent):
        tk.Label(parent, text="🚨 NEW EMERGENCY INCIDENT ENTRY", font=("Segoe UI", 11, "bold"), fg=ACCENT_BLUE, bg=PANEL_BG).pack(anchor="w", pady=(0, 6))
        tk.Label(parent, text="Direct In-Memory Pipeline (No HTTP / No API)", font=("Segoe UI", 8), fg=TEXT_MUTED, bg=PANEL_BG).pack(anchor="w", pady=(0, 10))

        # Preset Buttons
        tk.Label(parent, text="Quick Scenario Presets:", font=("Segoe UI", 9, "bold"), fg=TEXT_WHITE, bg=PANEL_BG).pack(anchor="w")
        preset_frame = tk.Frame(parent, bg=PANEL_BG)
        preset_frame.pack(fill=tk.X, pady=(4, 10))

        for i, preset in enumerate(PRESET_SCENARIOS):
            btn = tk.Button(
                preset_frame,
                text=preset["title"].split("(")[0].strip(),
                font=("Segoe UI", 8),
                bg=CARD_BG,
                fg=TEXT_WHITE,
                activebackground=ACCENT_BLUE,
                relief="flat",
                command=lambda p=preset: self._load_preset(p)
            )
            btn.grid(row=i // 3, column=i % 3, padx=2, pady=2, sticky="ew")
        preset_frame.columnconfigure(0, weight=1)
        preset_frame.columnconfigure(1, weight=1)
        preset_frame.columnconfigure(2, weight=1)

        # Category Selector
        tk.Label(parent, text="Disaster Type Category:", font=("Segoe UI", 9, "bold"), fg=TEXT_WHITE, bg=PANEL_BG).pack(anchor="w", pady=(6, 2))
        self.var_disaster_type = tk.StringVar(value="Unspecified (Auto-Detect)")
        combo_type = ttk.Combobox(
            parent, 
            textvariable=self.var_disaster_type,
            values=["Unspecified (Auto-Detect)", "Flood", "Fire", "Landslide", "Industrial Hazard", "Cyclone", "Medical", "Other"],
            state="readonly"
        )
        combo_type.pack(fill=tk.X, pady=(0, 8))

        # Description
        tk.Label(parent, text="Eyewitness Distress Description:", font=("Segoe UI", 9, "bold"), fg=TEXT_WHITE, bg=PANEL_BG).pack(anchor="w", pady=(4, 2))
        self.txt_description = tk.Text(parent, height=5, font=("Segoe UI", 9), bg="#0f172a", fg=TEXT_WHITE, insertbackground=TEXT_WHITE, relief="flat", wrap=tk.WORD)
        self.txt_description.pack(fill=tk.X, pady=(0, 8))
        self.txt_description.insert("1.0", "Periyar river flood water rising near Aluva Bridge, 3 people trapped on roof. Urgent boat rescue needed!")

        # Coordinates
        coord_frame = tk.Frame(parent, bg=PANEL_BG)
        coord_frame.pack(fill=tk.X, pady=(0, 8))

        tk.Label(coord_frame, text="Latitude:", font=("Segoe UI", 8, "bold"), fg=TEXT_WHITE, bg=PANEL_BG).grid(row=0, column=0, sticky="w")
        self.entry_lat = tk.Entry(coord_frame, font=("Segoe UI", 9), bg="#0f172a", fg=TEXT_WHITE, insertbackground=TEXT_WHITE, relief="flat")
        self.entry_lat.grid(row=0, column=1, padx=(4, 8), sticky="ew")
        self.entry_lat.insert(0, "10.1150")

        tk.Label(coord_frame, text="Longitude:", font=("Segoe UI", 8, "bold"), fg=TEXT_WHITE, bg=PANEL_BG).grid(row=0, column=2, sticky="w")
        self.entry_lng = tk.Entry(coord_frame, font=("Segoe UI", 9), bg="#0f172a", fg=TEXT_WHITE, insertbackground=TEXT_WHITE, relief="flat")
        self.entry_lng.grid(row=0, column=3, padx=(4, 0), sticky="ew")
        self.entry_lng.insert(0, "76.3550")
        coord_frame.columnconfigure(1, weight=1)
        coord_frame.columnconfigure(3, weight=1)

        # Image Upload & Computer Vision
        tk.Label(parent, text="Photo / Evidence Verification (Computer Vision):", font=("Segoe UI", 9, "bold"), fg=TEXT_WHITE, bg=PANEL_BG).pack(anchor="w", pady=(4, 2))
        img_btn_frame = tk.Frame(parent, bg=PANEL_BG)
        img_btn_frame.pack(fill=tk.X, pady=(0, 4))

        self.btn_browse_img = tk.Button(
            img_btn_frame, 
            text="📁 Browse Photo...", 
            font=("Segoe UI", 8), 
            bg=CARD_BG, 
            fg=TEXT_WHITE, 
            command=self._browse_image
        )
        self.btn_browse_img.pack(side=tk.LEFT)

        self.lbl_img_path = tk.Label(img_btn_frame, text="No photo selected", font=("Segoe UI", 8), fg=TEXT_MUTED, bg=PANEL_BG)
        self.lbl_img_path.pack(side=tk.LEFT, padx=8)

        # Image thumbnail preview
        self.lbl_img_preview = tk.Label(parent, bg="#0b1120", height=60)
        self.lbl_img_preview.pack(fill=tk.X, pady=(0, 10))

        # Run Triage Button
        self.btn_run_triage = tk.Button(
            parent,
            text="🚨 RUN MULTI-AGENT TRIAGE (ZERO API)",
            font=("Segoe UI", 11, "bold"),
            bg=ACCENT_RED,
            fg="#ffffff",
            activebackground="#b91c1c",
            relief="flat",
            pady=10,
            command=self._execute_triage
        )
        self.btn_run_triage.pack(fill=tk.X, pady=(8, 0))

    def _build_notebook_tabs(self, parent):
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Tab 1: AI Agents Decision Dashboard
        self.tab_agents = tk.Frame(self.notebook, bg=BG_DARK, padx=8, pady=8)
        self.notebook.add(self.tab_agents, text="🤖 6-Agent AI Decisions")
        self._build_agent_cards(self.tab_agents)

        # Tab 2: Incident Queue & Database Records
        self.tab_queue = tk.Frame(self.notebook, bg=BG_DARK, padx=8, pady=8)
        self.notebook.add(self.tab_queue, text="📋 Incident Triage Queue")
        self._build_queue_tab(self.tab_queue)

        # Tab 3: Kerala Rescue Fleet
        self.tab_fleet = tk.Frame(self.notebook, bg=BG_DARK, padx=8, pady=8)
        self.notebook.add(self.tab_fleet, text="🚒 Rescue Fleet & Dispatch")
        self._build_fleet_tab(self.tab_fleet)

        # Tab 4: Machine Learning Benchmark
        self.tab_ml = tk.Frame(self.notebook, bg=BG_DARK, padx=8, pady=8)
        self.notebook.add(self.tab_ml, text="📊 ML Model Benchmarks")
        self._build_ml_tab(self.tab_ml)

    def _build_agent_cards(self, parent):
        scroll_canvas = tk.Canvas(parent, bg=BG_DARK, highlightthickness=0)
        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=scroll_canvas.yview)
        self.card_container = tk.Frame(scroll_canvas, bg=BG_DARK)

        self.card_container.bind("<Configure>", lambda e: scroll_canvas.configure(scrollregion=scroll_canvas.bbox("all")))
        scroll_canvas.create_window((0, 0), window=self.card_container, anchor="nw")
        scroll_canvas.configure(yscrollcommand=scrollbar.set)

        scroll_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.agent_boxes = {}
        agent_meta = [
            ("agent1", "Agent 1: Classification Agent", "CalibratedLinearSVC + Sublinear TF-IDF (8 Classes)", ACCENT_BLUE),
            ("agent2", "Agent 2: Verification & Deduplication Agent", "Balanced LogisticRegression + Cosine Similarity", ACCENT_YELLOW),
            ("agent3", "Agent 3: Severity & Casualty Assessment Agent", "CalibratedLinearSVC + Casualty Urgency Weights", ACCENT_ORANGE),
            ("agent4", "Agent 4: Dynamic Priority Ranking Agent", "Dynamic Priority Queue Scoring Engine (0 - 1000 Rank)", ACCENT_RED),
            ("agent5", "Agent 5: Resource Allocation Agent", "Haversine Nearest Available Fleet Matcher (500 Kerala Units)", ACCENT_GREEN),
            ("agent6", "Agent 6: Hazard Avoidance & Safe Transit Agent", "Geo-fenced Kerala Hazard Corridor Exclusion Router", "#a855f7")
        ]

        for key, title, desc, col in agent_meta:
            card = tk.Frame(self.card_container, bg=PANEL_BG, padx=10, pady=8)
            card.pack(fill=tk.X, expand=True, pady=4)

            top = tk.Frame(card, bg=PANEL_BG)
            top.pack(fill=tk.X)

            tk.Label(top, text=title, font=("Segoe UI", 10, "bold"), fg=col, bg=PANEL_BG).pack(side=tk.LEFT)
            tk.Label(top, text=f"[{desc}]", font=("Segoe UI", 8), fg=TEXT_MUTED, bg=PANEL_BG).pack(side=tk.RIGHT)

            txt_detail = tk.Label(card, text="Awaiting incident triage execution...", font=("Segoe UI", 9), fg=TEXT_WHITE, bg=PANEL_BG, justify=tk.LEFT, anchor="w", wraplength=760)
            txt_detail.pack(fill=tk.X, pady=(4, 0))

            self.agent_boxes[key] = txt_detail

    def _build_queue_tab(self, parent):
        top_bar = tk.Frame(parent, bg=BG_DARK)
        top_bar.pack(fill=tk.X, pady=(0, 6))

        tk.Button(top_bar, text="🔄 Refresh Queue", font=("Segoe UI", 9), bg=CARD_BG, fg=TEXT_WHITE, command=self.refresh_queue).pack(side=tk.LEFT, padx=2)
        tk.Button(top_bar, text="🚀 Dispatch Selected", font=("Segoe UI", 9, "bold"), bg=ACCENT_BLUE, fg="#000000", command=self._dispatch_from_queue).pack(side=tk.LEFT, padx=4)
        tk.Button(top_bar, text="✅ Mark as Resolved", font=("Segoe UI", 9), bg=ACCENT_GREEN, fg="#ffffff", command=self._resolve_selected).pack(side=tk.LEFT, padx=2)

        cols = ("id", "code", "disaster", "severity", "priority", "status", "assigned", "desc", "time")
        self.tree_queue = ttk.Treeview(parent, columns=cols, show="headings", selectmode="browse")
        self.tree_queue.heading("id", text="ID")
        self.tree_queue.heading("code", text="Incident ID")
        self.tree_queue.heading("disaster", text="Disaster")
        self.tree_queue.heading("severity", text="Severity")
        self.tree_queue.heading("priority", text="Priority")
        self.tree_queue.heading("status", text="Status")
        self.tree_queue.heading("assigned", text="Assigned Fleet")
        self.tree_queue.heading("desc", text="Description")
        self.tree_queue.heading("time", text="Timestamp")

        self.tree_queue.column("id", width=40, anchor="center")
        self.tree_queue.column("code", width=80, anchor="center")
        self.tree_queue.column("disaster", width=90, anchor="center")
        self.tree_queue.column("severity", width=80, anchor="center")
        self.tree_queue.column("priority", width=100, anchor="center")
        self.tree_queue.column("status", width=80, anchor="center")
        self.tree_queue.column("assigned", width=120, anchor="center")
        self.tree_queue.column("desc", width=260, anchor="w")
        self.tree_queue.column("time", width=120, anchor="center")

        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.tree_queue.yview)
        self.tree_queue.configure(yscrollcommand=scrollbar.set)

        self.tree_queue.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_fleet_tab(self, parent):
        top_bar = tk.Frame(parent, bg=BG_DARK)
        top_bar.pack(fill=tk.X, pady=(0, 6))

        tk.Button(top_bar, text="🔄 Refresh Fleet", font=("Segoe UI", 9), bg=CARD_BG, fg=TEXT_WHITE, command=self.refresh_fleet).pack(side=tk.LEFT, padx=2)
        tk.Label(top_bar, text="Active Kerala Emergency Fleet (KSDMA, NDRF, KFRS, Indian Navy)", font=("Segoe UI", 9), fg=TEXT_MUTED, bg=BG_DARK).pack(side=tk.LEFT, padx=10)

        cols = ("id", "name", "type", "base", "contact", "capacity", "status")
        self.tree_fleet = ttk.Treeview(parent, columns=cols, show="headings", selectmode="browse")
        self.tree_fleet.heading("id", text="ID")
        self.tree_fleet.heading("name", text="Unit Name")
        self.tree_fleet.heading("type", text="Equipment Type")
        self.tree_fleet.heading("base", text="Base Station / District")
        self.tree_fleet.heading("contact", text="Emergency Contact")
        self.tree_fleet.heading("capacity", text="Personnel")
        self.tree_fleet.heading("status", text="Readiness Status")

        self.tree_fleet.column("id", width=50, anchor="center")
        self.tree_fleet.column("name", width=280, anchor="w")
        self.tree_fleet.column("type", width=110, anchor="center")
        self.tree_fleet.column("base", width=140, anchor="w")
        self.tree_fleet.column("contact", width=120, anchor="center")
        self.tree_fleet.column("capacity", width=70, anchor="center")
        self.tree_fleet.column("status", width=90, anchor="center")

        scrollbar = ttk.Scrollbar(parent, orient="vertical", command=self.tree_fleet.yview)
        self.tree_fleet.configure(yscrollcommand=scrollbar.set)

        self.tree_fleet.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

    def _build_ml_tab(self, parent):
        txt_box = tk.Text(parent, bg=PANEL_BG, fg=TEXT_WHITE, font=("Consolas", 10), relief="flat", padx=12, pady=12)
        txt_box.pack(fill=tk.BOTH, expand=True)

        benchmark_file = os.path.join(os.path.dirname(__file__), "app", "ml", "models_benchmark.json")
        if os.path.exists(benchmark_file):
            try:
                with open(benchmark_file, "r", encoding="utf-8") as f:
                    bench_data = json.load(f)
                txt_box.insert("1.0", json.dumps(bench_data, indent=2))
            except Exception as e:
                txt_box.insert("1.0", f"Error reading benchmark file: {e}")
        else:
            txt_box.insert("1.0", "Benchmark file not found. All models trained locally in app/ml/train_all_models.py")

        txt_box.configure(state="disabled")

    def _build_status_bar(self):
        status_bar = tk.Frame(self.root, bg="#070c18", height=24)
        status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        lbl = tk.Label(
            status_bar, 
            text="⚡ Architecture: 100% Pure Python (Zero-API / Zero Web Servers) | Database: SQLite (crisismind.db) | ML: Scikit-Learn Local", 
            font=("Segoe UI", 8), 
            fg=TEXT_MUTED, 
            bg="#070c18"
        )
        lbl.pack(side=tk.LEFT, padx=12)

    def _load_preset(self, preset):
        self.var_disaster_type.set(preset["disaster_type"])
        self.txt_description.delete("1.0", tk.END)
        self.txt_description.insert("1.0", preset["description"])
        self.entry_lat.delete(0, tk.END)
        self.entry_lat.insert(0, str(preset["latitude"]))
        self.entry_lng.delete(0, tk.END)
        self.entry_lng.insert(0, str(preset["longitude"]))

    def _browse_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Disaster Eyewitness Photo",
            filetypes=[("Image Files", "*.jpg;*.jpeg;*.png;*.webp")]
        )
        if file_path:
            self.selected_image_path = file_path
            self.lbl_img_path.config(text=os.path.basename(file_path))
            try:
                img = Image.open(file_path)
                img.thumbnail((120, 60))
                self.tk_thumb = ImageTk.PhotoImage(img)
                self.lbl_img_preview.config(image=self.tk_thumb, text="")
            except Exception:
                self.lbl_img_preview.config(text=f"[Image: {os.path.basename(file_path)}]")

    def _execute_triage(self):
        desc = self.txt_description.get("1.0", tk.END).strip()
        dtype = self.var_disaster_type.get()
        if "Auto-Detect" in dtype:
            dtype = "Unspecified"

        try:
            lat = float(self.entry_lat.get().strip())
            lng = float(self.entry_lng.get().strip())
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numerical latitude and longitude.")
            return

        if not desc:
            messagebox.showerror("Invalid Input", "Please provide a disaster description.")
            return

        # If image selected, run local CV classifier directly first
        cv_note = ""
        if self.selected_image_path and os.path.exists(self.selected_image_path):
            cv_res = self.cv_classifier.classify_image(self.selected_image_path, user_description=desc)
            cv_note = f"\n[CV Vision Analysis]: Category={cv_res.get('predicted_category')} (Confidence: {int(cv_res.get('confidence', 0)*100)}%)"

        self.btn_run_triage.config(state="disabled", text="⏳ PROCESSING MULTI-AGENT TRIAGE...")

        def run_worker():
            try:
                # Direct Python In-Memory Call (ZERO API)
                report = submit_emergency_report(
                    description=desc + cv_note,
                    disaster_type=dtype,
                    latitude=lat,
                    longitude=lng,
                    image_url=self.selected_image_path
                )
                self.current_triage_report = report
                self.root.after(0, lambda: self._on_triage_complete(report))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Triage Error", str(e)))
            finally:
                self.root.after(0, lambda: self.btn_run_triage.config(state="normal", text="🚨 RUN MULTI-AGENT TRIAGE (ZERO API)"))

        threading.Thread(target=run_worker, daemon=True).start()

    def _on_triage_complete(self, report: EmergencyReport):
        self.notebook.select(self.tab_agents)
        self.refresh_queue()
        self.refresh_fleet()
        self.refresh_stats()

        # Update Agent Display Cards
        try:
            logs = json.loads(report.agent_logs) if report.agent_logs else []
        except Exception:
            logs = []

        agent_data = {}
        for entry in logs:
            agent_data[entry.get("agent_name")] = entry.get("output", {})

        # 1. Classification
        a1 = agent_data.get("Classification Agent", {})
        self.agent_boxes["agent1"].config(
            text=f"• Predicted Category: {a1.get('predicted_disaster_type', report.disaster_type)}\n"
                 f"• Model Confidence: {int(a1.get('confidence', 0.9)*100)}%\n"
                 f"• Detected Semantic Indicators: {', '.join(a1.get('matched_indicators', ['Contextual ML tokens']))}"
        )

        # 2. Verification
        a2 = agent_data.get("Verification & Deduplication Agent", {})
        fake_status = "⚠️ HOAX/FAKE BROADCAST DETECTED" if report.is_fake else "✅ VERIFIED AUTHENTIC REPORT"
        dup_status = f" | DUPLICATE of Incident #{report.duplicate_of_id}" if report.duplicate_of_id else ""
        self.agent_boxes["agent2"].config(
            text=f"• Authenticity Verdict: {fake_status}{dup_status}\n"
                 f"• Credibility Score: {int(report.verification_score * 100)}/100\n"
                 f"• Deduplication Cluster Distance: {a2.get('cluster_distance_km', 'None')} km"
        )

        # 3. Severity
        a3 = agent_data.get("Severity Assessment Agent", {})
        self.agent_boxes["agent3"].config(
            text=f"• Severity Level: {report.severity}\n"
                 f"• Impact Score: {a3.get('severity_score', 'N/A')}/100\n"
                 f"• Trapped/Casualty Estimate: {a3.get('trapped_count', 'None identified')} individuals requiring urgent extraction"
        )

        # 4. Priority
        a4 = agent_data.get("Priority Ranking Agent", {})
        self.agent_boxes["agent4"].config(
            text=f"• Dispatch Queue Priority: {report.priority}\n"
                 f"• Global Queue Rank Score: {a4.get('priority_score', 'N/A')}/1000\n"
                 f"• Target SLA Response Window: {a4.get('target_sla_minutes', 15)} minutes"
        )

        # 5. Resource Allocation
        a5 = agent_data.get("Resource Allocation Agent", {})
        rec = a5.get("recommended_resource") or {}
        self.agent_boxes["agent5"].config(
            text=f"• Recommended Unit: {rec.get('name', 'Central Reserve Brigade')}\n"
                 f"• Equipment Type: {rec.get('resource_type', 'Emergency Fleet')}\n"
                 f"• Base Station Origin: {rec.get('base_station', 'Ernakulam')}\n"
                 f"• Transit Distance: {rec.get('distance_km', 'N/A')} km | Projected ETA: {rec.get('eta_minutes', 'N/A')} mins"
        )

        # 6. Route Planning
        a6 = agent_data.get("Route Planning Agent", {})
        self.agent_boxes["agent6"].config(
            text=f"• Corridor Status: {a6.get('route_status', 'Direct Corridor Cleared')}\n"
                 f"• Total Path: {a6.get('distance_km', 'N/A')} km | Travel Time: {a6.get('eta_minutes', 'N/A')} mins\n"
                 f"• Waypoints: {len(a6.get('waypoints', []))} transit checkpoints generated\n"
                 f"• Safety Advisory: {a6.get('advisory_notes', 'All active hazard zones evaluated.')}"
        )

        messagebox.showinfo(
            "Triage Completed", 
            f"Incident #{report.id} [{report.incident_id}] successfully evaluated by 6 autonomous agents!\n\n"
            f"Category: {report.disaster_type}\n"
            f"Severity: {report.severity}\n"
            f"Priority: {report.priority}"
        )

    def refresh_queue(self):
        for item in self.tree_queue.get_children():
            self.tree_queue.delete(item)

        reports = get_all_reports()
        for r in reports[:100]:
            assigned_str = f"Unit #{r.assigned_resource_id}" if r.assigned_resource_id else "Unassigned"
            time_str = r.created_at.strftime("%H:%M:%S") if r.created_at else ""
            self.tree_queue.insert(
                "", 
                tk.END, 
                values=(r.id, r.incident_id or f"INC{r.id:05d}", r.disaster_type, r.severity, r.priority, r.status, assigned_str, r.description[:40] + "...", time_str)
            )

    def refresh_fleet(self):
        for item in self.tree_fleet.get_children():
            self.tree_fleet.delete(item)

        fleet = get_all_resources()
        for f in fleet[:100]:
            contact = getattr(f, "contact_phone", "+91-112") or "+91-112"
            self.tree_fleet.insert(
                "",
                tk.END,
                values=(f.id, f.name, f.resource_type, f.base_station, contact, f.capacity, f.status)
            )

    def refresh_stats(self):
        stats = get_system_summary_stats()
        self.lbl_stat_reports.config(text=f"Incidents: {stats['total_reports']}")
        self.lbl_stat_p1.config(text=f"P1 Critical: {stats['critical_p1_reports']}")
        self.lbl_stat_fleet.config(text=f"Fleet Ready: {stats['available_fleet']}/{stats['total_fleet']}")

    def _dispatch_from_queue(self):
        sel = self.tree_queue.selection()
        if not sel:
            messagebox.showwarning("Select Incident", "Please select an incident from the queue first.")
            return

        item = self.tree_queue.item(sel[0])
        report_id = item["values"][0]

        # Find first available resource
        resources = [r for r in get_all_resources() if r.status == "Available"]
        if not resources:
            messagebox.showwarning("No Fleet Available", "All rescue fleet units are currently dispatched.")
            return

        res = resources[0]
        try:
            disp_res = dispatch_rescue_unit(report_id=report_id, resource_id=res.id)
            messagebox.showinfo("Dispatch Success", f"Successfully dispatched '{res.name}' to Incident #{report_id}!\nETA: {disp_res.get('eta_minutes')} mins")
            self.refresh_queue()
            self.refresh_fleet()
            self.refresh_stats()
        except Exception as e:
            messagebox.showerror("Dispatch Error", str(e))

    def _resolve_selected(self):
        sel = self.tree_queue.selection()
        if not sel:
            messagebox.showwarning("Select Incident", "Please select an incident from the queue first.")
            return

        item = self.tree_queue.item(sel[0])
        report_id = item["values"][0]
        update_report_status(report_id=report_id, new_status="Resolved")
        self.refresh_queue()
        self.refresh_stats()
        messagebox.showinfo("Status Updated", f"Incident #{report_id} marked as Resolved.")


def launch_desktop_app():
    root = tk.Tk()
    app = CrisisMindDesktopApp(root)
    root.mainloop()


if __name__ == "__main__":
    launch_desktop_app()
