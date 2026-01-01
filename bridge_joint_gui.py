import customtkinter as ctk
import tkinter as tk
from tkinter import simpledialog, messagebox
import threading
import queue
import traceback

from ai_calibrator import InverseAnalyzer, ParamSpec
import numpy as np

# ──────────────────────────────────────────────────────────────────────────────
# 3D display convention
# Engineering model uses: X = span, Y = vertical (depth), Z = width/out-of-plane
# Matplotlib's 3D camera behaves more 'CAD-like' with Z as the visual 'up' axis.
# To avoid confusion, we render using a swapped Y/Z mapping by default:
#   plot(x,y,z) = (x, z, y)  -> so engineering Y appears as the 'up' axis in view.
# This is DISPLAY-ONLY (does not affect OpenSees / analysis coordinates).
PLOT_SWAP_YZ = True

def p3(x, y, z):
    """Map engineering coordinates (x,y,z) to plotting coordinates."""
    if PLOT_SWAP_YZ:
        return (x, z, y)
    return (x, y, z)
# ──────────────────────────────────────────────────────────────────────────────

import os
import sys
import subprocess
import re
import math
from datetime import datetime
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from opensees.runner import run_opensees_case, OpenSeesNotFound

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ===================== Abaqus-like View Style =====================
# Requested: make web bolts/anchors visible and improve realism/contrast.
# We render the 3D viewport with a light background + crisp edges,
# similar to Abaqus/CAE defaults.
ABAQUS_STYLE = True

def _get_view_palette():
    """Return a dict of RGBA/RGB colors used in rendering."""
    if ABAQUS_STYLE:
        return {
            "bg": (0.97, 0.97, 0.97, 1.0),
            "pane": (0.97, 0.97, 0.97, 1.0),
            "concrete": (0.75, 0.75, 0.78),     # Slightly more visible
            "steel": (0.20, 0.45, 0.82),        # Blue plates
            "fastener": "#1a1a1a",              # Dark bolts (visible)
            "fastener_head": "#333333",         # Bolt heads
            "rebar": "#c0392b",
            "stirrup": "#8e44ad",
            "edge": (0.1, 0.1, 0.1, 0.4),       # Stronger edges
        }
    # Legacy dark style
    return {
        "bg": (0.02, 0.02, 0.02, 1.0),
        "pane": (0.02, 0.02, 0.02, 1.0),
        "concrete": (0.88, 0.88, 0.88),
        "steel": (0.15, 0.55, 0.90),
        "fastener": "#2b2b2b",
        "fastener_head": "#444444",
        "rebar": "#ff6b6b",
        "stirrup": "#9b59b6",
        "edge": (1, 1, 1, 0.03),
    }


# ===================== 3D Drawing Functions =====================
def add_tube(ax, p0, p1, r, color, alpha=1.0, n_theta=8, n_len=2, use_simple=False):
    p0 = np.asarray(p3(p0[0], p0[1], p0[2]), dtype=float) if PLOT_SWAP_YZ else np.asarray(p0, dtype=float)
    p1 = np.asarray(p3(p1[0], p1[1], p1[2]), dtype=float) if PLOT_SWAP_YZ else np.asarray(p1, dtype=float)
    v = p1 - p0
    L = np.linalg.norm(v)
    if L <= 1e-9 or r <= 0:
        return
    
    if use_simple:
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], [p0[2], p1[2]], 
                color=color, linewidth=max(2.8, r*0.9), alpha=alpha, solid_capstyle='round')
        return
    
    v = v / L
    a = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(a, v)) > 0.85:
        a = np.array([0.0, 1.0, 0.0])

    u = np.cross(v, a)
    u = u / (np.linalg.norm(u) + 1e-12)
    w = np.cross(v, u)
    w = w / (np.linalg.norm(w) + 1e-12)

    t = np.linspace(0.0, 1.0, n_len)
    th = np.linspace(0.0, 2.0 * np.pi, n_theta)
    T, TH = np.meshgrid(t, th)

    center = p0[None, None, :] + (T[:, :, None] * (p1 - p0)[None, None, :])
    circle = (np.cos(TH)[:, :, None] * u[None, None, :] +
              np.sin(TH)[:, :, None] * w[None, None, :])

    pts = center + r * circle
    ax.plot_surface(pts[:, :, 0], pts[:, :, 1], pts[:, :, 2], 
                   color=color, alpha=alpha, linewidth=0, antialiased=False, shade=True)


def add_cylinder_x(ax, x0, x1, yc, zc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (x0, yc, zc), (x1, yc, zc), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cylinder_y(ax, y0, y1, xc, zc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (xc, y0, zc), (xc, y1, zc), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cylinder_z(ax, z0, z1, xc, yc, r, color, alpha=0.95, n_theta=8, use_simple=False):
    add_tube(ax, (xc, yc, z0), (xc, yc, z1), r=r, color=color, alpha=alpha, n_theta=n_theta, n_len=2, use_simple=use_simple)

def add_cuboid(ax, x0, x1, y0, y1, z0, z1, color, alpha=0.18, edge_color=(1, 1, 1, 0.03)):
    v = np.array([
        p3(x0, y0, z0), p3(x1, y0, z0), p3(x1, y1, z0), p3(x0, y1, z0),
        p3(x0, y0, z1), p3(x1, y0, z1), p3(x1, y1, z1), p3(x0, y1, z1),
    ], dtype=float)
    faces = [
        [v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]], [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]], [v[0], v[3], v[7], v[4]],
    ]
    poly = Poly3DCollection(
        faces,
        facecolors=color,
        edgecolors=edge_color,
        linewidths=0.7,
        alpha=alpha,
    )
    ax.add_collection3d(poly)

def clamp(a, lo, hi):
    return max(lo, min(hi, a))

def z_positions_for_bars(b, cover, stir_d, bar_d, n):
    if n <= 1:
        return np.array([0.0])
    # IMPORTANT (project convention):
    #   - 'cover' is the clear cover to the *surface* of the first longitudinal bar layer.
    #   - DO NOT include stirrup diameter when locating longitudinal bars.
    z0 = -b/2 + (cover + bar_d/2)
    z1 = +b/2 - (cover + bar_d/2)
    if z1 <= z0:
        return np.array([0.0])
    return np.linspace(z0, z1, n)


# ===================== APP =====================
class Joint3DApp(ctk.CTk):
    PROTRUDE = 15.0  # Real bolt protrusion (mm)

    def __init__(self):
        super().__init__()
        self.saved_view = None
        self.title("Bridge Joint Suite v3.3 (Pure Research - Auto Props)")
        self.geometry("1600x900")
        self.configure(fg_color="#0a0a0a")

        # State
        self._redraw_job = None
        self._base_limits = None
        self._last_mouse_event = None
        self._current_view = "3D"  # "3D" or "Results"
        self.last_run_dir = None
        self.last_tcl_path = None
        self._saved_analyses = {}  # {name: results_dict}
        self._current_results = None

        # Grid
        self.grid_columnconfigure(0, weight=0, minsize=380)
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # ========== LEFT SIDEBAR ==========
        self.sidebar = ctk.CTkFrame(self, width=380, corner_radius=0, fg_color="#1a1a2e")
        self.sidebar.grid(row=0, column=0, sticky="nsew")
        self.sidebar.grid_propagate(False)
        self.sidebar.grid_rowconfigure(1, weight=1)
        self.sidebar.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            self.sidebar, text="⚙️ Parameters", 
            font=("Arial", 20, "bold"), text_color="#00d4ff"
        ).grid(row=0, column=0, sticky="ew", padx=15, pady=(15, 10))

        # ===== TABVIEW =====
        self.tabs = ctk.CTkTabview(
            self.sidebar, 
            fg_color="#16213e",
            segmented_button_fg_color="#0f3460",
            segmented_button_selected_color="#00d4ff",
            segmented_button_selected_hover_color="#00a8cc",
            segmented_button_unselected_color="#1a1a2e",
            segmented_button_unselected_hover_color="#0f3460"
        )
        self.tabs.grid(row=1, column=0, sticky="nsew", padx=10, pady=5)

        # Create tabs (5 tabs: Beam, Connect, Rebar, Materials, Analysis)
        self.tab_beam = self.tabs.add("📐 Beam")
        self.tab_conn = self.tabs.add("🔩 Connect")
        self.tab_rebar = self.tabs.add("🔗 Rebar")
        self.tab_materials = self.tabs.add("🧱 Materials")
        self.tab_analysis = self.tabs.add("📊 Analysis")
        self.tab_ai = self.tabs.add("AI Calibration")

        # Scrollable frames inside each tab
        self.beam_scroll = ctk.CTkScrollableFrame(self.tab_beam, fg_color="transparent")
        self.beam_scroll.pack(fill="both", expand=True)
        
        self.conn_scroll = ctk.CTkScrollableFrame(self.tab_conn, fg_color="transparent")
        self.conn_scroll.pack(fill="both", expand=True)
        
        self.rebar_scroll = ctk.CTkScrollableFrame(self.tab_rebar, fg_color="transparent")
        self.rebar_scroll.pack(fill="both", expand=True)

        self.materials_scroll = ctk.CTkScrollableFrame(self.tab_materials, fg_color="transparent")
        self.materials_scroll.pack(fill="both", expand=True)

        self.analysis_scroll = ctk.CTkScrollableFrame(self.tab_analysis, fg_color="transparent")
        self.analysis_scroll.pack(fill="both", expand=True)

        self.ai_scroll = ctk.CTkScrollableFrame(self.tab_ai, fg_color="transparent")
        self.ai_scroll.pack(fill="both", expand=True)

        # Build inputs
        self._build_beam_tab()
        self._build_conn_tab()
        self._build_rebar_tab()
        self._build_materials_tab()
        self._build_analysis_tab()
        self._build_ai_tab()

        # Run Analysis button (fixed at bottom)
        self.btn_run = ctk.CTkButton(
            self.sidebar, text="▶ Run Analysis",
            height=50, font=("Arial", 15, "bold"),
            fg_color="#00d4ff", hover_color="#00a8cc", text_color="#000",
            command=self._run_analysis
        )
        self.btn_run.grid(row=2, column=0, sticky="ew", padx=15, pady=(10, 15))

        # ========== RIGHT VIEWPORT ==========
        self.view = ctk.CTkFrame(self, corner_radius=0, fg_color="#0a0a0a")
        self.view.grid(row=0, column=1, sticky="nsew")
        self.view.grid_rowconfigure(1, weight=1)
        self.view.grid_columnconfigure(0, weight=1)

        # Control bar
        self.ctrl = ctk.CTkFrame(self.view, fg_color="#16213e", height=55, corner_radius=0)
        self.ctrl.grid(row=0, column=0, sticky="ew")
        self.ctrl.grid_propagate(False)

        # View toggle buttons (3D Model / Results)
        toggle_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        toggle_frame.pack(side="left", padx=15, pady=10)
        
        self.btn_3d = ctk.CTkButton(
            toggle_frame, text="🏗️ 3D Model", width=120, height=38,
            font=("Arial", 13, "bold"),
            fg_color="#00d4ff", hover_color="#00a8cc", text_color="#000",
            command=lambda: self._switch_view("3D")
        )
        self.btn_3d.pack(side="left", padx=3)
        
        self.btn_results = ctk.CTkButton(
            toggle_frame, text="📊 Results", width=120, height=38,
            font=("Arial", 13, "bold"),
            fg_color="#0f3460", hover_color="#00a8cc", text_color="#fff",
            command=lambda: self._switch_view("Results")
        )
        self.btn_results.pack(side="left", padx=3)

        # 3D Control buttons
        btn_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        btn_frame.pack(side="left", padx=15, pady=10)

        btn_style = {"width": 50, "height": 38, "font": ("Arial", 16, "bold"),
                     "fg_color": "#00d4ff", "hover_color": "#00a8cc", "text_color": "#000"}
        
        ctk.CTkButton(btn_frame, text="+", command=lambda: self._zoom_button(1), **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="-", command=lambda: self._zoom_button(-1), **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="⛶", command=self._fit_view, **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="🏠", command=self._reset_view, **btn_style).pack(side="left", padx=3)
        ctk.CTkButton(btn_frame, text="↻", command=self.draw_3d, **btn_style).pack(side="left", padx=3)
        # Zoom to joint region button
        ctk.CTkButton(btn_frame, text="🔩", command=self._zoom_to_joint, width=50, height=38,
                     font=("Arial", 16), fg_color="#ff6b35", hover_color="#ff8c5a", 
                     text_color="#fff").pack(side="left", padx=3)

        # Quality (rendering)
        qual_frame = ctk.CTkFrame(self.ctrl, fg_color="transparent")
        qual_frame.pack(side="right", padx=15, pady=10)
        ctk.CTkLabel(qual_frame, text="Render:", font=("Arial", 13, "bold"), text_color="#00d4ff").pack(side="left", padx=5)
        self.in_quality = ctk.CTkOptionMenu(
            # Default should be light/fast while rotating; user can switch to a heavier "Quality" mode.
            qual_frame, values=["Fast", "Quality"],
            width=100, height=32, fg_color="#0f3460", button_color="#00d4ff",
            button_hover_color="#00a8cc", dropdown_fg_color="#16213e",
            command=lambda _: self._schedule_redraw(100)
        )
        self.in_quality.set("Fast")
        self.in_quality.pack(side="left")

        # ========== 3D CANVAS CONTAINER ==========
        container_bg = "#f8f8f8" if ABAQUS_STYLE else "#050505"
        self.canvas_container = ctk.CTkFrame(self.view, fg_color=container_bg, corner_radius=0)
        self.canvas_container.grid(row=1, column=0, sticky="nsew", padx=0, pady=0)
        self.canvas_container.grid_rowconfigure(0, weight=1)
        self.canvas_container.grid_columnconfigure(0, weight=1)
        self.canvas_container.grid_propagate(False)

        # Create figure
        fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.fig = Figure(facecolor=fig_bg)
        self.fig.set_constrained_layout(False)
        self.ax = self.fig.add_axes([0.0, 0.0, 1.0, 1.0], projection='3d')
        # Keep camera stable across redraws (do not auto-reset zoom)
        self._view_initialized = False
        fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.ax.set_facecolor(fig_bg)

        # Small axes triad (overlay) for orientation
        # (kept lightweight so it doesn't slow down interaction)
        self.ax_triad = self.fig.add_axes([0.02, 0.02, 0.18, 0.18], projection='3d')
        try:
            self.ax_triad.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass

        # Canvas
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.canvas_container)
        self.canvas_widget = self.canvas.get_tk_widget()
        canvas_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
        self.canvas_widget.configure(background=canvas_bg, highlightthickness=0, borderwidth=0)
        self.canvas_widget.grid(row=0, column=0, sticky="nsew")

        # Events
        self.canvas_widget.bind("<Configure>", self._on_canvas_resize, add="+")
        self.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.canvas.mpl_connect("scroll_event", self._on_scroll_zoom_cursor)

        # Triad update throttling
        self._triad_job = None

        # ========== RESULTS VIEW ==========
        self._build_results_view()

        self.after(300, self.draw_3d)

    # ========== BUILD TABS ==========
    def _build_beam_tab(self):
        """Beam geometry and view settings"""
        parent = self.beam_scroll
        
        self._section(parent, "📐 Beam Dimensions")
        f1 = self._row(parent)
        self.in_H = self._entry(f1, "Height H (mm)", 500, 0)
        self.in_b = self._entry(f1, "Width b (mm)", 250, 2)
        
        f2 = self._row(parent)
        # Joint Gap input removed (forced gap=0 in concrete-cut v21)
        self.in_span = self._entry(f2, "Segment length (end-to-joint) (mm)", 1500, 0)
        self.in_cover = self._entry(f2, "Cover to bar surface (mm)", 35, 2)  # moved from Rebar tab
        
        # Mesh Settings (geometry-related)
        f3 = self._row(parent)
        self.os_endoff = self._entry(f3, "End Offset (mm)", 100, 0)

    def _build_conn_tab(self):
        """Connection details: steel plates & bolts"""
        parent = self.conn_scroll
        
        self._section(parent, "🔩 Steel Plates")
        f1 = self._row(parent)
        self.in_p_len = self._entry(f1, "Length (mm)", 800, 0)
        self.in_top_t = self._entry(f1, "Top Thick (mm)", 12, 2)
        
        f2 = self._row(parent)
        self.in_side_t = self._entry(f2, "Side Thick (mm)", 10, 0)
        self._section(parent, "🔧 Side Bolts")
        f3 = self._row(parent)
        self.in_edge_x = self._entry(f3, "Edge X (mm)", 50, 0)
        self.in_pitch_x = self._entry(f3, "Pitch X (mm)", 80, 2)
        
        f4 = self._row(parent)
        self.in_gage_y = self._entry(f4, "Gage Y (mm)", 100, 0)
        self.in_side_bolt_d = self._entry(f4, "Bolt Ø (mm)", 16, 2)
        
        f5 = self._row(parent)
        ctk.CTkLabel(f5, text="Pattern", font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=0, sticky="w", padx=3)
        self.in_pattern = ctk.CTkEntry(f5, width=180, height=30, fg_color="#0f3460", border_color="#00d4ff")
        self.in_pattern.insert(0, "2,2,2,2")
        self.in_pattern.grid(row=0, column=1, columnspan=3, sticky="w", padx=3)
        self.in_pattern.bind("<KeyRelease>", lambda _: self._schedule_redraw())

        self._section(parent, "🔺 Top Anchors")
        f6 = self._row(parent)
        self.in_embed = self._entry(f6, "Embed (mm)", 150, 0)
        self.in_top_bolt_d = self._entry(f6, "Anchor Ø (mm)", 20, 2)

        f7 = self._row(parent)
        self.in_top_edge_x = self._entry(f7, "Edge X (mm)", 60, 0)
        self.in_top_pitch_x = self._entry(f7, "Pitch X (mm)", 120, 2)

        f8 = self._row(parent)
        self.in_top_gage_z = self._entry(f8, "Gage Z (mm)", 150, 0)
        ctk.CTkLabel(f8, text="Pattern", font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=2, sticky="w", padx=3)
        self.in_top_pattern = ctk.CTkEntry(f8, width=180, height=30, fg_color="#0f3460", border_color="#00d4ff")
        self.in_top_pattern.insert(0, "2,1,2")
        self.in_top_pattern.grid(row=0, column=3, sticky="w", padx=3)
        self.in_top_pattern.bind("<KeyRelease>", lambda _: self._schedule_redraw())
        # Epoxy inputs removed in v21 (concreteCut_noEpoxy)

    def _build_rebar_tab(self):
        """Reinforcement: stirrups and longitudinal bars"""
        parent = self.rebar_scroll
        # Confinement/stirrups inputs removed in v21 (no Mander / no confinement)
        # Cover input moved to "Beam Dimensions" tab (single source of truth).

        f4 = self._row(parent)
        self.row_layer_gap = f4
        self.in_layer_gap = self._entry(f4, "Layer gap (clear) (mm)", 25, 0)

        self._section(parent, "📊 Hogging Zone (Top Tension)")
        f5 = self._row(parent)
        self.in_hog_layers = self._option(f5, "Layers", ["1", "2"], "1", 0)
        self.in_hog_length = self._entry(f5, "Length (mm)", 800, 2)
        
        f6 = self._row(parent)
        self.in_hog_n1 = self._entry(f6, "Layer1 n (-)", 4, 0)
        self.in_hog_d1 = self._entry(f6, "Layer1 Ø (mm)", 16, 2)
        
        f7 = self._row(parent)
        self.row_hog_layer2 = f7
        self.in_hog_n2 = self._entry(f7, "Layer2 n (-)", 4, 0)
        self.in_hog_d2 = self._entry(f7, "Layer2 Ø (mm)", 16, 2)
        
        f8 = self._row(parent)
        self.row_hog_comp = f8
        self.in_hog_comp_n = self._entry(f8, "Comp n (-)", 2, 0)
        self.in_hog_comp_d = self._entry(f8, "Comp Ø (mm)", 12, 2)

        f8b = self._row(parent)
        self.in_hog_comp_len = self._entry(f8b, "Comp Len (mm)", 0, 0)
        ctk.CTkLabel(f8b, text="", font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=2, sticky="w", padx=3)
        ctk.CTkLabel(f8b, text="", font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=3, sticky="w", padx=3)

        self._section(parent, "📈 Sagging Zone (Bottom Tension)")
        f9 = self._row(parent)
        self.in_sag_layers = self._option(f9, "Layers", ["1", "2"], "1", 0)
        self.in_sag_length = self._entry(f9, "Length (mm)", 1200, 2)
        self.in_hog_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        self.in_sag_layers.configure(command=lambda _: self._update_rebar_layer_visibility())
        
        f10 = self._row(parent)
        self.in_sag_n1 = self._entry(f10, "Layer1 n (-)", 4, 0)
        self.in_sag_d1 = self._entry(f10, "Layer1 Ø (mm)", 16, 2)
        
        f11 = self._row(parent)
        self.row_sag_layer2 = f11
        self.in_sag_n2 = self._entry(f11, "Layer2 n (-)", 4, 0)
        self.in_sag_d2 = self._entry(f11, "Layer2 Ø (mm)", 16, 2)
        
        f12 = self._row(parent)
        self.row_sag_comp = f12
        self.in_sag_comp_n = self._entry(f12, "Comp n (-)", 0, 0)
        self.in_sag_comp_d = self._entry(f12, "Comp Ø (mm)", 12, 2)

        f12b = self._row(parent)
        self.in_sag_comp_len = self._entry(f12b, "Comp Len (mm)", 0, 0)
        ctk.CTkLabel(f12b, text="", font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=2, sticky="w", padx=3)
        ctk.CTkLabel(f12b, text="", font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=3, sticky="w", padx=3)
        self._update_rebar_layer_visibility()
    def _build_materials_tab(self):
        """Materials: Parallel Tracks (Standard AI Mode vs Lab Calibration Mode)."""
        parent = self.materials_scroll

        # ---------------------------------------------------------
        # Concrete: Concrete02 (enables tension/cracking)
        # ---------------------------------------------------------
        self._section(parent, "🧱 Concrete (Concrete02 - Full Model)")

        # Mode switch: Standard (code-derived) vs Lab Calibration (manual overrides)
        self.var_manual_mat = ctk.BooleanVar(value=False)
        self.chk_manual = ctk.CTkCheckBox(
            parent,
            text="Activate Lab Calibration Mode (Override Codes)",
            variable=self.var_manual_mat,
            command=self._toggle_mat_fields,
        )
        self.chk_manual.pack(anchor="w", padx=10, pady=(6, 2))

        ctk.CTkLabel(
            parent,
            text="Standard mode: properties derived from ACI-style relations (Ec, ft, etc.).\n"
                 "Calibration mode: you may override any field below (0 keeps the theoretical default).",
            text_color="gray",
            font=("Arial", 10),
            justify="left",
        ).pack(anchor="w", padx=10, pady=(0, 6))

        # Base input (always required)
        f1 = self._row(parent)
        self.mat_fc = self._entry(f1, "Cylinder fc' (MPa)", 35, 0)

        # Advanced concrete calibration inputs (shown only in Calibration Mode)
        self.frame_adv_conc = ctk.CTkFrame(parent, fg_color="transparent")

        f_adv1 = self._row(self.frame_adv_conc)
        self.mat_Ec = self._entry(f_adv1, "Ec (MPa) [0=Auto]", 0.0, 0)
        self.mat_epsc0 = self._entry(f_adv1, "epsc0 [0=Auto]", 0.0, 2)

        f_adv2 = self._row(self.frame_adv_conc)
        self.mat_fcu = self._entry(f_adv2, "fcu (MPa) [0=Auto]", 0.0, 0)
        self.mat_epscu = self._entry(f_adv2, "epscu [0=Auto]", 0.0, 2)

        f_adv3 = self._row(self.frame_adv_conc)
        self.mat_ft = self._entry(f_adv3, "ft (MPa) [0=Auto]", 0.0, 0)
        self.mat_Ets = self._entry(f_adv3, "Ets (MPa) [0=Auto]", 0.0, 2)

        # Advanced steel calibration inputs (shown only in Calibration Mode)
        # Each component has independent Es and hardening b (0 = Auto/default)
        self.frame_adv_steel = ctk.CTkFrame(parent, fg_color="transparent")
        self._section(self.frame_adv_steel, "🔧 Steel (Independent Overrides)")

        f_pl = self._row(self.frame_adv_steel)
        self.mat_plate_E = self._entry(f_pl, "Plate Es (MPa) [0=Auto]", 0.0, 0)
        self.mat_plate_b = self._entry(f_pl, "Plate b [0=Auto]", 0.0, 2)

        f_rb = self._row(self.frame_adv_steel)
        self.mat_rebar_E = self._entry(f_rb, "Rebar Es (MPa) [0=Auto]", 0.0, 0)
        self.mat_rebar_b = self._entry(f_rb, "Rebar b [0=Auto]", 0.0, 2)

        f_bl = self._row(self.frame_adv_steel)
        self.mat_bolt_E = self._entry(f_bl, "Bolt Es (MPa) [0=Auto]", 0.0, 0)
        self.mat_bolt_b = self._entry(f_bl, "Bolt b [0=Auto]", 0.0, 2)

        # ---------------------------------------------------------
        # Steel yield strengths (always visible)
        # ---------------------------------------------------------
        self._section(parent, "🔩 Steel Yield Strength")
        f_y = self._row(parent)
        self.mat_plate_fy = self._entry(f_y, "Plate fy (MPa)", 355, 0)
        self.mat_rebar_fy = self._entry(f_y, "Rebar fy (MPa)", 500, 2)
        self.mat_bolt_fy = self._entry(self._row(parent), "Bolt fy (MPa)", 640, 0)

        # Initial state
        self._toggle_mat_fields()

    def _toggle_mat_fields(self):
        """Show/hide calibration fields."""
        if not hasattr(self, "frame_adv_conc") or not hasattr(self, "frame_adv_steel"):
            return
        if bool(self.var_manual_mat.get()):
            self.frame_adv_conc.pack(fill="x", padx=5, pady=(0, 6))
            self.frame_adv_steel.pack(fill="x", padx=5, pady=(0, 6))
        else:
            self.frame_adv_conc.pack_forget()
            self.frame_adv_steel.pack_forget()

    def _build_analysis_tab(self):
        """Analysis settings for OpenSees"""
        parent = self.analysis_scroll
        
        # OpenSees Settings
        self._section(parent, "⚙️ OpenSees Settings")
        
        fr1 = ctk.CTkFrame(parent, fg_color="transparent")
        fr1.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr1, text="OpenSees Path", text_color="#a8dadc").pack(side="left")
        
        # Browse button
        browse_btn = ctk.CTkButton(fr1, text="Browse...", width=70, height=24,
                                    command=self._browse_opensees,
                                    fg_color="#2a6f97", hover_color="#1d4e6e")
        browse_btn.pack(side="right", padx=(4, 0))
        
        self.os_exe_entry = ctk.CTkEntry(fr1, width=180)
        self.os_exe_entry.insert(0, os.path.join("opensees", "OpenSees.exe"))
        self.os_exe_entry.pack(side="right")
        
        # Mesh Settings
        self._section(parent, "🔲 Mesh Settings")
        f1 = self._row(parent)
        self.os_nelem = self._entry(f1, "Elements/Span (-)", 12, 0)
        # End Offset moved to Beam Dimensions tab (single source of truth)
        # Load Settings
        self._section(parent, "📥 Load Settings")
        fr2 = ctk.CTkFrame(parent, fg_color="transparent")
        fr2.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr2, text="Load Span", text_color="#a8dadc").pack(side="left")
        self.os_loadspan_var = ctk.StringVar(value="Left")
        self.os_loadspan_menu = ctk.CTkOptionMenu(fr2, values=["Left", "Right", "Both"], 
                                                   variable=self.os_loadspan_var, width=100)
        self.os_loadspan_menu.pack(side="right")

        # Guided loading: lock axial translation at load point(s)
        self.var_guided_loading = ctk.BooleanVar(value=True)
        self.os_guided_chk = ctk.CTkCheckBox(fr2, text="Guided load (lock X at load points)",
                                             variable=self.var_guided_loading)
        self.os_guided_chk.pack(side="left", padx=(12,0))
        # Visualization export (full-field)
        self._section(parent, "🎞️ Visualization Export")

        frv0 = self._row(parent)
        self.var_viz_export = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(
            frv0,
            text="Export full-field visualization files (NODE_COORDS.out, GLOBAL_DISP.out)",
            variable=self.var_viz_export
        ).pack(side="left", padx=6)

        frv1 = self._row(parent)
        self.in_viz_dt = self._entry(frv1, "Record interval dT (0 = every step)", 0.0, 0)



        # Control node for displacement control (useful when Load Span = Both)
        fr2b = ctk.CTkFrame(parent, fg_color="transparent")
        fr2b.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr2b, text="Control Node", text_color="#a8dadc").pack(side="left")
        self.os_controlnode_var = ctk.StringVar(value="Auto")
        self.os_controlnode_menu = ctk.CTkOptionMenu(fr2b, values=["Auto", "Left", "Right"],
                                                     variable=self.os_controlnode_var, width=100)
        self.os_controlnode_menu.pack(side="right")
        # OpenSees model dimension: this application runs the 3D model only (ndm=3, ndf=6).
        self.var_model3d = ctk.BooleanVar(value=True)
        # Displacement Control (simplified)
        self._section(parent, "⚙️ Solver Settings (Arc-Length)")
        f2 = self._row(parent)
        self.os_dutarget = self._entry(f2, "Stop Limit δ (mm)", 30, 0)
        self.os_duinc = self._entry(f2, "Init. Arc Radius (mm)", 0.5, 2)

        # Auto numerical settings (recommended) + Advanced (hidden)
        f2a = self._row(parent)
        self.var_os_auto_num = ctk.BooleanVar(value=True)
        self.chk_os_auto_num = ctk.CTkCheckBox(
            f2a, text="Auto (Research defaults)",
            variable=self.var_os_auto_num
        )
        self.chk_os_auto_num.grid(row=0, column=0, columnspan=2, sticky="w", padx=6)

        # Presets (used when Auto is enabled)
        self.os_preset_var = ctk.StringVar(value="Batch / AI (Robust)")
        self.os_preset_menu = ctk.CTkOptionMenu(
            f2a,
            values=["Batch / AI (Robust)", "Thesis Plot (High Precision)"],
            variable=self.os_preset_var,
            width=220,
            command=lambda _=None: (self._update_os_num_label(), self._on_os_auto_num_changed()),
        )
        self.os_preset_menu.grid(row=1, column=0, columnspan=2, sticky="w", padx=6, pady=(2, 0))

        self.btn_os_adv = ctk.CTkButton(f2a, text="⚙ Advanced", width=120, command=self._toggle_os_advanced)
        self.btn_os_adv.grid(row=0, column=2, sticky="e", padx=6)

        # Show computed settings for transparency (read-only)
        self.lbl_os_num = ctk.CTkLabel(f2a, text="", text_color="#a8dadc", anchor="e", font=("Arial", 10))
        self.lbl_os_num.grid(row=0, column=3, sticky="e", padx=6)

        # Advanced numerical settings (hidden by default)
        self._os_adv_visible = False
        self._os_adv_rows = []

        f2b = self._row(parent)
        self._os_adv_rows.append(f2b)

        f3 = self._row(parent)
        self.os_tol = self._entry(f3, "Tolerance (-)", 1e-4, 0)
        self.os_maxiter = self._entry(f3, "Max Iter (-)", 100, 2)
        self._os_adv_rows.append(f3)

        # start hidden
        for fr in self._os_adv_rows:
            fr.pack_forget()

        # wire events
        self.chk_os_auto_num.configure(command=self._on_os_auto_num_changed)
        self.os_dutarget.bind("<KeyRelease>", lambda _: self._update_os_num_label())
        self._update_os_num_label()
        # Analysis Name
        self._section(parent, "📝 Analysis Name")
        fr3 = ctk.CTkFrame(parent, fg_color="transparent")
        fr3.pack(fill="x", padx=8, pady=4)
        ctk.CTkLabel(fr3, text="Name", text_color="#a8dadc").pack(side="left")
        self.os_analysis_name = ctk.CTkEntry(fr3, width=200, placeholder_text="Auto timestamp if empty")
        self.os_analysis_name.pack(side="right")
        
        # Status
        self.os_status = ctk.CTkLabel(parent, text="Ready to analyze", text_color="#a8dadc", 
                                       wraplength=300, justify="left")
        self.os_status.pack(padx=10, pady=(15, 10), anchor="w")

    def _build_results_view(self):
        """Build results view with 4 plots and saved analyses list"""
        self.results_frame = ctk.CTkFrame(self.view, fg_color="#0a0a0a", corner_radius=0)
        # Don't grid it yet - will be shown when switching views
        
        self.results_frame.grid_rowconfigure(0, weight=1)
        self.results_frame.grid_columnconfigure(0, weight=1)
        self.results_frame.grid_columnconfigure(1, weight=1)
        self.results_frame.grid_columnconfigure(2, weight=0, minsize=250)
        
        # Create 4-plot figure (2x2)
        self.results_fig = Figure(figsize=(12, 8), facecolor='#0a0a0a')
        self.results_fig.subplots_adjust(left=0.08, right=0.95, top=0.92, bottom=0.1, hspace=0.35, wspace=0.25)
        
        # Create 4 subplots
        self.ax_pd = self.results_fig.add_subplot(221)  # P-δ curve
        self.ax_moment = self.results_fig.add_subplot(222)  # Moment distribution
        self.ax_energy = self.results_fig.add_subplot(223)  # Energy absorption
        self.ax_compare = self.results_fig.add_subplot(224)  # Compare analyses
        
        axes = [self.ax_pd, self.ax_moment, self.ax_energy, self.ax_compare]
        if hasattr(self, 'ax_ss'):
            axes.append(self.ax_ss)
        for ax in axes:
            ax.set_facecolor('#0a0a0a')
            ax.tick_params(colors='#888')
            ax.spines['bottom'].set_color('#444')
            ax.spines['top'].set_color('#444')
            ax.spines['left'].set_color('#444')
            ax.spines['right'].set_color('#444')
            ax.grid(True, alpha=0.2, color='#444')
        
        self.ax_pd.set_title("P-δ Curve (Total Load)", color='#00d4ff', fontsize=11)
        self.ax_pd.set_xlabel("δ (mm)", color='#888')
        self.ax_pd.set_ylabel("Total Load P_total (kN)", color='#888')
        
        self.ax_moment.set_title("Moment–Curvature (M–φ)", color='#00d4ff', fontsize=11)
        self.ax_moment.set_xlabel("Curvature φ (1/m)", color='#888')
        self.ax_moment.set_ylabel("Moment M (kN·m)", color='#888')
        
        self.ax_energy.set_title("Middle Support Reaction vs Total Load", color='#00d4ff', fontsize=11)
        self.ax_energy.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_energy.set_ylabel("Middle Reaction R_mid (kN)", color='#888')
        
        self.ax_compare.set_title("Compare Analyses", color='#00d4ff', fontsize=11)
        self.ax_compare.set_xlabel("δ (mm)", color='#888')
        self.ax_compare.set_ylabel("P (kN)", color='#888')

        if hasattr(self, 'ax_ss'):
            self.ax_ss.set_title("Stress–Strain (σ–ε) at Selected Fibers", color='#00d4ff', fontsize=11)
            self.ax_ss.set_xlabel("Strain ε (–)", color='#888')
            self.ax_ss.set_ylabel("Stress σ (MPa)", color='#888')

        if hasattr(self, 'ax_beta'):
            self.ax_beta.set_title("Moment Redistribution (β)", color='#00d4ff', fontsize=11)
            self.ax_beta.set_xlabel("Total Load P_total (kN)", color='#888')
            self.ax_beta.set_ylabel("β (%)", color='#888')

        
        # Scrollable plots area (so we can show more curves: P-δ, M-φ, reactions, stress–strain, ...)
        
        # Scrollable plots area (default visible)
        self.plots_scroll = ctk.CTkScrollableFrame(self.results_frame, fg_color="#0a0a0a")
        self.plots_scroll.grid(row=0, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        self.plots_scroll.grid_columnconfigure(0, weight=1)

        # ---- Plot group 1: 2x2 summary figure ----
        results_canvas_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        results_canvas_frame.grid(row=0, column=0, sticky="nsew", padx=0, pady=(0, 12))

        self.results_canvas = FigureCanvasTkAgg(self.results_fig, master=results_canvas_frame)
        self.results_canvas_widget = self.results_canvas.get_tk_widget()
        self.results_canvas_widget.configure(background='#0a0a0a')
        self.results_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 2: Stress–Strain (one plot, multiple curves) ----
        ss_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        ss_frame.grid(row=1, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.ss_fig = Figure(figsize=(12, 4.2), facecolor='#0a0a0a')
        self.ss_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_ss = self.ss_fig.add_subplot(111)
        self.ax_ss.set_facecolor('#0a0a0a')
        self.ax_ss.tick_params(colors='#888')
        self.ax_ss.grid(True, alpha=0.2, color='#444')
        self.ax_ss.set_title("Stress–Strain (σ–ε) at Selected Fibers", color='#00d4ff', fontsize=11)
        self.ax_ss.set_xlabel("Strain ε (–)", color='#888')
        self.ax_ss.set_ylabel("Stress σ (MPa)", color='#888')

        self.ss_canvas = FigureCanvasTkAgg(self.ss_fig, master=ss_frame)
        self.ss_canvas_widget = self.ss_canvas.get_tk_widget()
        self.ss_canvas_widget.configure(background='#0a0a0a')
        self.ss_canvas_widget.pack(fill="both", expand=True)

        # ---- Plot group 3: Moment Redistribution (β) ----
        beta_frame = ctk.CTkFrame(self.plots_scroll, fg_color="#0a0a0a")
        beta_frame.grid(row=2, column=0, sticky="nsew", padx=0, pady=(0, 8))

        self.beta_fig = Figure(figsize=(12, 4.2), facecolor='#0a0a0a')
        self.beta_fig.subplots_adjust(left=0.08, right=0.95, top=0.88, bottom=0.18)
        self.ax_beta = self.beta_fig.add_subplot(111)
        self.ax_beta.set_facecolor('#0a0a0a')
        self.ax_beta.tick_params(colors='#888')
        self.ax_beta.grid(True, alpha=0.2, color='#444')
        self.ax_beta.set_title("Moment Redistribution (β)", color='#00d4ff', fontsize=11)
        self.ax_beta.set_xlabel("Total Load P_total (kN)", color='#888')
        self.ax_beta.set_ylabel("β (%)", color='#888')

        self.beta_canvas = FigureCanvasTkAgg(self.beta_fig, master=beta_frame)
        self.beta_canvas_widget = self.beta_canvas.get_tk_widget()
        self.beta_canvas_widget.configure(background='#0a0a0a')
        self.beta_canvas_widget.pack(fill="both", expand=True)

        # Saved analyses sidebar
        sidebar = ctk.CTkFrame(self.results_frame, fg_color="#16213e", width=250)
        sidebar.grid(row=0, column=2, sticky="nsew", padx=5, pady=5)
        sidebar.grid_propagate(False)
        
        ctk.CTkLabel(sidebar, text="📋 Saved Analyses", font=("Arial", 14, "bold"), 
                     text_color="#00d4ff").pack(pady=(15, 10), padx=10, anchor="w")
        
        self.saved_list_frame = ctk.CTkScrollableFrame(sidebar, fg_color="transparent")
        self.saved_list_frame.pack(fill="both", expand=True, padx=5, pady=5)
        
        # Summary panel
        self.summary_label = ctk.CTkLabel(sidebar, text="No analysis yet", 
                                           text_color="#a8dadc", wraplength=230, justify="left")
        self.summary_label.pack(pady=10, padx=10, anchor="w")

        # M-φ summary table
        ctk.CTkLabel(sidebar, text="📈 M-φ Summary", font=("Arial", 12, "bold"),
                     text_color="#00d4ff").pack(pady=(10, 5), padx=10, anchor="w")
        self.mphi_text = ctk.CTkTextbox(sidebar, height=140, fg_color="#0f3460",
                                        text_color="#a8dadc", border_color="#00d4ff", border_width=1)
        self.mphi_text.pack(fill="x", padx=10, pady=(0, 10))
        self.mphi_text.insert("1.0", "No M-φ data yet")
        self.mphi_text.configure(state="disabled")

        ctk.CTkLabel(sidebar, text="🧩 Verification / FeView", font=("Arial", 12, "bold"),
                     text_color="#00d4ff").pack(pady=(5, 5), padx=10, anchor="w")

        
        ctk.CTkButton(sidebar, text="🚀 Open interactive 3D (Plotly)", command=self._open_interactive_3d_plotly,
                      height=36, font=("Arial", 13, "bold"),
                      fg_color="#27ae60", hover_color="#2ecc71", text_color="#fff").pack(fill="x", padx=10, pady=(0, 6))
        e = ctk.CTkEntry(parent, width=80, height=30, fg_color="#0f3460", border_color="#00d4ff")
        e.insert(0, str(default))
        e.grid(row=0, column=col+1, sticky="e", padx=3)
        e.bind("<KeyRelease>", lambda _: self._schedule_redraw())
        e.bind("<FocusOut>", lambda _: self._schedule_redraw(200))  # Faster when user leaves field
        return e

    def _option(self, parent, label, values, default, col):
        ctk.CTkLabel(parent, text=label, font=("Arial", 11), width=70, anchor="w",
                    text_color="#aaa").grid(row=0, column=col, sticky="w", padx=3)
        o = ctk.CTkOptionMenu(parent, values=values, width=80, height=30,
                             fg_color="#0f3460", button_color="#00d4ff", 
                             dropdown_fg_color="#16213e")
        o.set(default)
        o.grid(row=0, column=col+1, sticky="e", padx=3)
        return o

    def _schedule_redraw(self, delay_ms=1200):
        """Schedule a redraw after delay. Waits for user to finish typing."""
        if self._redraw_job:
            try: self.after_cancel(self._redraw_job)
            except: pass
        self._redraw_job = self.after(delay_ms, self.draw_3d)

    # ========== REBAR LAYERS VISIBILITY ==========
    def _update_rebar_layer_visibility(self):
        try:
            hog_L = int(self.in_hog_layers.get())
        except:
            hog_L = 1
        try:
            sag_L = int(self.in_sag_layers.get())
        except:
            sag_L = 1

        if hog_L >= 2:
            if not self.row_hog_layer2.winfo_ismapped():
                self.row_hog_layer2.pack(fill="x", padx=8, pady=3, before=self.row_hog_comp)
        else:
            if self.row_hog_layer2.winfo_ismapped():
                self.row_hog_layer2.pack_forget()

        if sag_L >= 2:
            if not self.row_sag_layer2.winfo_ismapped():
                self.row_sag_layer2.pack(fill="x", padx=8, pady=3, before=self.row_sag_comp)
        else:
            if self.row_sag_layer2.winfo_ismapped():
                self.row_sag_layer2.pack_forget()

        # Show the "Layer gap" input only when at least one zone uses 2 layers.
        try:
            needs_gap = (hog_L >= 2) or (sag_L >= 2)
            if needs_gap:
                if not self.row_layer_gap.winfo_ismapped():
                    # keep it above the hogging section
                    self.row_layer_gap.pack(fill="x", padx=8, pady=3, before=self.in_hog_layers.master)
            else:
                if self.row_layer_gap.winfo_ismapped():
                    self.row_layer_gap.pack_forget()
        except Exception:
            pass

        self._schedule_redraw(500)

    # ========== FIGURE SYNC ==========
    def _sync_figsize_to_canvas(self):
        try:
            w = int(self.canvas_widget.winfo_width())
            h = int(self.canvas_widget.winfo_height())
            if w < 50 or h < 50:
                return
            try:
                dpi = float(self.canvas_widget.winfo_fpixels('1i'))
            except:
                dpi = float(self.fig.get_dpi())
            if dpi <= 0:
                dpi = 100.0
            try:
                self.fig.set_dpi(dpi)
            except:
                pass
            self.fig.set_size_inches(w / dpi, h / dpi, forward=True)
            fig_bg = '#f8f8f8' if ABAQUS_STYLE else '#050505'
            self.fig.patch.set_facecolor(fig_bg)
            try:
                self.fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            except:
                pass
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
            except:
                pass
        except:
            pass

    # ========== CANVAS EVENTS ==========
    def _on_canvas_resize(self, event):
        try:
            try:
                self.after_idle(self._sync_figsize_to_canvas)
            except:
                pass
            try:
                canvas_bg = "#f8f8f8" if ABAQUS_STYLE else "#050505"
                self.canvas._tkcanvas.configure(background=canvas_bg, highlightthickness=0, borderwidth=0)
            except:
                pass
            try:
                self.fig.subplots_adjust(left=0.0, right=1.0, top=1.0, bottom=0.0)
            except:
                pass
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
                try:
                    self.ax.set_anchor("C")
                except:
                    pass
            except:
                pass
            self.canvas.draw_idle()
        except:
            pass

    def _on_mouse_move(self, event):
        # Track last cursor position on the main axis for cursor-zoom anchoring
        if event.inaxes == self.ax:
            self._last_mouse_event = event
            # While user rotates/pans the 3D view, keep the orientation triad in sync.
            self._schedule_triad_update(35)

    def _schedule_triad_update(self, delay_ms=35):
        """Throttle triad redraw so it doesn't hurt interaction performance."""
        if self._triad_job:
            try:
                self.after_cancel(self._triad_job)
            except Exception:
                pass
        self._triad_job = self.after(delay_ms, self._update_triad_from_main)

    def _update_triad_from_main(self):
        try:
            elev = getattr(self.ax, 'elev', None)
            azim = getattr(self.ax, 'azim', None)
            if elev is None or azim is None:
                elev, azim = 18, -65
            self._draw_axes_triad(float(elev), float(azim))
            self.canvas.draw_idle()
        except Exception:
            pass

    def _draw_axes_triad(self, elev, azim):
        """Draw an orientation triad (X/Y/Z) as a small overlay in the corner."""
        if not hasattr(self, "ax_triad") or self.ax_triad is None:
            return
        axT = self.ax_triad
        axT.clear()
        try:
            axT.set_navigate(False)
        except Exception:
            pass

        # Match main view orientation
        try:
            axT.view_init(elev=elev, azim=azim)
        except Exception:
            pass

        # Keep it clean/fast
        try:
            axT.set_facecolor((0, 0, 0, 0))
        except Exception:
            pass
        axT.set_xlim(0, 1)
        axT.set_ylim(0, 1)
        axT.set_zlim(0, 1)
        try:
            axT.set_box_aspect((1, 1, 1))
        except Exception:
            pass

        # Draw arrows
        L = 0.85
        try:
            if PLOT_SWAP_YZ:
                # DISPLAY mapping: plot(x,y,z) = (x, z, y)
                # So: engineering Y (vertical) is shown along plot +Z
                axT.quiver(0, 0, 0, L, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")  # X
                axT.quiver(0, 0, 0, 0, 0, L, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")  # Y (vertical)
                axT.quiver(0, 0, 0, 0, L, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4da6ff")  # Z (width)
            else:
                axT.quiver(0, 0, 0, L, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")
                axT.quiver(0, 0, 0, 0, L, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")
                axT.quiver(0, 0, 0, 0, 0, L, arrow_length_ratio=0.18, linewidth=2.0, color="#4da6ff")
        except Exception:
            # Fallback: simple lines if quiver not available
            if PLOT_SWAP_YZ:
                axT.plot([0, L], [0, 0], [0, 0])  # X
                axT.plot([0, 0], [0, 0], [0, L])  # Y
                axT.plot([0, 0], [0, L], [0, 0])  # Z
            else:
                axT.plot([0, L], [0, 0], [0, 0])
                axT.plot([0, 0], [0, L], [0, 0])
                axT.plot([0, 0], [0, 0], [0, L])

        # Labels
        try:
            axT.text(L + 0.05, 0, 0, "X", color="white", fontsize=10, weight="bold")
            if PLOT_SWAP_YZ:
                axT.text(0, 0, L + 0.05, "Y", color="white", fontsize=10, weight="bold")
                axT.text(0, L + 0.05, 0, "Z", color="white", fontsize=10, weight="bold")
            else:
                axT.text(0, L + 0.05, 0, "Y", color="white", fontsize=10, weight="bold")
                axT.text(0, 0, L + 0.05, "Z", color="white", fontsize=10, weight="bold")
        except Exception:
            pass

        axT.set_axis_off()

    def _anchor_from_cursor(self, event):
        xlim, ylim, zlim = self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d()
        bbox = self.ax.get_window_extent()
        if bbox.width <= 1 or bbox.height <= 1:
            return (0.5*(xlim[0]+xlim[1]), 0.5*(ylim[0]+ylim[1]), 0.5*(zlim[0]+zlim[1]))
        fx = clamp((event.x - bbox.x0) / bbox.width, 0, 1)
        fy = clamp((event.y - bbox.y0) / bbox.height, 0, 1)
        return (xlim[0]+fx*(xlim[1]-xlim[0]), ylim[0]+(1-fy)*(ylim[1]-ylim[0]), 0.5*(zlim[0]+zlim[1]))

    def _zoom_about_point(self, factor, anchor):
        x0, x1 = self.ax.get_xlim3d()
        y0, y1 = self.ax.get_ylim3d()
        z0, z1 = self.ax.get_zlim3d()
        ax_, ay_, az_ = anchor
        self.ax.set_xlim(ax_+(x0-ax_)/factor, ax_+(x1-ax_)/factor)
        self.ax.set_ylim(ay_+(y0-ay_)/factor, ay_+(y1-ay_)/factor)
        self.ax.set_zlim(az_+(z0-az_)/factor, az_+(z1-az_)/factor)

    def _on_scroll_zoom_cursor(self, event):
        if event.inaxes != self.ax: return
        factor = 1.15 if event.button == "up" else 1/1.15
        self._zoom_about_point(factor, self._anchor_from_cursor(event))
        self.canvas.draw_idle()

    def _zoom_button(self, direction):
        factor = 1.2 if direction > 0 else 1/1.2
        if self._last_mouse_event:
            anchor = self._anchor_from_cursor(self._last_mouse_event)
        else:
            x0, x1 = self.ax.get_xlim3d()
            y0, y1 = self.ax.get_ylim3d()
            z0, z1 = self.ax.get_zlim3d()
            anchor = (0.5*(x0+x1), 0.5*(y0+y1), 0.5*(z0+z1))
        self._zoom_about_point(factor, anchor)
        self.canvas.draw_idle()

    def _fit_view(self):
        if self._base_limits:
            (x0,x1), (y0,y1), (z0,z1) = self._base_limits
            self.ax.set_xlim(x0, x1); self.ax.set_ylim(y0, y1); self.ax.set_zlim(z0, z1)
            self.canvas.draw_idle()

    def _reset_view(self):
        try: elev, azim = float(self.in_elev.get()), float(self.in_azim.get())
        except: elev, azim = 18, -65
        self.ax.view_init(elev=elev, azim=azim)
        self._fit_view()

    def _zoom_to_joint(self):
        """Zoom to the joint region to see bolts clearly"""
        try:
            # Get joint dimensions
            H = self._safe_float(self.in_H.get(), 600)
            b = self._safe_float(self.in_b.get(), 400)
            p_len = self._safe_float(self.in_p_len.get(), 800)
            top_t = self._safe_float(self.in_top_t.get(), 12)
            side_t = self._safe_float(self.in_side_t.get(), 10)
            P = self.PROTRUDE
            
            # Joint region limits (centered on joint)
            margin = 50
            x_min, x_max = -p_len/2 - margin, p_len/2 + margin
            y_min, y_max = -margin, H + top_t + P + margin
            z_min, z_max = -b/2 - side_t - P - margin, b/2 + side_t + P + margin
            
            # Make equal aspect ratio
            dx = x_max - x_min
            dy = y_max - y_min
            dz = z_max - z_min
            max_range = max(dx, dy, dz)
            
            x_mid = (x_min + x_max) / 2
            y_mid = (y_min + y_max) / 2
            z_mid = (z_min + z_max) / 2
            
            x_min, x_max = x_mid - max_range/2, x_mid + max_range/2
            y_min, y_max = y_mid - max_range/2, y_mid + max_range/2
            z_min, z_max = z_mid - max_range/2, z_mid + max_range/2
            
            if PLOT_SWAP_YZ:
                self.ax.set_xlim(x_min, x_max)
                self.ax.set_ylim(z_min, z_max)
                self.ax.set_zlim(y_min, y_max)
            else:
                self.ax.set_xlim(x_min, x_max)
                self.ax.set_ylim(y_min, y_max)
                self.ax.set_zlim(z_min, z_max)
            
            # Set good viewing angle for joint
            self.ax.view_init(elev=25, azim=-50)
            self.canvas.draw_idle()
        except Exception as e:
            print(f"Zoom to joint error: {e}")

    def _quality_params(self):
        """Rendering detail controls.

        * Fast: lightweight primitives (lines instead of surfaces), fewer points.
        * Quality: smoother cylinders/bends and denser stirrup arcs.
        """
        q = (self.in_quality.get() or "").strip().lower()
        if q in ("quality", "high"):
            return dict(n_theta=8, n_arc=6, use_simple=False, stirrup_simple=False)

        # default = fast
        # In Abaqus-style view we still want cylinders to be real solids (not single lines),
        # otherwise bolts/anchors blend into the background and look "non-realistic".
        if ABAQUS_STYLE:
            return dict(n_theta=4, n_arc=3, use_simple=False, stirrup_simple=True)
        return dict(n_theta=4, n_arc=3, use_simple=True, stirrup_simple=True)

    def _update_axes_triad(self, elev=None, azim=None):
        """Draw a small XYZ axes triad in the corner of the 3D viewport."""
        if not hasattr(self, "ax_triad") or self.ax_triad is None:
            return
        ax = self.ax_triad
        ax.clear()
        ax.set_axis_off()

        try:
            if elev is None:
                elev = getattr(self.ax, "elev", 20)
            if azim is None:
                azim = getattr(self.ax, "azim", -60)
            ax.view_init(elev=float(elev), azim=float(azim))
        except Exception:
            pass

        # Keep fixed limits so the triad doesn't auto-scale
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_zlim(0, 1)

        # Draw arrows (quiver) + labels
        try:
            if PLOT_SWAP_YZ:
                ax.quiver(0, 0, 0, 0.85, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")  # X
                ax.quiver(0, 0, 0, 0, 0, 0.85, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")  # Y
                ax.quiver(0, 0, 0, 0, 0.85, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4d88ff")  # Z
                ax.text(0.92, 0, 0, "X", fontsize=10, color="#ffcccc")
                ax.text(0, 0, 0.92, "Y", fontsize=10, color="#ccffcc")
                ax.text(0, 0.92, 0, "Z", fontsize=10, color="#cce0ff")
            else:
                ax.quiver(0, 0, 0, 0.85, 0, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#ff4d4d")
                ax.quiver(0, 0, 0, 0, 0.85, 0, arrow_length_ratio=0.18, linewidth=2.0, color="#4dff4d")
                ax.quiver(0, 0, 0, 0, 0, 0.85, arrow_length_ratio=0.18, linewidth=2.0, color="#4d88ff")
                ax.text(0.92, 0, 0, "X", fontsize=10, color="#ffcccc")
                ax.text(0, 0.92, 0, "Y", fontsize=10, color="#ccffcc")
                ax.text(0, 0, 0.92, "Z", fontsize=10, color="#cce0ff")
        except Exception:
            # Fallback if quiver fails on some backends
            if PLOT_SWAP_YZ:
                ax.plot([0, 0.85], [0, 0], [0, 0])  # X
                ax.plot([0, 0], [0, 0], [0, 0.85])  # Y
                ax.plot([0, 0], [0, 0.85], [0, 0])  # Z
            else:
                ax.plot([0, 0.85], [0, 0], [0, 0])
                ax.plot([0, 0], [0, 0.85], [0, 0])
                ax.plot([0, 0], [0, 0], [0, 0.85])

    def _safe_float(self, s, default=0.0):
        """Safely convert string to float, return default on error"""
        try:
            return float(s.strip().replace(',', '.'))
        except (ValueError, AttributeError):
            return default
    
    def _safe_int(self, s, default=0):
        """Safely convert string to int, return default on error"""
        try:
            return int(float(s.strip().replace(',', '.')))
        except (ValueError, AttributeError):
            return default


    def _find_zero_numeric_paths(self, obj, prefix=""):
        """Recursively find any numeric values equal to 0 inside nested dict/list structures.
        Booleans are ignored (because bool is a subclass of int in Python).
        Returns a list of dotted paths, e.g.:
          materials.confinement.spacing_mm
          rebar_layers[0].dia_mm
        """
        paths = []

        def _walk(x, p):
            # Ignore booleans explicitly
            if isinstance(x, bool) or x is None:
                return
            # Numbers
            if isinstance(x, (int, float)) and not isinstance(x, bool):
                if float(x) == 0.0:
                    paths.append(p if p else "<root>")
                return
            # Dict
            if isinstance(x, dict):
                for k, v in x.items():
                    kk = str(k)
                    np = f"{p}.{kk}" if p else kk
                    _walk(v, np)
                return
            # List / tuple
            if isinstance(x, (list, tuple)):
                for i, v in enumerate(x):
                    np = f"{p}[{i}]" if p else f"[{i}]"
                    _walk(v, np)
                return
            # Other types: ignore (strings, etc.)
            return

        _walk(obj, prefix)
        # Sort for stable display
        return sorted(set(paths))

    def _parse_int_list(self, text, default=None, allowed=None):
        """Parse a comma/space-separated list of ints.
        - default: list returned if parsing yields nothing/invalid
        - allowed: optional set/tuple of allowed values (e.g., {1,2})
        """
        if default is None:
            default = []
        try:
            raw = str(text).strip()
            if not raw:
                return list(default)
            parts = [p for p in re.split(r"[\s,]+", raw) if p]
            vals = [int(p) for p in parts]
        except Exception:
            return list(default)
        if allowed is not None:
            vals = [v for v in vals if v in allowed]
        return vals if vals else list(default)

    def _get_layers(self, layers_opt, n1, d1, n2, d2, length, comp_n, comp_d, comp_len):
        L = self._safe_int(layers_opt.get(), 1)
        layers = [(self._safe_float(d1.get(), 16), max(1, self._safe_int(n1.get(), 3)))]
        if L == 2: 
            layers.append((self._safe_float(d2.get(), 16), max(1, self._safe_int(n2.get(), 2))))
        return layers, self._safe_float(length.get(), 2000), self._safe_int(comp_n.get(), 2), self._safe_float(comp_d.get(), 12), self._safe_float(comp_len.get(), 800)

    def _stirrup_positions_left(self, x_support, x_joint, s_support, s_joint):
        """
        Stirrup spacing in the left span:
        x_support < x_joint (support on the left, joint on the right)
        """
        if x_joint <= x_support or s_support <= 0 or s_joint <= 0:
            return np.array([])
        
        mid = (x_support + x_joint) / 2.0
        pts = set()
        
        # From support: 50, 100, then every s_support
        pts.add(x_support + 50)
        pts.add(x_support + 100)
        x = x_support + 100 + s_support
        while x <= mid + 1e-9:
            pts.add(x)
            x += s_support
        
        # From joint: 50, then every s_joint
        pts.add(x_joint - 50)
        x = x_joint - 50 - s_joint
        while x >= mid - 1e-9:
            pts.add(x)
            x -= s_joint
        
        return np.array(sorted([p for p in pts if x_support <= p <= x_joint]))
    
    def _stirrup_positions_right(self, x_joint, x_support, s_support, s_joint):
        """
        Stirrup spacing in the right span:
        x_joint < x_support (joint on the left, support on the right)
        """
        if x_support <= x_joint or s_support <= 0 or s_joint <= 0:
            return np.array([])
        
        mid = (x_joint + x_support) / 2.0
        pts = set()
        
        # From joint: 50, then every s_joint
        pts.add(x_joint + 50)
        x = x_joint + 50 + s_joint
        while x <= mid + 1e-9:
            pts.add(x)
            x += s_joint
        
        # From support: 50, 100, then every s_support
        pts.add(x_support - 50)
        pts.add(x_support - 100)
        x = x_support - 100 - s_support
        while x >= mid - 1e-9:
            pts.add(x)
            x -= s_support
        
        return np.array(sorted([p for p in pts if x_joint <= p <= x_support]))

    # ========== DRAW ==========
    def draw_3d(self):
        try:
            self._sync_figsize_to_canvas()

            # Read values with safe conversion
            H = self._safe_float(self.in_H.get(), 600)
            b = self._safe_float(self.in_b.get(), 400)
            gap = 0.0  # forced: concrete cut (Gap=0)
            span = self._safe_float(self.in_span.get(), 5000)
            p_len = self._safe_float(self.in_p_len.get(), 800)
            top_t = self._safe_float(self.in_top_t.get(), 12)
            side_t = self._safe_float(self.in_side_t.get(), 10)
            edge_x = self._safe_float(self.in_edge_x.get(), 50)
            pitch_x = self._safe_float(self.in_pitch_x.get(), 100)
            gage_y = self._safe_float(self.in_gage_y.get(), 80)
            try:
                pattern = [int(x.strip()) for x in self.in_pattern.get().split(",") if x.strip().isdigit()]
                if not pattern:
                    pattern = [2, 2, 2, 2]
            except:
                pattern = [2, 2, 2, 2]
            side_bolt_d = self._safe_float(self.in_side_bolt_d.get(), 16)
            embed = self._safe_float(self.in_embed.get(), 150)
            top_edge_x = self._safe_float(self.in_top_edge_x.get(), 60)
            top_pitch_x = self._safe_float(self.in_top_pitch_x.get(), 120)
            top_gage_z = self._safe_float(self.in_top_gage_z.get(), 140)
            try:
                top_pattern = [int(x.strip()) for x in self.in_top_pattern.get().split(",") if x.strip().lstrip("-").isdigit()]
                if not top_pattern:
                    top_pattern = [2, 1, 2]
            except:
                top_pattern = [2, 1, 2]
            top_bolt_d = self._safe_float(self.in_top_bolt_d.get(), 20)
            cover = self._safe_float(self.in_cover.get(), 35)
            stir_d = 0.0  # removed in v21
            stir_s_support = 100.0  # default (inputs removed)
            stir_s_joint = 150.0  # default (inputs removed)
            layer_gap = self._safe_float(self.in_layer_gap.get(), 30)

            hog_layers, hog_L, hog_comp_n, hog_comp_d, hog_comp_L = self._get_layers(self.in_hog_layers, self.in_hog_n1, self.in_hog_d1, self.in_hog_n2, self.in_hog_d2, self.in_hog_length, self.in_hog_comp_n, self.in_hog_comp_d, self.in_hog_comp_len)
            sag_layers, sag_L, sag_comp_n, sag_comp_d, sag_comp_L = self._get_layers(self.in_sag_layers, self.in_sag_n1, self.in_sag_d1, self.in_sag_n2, self.in_sag_d2, self.in_sag_length, self.in_sag_comp_n, self.in_sag_comp_d, self.in_sag_comp_len)
            elev = 18.0  # default (camera UI removed)
            azim = -65.0  # default (camera UI removed)
            qp = self._quality_params()
            n_theta, n_arc, use_simple, stirrup_simple = qp["n_theta"], qp["n_arc"], qp["use_simple"], qp["stirrup_simple"]

            # Preserve current camera before redraw (so edits won't reset zoom)
            self.saved_view = None
            if getattr(self, '_view_initialized', False):
                try:
                    self.saved_view = (self.ax.elev, self.ax.azim, self.ax.get_xlim3d(), self.ax.get_ylim3d(), self.ax.get_zlim3d())
                except Exception:
                    self.saved_view = None

            # Clear
            self.ax.clear()
            pal = _get_view_palette()
            self.ax.set_facecolor(pal["bg"])
            self.ax.grid(False)
            try:
                bg = pal["pane"]
                for axis in (self.ax.xaxis, self.ax.yaxis, self.ax.zaxis):
                    try:
                        axis.pane.set_facecolor(bg)
                        axis.pane.set_edgecolor((0, 0, 0, 0))
                    except:
                        pass
                    try:
                        axis._axinfo['grid']['color'] = (0, 0, 0, 0)
                    except:
                        pass
            except:
                pass

            y0, y1, z0, z1 = -H/2, H/2, -b/2, b/2
            left_x0, left_x1 = -span, -gap/2
            right_x0, right_x1 = gap/2, span

            # Concrete (Abaqus-like: light grey, more transparent to see bolts)
            add_cuboid(self.ax, left_x0, left_x1, y0, y1, z0, z1, pal["concrete"], 0.25 if ABAQUS_STYLE else 0.13, edge_color=pal["edge"])
            add_cuboid(self.ax, right_x0, right_x1, y0, y1, z0, z1, pal["concrete"], 0.25 if ABAQUS_STYLE else 0.13, edge_color=pal["edge"])

            # Plates - more transparent to see bolts through them
            plate_x0, plate_x1 = -p_len/2, p_len/2
            steel = pal["steel"]
            # Very transparent (0.40) so bolts show through
            plate_alpha = 0.40 if ABAQUS_STYLE else 0.35
            add_cuboid(self.ax, plate_x0, plate_x1, y1, y1+top_t, z0, z1, steel, plate_alpha, edge_color=pal["edge"])
            add_cuboid(self.ax, plate_x0, plate_x1, y0, y1+top_t, z0-side_t, z0, steel, plate_alpha, edge_color=pal["edge"])
            add_cuboid(self.ax, plate_x0, plate_x1, y0, y1+top_t, z1, z1+side_t, steel, plate_alpha, edge_color=pal["edge"])

            # Visual aid: show the "effective" required half-length based on bolt/anchor patterns
            # so if the user enters a plate length longer than needed it is obvious in the view.
            try:
                req_side = (gap/2 + edge_x + max(0, len(pattern)-1)*pitch_x)
                req_top = (gap/2 + top_edge_x + max(0, len(top_pattern)-1)*top_pitch_x)
                req_half = max(req_side, req_top) + max(20.0, 0.5*max(side_bolt_d, top_bolt_d))
                if req_half < (p_len/2 - 1e-6):
                    y_vis = y1 + top_t + (0.15*top_t + 2.0)
                    z_vis0, z_vis1 = z0 - 0.15*side_t, z1 + 0.15*side_t
                    xA, xB = -req_half, req_half
                    # dashed frame indicating where fastener lines end
                    X0, Z0, Y0v = p3(xA, y_vis, z_vis0)
                    X1, Z1, Y1v = p3(xA, y_vis, z_vis1)
                    X2, Z2, Y2v = p3(xB, y_vis, z_vis0)
                    X3, Z3, Y3v = p3(xB, y_vis, z_vis1)
                    self.ax.plot([X0, X1], [Z0, Z1], [Y0v, Y1v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X2, X3], [Z2, Z3], [Y2v, Y3v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X0, X2], [Z0, Z2], [Y0v, Y2v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
                    self.ax.plot([X1, X3], [Z1, Z3], [Y1v, Y3v], linestyle='--', linewidth=1.2, color=(0,0,0,0.35))
            except Exception:
                pass

            P = self.PROTRUDE
            # Real bolt dimensions (no scaling)
            r_side = side_bolt_d / 2.0
            r_nut = side_bolt_d / 2.0 * 1.5  # Nut is 1.5x bolt diameter
            nut_len = side_bolt_d * 0.8
            # Bolts extend through the plates
            z_sh0, z_sh1 = z0 - side_t - P, z1 + side_t + P

            def _centered_positions(n: int, spacing: float):
                """Return n positions centered around 0 with adjacent spacing."""
                try:
                    n = int(n)
                except Exception:
                    return []
                if n <= 0:
                    return []
                if n == 1:
                    return [0.0]
                # positions: (i - (n-1)/2) * spacing
                mid = 0.5 * (n - 1)
                return [float((i - mid) * spacing) for i in range(n)]

            for side in (-1, 1):
                for i, num in enumerate(pattern):
                    x = side * (gap/2 + edge_x + i*pitch_x)
                    if abs(x) > p_len/2 - 1e-6: continue
                    for yy in _centered_positions(num, gage_y):
                        # Web bolts: force high contrast in Abaqus-style view
                        add_cylinder_z(self.ax, z_sh0, z_sh1, x, yy, r_side, pal["fastener"], 1.0, n_theta, use_simple)
                        if not use_simple:
                            add_cylinder_z(self.ax, z_sh0, z_sh0+nut_len, x, yy, r_nut, pal["fastener_head"], 1.0, n_theta)
                            add_cylinder_z(self.ax, z_sh1-nut_len, z_sh1, x, yy, r_nut, pal["fastener_head"], 1.0, n_theta)

            # Top anchors - real dimensions
            r_top = top_bolt_d / 2.0
            r_head = top_bolt_d / 2.0 * 1.5
            head_len = top_bolt_d * 0.8
            y_plate_top, y_sh_top, y_sh_bot = y1 + top_t, y1 + top_t + P, y1 + top_t - embed

            # Top anchors: symmetric about the joint center. Pattern values are number of anchors
            # on the same x-line, distributed in Z symmetrically about z=0 using top_gage_z.

            def _centered_positions_z(n: int, spacing: float):
                if n <= 0:
                    return []
                if n == 1 or spacing <= 0:
                    return [0.0]
                half = 0.5 * (n - 1)
                return [float((i - half) * spacing) for i in range(n)]

            for side in (-1, 1):
                for i, num in enumerate(top_pattern):
                    x = side * (gap/2 + top_edge_x + i*top_pitch_x)
                    if abs(x) > p_len/2 - 1e-6:
                        continue
                    z_list = _centered_positions_z(int(num), float(top_gage_z))
                    for zz in z_list:
                        # Anchors: dark + visible (avoid blending with background)
                        add_cylinder_y(self.ax, y_sh_bot, y_sh_top, x, zz, r_top, pal["fastener"], 1.0, n_theta, use_simple)
                        if not use_simple:
                            add_cylinder_y(self.ax, y_plate_top, y_plate_top+head_len, x, zz, r_head, pal["fastener_head"], 1.0, n_theta)

            # Stirrups
            r_st = max(0.7, stir_d/2)
            yB, yT, zL, zR = y0+cover+stir_d/2, y1-cover-stir_d/2, z0+cover+stir_d/2, z1-cover-stir_d/2
            rf = max(0, min(max(2*stir_d, 10), 0.45*(yT-yB), 0.45*(zR-zL)))

            def stirrup_pts(xc):
                if use_simple: return [(xc,yB,zL), (xc,yB,zR), (xc,yT,zR), (xc,yT,zL), (xc,yB,zL)]
                pts = [(xc, yB, zL+rf), (xc, yB, zR-rf)]
                for th in np.linspace(-np.pi/2, 0, n_arc): pts.append((xc, yB+rf+rf*np.sin(th), zR-rf+rf*np.cos(th)))
                pts.append((xc, yT-rf, zR))
                for th in np.linspace(0, np.pi/2, n_arc): pts.append((xc, yT-rf+rf*np.sin(th), zR-rf+rf*np.cos(th)))
                pts.append((xc, yT, zL+rf))
                for th in np.linspace(np.pi/2, np.pi, n_arc): pts.append((xc, yT-rf+rf*np.sin(th), zL+rf+rf*np.cos(th)))
                pts.append((xc, yB+rf, zL))
                for th in np.linspace(np.pi, 3*np.pi/2, n_arc): pts.append((xc, yB+rf+rf*np.sin(th), zL+rf+rf*np.cos(th)))
                pts.append((xc, yB, zL+rf))
                return pts

            def draw_stirrups_left(x_support, x_joint):
                """Draw stirrups in the left span"""
                xs = self._stirrup_positions_left(x_support, x_joint, stir_s_support, stir_s_joint)
                if len(xs) == 0: return
                for xc in xs:
                    pts = stirrup_pts(xc)
                    if stirrup_simple:
                        # Fast: simple line segments
                        coords = [(p3(p[0], p[1], p[2])) for p in pts]
                        xs_line = [c[0] for c in coords]
                        ys_line = [c[1] for c in coords]
                        zs_line = [c[2] for c in coords]
                        self.ax.plot(xs_line, ys_line, zs_line, color=pal["stirrup"], linewidth=1.5, alpha=0.9)
                    else:
                        for a, b_ in zip(pts[:-1], pts[1:]):
                            add_tube(self.ax, a, b_, r_st, pal["stirrup"], 0.95 if ABAQUS_STYLE else 0.88, n_theta, 2, use_simple)

            def draw_stirrups_right(x_joint, x_support):
                """Draw stirrups in the right span"""
                xs = self._stirrup_positions_right(x_joint, x_support, stir_s_support, stir_s_joint)
                if len(xs) == 0: return
                for xc in xs:
                    pts = stirrup_pts(xc)
                    if stirrup_simple:
                        # Fast: simple line segments
                        coords = [(p3(p[0], p[1], p[2])) for p in pts]
                        xs_line = [c[0] for c in coords]
                        ys_line = [c[1] for c in coords]
                        zs_line = [c[2] for c in coords]
                        self.ax.plot(xs_line, ys_line, zs_line, color=pal["stirrup"], linewidth=1.5, alpha=0.9)
                    else:
                        for a, b_ in zip(pts[:-1], pts[1:]):
                            add_tube(self.ax, a, b_, r_st, pal["stirrup"], 0.95 if ABAQUS_STYLE else 0.88, n_theta, 2, use_simple)

            # Left span: left_x0 = support, left_x1 = joint
            draw_stirrups_left(left_x0, left_x1)
            # Right span: right_x0 = joint, right_x1 = support
            draw_stirrups_right(right_x0, right_x1)

            # Longitudinal bars
            def draw_layers(xa, xb, is_top, layers, color):
                if xb <= xa or not layers: return
                offsets, d_prev = [], None
                for k, (d, n) in enumerate(layers):
                    # 'cover' is clear cover to bar surface (layer-1).
                    # 'layer_gap' is clear distance between bar surfaces (vertical).
                    offsets.append(cover + d/2 if k == 0 else cover + d_prev + layer_gap + d/2)
                    d_prev = d
                for (d, n), off in zip(layers, offsets):
                    if n <= 0 or d <= 0: continue
                    r, y = max(0.7, d/2), (y1-off) if is_top else (y0+off)
                    for zc in z_positions_for_bars(b, cover, stir_d, d, n):
                        add_cylinder_x(self.ax, xa, xb, y, zc, r, color, 0.98 if ABAQUS_STYLE else 0.93, n_theta, use_simple)

            def draw_face(xa, xb, is_top, n, d, color):
                if xb <= xa or n <= 0 or d <= 0: return
                r, off = max(0.7, d/2), cover + d/2
                y = (y1-off) if is_top else (y0+off)
                for zc in z_positions_for_bars(b, cover, stir_d, d, n):
                    add_cylinder_x(self.ax, xa, xb, y, zc, r, color, 0.93, n_theta, use_simple)

            xL_hog_a, xL_hog_b = max(left_x0+cover, left_x1-cover-hog_L), left_x1-cover
            xR_hog_a, xR_hog_b = right_x0+cover, min(right_x1-cover, right_x0+cover+hog_L)
            xL_sag_a, xL_sag_b = left_x0+cover, min(left_x1-cover, left_x0+cover+sag_L)
            xR_sag_a, xR_sag_b = max(right_x0+cover, right_x1-cover-sag_L), right_x1-cover

            # Set compression zone length to tension zone length if not specified
            if hog_comp_L <= 0:
                hog_comp_L = hog_L
            if sag_comp_L <= 0:
                sag_comp_L = sag_L

            xL_hogc_a, xL_hogc_b = max(left_x0+cover, left_x1-cover-hog_comp_L), left_x1-cover
            xR_hogc_a, xR_hogc_b = right_x0+cover, min(right_x1-cover, right_x0+cover+hog_comp_L)
            xL_sagc_a, xL_sagc_b = left_x0+cover, min(left_x1-cover, left_x0+cover+sag_comp_L)
            xR_sagc_a, xR_sagc_b = max(right_x0+cover, right_x1-cover-sag_comp_L), right_x1-cover

            draw_layers(xL_hog_a, xL_hog_b, True, hog_layers, pal["rebar"])
            draw_layers(xR_hog_a, xR_hog_b, True, hog_layers, pal["rebar"])
            draw_face(xL_hogc_a, xL_hogc_b, False, hog_comp_n, hog_comp_d, pal["rebar"])
            draw_face(xR_hogc_a, xR_hogc_b, False, hog_comp_n, hog_comp_d, pal["rebar"])
            draw_layers(xL_sag_a, xL_sag_b, False, sag_layers, pal["rebar"])
            draw_layers(xR_sag_a, xR_sag_b, False, sag_layers, pal["rebar"])
            draw_face(xL_sagc_a, xL_sagc_b, True, sag_comp_n, sag_comp_d, pal["rebar"])
            draw_face(xR_sagc_a, xR_sagc_b, True, sag_comp_n, sag_comp_d, pal["rebar"])

            # View
            self.ax.view_init(elev=elev, azim=azim)
            x_min, x_max = left_x0-140, right_x1+140
            y_min, y_max = y0-160, y1+top_t+P+220
            z_min, z_max = z0-side_t-P-220, z1+side_t+P+220
            
            # Make equal aspect ratio - same scale in all directions
            dx = x_max - x_min
            dy = y_max - y_min
            dz = z_max - z_min
            max_range = max(dx, dy, dz)
            
            # Center and expand each axis to max_range
            x_mid = (x_min + x_max) / 2
            y_mid = (y_min + y_max) / 2
            z_mid = (z_min + z_max) / 2
            
            x_min, x_max = x_mid - max_range/2, x_mid + max_range/2
            y_min, y_max = y_mid - max_range/2, y_mid + max_range/2
            z_min, z_max = z_mid - max_range/2, z_mid + max_range/2
            
            if PLOT_SWAP_YZ:
                self._base_limits = ((x_min, x_max), (z_min, z_max), (y_min, y_max))
                self.ax.set_xlim(x_min, x_max); self.ax.set_ylim(z_min, z_max); self.ax.set_zlim(y_min, y_max)
            else:
                self._base_limits = ((x_min, x_max), (y_min, y_max), (z_min, z_max))
                self.ax.set_xlim(x_min, x_max); self.ax.set_ylim(y_min, y_max); self.ax.set_zlim(z_min, z_max)
            # Keep camera stable across parameter edits
            if self.saved_view is not None:
                try:
                    elev0, azim0, xl, yl, zl = self.saved_view
                    self.ax.view_init(elev=elev0, azim=azim0)
                    self.ax.set_xlim3d(xl); self.ax.set_ylim3d(yl); self.ax.set_zlim3d(zl)
                except Exception:
                    pass

            try:
                self.ax.set_position([0.0, 0.0, 1.0, 1.0])
                try:
                    self.ax.set_anchor('C')
                except:
                    pass
            except:
                pass
            try:
                # Equal aspect ratio - 1mm = 1mm in all directions
                self.ax.set_box_aspect((1, 1, 1))
            except:
                pass
            self.ax.set_axis_off()
            if not getattr(self, '_view_initialized', False):
                self._view_initialized = True

            # Update orientation triad (corner axes)
            try:
                self._draw_axes_triad(elev, azim)
            except Exception:
                pass
            self.canvas.draw_idle()

        except Exception as e:
            print(f"Draw error: {e}")
            import traceback; traceback.print_exc()

    # ---------- OpenSees displacement-control UI helpers ----------
    def _toggle_os_advanced(self):
        """Show/hide advanced numerical inputs (UI only)."""
        self._os_adv_visible = not getattr(self, "_os_adv_visible", False)
        for fr in getattr(self, "_os_adv_rows", []):
            try:
                if self._os_adv_visible and (not getattr(self, "var_os_auto_num", None) or not self.var_os_auto_num.get()):
                    fr.pack(fill="x", padx=8, pady=3)
                else:
                    fr.pack_forget()
            except Exception:
                pass
        self._schedule_redraw()

    def _on_os_auto_num_changed(self):
        """Auto on: hide advanced and use recommended values. Auto off: allow advanced."""
        auto = True
        try:
            auto = bool(self.var_os_auto_num.get())
        except Exception:
            auto = True

        if auto:
            self._os_adv_visible = False
            for fr in getattr(self, "_os_adv_rows", []):
                try:
                    fr.pack_forget()
                except Exception:
                    pass

        try:
            state = "disabled" if auto else "normal"
            self.os_duinc.configure(state=state)
            self.os_tol.configure(state=state)
            self.os_maxiter.configure(state=state)
        except Exception:
            pass

        self._update_os_num_label()
        self._schedule_redraw()
    def _compute_os_num_settings(self):
        """Compute effective Arc-Length solver settings.

        In Arc-Length mode, the GUI fields keep their historical names but meanings are:
        - Stop Limit δ (mm): stop criterion only
        - Init. Arc Radius (mm): initial arc-length radius s0
        """
        target = self._safe_float(self.os_dutarget.get(), 30.0)
        auto = bool(self.var_os_auto_num.get()) if hasattr(self, "var_os_auto_num") else True
        preset = "Batch / AI (Robust)"
        if hasattr(self, "os_preset_var"):
            try:
                preset = str(self.os_preset_var.get())
            except Exception:
                preset = "Batch / AI (Robust)"

        if auto:
            if "Thesis" in preset:
                dU_abs, tol, max_iter = 0.1, 1.0e-6, 50
            else:
                dU_abs, tol, max_iter = 0.5, 1.0e-4, 100
        else:
            dU_abs = abs(self._safe_float(self.os_duinc.get(), 0.5))
            tol = float(self._safe_float(self.os_tol.get(), 1.0e-4))
            max_iter = int(max(1, round(self._safe_float(self.os_maxiter.get(), 100))))

        # Keep sign of the current Arc Radius input (if user wants negative direction displayed)
        cur_du = self._safe_float(self.os_duinc.get(), -dU_abs)
        sign = -1.0 if cur_du < 0 else 1.0
        dU_inc = sign * dU_abs

        # For Arc-Length, tcl_builder enforces a large minimum max_steps.
        # Here we estimate steps for display purposes only.
        if dU_abs > 1e-12:
            max_steps = int(max(60, min(5000, round(abs(target) / dU_abs) * 2)))
        else:
            max_steps = 5000

        return float(dU_inc), int(max_steps), float(tol), int(max_iter)

    def _update_os_num_label(self):
        """Update label showing effective solver settings."""
        try:
            dU_inc, max_steps, tol, max_iter = self._compute_os_num_settings()
            if hasattr(self, "lbl_os_num"):
                self.lbl_os_num.configure(
                    text=f"s0={abs(dU_inc):.3g} mm | tol={tol:.1e} | iter={max_iter} | steps≈{max_steps}"
                )
        except Exception:
            if hasattr(self, "lbl_os_num"):
                self.lbl_os_num.configure(text="solver settings: (invalid input)")

    def _build_ai_tab(self):
        """Build the AI calibration tab (inverse analysis vs experimental CSV)."""
        # State
        self.ai_exp_csv_var = tk.StringVar(value="")
        self.ai_trials_var = tk.StringVar(value="30")
        self.ai_clean_var = tk.BooleanVar(value=True)
        self.ai_running = False

        # Header
        title = ctk.CTkLabel(
            self.ai_scroll,
            text="AI-Based Inverse Analysis (Calibration)",
            font=("Arial", 16, "bold"),
            text_color="#00d4ff",
        )
        title.pack(anchor="w", padx=12, pady=(12, 6))

        info = ctk.CTkLabel(
            self.ai_scroll,
            text="Calibrate model parameters to match an experimental Load–Deflection curve (CSV: disp_mm, load_kN).",
            font=("Arial", 12),
            text_color="#a0a0a0",
            wraplength=330,
            justify="left",
        )
        info.pack(anchor="w", padx=12, pady=(0, 10))

        # CSV selection
        csv_frame = ctk.CTkFrame(self.ai_scroll, fg_color="#16213e", corner_radius=10)
        csv_frame.pack(fill="x", padx=12, pady=(0, 10))

        ctk.CTkLabel(csv_frame, text="Experimental CSV", font=("Arial", 13, "bold"), text_color="#ffffff").pack(
            anchor="w", padx=12, pady=(10, 6)
        )

        row = ctk.CTkFrame(csv_frame, fg_color="transparent")
        row.pack(fill="x", padx=12, pady=(0, 10))

        self.ai_csv_entry = ctk.CTkEntry(row, textvariable=self.ai_exp_csv_var, height=34)
        self.ai_csv_entry.pack(side="left", fill="x", expand=True)

        btn_browse = ctk.CTkButton(
            row,
            text="Browse...",
            width=100,
            height=34,
            fg_color="#0f3460",
            hover_color="#00a8cc",
            command=self._browse_ai_csv,
        )
        btn_browse.pack(side="left", padx=(10, 0))

        # Settings + parameter selection
        settings_frame = ctk.CTkFrame(self.ai_scroll, fg_color="#16213e", corner_radius=10)
        settings_frame.pack(fill="x", padx=12, pady=(0, 10))

        ctk.CTkLabel(settings_frame, text="Calibration Setup", font=("Arial", 13, "bold"), text_color="#ffffff").pack(
            anchor="w", padx=12, pady=(10, 6)
        )

        set_row = ctk.CTkFrame(settings_frame, fg_color="transparent")
        set_row.pack(fill="x", padx=12, pady=(0, 8))
        ctk.CTkLabel(set_row, text="Trials", font=("Arial", 12), text_color="#a0a0a0").pack(side="left")
        self.ai_trials_entry = ctk.CTkEntry(set_row, textvariable=self.ai_trials_var, width=80, height=30)
        self.ai_trials_entry.pack(side="left", padx=(10, 0))
        self.ai_clean_chk = ctk.CTkCheckBox(
            set_row, text="Clean temp results", variable=self.ai_clean_var, onvalue=True, offvalue=False
        )
        self.ai_clean_chk.pack(side="left", padx=(18, 0))

        # Default values from current UI params
        try:
            base = self._collect_params()
        except Exception:
            base = {}

        def _get_nested(dct, path, default=0.0):
            cur = dct
            for k in path.split("."):
                if not isinstance(cur, dict) or k not in cur:
                    return default
                cur = cur[k]
            return cur

        param_defs = [
            {"label": "Concrete compressive strength fc (MPa)", "path": "materials.fc", "log": False, "kind": "float"},
            {"label": "Bolt stiffness factor (0.10 to 1.00)", "path": "connection.bolt_stiffness_factor", "log": False, "kind": "float", "low_default": 0.10, "high_default": 1.00},
            {"label": "Top anchor shear factor (0.00 to 1.00)", "path": "connection.top_anchors.shear_factor", "log": False, "kind": "float", "low_default": 0.00, "high_default": 1.00},
            {"label": "Web bolt rows (longitudinal) - design variable", "path": "connection.web_bolts.n_rows", "log": False, "kind": "web_bolt_rows", "low_default": 1, "high_default": 12},
        ]

        self.ai_param_rows = []
        for pd in param_defs:
            kind = (pd.get("kind") or "float").lower()

            # Determine a current value to build default bounds for the UI
            if kind in ("web_bolt_rows", "bolt_rows"):
                pat = _get_nested(base, "connection.web_bolts.pattern", []) or []
                try:
                    cur_val = int(len(pat)) if isinstance(pat, (list, tuple)) else int(pat)
                except Exception:
                    cur_val = 4
                cur_val = max(1, cur_val)
                low0 = int(pd.get("low_default", max(1, cur_val // 2)))
                high0 = int(pd.get("high_default", max(low0 + 1, cur_val * 2)))
            else:
                try:
                    cur_val = float(_get_nested(base, pd["path"], 0.0) or 0.0)
                except Exception:
                    cur_val = 0.0

                if cur_val <= 0.0:
                    if pd["path"] == "materials.fc":
                        cur_val = 30.0
                    elif pd["path"] in ("connection.bolt_stiffness_factor", "connection.top_anchors.shear_factor"):
                        cur_val = 1.0
                    else:
                        cur_val = 1.0

                if pd["path"] in ("connection.bolt_stiffness_factor", "connection.top_anchors.shear_factor"):
                    low0 = float(pd.get("low_default", 0.10))
                    high0 = float(pd.get("high_default", 1.00))
                else:
                    low0 = 0.7 * cur_val
                    high0 = 1.3 * cur_val
                    if bool(pd.get("log", False)):
                        low0 = max(low0, cur_val * 0.2)
                        high0 = max(high0, cur_val * 2.0)

            rowf = ctk.CTkFrame(settings_frame, fg_color="transparent")
            rowf.pack(fill="x", padx=12, pady=(0, 6))

            var_on = tk.BooleanVar(value=False)
            chk = ctk.CTkCheckBox(rowf, text=pd["label"], variable=var_on, onvalue=True, offvalue=False)
            chk.pack(side="left")

            e_low = ctk.CTkEntry(rowf, width=95, height=28)
            e_low.insert(0, str(int(low0)) if kind in ("web_bolt_rows","bolt_rows","int") else f"{low0:.6g}")
            e_low.pack(side="left", padx=(12, 0))

            e_high = ctk.CTkEntry(rowf, width=95, height=28)
            e_high.insert(0, str(int(high0)) if kind in ("web_bolt_rows","bolt_rows","int") else f"{high0:.6g}")
            e_high.pack(side="left", padx=(8, 0))

            ctk.CTkLabel(rowf, text="min / max", font=("Arial", 11), text_color="#777").pack(side="left", padx=(8, 0))

            self.ai_param_rows.append({"var": var_on, "low": e_low, "high": e_high, "path": pd["path"], "log": pd["log"], "kind": kind})

        # Start button
        btn_row = ctk.CTkFrame(self.ai_scroll, fg_color="transparent")
        btn_row.pack(fill="x", padx=12, pady=(0, 8))

        self.ai_btn_start = ctk.CTkButton(
            btn_row,
            text="Start Calibration",
            height=38,
            font=("Arial", 13, "bold"),
            fg_color="#00d4ff",
            hover_color="#00a8cc",
            text_color="#000",
            command=self._start_ai_calibration,
        )
        self.ai_btn_start.pack(side="left")

        self.ai_status_lbl = ctk.CTkLabel(btn_row, text="", font=("Arial", 12), text_color="#a0a0a0")
        self.ai_status_lbl.pack(side="left", padx=(12, 0))

        # Log box
        log_frame = ctk.CTkFrame(self.ai_scroll, fg_color="#0f3460", corner_radius=10)
        log_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        ctk.CTkLabel(log_frame, text="Calibration Log", font=("Arial", 13, "bold"), text_color="#ffffff").pack(
            anchor="w", padx=12, pady=(10, 6)
        )
        self.ai_logbox = ctk.CTkTextbox(log_frame, height=220, wrap="word")
        self.ai_logbox.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        self.ai_logbox.insert("end", "Ready.\n")

    def _browse_ai_csv(self):
        """Select an experimental CSV file."""
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            title="Select Experimental CSV",
            filetypes=[("CSV", "*.csv"), ("All files", "*.*")]
        )
        if path:
            self.ai_exp_csv_var.set(path)

    def _ai_log(self, msg: str):
        """Thread-safe log appending."""
        def _append():
            try:
                self.ai_logbox.insert("end", msg.rstrip() + "\n")
                self.ai_logbox.see("end")
            except Exception:
                pass
        self.after(0, _append)

    def _start_ai_calibration(self):
        """Start Optuna-based calibration in a background thread."""
        if getattr(self, "ai_running", False):
            messagebox.showinfo("AI Calibration", "Calibration is already running.")
            return

        csv_path = (self.ai_exp_csv_var.get() or "").strip()
        if not csv_path:
            messagebox.showerror("AI Calibration", "Please select an experimental CSV file.")
            return
        if not os.path.isfile(csv_path):
            messagebox.showerror("AI Calibration", f"CSV file not found:\n{csv_path}")
            return

        # Gather selected parameters
        specs = []
        for row in getattr(self, "ai_param_rows", []):
            try:
                if not bool(row["var"].get()):
                    continue
                low = float(row["low"].get())
                high = float(row["high"].get())
                if low == high:
                    continue
                if low > high:
                    low, high = high, low
                specs.append(ParamSpec(path=row["path"], low=low, high=high, log=bool(row["log"]), kind=str(row.get("kind","float"))))
            except Exception:
                continue

        if not specs:
            messagebox.showerror("AI Calibration", "Please enable at least one parameter to calibrate.")
            return

        try:
            n_trials = int(float(self.ai_trials_var.get()))
        except Exception:
            n_trials = 30
        n_trials = max(1, min(500, n_trials))

        # Base params from current UI
        try:
            base_params = self._collect_params()
        except Exception as e:
            messagebox.showerror("AI Calibration", f"Failed to collect model parameters.\n{e}")
            return

        exe_path = None
        try:
            exe_path = self.os_exe_entry.get().strip() if hasattr(self, "os_exe_entry") else None
            if exe_path == "":
                exe_path = None
        except Exception:
            exe_path = None

        self.ai_running = True
        try:
            self.ai_btn_start.configure(state="disabled")
        except Exception:
            pass
        try:
            self.ai_status_lbl.configure(text="Running...")
        except Exception:
            pass

        self._ai_log(f"CSV: {csv_path}")
        self._ai_log(f"Model: {base_params.get('analysis', {}).get('model_dim', 'Auto')}")
        self._ai_log(f"Trials: {n_trials}")
        self._ai_log("Parameters:")
        for s in specs:
            self._ai_log(f"  - {s.path}: [{s.low:g}, {s.high:g}] (log={s.log})")

        def _worker():
            try:
                analyzer = InverseAnalyzer(
                    base_params=base_params,
                    experimental_csv_path=csv_path,
                    param_specs=specs,
                    exe_path=exe_path,
                    results_root=os.path.join("temp_calib"),
                    log_cb=self._ai_log,
                    clean_results=bool(self.ai_clean_var.get()),
                )
                best_params, best_rmse = analyzer.run(n_trials=n_trials)
                self._ai_log("")
                self._ai_log("Best parameters:")
                for k, v in best_params.items():
                    self._ai_log(f"  {k} = {v:.6g}")
                self._ai_log(f"Best RMSE: {best_rmse:.6g}")

                def _done_ok():
                    self.ai_status_lbl.configure(text="Done")
                self.after(0, _done_ok)
            except Exception as e:
                tb = traceback.format_exc()
                self._ai_log("")
                self._ai_log("Calibration failed:")
                self._ai_log(str(e))
                self._ai_log(tb)

                def _done_fail():
                    try:
                        self.ai_status_lbl.configure(text="Failed")
                    except Exception:
                        pass
                self.after(0, _done_fail)
            finally:
                def _reset():
                    self.ai_running = False
                    try:
                        self.ai_btn_start.configure(state="normal")
                    except Exception:
                        pass
                self.after(0, _reset)

        threading.Thread(target=_worker, daemon=True).start()