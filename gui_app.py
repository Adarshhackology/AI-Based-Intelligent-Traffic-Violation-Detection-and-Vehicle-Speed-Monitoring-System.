"""Native Windows Desktop GUI (Tkinter) for Smart Traffic AI.

Provides:
1. Live Desktop Video Analyzer with real-time annotated frame rendering
2. One-click Streamlit Web Dashboard Launcher & Log Viewer
3. System & CUDA Hardware Diagnostics Inspector
4. Config & Safe .env (DRY_RUN / SMTP) Editor + Quick Folder Shortcuts
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
from tkinter import BOTH, END, LEFT, RIGHT, TOP, VERTICAL, X, Y, BooleanVar, StringVar, filedialog, messagebox, scrolledtext, ttk
import tkinter as tk

import cv2
from PIL import Image, ImageTk

from challan.emailer import load_email_config
from src.database import TrafficDatabase
from src.utils import PROJECT_ROOT, collect_diagnostics, load_config, resolve_path, save_config
from src.video_processor import VideoProcessor, create_synthetic_demo_video


class SmartTrafficDesktopGUI:
    """Tkinter desktop interface wrapping Smart Traffic AI locally on Windows."""

    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Smart Traffic AI — Desktop GUI Command Center")
        self.root.geometry("1160x760")
        self.root.minsize(980, 660)

        self.config_path = PROJECT_ROOT / "config.yaml"
        self.cfg = load_config(self.config_path)
        self.db = TrafficDatabase(self.cfg.get("database", {}).get("path", "data/smart_traffic.db"))

        self._streamlit_proc: subprocess.Popen | None = None
        self._stop_flag = threading.Event()
        self._ui_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._canvas_img = None

        self._build_styles()
        self._build_header()
        self._build_tabs()
        self._refresh_diagnostics_async()
        self.root.after(60, self._poll_queue)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_styles(self) -> None:
        style = ttk.Style(self.root)
        if "clam" in style.theme_names():
            style.theme_use("clam")
        self.root.configure(bg="#0f172a")
        style.configure("TFrame", background="#0f172a")
        style.configure("TLabelframe", background="#0f172a", foreground="#e2e8f0")
        style.configure("TLabelframe.Label", background="#0f172a", foreground="#38bdf8", font=("Segoe UI", 10, "bold"))
        style.configure("TLabel", background="#0f172a", foreground="#e2e8f0", font=("Segoe UI", 10))
        style.configure("Header.TLabel", background="#1e293b", foreground="#f8fafc", font=("Segoe UI", 13, "bold"))
        style.configure("Banner.TLabel", background="#7f1d1d", foreground="#fef2f2", font=("Segoe UI", 9, "bold"))
        style.configure("TNotebook", background="#0f172a")
        style.configure("TNotebook.Tab", padding=(14, 7), font=("Segoe UI", 10, "bold"))
        style.configure("Accent.TButton", font=("Segoe UI", 10, "bold"), padding=(12, 6))

    def _build_header(self) -> None:
        top = tk.Frame(self.root, bg="#1e293b", pady=8, padx=14)
        top.pack(fill=X)

        ttk.Label(top, text="🚦 Smart Traffic AI — Desktop Control Center", style="Header.TLabel").pack(side=LEFT)
        self.badge_var = StringVar(value="Probing GPU/models...")
        ttk.Label(top, textvariable=self.badge_var, background="#1e293b", foreground="#38bdf8").pack(side=RIGHT)

        banner = ttk.Label(
            self.root,
            text="  ACADEMIC DECISION-SUPPORT PROTOTYPE — Human review mandatory; e-Challan defaults to DRY_RUN=true (no real fines/emails).",
            style="Banner.TLabel",
            anchor="w",
            padding=(8, 4),
        )
        banner.pack(fill=X)

    def _build_tabs(self) -> None:
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=BOTH, expand=True, padx=10, pady=10)

        self.tab_analyzer = ttk.Frame(self.notebook)
        self.tab_dashboard = ttk.Frame(self.notebook)
        self.tab_diag = ttk.Frame(self.notebook)
        self.tab_settings = ttk.Frame(self.notebook)

        self.notebook.add(self.tab_analyzer, text="1. Live Video Analyzer")
        self.notebook.add(self.tab_dashboard, text="2. Streamlit Web GUI")
        self.notebook.add(self.tab_diag, text="3. Diagnostics & Folders")
        self.notebook.add(self.tab_settings, text="4. Config & e-Challan .env")

        self._build_analyzer_tab()
        self._build_dashboard_tab()
        self._build_diag_tab()
        self._build_settings_tab()

    # --- Tab 1: Desktop Video Analyzer ---
    def _build_analyzer_tab(self) -> None:
        ctrl = ttk.LabelFrame(self.tab_analyzer, text="Video / Stream Source & Controls", padding=10)
        ctrl.pack(fill=X, padx=8, pady=6)

        self.source_var = StringVar(value="")
        row1 = ttk.Frame(ctrl)
        row1.pack(fill=X, pady=3)
        ttk.Label(row1, text="Video / RTSP / Cam:").pack(side=LEFT, padx=(0, 8))
        ttk.Entry(row1, textvariable=self.source_var, width=58).pack(side=LEFT, fill=X, expand=True, padx=4)
        ttk.Button(row1, text="Browse Video...", command=self._browse_video).pack(side=LEFT, padx=4)
        ttk.Button(row1, text="Use Synthetic Demo", command=self._use_synthetic_demo).pack(side=LEFT, padx=4)

        row2 = ttk.Frame(ctrl)
        row2.pack(fill=X, pady=(6, 0))
        self.stride_var = StringVar(value=str(self.cfg.get("runtime", {}).get("frame_stride", 2)))
        self.imgsz_var = StringVar(value=str(self.cfg.get("runtime", {}).get("image_size", 512)))
        self.save_out_var = BooleanVar(value=True)

        ttk.Label(row2, text="Frame Stride:").pack(side=LEFT)
        ttk.Spinbox(row2, from_=1, to=10, textvariable=self.stride_var, width=5).pack(side=LEFT, padx=(4, 14))
        ttk.Label(row2, text="Img Size:").pack(side=LEFT)
        ttk.Combobox(row2, textvariable=self.imgsz_var, values=["416", "512", "640"], width=6, state="readonly").pack(side=LEFT, padx=(4, 14))
        ttk.Checkbutton(row2, text="Save Annotated MP4", variable=self.save_out_var).pack(side=LEFT, padx=8)

        self.btn_start = ttk.Button(row2, text="▶ Start Analysis", style="Accent.TButton", command=self._start_analysis)
        self.btn_start.pack(side=RIGHT, padx=4)
        self.btn_stop = ttk.Button(row2, text="■ Stop", command=self._stop_analysis, state="disabled")
        self.btn_stop.pack(side=RIGHT, padx=4)

        body = ttk.Frame(self.tab_analyzer)
        body.pack(fill=BOTH, expand=True, padx=8, pady=4)

        left = ttk.LabelFrame(body, text="Annotated Frame Preview", padding=6)
        left.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 6))
        self.video_canvas = tk.Label(left, bg="#020617", fg="#94a3b8", text="Select a video or click 'Use Synthetic Demo' to begin.")
        self.video_canvas.pack(fill=BOTH, expand=True)

        right = ttk.LabelFrame(body, text="Telemetry & Candidate Events", padding=6)
        right.pack(side=RIGHT, fill=BOTH, expand=False)
        self.status_var = StringVar(value="Idle")
        ttk.Label(right, textvariable=self.status_var, width=42).pack(fill=X, pady=(0, 6))
        self.progress = ttk.Progressbar(right, mode="determinate")
        self.progress.pack(fill=X, pady=(0, 8))

        cols = ("type", "track", "riders", "conf")
        self.events_tree = ttk.Treeview(right, columns=cols, show="headings", height=16)
        for col, title, w in [("type", "Violation", 130), ("track", "Bike ID", 65), ("riders", "Riders", 55), ("conf", "Conf", 55)]:
            self.events_tree.heading(col, text=title)
            self.events_tree.column(col, width=w, anchor="center")
        self.events_tree.pack(fill=BOTH, expand=True)

    # --- Tab 2: Streamlit Web GUI Launcher ---
    def _build_dashboard_tab(self) -> None:
        box = ttk.LabelFrame(self.tab_dashboard, text="Streamlit Full Multi-Page Dashboard (Violations, e-Challan, Calibration, Metrics)", padding=12)
        box.pack(fill=BOTH, expand=True, padx=10, pady=10)

        btn_row = ttk.Frame(box)
        btn_row.pack(fill=X, pady=(0, 8))
        self.btn_launch_st = ttk.Button(btn_row, text="🚀 Launch Streamlit GUI (port 8501)", style="Accent.TButton", command=self._start_streamlit)
        self.btn_launch_st.pack(side=LEFT, padx=4)
        self.btn_open_browser = ttk.Button(btn_row, text="🌐 Open in Browser", command=lambda: webbrowser.open("http://localhost:8501"))
        self.btn_open_browser.pack(side=LEFT, padx=4)
        self.btn_stop_st = ttk.Button(btn_row, text="■ Stop Server", command=self._stop_streamlit, state="disabled")
        self.btn_stop_st.pack(side=LEFT, padx=4)

        self.st_log = scrolledtext.ScrolledText(box, bg="#020617", fg="#cbd5e1", font=("Consolas", 9))
        self.st_log.pack(fill=BOTH, expand=True)

    # --- Tab 3: Diagnostics & Folders ---
    def _build_diag_tab(self) -> None:
        top = ttk.Frame(self.tab_diag)
        top.pack(fill=X, padx=10, pady=8)
        ttk.Button(top, text="Refresh System Diagnostics", style="Accent.TButton", command=self._refresh_diagnostics_async).pack(side=LEFT, padx=4)
        for label, rel in [
            ("Open Evidence", "evidence"),
            ("Open Exports", "exports"),
            ("Open Challans", "exports/challans"),
            ("Open Models", "models"),
        ]:
            ttk.Button(top, text=label, command=lambda r=rel: self._open_folder(r)).pack(side=LEFT, padx=4)

        self.diag_text = scrolledtext.ScrolledText(self.tab_diag, bg="#020617", fg="#a7f3d0", font=("Consolas", 10))
        self.diag_text.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))

    # --- Tab 4: Settings & .env ---
    def _build_settings_tab(self) -> None:
        frame = ttk.LabelFrame(self.tab_settings, text="Runtime & e-Challan Safety Settings", padding=12)
        frame.pack(fill=BOTH, expand=True, padx=10, pady=10)

        email_cfg = load_email_config()
        self.cfg_device_var = StringVar(value=str(self.cfg.get("runtime", {}).get("device", "auto")))
        self.cfg_lowmem_var = BooleanVar(value=bool(self.cfg.get("runtime", {}).get("low_memory_mode", True)))
        self.env_dry_run_var = BooleanVar(value=email_cfg.dry_run)
        self.env_host_var = StringVar(value=email_cfg.smtp_host)
        self.env_user_var = StringVar(value=email_cfg.smtp_username)

        grid = ttk.Frame(frame)
        grid.pack(fill=X, pady=6)
        fields = [
            ("Compute Device (auto/cuda:0/cpu):", self.cfg_device_var),
            ("SMTP Host (for .env):", self.env_host_var),
            ("SMTP Username / Sender Email:", self.env_user_var),
        ]
        for row_idx, (lbl, var) in enumerate(fields):
            ttk.Label(grid, text=lbl).grid(row=row_idx, column=0, sticky="w", pady=5, padx=6)
            ttk.Entry(grid, textvariable=var, width=45).grid(row=row_idx, column=1, sticky="w", pady=5)

        ttk.Checkbutton(frame, text="Low-Memory Mode (recommended for GTX 1650 / 8 GB RAM)", variable=self.cfg_lowmem_var).pack(anchor="w", pady=4)
        ttk.Checkbutton(frame, text="DRY_RUN=true (safety default: never send real emails)", variable=self.env_dry_run_var).pack(anchor="w", pady=4)
        ttk.Button(frame, text="Save Runtime Config", style="Accent.TButton", command=self._save_quick_settings).pack(anchor="w", pady=12)
        ttk.Label(
            frame,
            text="Note: Store SMTP App Passwords only in the local .env file (never in SQLite or config.yaml).",
            foreground="#fbbf24",
        ).pack(anchor="w")

    # --- Actions ---
    def _browse_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Select Traffic Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if path:
            self.source_var.set(path)

    def _use_synthetic_demo(self) -> None:
        synth = create_synthetic_demo_video()
        self.source_var.set(str(synth))
        self.status_var.set("Synthetic sample video ready (test data only).")

    def _start_analysis(self) -> None:
        src = self.source_var.get().strip()
        if not src:
            messagebox.showwarning("Missing Input", "Select a video file or click 'Use Synthetic Demo' first.")
            return

        self._stop_flag.clear()
        self.btn_start.configure(state="disabled")
        self.btn_stop.configure(state="normal")
        self.progress["value"] = 0
        for row in self.events_tree.get_children():
            self.events_tree.delete(row)

        run_cfg = load_config(self.config_path)
        run_cfg["runtime"]["frame_stride"] = int(self.stride_var.get() or 2)
        run_cfg["runtime"]["image_size"] = int(self.imgsz_var.get() or 512)
        save_out = bool(self.save_out_var.get())
        is_synth = "synthetic" in Path(src).name.lower()

        def worker() -> None:
            try:
                proc = VideoProcessor(config=run_cfg, database=self.db)
                parsed_src: str | int = int(src) if src.isdigit() else src

                def on_prog(frac: float, info: dict) -> None:
                    self._ui_queue.put(("progress", (frac * 100.0, info)))

                def on_frame(frame_bgr, frame_idx: int) -> None:
                    if frame_idx % 2 == 1:
                        self._ui_queue.put(("frame", frame_bgr))

                summary = proc.process_video(
                    parsed_src,
                    save_annotated_video=save_out,
                    is_synthetic=is_synth,
                    progress_callback=on_prog,
                    frame_callback=on_frame,
                    stop_check=self._stop_flag.is_set,
                )
                self._ui_queue.put(("done", summary))
            except Exception as exc:
                self._ui_queue.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _stop_analysis(self) -> None:
        self._stop_flag.set()
        self.status_var.set("Stopping...")

    def _start_streamlit(self) -> None:
        if self._streamlit_proc and self._streamlit_proc.poll() is None:
            webbrowser.open("http://localhost:8501")
            return
        cmd = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "app.py"), "--server.headless", "true"]
        self._streamlit_proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        self.btn_stop_st.configure(state="normal")
        self.st_log.insert(END, "Starting Streamlit GUI on http://localhost:8501 ...\n")

        def reader() -> None:
            assert self._streamlit_proc is not None and self._streamlit_proc.stdout is not None
            for line in self._streamlit_proc.stdout:
                self._ui_queue.put(("st_log", line))
            self._ui_queue.put(("st_stopped", None))

        threading.Thread(target=reader, daemon=True).start()
        self.root.after(1800, lambda: webbrowser.open("http://localhost:8501"))

    def _stop_streamlit(self) -> None:
        if self._streamlit_proc and self._streamlit_proc.poll() is None:
            self._streamlit_proc.terminate()
            self.st_log.insert(END, "Streamlit server stopped.\n")
        self.btn_stop_st.configure(state="disabled")

    def _refresh_diagnostics_async(self) -> None:
        def worker() -> None:
            import json

            diag = collect_diagnostics(self.config_path)
            self._ui_queue.put(("diag", (diag, json.dumps(diag, indent=2))))

        threading.Thread(target=worker, daemon=True).start()

    def _open_folder(self, rel: str) -> None:
        target = resolve_path(rel)
        target.mkdir(parents=True, exist_ok=True)
        if os.name == "nt":
            os.startfile(str(target))  # type: ignore[attr-defined]
        else:
            webbrowser.open(target.as_uri())

    def _save_quick_settings(self) -> None:
        self.cfg["runtime"]["device"] = self.cfg_device_var.get().strip() or "auto"
        self.cfg["runtime"]["low_memory_mode"] = bool(self.cfg_lowmem_var.get())
        save_config(self.cfg, self.config_path)
        messagebox.showinfo("Saved", "Updated config.yaml runtime settings.")

    def _poll_queue(self) -> None:
        try:
            while True:
                kind, payload = self._ui_queue.get_nowait()
                if kind == "frame":
                    rgb = cv2.cvtColor(payload, cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(rgb)
                    pil.thumbnail((680, 440))
                    self._canvas_img = ImageTk.PhotoImage(pil)
                    self.video_canvas.configure(image=self._canvas_img, text="")
                elif kind == "progress":
                    pct, info = payload
                    self.progress["value"] = pct
                    self.status_var.set(
                        f"Frames: {info['frames_processed']} | FPS: {info['fps']} | Events: {info['events']}"
                    )
                elif kind == "done":
                    summary = payload
                    self.btn_start.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    self.progress["value"] = 100
                    self.status_var.set(
                        f"Done: {summary.frames_processed} frames @ {summary.avg_fps} FPS | Events: {len(summary.events)}"
                    )
                    for ev in summary.events:
                        self.events_tree.insert(
                            "",
                            END,
                            values=(ev.violation_type, ev.motorcycle_track_id, ev.rider_count, ev.model_confidence),
                        )
                elif kind == "error":
                    self.btn_start.configure(state="normal")
                    self.btn_stop.configure(state="disabled")
                    messagebox.showerror("Analysis Error", str(payload))
                elif kind == "st_log":
                    self.st_log.insert(END, str(payload))
                    self.st_log.see(END)
                elif kind == "st_stopped":
                    self.btn_stop_st.configure(state="disabled")
                elif kind == "diag":
                    diag, pretty = payload
                    gpu = diag["gpu_name"] if diag["cuda_available"] else "CPU"
                    self.badge_var.set(f"Device: {gpu} | OpenCV: {diag['opencv_version']} | Streamlit: {'OK' if diag['streamlit_available'] else 'Missing'}")
                    self.diag_text.delete("1.0", END)
                    self.diag_text.insert(END, pretty)
        except queue.Empty:
            pass
        self.root.after(60, self._poll_queue)

    def _on_close(self) -> None:
        self._stop_flag.set()
        self._stop_streamlit()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    SmartTrafficDesktopGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
