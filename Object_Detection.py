import cv2
import os
import time
import threading
import queue
import tkinter as tk
from tkinter import messagebox, Toplevel, filedialog
from tkinter import ttk
from PIL import Image, ImageTk
from ultralytics import YOLO

class ObjectDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Object Detection")
        self.root.geometry("1200x800")
        self.root.configure(bg="white")

        
        # YOLOv8 model (auto-downloads on first run)
        self.model = YOLO('yolov8n.pt')
        self.names_path = "coco.names"
        self.colors = (0, 255, 255)  # Brighter cyan color

       
        self.cap = None
        self.running = False
        self.frame = None
        self.frame_counter = 0
        
        # Threading variables
        self.inference_queue = queue.Queue(maxsize=1)
        self.result_queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.inference_thread = None
        self.latest_detections = []

        
        self.save_dir = "snapshots"
        os.makedirs(self.save_dir, exist_ok=True)

        # History logging removed

        # Neon button style helper
        def style_neon_button(widget, base_color, hover_color, container_bg):
            widget.configure(
                fg=base_color,
                bg=container_bg,
                activebackground=container_bg,
                activeforeground=hover_color,
                relief="flat",
                bd=0,
                highlightthickness=2,
                highlightbackground=base_color,
                font=("Segoe UI", 11, "bold")
            )
            # Apply shadow-esque effect via custom attributes for later tweaks
            def _on_enter(_):
                widget.configure(fg=hover_color, highlightbackground=hover_color)
            def _on_leave(_):
                widget.configure(fg=base_color, highlightbackground=base_color)
            widget.bind("<Enter>", _on_enter)
            widget.bind("<Leave>", _on_leave)

        self._style_neon_button = style_neon_button

        
        # Landing page - Clean white background
        self.landing_frame = tk.Frame(self.root, bg="white")
        self.landing_frame.pack(fill="both", expand=True)

        # Top section with guidance text
        top_section = tk.Frame(self.landing_frame, bg="white")
        top_section.pack(fill="x", pady=(15, 0))
        
        guidance_text = tk.Label(self.landing_frame, text="Under the guidance of Prof. Krishna Mehar", 
                                font=("Segoe UI", 11, "italic"), fg="#333333", bg="white")
        # Moved below developer names as requested
        # guidance_text.place(relx=0.98, rely=0.03, anchor="ne")

        # Main heading - moved up
        heading_icon = tk.Label(self.landing_frame, text="🎯", font=("Segoe UI", 55), bg="white")
        heading_icon.place(relx=0.5, rely=0.15, anchor="center")
        
        heading_text = "OBJECT DETECTION"
        heading = tk.Label(self.landing_frame, text=heading_text, 
                          font=("Segoe UI", 46, "bold"), fg="#1a1a1a", bg="white")
        heading.place(relx=0.5, rely=0.25, anchor="center")

        # Subtitle
        subtitle = tk.Label(self.landing_frame, text="Powered by YOLOv8 AI Technology", 
                           font=("Segoe UI", 13), fg="#555555", bg="white")
        subtitle.place(relx=0.5, rely=0.32, anchor="center")

        # Developer section
        dev_label = tk.Label(self.landing_frame, text="DEVELOPED BY", 
                font=("Segoe UI", 11, "bold"), fg="#333333", bg="white")
        dev_label.place(relx=0.5, rely=0.40, anchor="center")
        
        # Developer names - keeping colorful names
        name1 = tk.Label(self.landing_frame, text="Mohammed Taher  •  1IC23AI401", 
                        font=("Segoe UI", 14, "bold"), fg="#ff6b9d", bg="white")
        name1.place(relx=0.5, rely=0.46, anchor="center")
        
        name2 = tk.Label(self.landing_frame, text="Abdul Khader  •  1IC23AI400", 
                        font=("Segoe UI", 14, "bold"), fg="#4dd0e1", bg="white")
        name2.place(relx=0.5, rely=0.51, anchor="center")
        
        name3 = tk.Label(self.landing_frame, text="Kashif Kamran  •  1IC23AI403", 
                        font=("Segoe UI", 14, "bold"), fg="#ffd54f", bg="white")
        name3.place(relx=0.5, rely=0.56, anchor="center")
        
        # Guidance text placed here
        guidance_text.place(relx=0.5, rely=0.61, anchor="center")
        
        project_label = tk.Label(self.landing_frame, text="ICEAS Student Project 2026", 
                font=("Segoe UI", 10), fg="#666666", bg="white")
        project_label.place(relx=0.5, rely=0.66, anchor="center")

        # Launch button
        btn_y_pos = 0.75
        
        # Create glow effect layers
        glow_outer = tk.Frame(self.landing_frame, bg="#1976d2", bd=0)
        glow_outer.place(relx=0.5, rely=btn_y_pos, anchor="center")
        
        # Inner glow frame
        glow_middle = tk.Frame(glow_outer, bg="#2196f3", bd=0)
        glow_middle.pack(padx=2, pady=2)
        
        self.start_app_btn = tk.Button(
            glow_middle, text="🚀  LAUNCH APPLICATION  🚀", command=self.show_detection_page,
            width=28, height=2, bg="#1565c0", fg="#ffffff", 
            font=("Segoe UI", 13, "bold"), relief="flat", bd=0,
            activebackground="#1976d2", activeforeground="#ffffff",
            cursor="hand2", padx=20, pady=10
        )
        self.start_app_btn.pack()
        
        # Animated button hover effect
        def btn_enter(_):
            self.start_app_btn.config(bg="#1976d2")
            glow_outer.config(bg="#42a5f5")
            glow_middle.config(bg="#64b5f6")
        def btn_leave(_):
            self.start_app_btn.config(bg="#1565c0")
            glow_outer.config(bg="#1976d2")
            glow_middle.config(bg="#2196f3")
        
        self.start_app_btn.bind("<Enter>", btn_enter)
        self.start_app_btn.bind("<Leave>", btn_leave)

        # Footer
        footer_frame = tk.Frame(self.landing_frame, bg="white")
        footer_frame.place(relx=0.5, rely=0.95, anchor="s")
        tk.Label(
            footer_frame, text="IMPACT COLLEGE OF ENGINEERING", font=("Arial", 10, "bold"), fg="#333333", bg="white"
        ).pack()
        tk.Label(
            footer_frame,
            text="Kodigehalli, South, 60 Feet Rd, Sahakar Nagar, Koti Hosahalli, Bengaluru, Karnataka 560092",
            font=("Arial", 9), fg="#666666", bg="white"
        ).pack()

        
        # Detection page container with scrollbar - white background
        self.detection_frame = tk.Frame(self.root, bg="white")

        # Create canvas and scrollbar
        self.canvas = tk.Canvas(self.detection_frame, bg="white", highlightthickness=0)
        self.scrollbar = tk.Scrollbar(self.detection_frame, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas, bg="white")

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )

        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        # Enable mousewheel scrolling
        def _on_mousewheel(event):
            self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")
        self.canvas.bind_all("<MouseWheel>", _on_mousewheel)

        # Back button at top of detection page
        back_btn_container = tk.Frame(self.scrollable_frame, bg="white")
        back_btn_container.pack(anchor="nw", padx=20, pady=15)
        
        self.back_btn = tk.Button(back_btn_container, text="← BACK TO HOME", command=self.show_landing_page,
                                   width=18, height=2, bg="#f0f0f0", fg="#ff6b6b", 
                                   font=("Segoe UI", 11, "bold"), relief="flat", bd=0,
                                   highlightthickness=2, highlightbackground="#ff6b6b")
        self.back_btn.pack()
        
        def back_enter(_):
            self.back_btn.config(bg="#ff6b6b", fg="white", highlightbackground="#ff9999")
        def back_leave(_):
            self.back_btn.config(bg="#f0f0f0", fg="#ff6b6b", highlightbackground="#ff6b6b")
        self.back_btn.bind("<Enter>", back_enter)
        self.back_btn.bind("<Leave>", back_leave)

        # Video area with border
        video_container = tk.Frame(self.scrollable_frame, bg="white", padx=20, pady=10)
        video_container.pack()
        video_border = tk.Frame(video_container, bg="#e0e0e0", bd=0, highlightthickness=3, highlightbackground="#2196f3")
        video_border.pack()
        self.video_label = tk.Label(video_border, bg="#000000")
        self.video_label.pack(padx=3, pady=3)

        # Buttons in a single row
        btn_frame = tk.Frame(self.scrollable_frame, bg="white")
        btn_frame.pack(pady=20)

        btn_font = ("Segoe UI", 11, "bold")
        self.start_btn = tk.Button(btn_frame, text="▶ START", command=self.start_detection, width=14, height=2)
        self.start_btn.grid(row=0, column=0, padx=10)

        self.stop_btn = tk.Button(btn_frame, text="■ STOP", command=self.stop_detection, width=14, height=2)
        self.stop_btn.grid(row=0, column=1, padx=10)

        self.snapshot_btn = tk.Button(btn_frame, text="📷 SNAPSHOT", command=self.take_snapshot, width=14, height=2)
        self.snapshot_btn.grid(row=0, column=2, padx=10)

        self.gallery_btn = tk.Button(btn_frame, text="🖼 GALLERY", command=self.open_gallery, width=14, height=2)
        self.gallery_btn.grid(row=0, column=3, padx=10)

        self.upload_btn = tk.Button(btn_frame, text="🎹 UPLOAD VIDEO", command=self.upload_video_detection, width=14, height=2)
        self.upload_btn.grid(row=0, column=4, padx=10)

        self.upload_image_btn = tk.Button(btn_frame, text="🖼 UPLOAD IMAGE", command=self.upload_image_detection, width=14, height=2)
        self.upload_image_btn.grid(row=0, column=5, padx=10)

        # Apply neon styles with white background
        self._style_neon_button(self.start_btn, base_color="#00ff00", hover_color="#66ff66", container_bg="white")
        self._style_neon_button(self.stop_btn, base_color="#ff3366", hover_color="#ff6699", container_bg="white")
        self._style_neon_button(self.snapshot_btn, base_color="#00cccc", hover_color="#66ddff", container_bg="white")
        self._style_neon_button(self.gallery_btn, base_color="#cc66ff", hover_color="#dd99ff", container_bg="white")
        self._style_neon_button(self.upload_btn, base_color="#ffaa00", hover_color="#ffcc66", container_bg="white")
        self._style_neon_button(self.upload_image_btn, base_color="#ff00ff", hover_color="#ff66ff", container_bg="white")

        # ===== CONTROLS SECTION =====
        controls_frame = tk.Frame(self.scrollable_frame, bg="#f0f0f0", bd=2, relief="ridge")
        controls_frame.pack(pady=20, padx=40, fill="x")
        
        controls_title = tk.Label(controls_frame, text="⚙️ CONTROLS", 
                                  font=("Segoe UI", 12, "bold"), fg="#2196f3", bg="#f0f0f0")
        controls_title.pack(pady=(10, 15))
        
        # Model Selector
        model_frame = tk.Frame(controls_frame, bg="#f0f0f0")
        model_frame.pack(pady=10, padx=20, fill="x")
        
        tk.Label(model_frame, text="Model:", font=("Segoe UI", 10, "bold"), 
                fg="#333333", bg="#f0f0f0").pack(side="left", padx=(0, 10))
        
        self.model_var = tk.StringVar(value="yolov8n.pt")
        model_options = ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"]
        
        from tkinter import ttk
        self.model_selector = ttk.Combobox(model_frame, textvariable=self.model_var, 
                                          values=model_options, state="readonly", width=20)
        self.model_selector.pack(side="left", padx=5)
        self.model_selector.bind("<<ComboboxSelected>>", self.on_model_change)
        
        # Confidence Slider
        conf_frame = tk.Frame(controls_frame, bg="#f0f0f0")
        conf_frame.pack(pady=10, padx=20, fill="x")
        
        tk.Label(conf_frame, text="Confidence:", font=("Segoe UI", 10, "bold"), 
                fg="#333333", bg="#f0f0f0").pack(side="left", padx=(0, 10))
        
        self.confidence_var = tk.DoubleVar(value=0.6)  # Increased default to 0.6 to reduce false positives
        self.conf_label = tk.Label(conf_frame, text="0.60", font=("Consolas", 10, "bold"), 
                                   fg="#2196f3", bg="#f0f0f0", width=5)
        self.conf_label.pack(side="right", padx=5)
        
        self.confidence_slider = tk.Scale(conf_frame, from_=0.1, to=0.9, resolution=0.05,
                                         orient="horizontal", variable=self.confidence_var,
                                         command=self.on_confidence_change, bg="#f0f0f0",
                                         highlightthickness=0, length=400)
        self.confidence_slider.pack(side="left", padx=10, fill="x", expand=True)
        
        # Frame Skip Control for Performance
        skip_frame = tk.Frame(controls_frame, bg="#f0f0f0")
        skip_frame.pack(pady=10, padx=20, fill="x")
        
        tk.Label(skip_frame, text="Frame Skip:", font=("Segoe UI", 10, "bold"), 
                fg="#333333", bg="#f0f0f0").pack(side="left", padx=(0, 10))
        
        self.frame_skip_var = tk.IntVar(value=1)
        self.skip_label = tk.Label(skip_frame, text="Process Every Frame", font=("Consolas", 10, "bold"), 
                                   fg="#2196f3", bg="#f0f0f0", width=20)
        self.skip_label.pack(side="right", padx=5)
        
        self.frame_skip_slider = tk.Scale(skip_frame, from_=1, to=5, resolution=1,
                                         orient="horizontal", variable=self.frame_skip_var,
                                         command=self.on_frame_skip_change, bg="#f0f0f0",
                                         highlightthickness=0, length=400)
        self.frame_skip_slider.pack(side="left", padx=10, fill="x", expand=True)
        
        # Turbo Mode Control
        turbo_frame = tk.Frame(controls_frame, bg="#f0f0f0")
        turbo_frame.pack(pady=5, padx=20, fill="x")
        
        self.turbo_mode_var = tk.BooleanVar(value=False)
        self.turbo_check = tk.Checkbutton(turbo_frame, text="⚡ Turbo Mode (Faster, less accurate)", 
                                         variable=self.turbo_mode_var, bg="#f0f0f0", 
                                         font=("Segoe UI", 10, "bold"), fg="#ff3366",
                                         activebackground="#f0f0f0", activeforeground="#ff3366")
        self.turbo_check.pack(side="left")
        
        # Info label
        info_label = tk.Label(controls_frame, 
                             text="💡 Tip: 'Pen' is not in standard AI models (often seen as toothbrush).\n⚡ Turbo Mode: Boosts speed on CPU by reducing resolution.",
                             font=("Segoe UI", 9, "italic"), fg="#666666", bg="#f0f0f0", justify="left")
        info_label.pack(pady=(5, 10))

        # Status label with white background theme
        self.status_label = tk.Label(self.scrollable_frame, text="● Status: Idle", fg="#2196f3", bg="#f0f0f0", font=("Consolas", 12, "bold"), padx=20, pady=10)
        self.status_label.pack(pady=(10, 20))
    
    def on_model_change(self, event=None):
        """Handle model selection change"""
        selected_model = self.model_var.get()
        try:
            self.status_label.config(text=f"● Status: Loading {selected_model}...", fg="#ffaa00")
            self.root.update()
            
            # Load new model
            self.model = YOLO(selected_model)
            
            self.status_label.config(text=f"● Status: Model {selected_model} loaded!", fg="#00ff00")
            
            # Auto-suggest optimization for heavy models
            if "l.pt" in selected_model or "x.pt" in selected_model:
                self.frame_skip_var.set(3)
                self.on_frame_skip_change(3)
                self.turbo_mode_var.set(True)
                messagebox.showinfo("Performance Optimization", 
                    f"Selected {selected_model} is heavy for CPU.\n"
                    "Enabled 'Turbo Mode' and set Frame Skip to 3 for better performance.")
                
        except Exception as e:
            self.status_label.config(text=f"● Status: Error loading model", fg="#ff3366")
            messagebox.showerror("Model Error", f"Could not load {selected_model}:\n{str(e)}")
    
    def on_confidence_change(self, value):
        """Handle confidence slider change"""
        conf_value = float(value)
        self.conf_label.config(text=f"{conf_value:.2f}")
    
    def on_frame_skip_change(self, value):
        """Handle frame skip slider change"""
        skip_value = int(value)
        if skip_value == 1:
            self.skip_label.config(text="Process Every Frame")
        else:
            self.skip_label.config(text=f"Process Every {skip_value} Frames")

    def show_detection_page(self):
        self.landing_frame.pack_forget()
        self.detection_frame.pack(fill="both", expand=True)

    def show_landing_page(self):
        """Return to landing page"""
        self.stop_detection()  # Stop any running detection
        
        # Clear the video label
        self.video_label.configure(image='')
        self.video_label.imgtk = None
        
        # Reset frame
        self.frame = None
        
        # Reset status
        self.status_label.config(text="● Status: Idle", fg="#00ffff")
        
        # Pack/unpack frames
        self.detection_frame.pack_forget()
        self.landing_frame.pack(fill="both", expand=True)

    def start_detection(self):
        if self.running:
            return
        
        try:
            self.status_label.config(text="● Status: Initializing camera...", fg="#ffaa00")
            self.root.update()  # Force UI update
            
            self.cap = cv2.VideoCapture(0)
            
            # Give camera time to initialize
            import time
            time.sleep(0.5)
            
            if not self.cap.isOpened():
                messagebox.showerror("Camera Error", 
                    "Cannot access webcam.\n\nPlease check:\n" +
                    "1. Camera is connected\n" +
                    "2. Camera permissions are granted\n" +
                    "3. No other app is using the camera")
                self.status_label.config(text="● Status: Camera Error", fg="#ff3366")
                return
                
            self.running = True
            self.frame_counter = 0
            self.latest_detections = []
            
            # Start inference thread
            self.stop_event.clear()
            self.inference_thread = threading.Thread(target=self.inference_worker, daemon=True)
            self.inference_thread.start()
            
            self.status_label.config(text="● Status: Running", fg="#00ff00")
            self.update_frame()
            
        except Exception as e:
            messagebox.showerror("Error", f"Failed to start detection:\n{str(e)}")
            self.status_label.config(text="● Status: Error", fg="#ff3366")
            self.running = False

    def stop_detection(self):
        self.running = False
        self.stop_event.set()
        
        if self.cap:
            self.cap.release()
            
        # Clear queues
        with self.inference_queue.mutex:
            self.inference_queue.queue.clear()
            
        self.status_label.config(text="● Status: Stopped", fg="#ff3366")
        if hasattr(self, 'current_video_path'):
            delattr(self, 'current_video_path')

    def take_snapshot(self):
        if self.frame is not None:
            snap_path = os.path.join(self.save_dir, f"snapshot_{int(time.time())}.jpg")
            cv2.imwrite(snap_path, self.frame)
            messagebox.showinfo("Snapshot Saved", f"Saved snapshot to:\n{snap_path}")

    def open_gallery(self):
        gallery = Toplevel(self.root)
        gallery.title("📸 SNAPSHOT GALLERY")
        gallery.geometry("800x600")
        gallery.configure(bg="#0f1419")

        # Top bar with refresh and back buttons
        top_bar = tk.Frame(gallery, bg="#0f1419")
        top_bar.pack(pady=10, fill="x", padx=10)
        
        back_gallery_btn = tk.Button(top_bar, text="← BACK", command=gallery.destroy, 
                                      bg="#ff6b6b", fg="white", font=("Arial", 11, "bold"), 
                                      relief="flat", padx=20, pady=5)
        back_gallery_btn.pack(side="left", padx=5)
        
        refresh_btn = tk.Button(top_bar, text="🔄 Refresh", command=lambda: self.load_gallery(gallery), 
                               bg="#2979ff", fg="white", font=("Arial", 11, "bold"), 
                               relief="flat", padx=20, pady=5)
        refresh_btn.pack(side="left", padx=5)
        
        self.load_gallery(gallery)

    def load_gallery(self, window):
        # Remove old content except top bar buttons
        for widget in window.winfo_children():
            if isinstance(widget, tk.Label) or isinstance(widget, tk.Frame):
                if not any(isinstance(child, tk.Button) for child in widget.winfo_children()):
                    widget.destroy()

        img_files = [f for f in os.listdir(self.save_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
        if not img_files:
            tk.Label(window, text="No snapshots found.", fg="white", bg="#0f1419", font=("Arial", 14)).pack()
            return

        frame = tk.Frame(window, bg="#0f1419")
        frame.pack()

        for i, img_file in enumerate(sorted(img_files, reverse=True)):
            img_path = os.path.join(self.save_dir, img_file)
            img = Image.open(img_path).resize((200, 150))
            imgtk = ImageTk.PhotoImage(img)

            thumb_wrap = tk.Frame(frame, bg="#0f1419", highlightthickness=2, highlightbackground="#2d3548")
            thumb_wrap.grid(row=i // 4, column=i % 4, padx=10, pady=10)

            def on_enter_thumb(e, w=thumb_wrap):
                w.configure(highlightbackground="#4b556e")
            def on_leave_thumb(e, w=thumb_wrap):
                w.configure(highlightbackground="#2d3548")

            lbl = tk.Label(thumb_wrap, image=imgtk, bg="#1e1e1e")
            lbl.image = imgtk
            lbl.pack()
            lbl.bind("<Button-1>", lambda e, p=img_path: self.open_full_image(p))
            lbl.bind("<Enter>", on_enter_thumb)
            lbl.bind("<Leave>", on_leave_thumb)

    def open_full_image(self, path):
        top = Toplevel(self.root)
        top.title("Snapshot Viewer")
        img = Image.open(path)
        imgtk = ImageTk.PhotoImage(img)
        lbl = tk.Label(top, image=imgtk)
        lbl.image = imgtk
        lbl.pack()

    def upload_video_detection(self):
        filetypes = (
            ("Video Files", "*.mp4 *.avi *.mov *.mkv"),
            ("All Files", "*.*"),
        )
        filepath = filedialog.askopenfilename(title="Select Video File", filetypes=filetypes)
        if filepath:
            self.start_video_file_detection(filepath)

    def start_video_file_detection(self, filepath):
        self.stop_detection()
        self.cap = cv2.VideoCapture(filepath)
        if not self.cap.isOpened():
            messagebox.showerror("Error", "Cannot open selected video file.")
            return
        self.current_video_path = filepath
        self.running = True
        self.status_label.config(text="● Status: Processing Video File", fg="#00ffff")
        self.process_video_file()

    def process_video_file(self):
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        self.current_frame_index = 0

        def process_next_frame():
            if not self.running or not (self.cap and self.cap.isOpened()):
                if self.cap:
                    self.cap.release()
                self.running = False
                self.status_label.config(text="● Status: Video Processing Complete", fg="#00ff00")
                return

            ret, frame = self.cap.read()
            if not ret:
                if self.cap:
                    self.cap.release()
                self.running = False
                self.status_label.config(text="● Status: Video Processing Complete", fg="#00ff00")
                return

            results = self.model.predict(frame, conf=0.5, verbose=False, imgsz=640)
            frame, detections = self.draw_and_collect(frame, results)

            self.frame = frame
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            self.current_frame_index += 1
            if self.total_frames > 0:
                self.status_label.config(text=f"● Status: Processing Video (Frame {self.current_frame_index}/{self.total_frames})", fg="#00ffff")

            self.root.after(1, process_next_frame)

        process_next_frame()

    def upload_image_detection(self):
        """New feature: Upload and detect objects in an image"""
        filetypes = (
            ("Image Files", "*.jpg *.jpeg *.png *.bmp"),
            ("All Files", "*.*"),
        )
        filepath = filedialog.askopenfilename(title="Select Image File", filetypes=filetypes)
        if filepath:
            self.process_and_display_image(filepath)

    def process_and_display_image(self, filepath):
        """Process image and show original vs detected side by side"""
        # Read original image
        original_img = cv2.imread(filepath)
        if original_img is None:
            messagebox.showerror("Error", "Cannot open selected image file.")
            return
        
        # Run detection
        results = self.model.predict(original_img, conf=0.5, verbose=False, imgsz=640)
        detected_img, detections = self.draw_and_collect(original_img.copy(), results, larger_text=True)
        
        # Create comparison window
        compare_window = Toplevel(self.root)
        compare_window.title("🔍 Image Detection Result")
        compare_window.configure(bg="#296266")
        compare_window.geometry("1400x900")
        
        # Back button at top
        back_compare_btn = tk.Button(compare_window, text="← BACK", command=compare_window.destroy,
                                      bg="#1a4a4d", fg="#ff6b6b", font=("Segoe UI", 11, "bold"),
                                      relief="flat", bd=0, highlightthickness=2, highlightbackground="#ff6b6b",
                                      padx=20, pady=8)
        back_compare_btn.pack(anchor="nw", padx=20, pady=15)
        
        def back_cmp_enter(_):
            back_compare_btn.config(fg="#ff9999", highlightbackground="#ff9999")
        def back_cmp_leave(_):
            back_compare_btn.config(fg="#ff6b6b", highlightbackground="#ff6b6b")
        back_compare_btn.bind("<Enter>", back_cmp_enter)
        back_compare_btn.bind("<Leave>", back_cmp_leave)
        
        # Title
        title_label = tk.Label(compare_window, text="ORIGINAL vs DETECTED", 
                               font=("Segoe UI", 20, "bold"), fg="#00ffff", bg="#296266")
        title_label.pack(pady=10)
        
        # Container for images
        img_container = tk.Frame(compare_window, bg="#296266")
        img_container.pack(padx=20, pady=10)
        
        # Resize images for display
        max_height = 550
        max_width = 650
        h, w = original_img.shape[:2]
        scale = min(max_width/w, max_height/h)
        new_w, new_h = int(w*scale), int(h*scale)
        
        # Original image frame
        orig_frame = tk.Frame(img_container, bg="#1a4a4d", highlightthickness=3, highlightbackground="#00ffff")
        orig_frame.grid(row=0, column=0, padx=15, pady=10)
        
        orig_label_title = tk.Label(orig_frame, text="ORIGINAL", font=("Arial", 14, "bold"), 
                                     fg="#00ffff", bg="#1a4a4d")
        orig_label_title.pack(pady=8)
        
        orig_resized = cv2.resize(original_img, (new_w, new_h))
        orig_rgb = cv2.cvtColor(orig_resized, cv2.COLOR_BGR2RGB)
        orig_pil = Image.fromarray(orig_rgb)
        orig_tk = ImageTk.PhotoImage(orig_pil)
        
        orig_display = tk.Label(orig_frame, image=orig_tk, bg="#000000")
        orig_display.image = orig_tk
        orig_display.pack(padx=5, pady=5)
        
        # Detected image frame
        det_frame = tk.Frame(img_container, bg="#1a4a4d", highlightthickness=3, highlightbackground="#00ff00")
        det_frame.grid(row=0, column=1, padx=15, pady=10)
        
        det_label_title = tk.Label(det_frame, text="DETECTED", font=("Arial", 14, "bold"), 
                                    fg="#00ff00", bg="#1a4a4d")
        det_label_title.pack(pady=8)
        
        det_resized = cv2.resize(detected_img, (new_w, new_h))
        det_rgb = cv2.cvtColor(det_resized, cv2.COLOR_BGR2RGB)
        det_pil = Image.fromarray(det_rgb)
        det_tk = ImageTk.PhotoImage(det_pil)
        
        det_display = tk.Label(det_frame, image=det_tk, bg="#000000")
        det_display.image = det_tk
        det_display.pack(padx=5, pady=5)
        
        # Detection info with larger, more visible text
        info_frame = tk.Frame(compare_window, bg="#1a4a4d", highlightthickness=3, highlightbackground="#00ffff")
        info_frame.pack(pady=20, padx=40, fill="x")
        
        info_title = tk.Label(info_frame, text=f"🎯 OBJECTS DETECTED: {len(detections)}", 
                              font=("Arial", 18, "bold"), fg="#00ffff", bg="#1a4a4d")
        info_title.pack(pady=15)
        
        if detections:
            # Create scrollable text area for detected objects
            text_frame = tk.Frame(info_frame, bg="#1a4a4d")
            text_frame.pack(pady=(0, 15), padx=20, fill="both")
            
            det_display_text = tk.Text(text_frame, height=6, width=90, bg="#0f1419", fg="#00ff00",
                                       font=("Consolas", 13, "bold"), relief="flat", wrap="word")
            det_display_text.pack(side="left", fill="both", expand=True)
            
            scrollbar = tk.Scrollbar(text_frame, command=det_display_text.yview)
            scrollbar.pack(side="right", fill="y")
            det_display_text.config(yscrollcommand=scrollbar.set)
            
            # Format detections for better visibility
            for i, (label, conf) in enumerate(detections, 1):
                det_display_text.insert("end", f"{i}. {label.upper()} - Confidence: {int(conf*100)}%\n")
            
            det_display_text.config(state="disabled")
        else:
            no_det_label = tk.Label(info_frame, text="No objects detected in this image.", 
                                   font=("Arial", 14), fg="#ff6b6b", bg="#1a4a4d")
            no_det_label.pack(pady=15)
        
        # Save button
        save_btn = tk.Button(compare_window, text="💾 SAVE DETECTED IMAGE", 
                            command=lambda: self.save_detected_image(detected_img),
                            bg="#1a4a4d", fg="#00ff00", font=("Segoe UI", 12, "bold"),
                            relief="flat", bd=0, highlightthickness=2, highlightbackground="#00ff00",
                            padx=25, pady=12)
        save_btn.pack(pady=15)
        
        def save_hover_enter(_):
            save_btn.config(fg="#66ff66", highlightbackground="#66ff66")
        def save_hover_leave(_):
            save_btn.config(fg="#00ff00", highlightbackground="#00ff00")
        save_btn.bind("<Enter>", save_hover_enter)
        save_btn.bind("<Leave>", save_hover_leave)

    def save_detected_image(self, img):
        """Save the detected image to snapshots folder"""
        save_path = os.path.join(self.save_dir, f"detected_{int(time.time())}.jpg")
        cv2.imwrite(save_path, img)
        messagebox.showinfo("Image Saved", f"Detected image saved to:\n{save_path}")

    def inference_worker(self):
        """Background thread for running YOLO inference"""
        while not self.stop_event.is_set():
            try:
                # Get frame from queue with timeout to check stop_event
                frame, conf, turbo = self.inference_queue.get(timeout=0.1)
                
                # Run inference
                imgsz = 320 if turbo else 640
                results = self.model.predict(frame, conf=conf, verbose=False, imgsz=imgsz)
                
                # Put results in output queue (remove old if full)
                if self.result_queue.full():
                    try: self.result_queue.get_nowait()
                    except queue.Empty: pass
                self.result_queue.put(results)
                
            except queue.Empty:
                continue
            except Exception as e:
                print(f"Inference error: {e}")
                continue

    def update_frame(self):
        if not self.running or not (self.cap and self.cap.isOpened()):
            if self.cap:
                self.cap.release()
            return

        try:
            ret, frame = self.cap.read()
            if not ret:
                self.stop_detection()
                return

            # 1. Send to inference thread (if slot available)
            # We only send if queue is empty to avoid lag buildup
            if self.inference_queue.empty():
                # Pass a copy to avoid threading issues with modification
                self.inference_queue.put((frame.copy(), self.confidence_var.get(), self.turbo_mode_var.get()))

            # 2. Check for new results
            try:
                results = self.result_queue.get_nowait()
                self.latest_detections = results
            except queue.Empty:
                pass

            # 3. Draw latest detections on CURRENT frame
            # This ensures video is smooth (30fps) even if detections update at 5fps
            display_frame, _ = self.draw_and_collect(frame, self.latest_detections)
            self.frame = display_frame

            # Display frame
            img = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(img)
            imgtk = ImageTk.PhotoImage(image=img)
            self.video_label.imgtk = imgtk
            self.video_label.configure(image=imgtk)

            self.root.after(10, self.update_frame)
            
        except Exception as e:
            print(f"Error during detection: {str(e)}")
            self.stop_detection()
            self.status_label.config(text="● Status: Detection Error", fg="#ff3366")
            messagebox.showerror("Detection Error", f"An error occurred during detection:\n{str(e)}")

    def draw_and_collect(self, frame, results, larger_text=False):
        # Draw YOLOv8 detections and collect labels/confidence
        detections = []
        if not results:
            return frame, detections
        res = results[0]
        names = getattr(self.model, 'names', {})
        if res.boxes is None:
            return frame, detections
        for box in res.boxes:
            xyxy = box.xyxy[0].tolist()
            x1, y1, x2, y2 = map(int, xyxy)
            cls_id = int(box.cls[0]) if box.cls is not None else -1
            conf = float(box.conf[0]) if box.conf is not None else 0.0
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            detections.append((label, conf))
            
            # Use larger settings for image detection
            if larger_text:
                box_thickness = 8
                font_scale = 2.0
                text_thickness = 5
            else:
                box_thickness = 5
                font_scale = 1.0
                text_thickness = 3
            
            # Thicker bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), self.colors, box_thickness)
            
            # Larger text with background for better visibility
            conf_pct = int(round(conf * 100))
            text = f"{label.upper()} {conf_pct}%"
            
            # Get text size for background rectangle
            font = cv2.FONT_HERSHEY_SIMPLEX
            (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)
            
            # Draw background rectangle for text
            padding = 10 if larger_text else 5
            cv2.rectangle(frame, (x1, y1 - text_height - baseline - padding*2), 
                         (x1 + text_width + padding*2, y1), (0, 0, 0), -1)
            
            # Draw text on top of background
            cv2.putText(frame, text, (x1 + padding, y1 - padding*2), font, font_scale, self.colors, text_thickness)
        return frame, detections

def main():
    root = tk.Tk()
    app = ObjectDetectionApp(root)
    root.mainloop()

if __name__ == "__main__":
    main()
