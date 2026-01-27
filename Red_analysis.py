import tkinter as tk
from tkinter import ttk, filedialog, messagebox, colorchooser, simpledialog
from PIL import Image, ImageTk, ImageDraw
import cv2
import numpy as np
import os
from datetime import datetime
from copy import deepcopy
import gc

COLOR_SCHEME = {
    # Backgrounds
    'window_bg': '#F5F5F5',          # Light gray (main background)
    'panel_bg': '#FFFFFF',           # White (panels)
    'toolbar_bg': '#E8E8E8',         # Light gray (toolbars)
    'canvas_bg': '#2D2D30',          # Dark gray (canvas area)
    
    # Accent colors (minimal use)
    'primary': '#0078D4',            # Windows blue
    'success': '#107C10',            # Green
    'warning': '#FF8C00',            # Orange
    'danger': '#D13438',             # Red
    
    # Text
    'text_dark': '#1E1E1E',          # Almost black
    'text_medium': '#616161',        # Gray
    'text_light': '#A0A0A0',         # Light gray
    'text_white': '#FFFFFF',         # White
    
    # Borders
    'border': '#CCCCCC',             # Light border
    'border_dark': '#999999',        # Medium border
}

class AutoSaveManager:
    """Manages automatic saving of all operations to a designated folder"""
    def __init__(self):
        self.save_folder = None
        self.auto_save_enabled = False
        self.session_name = datetime.now().strftime("%Y%m%d_%H%M%S")

    def setup_save_folder(self, parent_window):
        """Let user select or create a save folder"""
        choice = messagebox.askyesnocancel(
            "Auto-Save Setup",
            "Do you want to:\n\n" +
            "YES - Select existing folder\n" +
            "NO - Create new project folder\n" +
            "CANCEL - Skip auto-save"
        )

        if choice is None:
            return False

        if choice:
            folder = filedialog.askdirectory(title="Select Save Folder")
            if folder:
                self.save_folder = folder
                self.auto_save_enabled = True
                messagebox.showinfo("Auto-Save Enabled", 
                                   f"✅ Saving to:\n{folder}")
                return True
        else:
            base_folder = filedialog.askdirectory(title="Select Location for New Project Folder")
            if base_folder:
                project_name = simpledialog.askstring(
                    "Project Name",
                    "Enter project folder name:",
                    initialvalue=f"LeafAnalysis_{self.session_name}"
                )
                if project_name:
                    self.save_folder = os.path.join(base_folder, project_name)
                    try:
                        os.makedirs(self.save_folder, exist_ok=True)
                        os.makedirs(os.path.join(self.save_folder, "palettes"), exist_ok=True)
                        os.makedirs(os.path.join(self.save_folder, "boundaries"), exist_ok=True)
                        os.makedirs(os.path.join(self.save_folder, "edits"), exist_ok=True)
                        os.makedirs(os.path.join(self.save_folder, "merged"), exist_ok=True)

                        self.auto_save_enabled = True
                        messagebox.showinfo("Auto-Save Enabled", 
                                           f"✅ Project folder created:\n{self.save_folder}")
                        return True
                    except Exception as e:
                        messagebox.showerror("Error", f"Failed to create folder:\n{e}")
                        return False
        return False

    def change_save_folder(self, parent_window):
        """Change the save folder"""
        self.auto_save_enabled = False
        return self.setup_save_folder(parent_window)

    def save_palette(self, palette_id, image, category="palettes"):
        """Auto-save a palette image"""
        if not self.auto_save_enabled or self.save_folder is None:
            return None

        try:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"{palette_id}_{timestamp}.png"
            subfolder = os.path.join(self.save_folder, category)
            filepath = os.path.join(subfolder, filename)

            image.save(filepath)
            return filepath
        except Exception as e:
            print(f"Auto-save error: {e}")
            return None

    def save_cv_image(self, name, cv_image, category="boundaries"):
        """Auto-save OpenCV image"""
        if not self.auto_save_enabled or self.save_folder is None:
            return None

        try:
            timestamp = datetime.now().strftime("%H%M%S")
            filename = f"{name}_{timestamp}.png"
            subfolder = os.path.join(self.save_folder, category)
            filepath = os.path.join(subfolder, filename)

            cv2.imwrite(filepath, cv_image)
            return filepath
        except Exception as e:
            print(f"Auto-save error: {e}")
            return None

    def get_status(self):
        """Get auto-save status string"""
        if self.auto_save_enabled and self.save_folder:
            return f"✅ Auto-Save: ON ({os.path.basename(self.save_folder)})"
        return "❌ Auto-Save: OFF"

class LeafBoundaryTool:
    """Boundary extraction + local vein extraction"""
    def __init__(self, cv_image):
        self.original = cv_image
        self.original_rgb = cv2.cvtColor(self.original, cv2.COLOR_BGR2RGB)
        self.height, self.width = self.original_rgb.shape[:2]

        self.boundary_mask = self.extract_boundaries()

        self.boundary_img = np.ones((self.height, self.width, 3), dtype=np.uint8) * 255
        self.boundary_img[self.boundary_mask > 0] = [0, 0, 0]

        self.original_boundary_mask = self.boundary_mask.copy()
        self.original_boundary_img = self.boundary_img.copy()


    def extract_boundaries(self):
        gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)
        _, binary = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=1)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        boundary_mask = np.zeros((self.height, self.width), dtype=np.uint8)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            cv2.drawContours(boundary_mask, [largest], -1, 255, 2)
        return boundary_mask

    def extract_local_region(self, x, y):
        gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)
        seed_val = int(gray[y, x])
        tol = 15
        lower = max(0, seed_val - tol)
        upper = min(255, seed_val + tol)
        mask = cv2.inRange(gray, lower, upper)
        h, w = gray.shape
        flood_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
        cv2.floodFill(mask, flood_mask, (x, y), 255)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if area > 10:
                    cv2.drawContours(self.boundary_img, [cnt], -1, (0, 0, 0), 1)
                    cv2.drawContours(self.boundary_mask, [cnt], -1, 255, 1)
            return True
        return False

    def reset_boundaries(self):
        self.boundary_mask = np.zeros_like(self.original_boundary_mask)
        self.boundary_img = np.ones_like(self.original_boundary_img) * 255




class PaletteEditor:
    """OPTIMIZED palette editor with smooth RGB replacement"""
    def __init__(self, parent, palette_image, palette_id, callback, auto_save_manager=None):
        self.window = tk.Toplevel(parent)
        self.window.title(f"Edit {palette_id}")
        self.window.geometry("1100x850")
        self.window.minsize(900, 600)  # Minimum size
        self.window.resizable(True, True)  # Allow resize
    
        self.window.geometry("1400x850")
        self.window.configure(bg="#2b2b2b")
        self.window.transient(parent)  # Stay on top of parent
        self.window.focus_force()
        self.window.bind("<Configure>", self.on_window_resize)
        # Load saved size if exists
        if hasattr(PaletteEditor, 'saved_geometry'):
            self.window.geometry(PaletteEditor.saved_geometry)
        
        # Keyboard shortcuts
        self.window.bind("<Control-z>", lambda e: self.undo())
        self.window.bind("<Control-y>", lambda e: self.redo())
        self.window.bind("<Control-s>", lambda e: self.save_changes())
        self.window.bind("<Control-w>", lambda e: self.window.destroy())
        self.window.bind("<Control-plus>", lambda e: self.zoom_in())
        self.window.bind("<Control-minus>", lambda e: self.zoom_out())
        self.window.bind("<Control-0>", lambda e: self.zoom_reset())

        # Mac shortcuts
        self.window.bind("<Command-z>", lambda e: self.undo())
        self.window.bind("<Command-y>", lambda e: self.redo())
        self.window.bind("<Command-s>", lambda e: self.save_changes())
        self.window.bind("<Command-w>", lambda e: self.window.destroy())
        self.window.bind("<Command-plus>", lambda e: self.zoom_in())
        self.window.bind("<Command-minus>", lambda e: self.zoom_out())
        self.window.bind("<Command-0>", lambda e: self.zoom_reset())

        self.original_palette = palette_image.copy()
        self.edit_layer = Image.new('RGBA', palette_image.size, (0, 0, 0, 0))
        self.palette_image = palette_image.copy()

        self.palette_id = palette_id
        self.callback = callback
        self.auto_save_manager = auto_save_manager

        self.drawing = False
        self.last_x = None
        self.last_y = None
        self.current_tool = "pencil"
        # Fixed cursor radius (screen size, NOT image size)
        self.cursor_radius = 6

        # Tool size controller
        self.tool_size = tk.IntVar(value=6)

        # Eraser mode
        self.hard_erase = tk.BooleanVar(value=False)

        self.draw_color = (255, 0, 0)
        self.line_thickness = 5
        self.zoom_level = 1.0

        # OPTIMIZED: Reduced history from 50 to 15 to save memory
        self.history = [self.palette_image.copy()]
        self.history_index = 0
        self.max_history = 15

        self.temp_line_start = None

        # RGB replacement variables
        self.selected_rgb_to_replace = None
        self.replacement_rgb = None
        

        self.setup_ui()
        self.update_composite_image()
        self.display_canvas_image()

    def refocus_editor_window(self):
        """Force focus back to editor after dialogs"""
        self.window.lift()
        self.window.focus_force()
        self.canvas.focus_set()

    def _on_mousewheel(self, event):
        if event.delta:
            self.rgb_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _on_button_press(self, event):
        self.rgb_canvas.scan_mark(event.x, event.y)

    def _on_mouse_drag(self, event):
        self.rgb_canvas.scan_dragto(event.x, event.y, gain=1)

    def setup_ui(self):
        # Main container with LEFT (editor) and RIGHT (RGB panel)
        main_container = tk.Frame(self.window, bg="#2b2b2b")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        # LEFT SIDE - Editor
        left_frame = tk.Frame(main_container, bg="#2b2b2b")
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 5))

        # Toolbar
        toolbar = tk.Frame(left_frame, bg=COLOR_SCHEME['panel_bg'], relief=tk.FLAT, bd=0)
        toolbar.pack(fill=tk.X, pady=(0, 10))
        tk.Frame(toolbar, bg=COLOR_SCHEME['border'], height=1).pack(side=tk.BOTTOM, fill=tk.X)

        tk.Label(toolbar, text="Tools:", bg="#363636", fg="#FFD700",
                font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=10)

        # DROPDOWN MENU FOR DRAWING TOOLS
        tools_menu_btn = tk.Menubutton(toolbar, text="🎨 Drawing Tools ▼", 
                                    bg="#2196F3", fg="white", 
                                    font=("Arial", 10, "bold"),
                                    relief=tk.RAISED, padx=12, pady=6)
        tools_menu_btn.pack(side=tk.LEFT, padx=5)

        tools_menu = tk.Menu(tools_menu_btn, tearoff=0, bg="#f0f0f0", font=("Arial", 9))
        tools_menu_btn.config(menu=tools_menu)

        # Drawing tools in dropdown
        tools_menu.add_command(label="✏️  Pencil (Freehand)", 
                            command=lambda: self.select_tool("pencil"))
        tools_menu.add_command(label="🖌️  Brush (Thick Freehand)", 
                            command=lambda: self.select_tool("brush"))
        tools_menu.add_separator()
        tools_menu.add_command(label="📏  Straight Line", 
                            command=lambda: self.select_tool("line"))
        tools_menu.add_command(label="- - -  Dotted Line", 
                            command=lambda: self.select_tool("dotted_line"))
        tools_menu.add_separator()
        tools_menu.add_command(label="⭕  Circle (Outline)", 
                            command=lambda: self.select_tool("circle"))
        tools_menu.add_command(label="⬤  Filled Circle", 
                            command=lambda: self.select_tool("filled_circle"))
        tools_menu.add_separator()
        tools_menu.add_command(label="▭  Rectangle (Outline)", 
                            command=lambda: self.select_tool("rectangle"))
        tools_menu.add_command(label="▬  Filled Rectangle", 
                            command=lambda: self.select_tool("filled_rectangle"))
        tools_menu.add_separator()
        tools_menu.add_command(label="△  Triangle (Outline)", 
                            command=lambda: self.select_tool("triangle"))
        tools_menu.add_command(label="▲  Filled Triangle", 
                            command=lambda: self.select_tool("filled_triangle"))
        tools_menu.add_separator()
        tools_menu.add_command(label="🎨  Paint Bucket Fill", 
                            command=lambda: self.select_tool("fill"))
        tools_menu.add_command(label="🧹  Eraser (Hard)", 
                            command=lambda: self.select_tool("eraser"))

        # Tool size control
        size_frame = tk.Frame(toolbar, bg="#363636")
        size_frame.pack(side=tk.LEFT, padx=10)

        tk.Label(size_frame, text="Size",
                bg="#363636", fg="white",
                font=("Arial", 9, "bold")).pack()

        tk.Scale(
            size_frame,
            from_=1,
            to=40,
            orient=tk.HORIZONTAL,
            variable=self.tool_size,
            bg="#363636",
            fg="white",
            length=120,
            highlightthickness=0
        ).pack()

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # Color picker
        color_frame = tk.Frame(toolbar, bg="#363636")
        color_frame.pack(side=tk.LEFT, padx=5)

        tk.Label(color_frame, text="Color:", bg="#363636", fg="white",
                font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=5)

        self.color_display = tk.Canvas(color_frame, width=30, height=25, bg="#FF0000",
                                    relief=tk.SUNKEN, bd=2, cursor="hand2")
        self.color_display.pack(side=tk.LEFT)
        self.color_display.bind("<Button-1>", self.choose_color)

        preset_colors = [
            ("#000000", "Black")
        ]

        for color_hex, name in preset_colors:
            preset_btn = tk.Button(color_frame, bg=color_hex, width=2, height=1,
                                relief=tk.RAISED, bd=2,
                                command=lambda c=color_hex: self.set_preset_color(c))
            preset_btn.pack(side=tk.LEFT, padx=1)

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        tk.Button(toolbar, text="💾 Save", command=self.save_changes,
                bg="#E3F2FD", fg="black", font=("Arial", 10, "bold"),
                padx=15, pady=5).pack(side=tk.RIGHT, padx=5)
        
        tk.Button(toolbar, text="❌ Cancel", command=self.window.destroy,
                bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                padx=15, pady=5).pack(side=tk.RIGHT, padx=5)


        # Canvas frame
        canvas_frame = tk.Frame(left_frame, bg="#1e1e1e", relief=tk.SUNKEN, bd=3)
        canvas_frame.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(canvas_frame, bg="#1e1e1e", cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<MouseWheel>", self.on_mousewheel_zoom)
        self.canvas.bind("<Button-4>", self.on_mousewheel_zoom)
        self.canvas.bind("<Button-5>", self.on_mousewheel_zoom)

        self.canvas.bind("<Button-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        # BOTTOM BAR
        bottom_bar = tk.Frame(left_frame, bg="#363636", relief=tk.RAISED, bd=2)
        bottom_bar.pack(fill=tk.X, pady=(10, 0))

        # LEFT - Undo/Redo
        undo_frame = tk.Frame(bottom_bar, bg="#363636")
        undo_frame.pack(side=tk.LEFT, padx=10, pady=5)

        tk.Label(undo_frame, text="History:", bg="#363636", fg="#FFD700",
                font=("Arial", 9, "bold")).pack(side=tk.LEFT, padx=5)

        tk.Button(undo_frame, text="↶ Undo", command=self.undo,
                 bg="#E3F2FD", fg="Black", font=("Arial", 9, "bold"),
                 padx=10, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(undo_frame, text="↷ Redo", command=self.redo,
                 bg="#E3F2FD", fg="Black", font=("Arial", 9, "bold"),
                 padx=10, pady=4).pack(side=tk.LEFT, padx=2)

        self.history_label = tk.Label(undo_frame, text="1/1", bg="#363636",
                                      fg="#00E676", font=("Arial", 9, "bold"))
        self.history_label.pack(side=tk.LEFT, padx=5)

        # RIGHT - Zoom
        zoom_frame = tk.Frame(bottom_bar, bg="#363636")
        zoom_frame.pack(side=tk.RIGHT, padx=10, pady=5)

        self.zoom_label = tk.Label(zoom_frame, text="100%", bg="#363636",
                                   fg="#00E676", font=("Arial", 9, "bold"))
        self.zoom_label.pack(side=tk.RIGHT, padx=5)

        tk.Button(zoom_frame, text="1:1", command=self.zoom_reset,
                 bg="#E3F2FD", fg="Black", font=("Arial", 9, "bold"),
                 padx=8, pady=4).pack(side=tk.RIGHT, padx=2)

        tk.Button(zoom_frame, text="🔍-", command=self.zoom_out,
                 bg="#E3F2FD", fg="Black", font=("Arial", 9, "bold"),
                 padx=8, pady=4).pack(side=tk.RIGHT, padx=2)

        tk.Button(zoom_frame, text="🔍+", command=self.zoom_in,
                 bg="#E3F2FD", fg="Black", font=("Arial", 9, "bold"),
                 padx=8, pady=4).pack(side=tk.RIGHT, padx=2)

        tk.Label(zoom_frame, text="Zoom:", bg="#363636", fg="#FFD700",
                font=("Arial", 9, "bold")).pack(side=tk.RIGHT, padx=5)

        # Status bar
        self.status_bar = tk.Label(left_frame, text="Tool: Pencil",
                                   bg="#363636", fg="#00E676", font=("Arial", 9, "bold"),
                                   anchor=tk.W)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)

        # RIGHT SIDE - RGB Replacement Panel
        self.setup_rgb_panel(main_container)

    def on_window_resize(self, event):
        """Save window size when resized"""
        if event.widget == self.window:
            # Save geometry for next time
            PaletteEditor.saved_geometry = self.window.geometry()

    def setup_rgb_panel(self, parent):
        """Setup fixed RGB replacement panel on the right"""
        right_panel = tk.Frame(parent, bg="#363636", relief=tk.RAISED, bd=3, width=450)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(5, 0))
        right_panel.pack_propagate(False)

        # Header
        header = tk.Frame(right_panel, bg="#E91E63")
        header.pack(fill=tk.X)
        tk.Label(header, text="🔄 RGB Color Replacement", 
                bg="#E91E63", fg="white",
                font=("Arial", 17, "bold")).pack(pady=10)

        # Scrollable content
        canvas = tk.Canvas(right_panel, bg="#363636", highlightthickness=0)
        scrollbar = ttk.Scrollbar(right_panel, orient="vertical", command=canvas.yview)
        scrollable_frame = tk.Frame(canvas, bg="#363636")

        scrollable_frame.bind(
            "<Configure>",
            lambda e: canvas.configure(scrollregion=canvas.bbox("all"))
        )

        canvas.create_window((0, 0), window=scrollable_frame, anchor="nw")
        canvas.configure(yscrollcommand=scrollbar.set)

        # Mouse wheel scroll
        def _on_mousewheel(event):
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")

        def _on_linux_scroll_up(event):
            canvas.yview_scroll(-1, "units")

        def _on_linux_scroll_down(event):
            canvas.yview_scroll(1, "units")

        canvas.bind_all("<MouseWheel>", _on_mousewheel)
        canvas.bind_all("<Button-4>", _on_linux_scroll_up)
        canvas.bind_all("<Button-5>", _on_linux_scroll_down)

        canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        # Detect button
        detect_frame = tk.Frame(scrollable_frame, bg="#363636")
        detect_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Button(detect_frame, text="🔍 Detect Colors in Palette",
                 command=self.detect_and_populate_colors,
                 bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                 padx=15, pady=8).pack(fill=tk.X)

        # Info label
        self.info_label = tk.Label(scrollable_frame, 
                                   text="Click 'Detect Colors' to start",
                                   bg="#363636", fg="#FFD700",
                                   font=("Arial", 9, "bold"), wraplength=400)
        self.info_label.pack(pady=5, padx=10)

        # Source colors
        source_frame = tk.Frame(scrollable_frame, bg="#2b2b2b", relief=tk.RAISED, bd=2)
        source_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        header_frame = tk.Frame(source_frame, bg="#2b2b2b")
        header_frame.pack(fill=tk.X, pady=5)

        tk.Label(header_frame, text="Step 1: Select Colors",
                bg="#2b2b2b", fg="#FFD700", font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=10)

        self.select_all_var = tk.BooleanVar(value=False)
        select_all_cb = tk.Checkbutton(header_frame, text="Select All",
                                       variable=self.select_all_var,
                                       command=self.toggle_select_all_colors,
                                       bg="#2b2b2b", fg="#00FF00",
                                       selectcolor="#1e1e1e",
                                       font=("Arial", 9, "bold"))
        select_all_cb.pack(side=tk.RIGHT, padx=10)

        # Listbox
        list_container = tk.Frame(source_frame, bg="#2b2b2b")
        list_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        list_scrollbar = tk.Scrollbar(list_container)
        list_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.color_listbox = tk.Listbox(list_container, bg="#1e1e1e", fg="#00FF00",
                                        font=("Courier", 9), height=8,
                                        yscrollcommand=list_scrollbar.set,
                                        selectmode=tk.MULTIPLE,
                                        selectbackground="#4CAF50")
        self.color_listbox.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        list_scrollbar.config(command=self.color_listbox.yview)

        self.color_listbox.bind('<<ListboxSelect>>', self.on_source_colors_select)

        # Selected display
        display_frame = tk.Frame(source_frame, bg="#2b2b2b")
        display_frame.pack(pady=8)

        tk.Label(display_frame, text="Selected:", bg="#2b2b2b", fg="white",
                font=("Arial", 8)).pack(side=tk.LEFT, padx=5)

        self.source_color_display = tk.Canvas(display_frame, width=80, height=30, 
                                              bg="#FFFFFF", relief=tk.SUNKEN, bd=3)
        self.source_color_display.pack(side=tk.LEFT, padx=5)

        self.source_rgb_label = tk.Label(source_frame, text="No colors selected",
                                         bg="#2b2b2b", fg="#FFD700", font=("Arial", 9, "bold"))
        self.source_rgb_label.pack(pady=3)

        # Target color
        target_frame = tk.Frame(scrollable_frame, bg="#2b2b2b", relief=tk.RAISED, bd=2)
        target_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(target_frame, text="Step 2: Replacement Color",
                bg="#2b2b2b", fg="#FFD700", font=("Arial", 10, "bold")).pack(pady=5)

        target_display_frame = tk.Frame(target_frame, bg="#2b2b2b")
        target_display_frame.pack(pady=5)

        tk.Label(target_display_frame, text="New Color:", bg="#2b2b2b", fg="white",
                font=("Arial", 8)).pack(side=tk.LEFT, padx=5)

        self.target_color_display = tk.Canvas(target_display_frame, width=80, height=30,
                                              bg="#FFFFFF", relief=tk.SUNKEN, bd=3)
        self.target_color_display.pack(side=tk.LEFT, padx=5)

        self.target_rgb_label = tk.Label(target_frame, text="Click below to choose",
                                         bg="#2b2b2b", fg="#FFD700", font=("Arial", 9, "bold"))
        self.target_rgb_label.pack(pady=3)

        tk.Button(target_frame, text="🎨 Pick Color",
                 command=self.choose_replacement_color,
                 bg="#E3F2FD", fg="Black", font=("Arial", 9, "bold"),
                 padx=10, pady=6).pack(pady=5)

        # Tolerance
        tolerance_frame = tk.Frame(scrollable_frame, bg="#2b2b2b", relief=tk.RAISED, bd=2)
        tolerance_frame.pack(fill=tk.X, padx=10, pady=10)

        tk.Label(tolerance_frame, text="Tolerance:",
                bg="#2b2b2b", fg="white", font=("Arial", 9, "bold")).pack(pady=3)

        self.tolerance_var = tk.IntVar(value=5)
        tolerance_slider = ttk.Scale(tolerance_frame, from_=0, to=100,
                                    variable=self.tolerance_var, orient=tk.HORIZONTAL)
        tolerance_slider.pack(fill=tk.X, padx=15, pady=5)

        self.tolerance_label = tk.Label(tolerance_frame, text="± 5 RGB units",
                                       bg="#2b2b2b", fg="#00E676", font=("Arial", 9))
        self.tolerance_label.pack(pady=2)

        self.tolerance_var.trace_add("write", lambda *args: 
                                    self.tolerance_label.config(text=f"± {self.tolerance_var.get()} RGB units"))

        # Apply button
        apply_frame = tk.Frame(scrollable_frame, bg="#363636")
        apply_frame.pack(fill=tk.X, padx=10, pady=15)

        tk.Button(apply_frame, text="✅ Apply Replacement",
                 command=self.apply_rgb_replacement,
                 bg="#E3F2FD", fg="Black", font=("Arial", 11, "bold"),
                 padx=20, pady=10).pack(fill=tk.X)
        # Mouse wheel scroll
        canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # Click + drag scrolling
        canvas.bind("<ButtonPress-1>", self._on_button_press)
        canvas.bind("<B1-Motion>", self._on_mouse_drag)

    def detect_and_populate_colors(self):
        """Detect colors and populate listbox"""
        unique_colors = self.detect_unique_colors()

        if len(unique_colors) == 0:
            self.info_label.config(text="⚠️ No colors detected (only white background)")
            messagebox.showwarning("No Colors", "No colors detected in this palette!")
            return

        self.info_label.config(text=f"✓ Found {len(unique_colors)} unique color(s)")

        self.color_listbox.delete(0, tk.END)
        self.unique_colors_list = unique_colors

        for color, pixel_count in unique_colors:
            color_hex = '#{:02x}{:02x}{:02x}'.format(*color)
            display_text = f"RGB{color} | {pixel_count:>6,}px | {color_hex}"
            self.color_listbox.insert(tk.END, display_text)

    def toggle_select_all_colors(self):
        if self.select_all_var.get():
            self.color_listbox.selection_set(0, tk.END)
        else:
            self.color_listbox.selection_clear(0, tk.END)
        self.on_source_colors_select(None)

    def detect_unique_colors(self):
        """OPTIMIZED: More efficient color detection"""
        img_array = np.array(self.palette_image)
        pixels = img_array.reshape(-1, 3)
        non_white_mask = ~np.all(pixels > 250, axis=1)
        colored_pixels = pixels[non_white_mask]

        if len(colored_pixels) == 0:
            return []

        unique_colors, counts = np.unique(colored_pixels, axis=0, return_counts=True)
        sorted_indices = np.argsort(-counts)
        unique_colors = unique_colors[sorted_indices]
        counts = counts[sorted_indices]

        return [(tuple(color), int(count)) for color, count in zip(unique_colors, counts)]

    def on_source_colors_select(self, event):
        selections = self.color_listbox.curselection()
        if not selections:
            self.source_rgb_label.config(text="No colors selected")
            return

        self.selected_rgb_to_replace = [self.unique_colors_list[idx][0] for idx in selections]

        if len(selections) == 1:
            selected_color, pixel_count = self.unique_colors_list[selections[0]]
            color_hex = '#{:02x}{:02x}{:02x}'.format(*selected_color)
            self.source_color_display.config(bg=color_hex)
            self.source_rgb_label.config(text=f"RGB{selected_color} ({pixel_count:,}px)")
        else:
            first_color = self.unique_colors_list[selections[0]][0]
            color_hex = '#{:02x}{:02x}{:02x}'.format(*first_color)
            self.source_color_display.config(bg=color_hex)
            total_pixels = sum(self.unique_colors_list[idx][1] for idx in selections)
            self.source_rgb_label.config(text=f"{len(selections)} colors ({total_pixels:,}px)")

    def choose_replacement_color(self):
        self.window.lift()
        color = colorchooser.askcolor(
            title="Choose Replacement Color",
            parent=self.window
        )
        if color[0]:
            self.replacement_rgb = tuple(int(c) for c in color[0])
            self.target_color_display.config(bg=color[1])
            self.target_rgb_label.config(text=f"RGB{self.replacement_rgb}")
        self.window.after(100, self.refocus_editor_window)

    def apply_rgb_replacement(self):
        """OPTIMIZED AND STABILIZED RGB replacement"""
        if self.selected_rgb_to_replace is None or len(self.selected_rgb_to_replace) == 0:
        # Show warning in window instead of popup
            self.info_label.config(text="⚠️ Please select at least one color!", fg="#FF5722")
            return

        if self.replacement_rgb is None:
            self.info_label.config(text="⚠️ Please choose a replacement color!", fg="#FF5722")
            return


        # Create progress window
        progress_window = tk.Toplevel(self.window)
        progress_window.title("Processing...")
        progress_window.geometry("400x150")
        progress_window.transient(self.window)
        progress_window.grab_set()

        tk.Label(progress_window, text="Replacing colors, please wait...",
                font=("Arial", 12, "bold")).pack(pady=20)

        progress_var = tk.DoubleVar()
        progress_bar = ttk.Progressbar(progress_window, variable=progress_var,
                                      maximum=100, length=350)
        progress_bar.pack(pady=10)

        status_label = tk.Label(progress_window, text="Starting...",
                               font=("Arial", 10))
        status_label.pack(pady=10)

        progress_window.update()

        try:
            # OPTIMIZED: Work directly with numpy array
            img_array = np.array(self.palette_image, dtype=np.uint8)
            non_white_mask = ~np.all(img_array == 255, axis=2)
            tolerance = self.tolerance_var.get()
            total_pixels_changed = 0

            # Process each color with progress feedback
            num_colors = len(self.selected_rgb_to_replace)
            for idx, source_color in enumerate(self.selected_rgb_to_replace):
                status_label.config(text=f"Processing color {idx+1}/{num_colors}...")
                progress_var.set((idx / num_colors) * 90)
                progress_window.update()

                # OPTIMIZED: Vectorized operation
                target_color = np.array(source_color, dtype=np.int16)
                color_diff = np.abs(img_array.astype(np.int16) - target_color)
                mask = non_white_mask & np.all(color_diff <= tolerance, axis=2)


                pixels_changed = np.sum(mask)
                total_pixels_changed += pixels_changed

                if pixels_changed > 0:
                    img_array[mask] = self.replacement_rgb

            if total_pixels_changed == 0:
                progress_window.destroy()
                messagebox.showwarning("No Match", "No pixels found! Try increasing tolerance.")
                return

            # Update progress
            status_label.config(text="Updating display...")
            progress_var.set(95)
            progress_window.update()

            # OPTIMIZED: Convert to Image efficiently
            # RGB replacement becomes the new BASE image
            self.original_palette = Image.fromarray(img_array, mode='RGB')

            # Clear edit overlay so tools work on replaced colors
            self.edit_layer = Image.new(
                'RGBA',
                self.original_palette.size,
                (0, 0, 0, 0)
            )

            # Update preview from new base
            self.update_composite_image()

            # Reset history so replacement is permanent
            self.history.clear()
            self.history_index = -1
            self.save_to_history()




            # Clear old display to free memory
            self.canvas.delete("all")

            # Update display
            self.display_canvas_image()

            # OPTIMIZED: Save to history AFTER display update
            self.save_to_history()

            # Force garbage collection to free memory
            gc.collect()

            progress_var.set(100)
            status_label.config(text="Complete!")
            progress_window.update()

            # Auto-save
            if self.auto_save_manager:
                self.auto_save_manager.save_palette(f"{self.palette_id}_RGB_replaced", 
                                                   self.palette_image, "edits")

            progress_window.destroy()

            self.info_label.config(
                text=f"✅ SUCCESS! {total_pixels_changed:,} pixels replaced → RGB{self.replacement_rgb}",fg="#4CAF50")

            self.selected_rgb_to_replace = None
            self.replacement_rgb = None
            self.update_status_bar()

        except Exception as e:
            progress_window.destroy()
            messagebox.showerror("Error", f"RGB replacement failed:\n{str(e)}")
            print(f"RGB replacement error: {e}")

    def select_tool(self, tool):
        self.current_tool = tool
        self.update_status_bar()

    def choose_color(self, event=None):
        self.window.lift()
        color = colorchooser.askcolor(
            initialcolor=self.draw_color,
            parent=self.window
        )
        if color[0]:
            self.draw_color = tuple(int(c) for c in color[0])
            self.color_display.config(bg=color[1])
        self.window.after(100, self.refocus_editor_window)

    def set_preset_color(self, color_hex):
        color_hex = color_hex.lstrip('#')
        self.draw_color = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
        self.color_display.config(bg=f"#{color_hex}")

    def undo(self):
        if self.history_index > 0:
            self.history_index -= 1
            self.palette_image = self.history[self.history_index].copy()
            self.display_canvas_image()
            self.update_status_bar()
            gc.collect()

    def redo(self):
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            self.palette_image = self.history[self.history_index].copy()
            self.display_canvas_image()
            self.update_status_bar()
            gc.collect()

    def zoom_in(self):
        self.zoom_level = min(5.0, self.zoom_level + 0.25)
        self.display_canvas_image()
        self.update_status_bar()

    def zoom_out(self):
        self.zoom_level = max(0.25, self.zoom_level - 0.25)
        self.display_canvas_image()
        self.update_status_bar()

    def zoom_reset(self):
        self.zoom_level = 1.0
        self.display_canvas_image()
        self.update_status_bar()

    def on_mousewheel_zoom(self, event):
        if event.num == 4 or event.delta > 0:
            self.zoom_in()
        elif event.num == 5 or event.delta < 0:
            self.zoom_out()

    def update_status_bar(self):
        self.status_bar.config(text=f"Tool: {self.current_tool.capitalize()}")
        self.zoom_label.config(text=f"{int(self.zoom_level * 100)}%")
        self.history_label.config(text=f"{self.history_index + 1}/{len(self.history)}")

    def update_composite_image(self):
        base = self.original_palette.convert('RGBA')
        composite = Image.alpha_composite(base, self.edit_layer)
        self.palette_image = composite.convert('RGB')

    def display_canvas_image(self):
        """OPTIMIZED: Memory-efficient canvas update"""
        display_img = self.palette_image.copy()
        new_size = (int(display_img.width * self.zoom_level),
                   int(display_img.height * self.zoom_level))
        display_img = display_img.resize(new_size, Image.Resampling.LANCZOS)

        self.display_image = display_img

        # OPTIMIZED: Clear old image reference before creating new
        if hasattr(self, 'photo_image'):
            del self.photo_image

        self.photo_image = ImageTk.PhotoImage(display_img)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
        self.canvas.config(scrollregion=self.canvas.bbox(tk.ALL))

    def get_canvas_coords(self, x, y):
        img_x = int(x / self.zoom_level)
        img_y = int(y / self.zoom_level)
        img_x = max(0, min(self.palette_image.width - 1, img_x))
        img_y = max(0, min(self.palette_image.height - 1, img_y))
        return img_x, img_y

    def on_mouse_down(self, event):
        self.drawing = True
        img_x, img_y = self.get_canvas_coords(event.x, event.y)

        if self.current_tool == "fill":
            self.fill_enclosed_area(img_x, img_y)
        elif self.current_tool in ["line", "dotted_line", "circle", "filled_circle", 
                                "rectangle", "filled_rectangle", "triangle", "filled_triangle"]:
            self.temp_line_start = (img_x, img_y)
        else:
            self.last_x = img_x
            self.last_y = img_y

    def on_mouse_drag(self, event):
        # Always update cursor
        self.draw_cursor(event.x, event.y)

        if not self.drawing:
            return

        img_x, img_y = self.get_canvas_coords(event.x, event.y)

        if self.current_tool in ["pencil", "brush", "eraser"]:
            if self.last_x is not None and self.last_y is not None:
                self.draw_line_on_layer(self.last_x, self.last_y, img_x, img_y)
                self.last_x = img_x
                self.last_y = img_y


    def on_mouse_up(self, event):
        self.canvas.delete("cursor")
        
        if not self.drawing:
            return
            
        self.drawing = False
        
        img_x, img_y = self.get_canvas_coords(event.x, event.y)
        
        # Handle shape tools
        if self.temp_line_start and self.current_tool in ["line", "dotted_line", "circle", "filled_circle", 
                                                        "rectangle", "filled_rectangle", "triangle", "filled_triangle"]:
            x1, y1 = self.temp_line_start
            
            if self.current_tool == "line":
                self.draw_shape_line(x1, y1, img_x, img_y)
            elif self.current_tool == "dotted_line":
                self.draw_dotted_line(x1, y1, img_x, img_y)
            elif self.current_tool == "circle":
                self.draw_circle(x1, y1, img_x, img_y, filled=False)
            elif self.current_tool == "filled_circle":
                self.draw_circle(x1, y1, img_x, img_y, filled=True)
            elif self.current_tool == "rectangle":
                self.draw_rect(x1, y1, img_x, img_y, filled=False)
            elif self.current_tool == "filled_rectangle":
                self.draw_rect(x1, y1, img_x, img_y, filled=True)
            elif self.current_tool == "triangle":
                self.draw_triangle(x1, y1, img_x, img_y, filled=False)
            elif self.current_tool == "filled_triangle":
                self.draw_triangle(x1, y1, img_x, img_y, filled=True)
                
            self.temp_line_start = None
        
        self.save_to_history()



    def draw_line_on_layer(self, x1, y1, x2, y2):
        size = self.tool_size.get()

        if self.current_tool == "eraser":
            # ===== HARD ERASER (DESTROYS ORIGINAL IMAGE) =====
            base_draw = ImageDraw.Draw(self.original_palette)
            base_draw.line(
                [(x1, y1), (x2, y2)],
                fill=(255, 255, 255),  # erase to white
                width=size
            )

        else:
            # Pencil / Line tools draw on edit layer
            draw = ImageDraw.Draw(self.edit_layer)
            draw.line(
                [(x1, y1), (x2, y2)],
                fill=self.draw_color + (255,),
                width=size
            )

        # Merge layers and update
        self.update_composite_image()
        self.display_canvas_image()


    def fill_enclosed_area(self, x, y):
        """Fill area - applies to BASE image, not edit layer"""
        # Work on the COMPOSITE image (base + edits merged)
        img_array = np.array(self.palette_image)
        h, w = img_array.shape[:2]
        
        if x < 0 or x >= w or y < 0 or y >= h:
            return
        
        target_color = tuple(img_array[y, x, :3])
        fill_color = self.draw_color
        
        if target_color == fill_color:
            return
        
        # Don't fill pure white background
        if np.all(np.array(target_color) > 250):
            return
        
        visited = np.zeros((h, w), dtype=bool)
        stack = [(x, y)]
        tolerance = 30
        pixels_filled = 0
        
        while stack:
            cx, cy = stack.pop()
            if cx < 0 or cx >= w or cy < 0 or cy >= h:
                continue
            if visited[cy, cx]:
                continue
            
            current_color = img_array[cy, cx, :3]
            color_diff = np.abs(current_color.astype(int) - np.array(target_color))
            
            if not np.all(color_diff <= tolerance):
                continue
            
            visited[cy, cx] = True
            img_array[cy, cx, :3] = fill_color
            pixels_filled += 1
            
            stack.extend([(cx+1, cy), (cx-1, cy), (cx, cy+1), (cx, cy-1)])
        
        if pixels_filled > 0:
            # CRITICAL FIX: Update BOTH base and composite
            filled_image = Image.fromarray(img_array)
            
            # Method 1: Merge fill into base layer (makes it permanent)
            self.original_palette = filled_image.convert('RGB')
            
            # Clear edit layer since we merged everything
            self.edit_layer = Image.new('RGBA', self.original_palette.size, (0, 0, 0, 0))
            
            # Update composite
            self.update_composite_image()
            self.display_canvas_image()
            self.save_to_history()

    def save_to_history(self):
        """OPTIMIZED: Memory-efficient history management"""
        # Remove future history if we're not at the end
        self.history = self.history[:self.history_index + 1]

        # Add new state
        self.history.append(self.palette_image.copy())

        # OPTIMIZED: Keep only last max_history items
        if len(self.history) > self.max_history:
            self.history.pop(0)
        else:
            self.history_index += 1

        self.update_status_bar()

        # Force garbage collection
        gc.collect()
    
    def draw_shape_line(self, x1, y1, x2, y2):
        """Draw straight line"""
        draw = ImageDraw.Draw(self.edit_layer)
        draw.line([(x1, y1), (x2, y2)], fill=self.draw_color + (255,), width=self.tool_size.get())
        self.update_composite_image()
        self.display_canvas_image()

    def draw_dotted_line(self, x1, y1, x2, y2):
        """Draw dotted line"""
        draw = ImageDraw.Draw(self.edit_layer)
        
        # Calculate distance and number of dots
        distance = ((x2 - x1)**2 + (y2 - y1)**2)**0.5
        num_dots = int(distance / 10)  # dot every 10 pixels
        
        if num_dots < 2:
            num_dots = 2
        
        for i in range(0, num_dots + 1, 2):  # Skip every other dot
            t = i / num_dots
            x = int(x1 + t * (x2 - x1))
            y = int(y1 + t * (y2 - y1))
            
            size = self.tool_size.get()
            draw.ellipse([x - size//2, y - size//2, x + size//2, y + size//2], 
                        fill=self.draw_color + (255,))
        
        self.update_composite_image()
        self.display_canvas_image()

    def draw_circle(self, x1, y1, x2, y2, filled=False):
        """Draw circle from center to edge"""
        draw = ImageDraw.Draw(self.edit_layer)
        
        radius = int(((x2 - x1)**2 + (y2 - y1)**2)**0.5)
        bbox = [x1 - radius, y1 - radius, x1 + radius, y1 + radius]
        
        if filled:
            draw.ellipse(bbox, fill=self.draw_color + (255,))
        else:
            draw.ellipse(bbox, outline=self.draw_color + (255,), width=self.tool_size.get())
        
        self.update_composite_image()
        self.display_canvas_image()

    def draw_rect(self, x1, y1, x2, y2, filled=False):
        """Draw rectangle"""
        draw = ImageDraw.Draw(self.edit_layer)
        
        if filled:
            draw.rectangle([x1, y1, x2, y2], fill=self.draw_color + (255,))
        else:
            draw.rectangle([x1, y1, x2, y2], outline=self.draw_color + (255,), width=self.tool_size.get())
        
        self.update_composite_image()
        self.display_canvas_image()

    def draw_triangle(self, x1, y1, x2, y2, filled=False):
        """Draw triangle"""
        draw = ImageDraw.Draw(self.edit_layer)
        
        # Calculate third point
        x3 = x1 - (x2 - x1)
        y3 = y2
        
        points = [(x1, y1), (x2, y2), (x3, y3)]
        
        if filled:
            draw.polygon(points, fill=self.draw_color + (255,))
        else:
            draw.polygon(points, outline=self.draw_color + (255,), width=self.tool_size.get())
        
        self.update_composite_image()
        self.display_canvas_image()

    def save_changes(self):
        self.callback(self.palette_id, self.palette_image)

        if self.auto_save_manager:
            self.auto_save_manager.save_palette(f"{self.palette_id}_final", 
                                            self.palette_image, "palettes")

        # Show success message WITHOUT closing window or losing focus
        # Create custom message box that doesn't steal focus
        msg_label = tk.Label(self.window, text="✅ Changes Saved!", 
                            bg="#4CAF50", fg="white",
                            font=("Arial", 12, "bold"), 
                            padx=20, pady=10)
        msg_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        
        # Auto-hide after 1.5 seconds
        self.window.after(1500, msg_label.destroy)
        
        # Keep focus on this window
        self.window.focus_force()
        
    def draw_cursor(self, canvas_x, canvas_y):

        self.canvas.delete("cursor")

        r = self.cursor_radius
        self.canvas.create_oval(
            canvas_x - r, canvas_y - r,
            canvas_x + r, canvas_y + r,
            outline="#00FF00",
            width=2,
            tags="cursor"
        )

class BoundaryEditor:
    """Simplified editor for boundary images with drawing tools"""
    def __init__(self, parent, boundary_image, boundary_id, callback, auto_save_manager=None):
        self.window = tk.Toplevel(parent)
        self.window.title(f"Edit {boundary_id}")
        self.window.geometry("1200x800")
        self.window.minsize(900, 600)
        self.window.resizable(True, True)
        self.window.configure(bg="#2b2b2b")
        self.window.configure(bg=COLOR_SCHEME['window_bg'])
        self.window.transient(parent)
        self.window.focus_force()
        self.window.bind("<Configure>", self.on_window_resize)
        if hasattr(BoundaryEditor, 'saved_geometry'):
            self.window.geometry(BoundaryEditor.saved_geometry)

        # Keyboard shortcuts
        self.window.bind("<Control-z>", lambda e: self.undo())
        self.window.bind("<Control-y>", lambda e: self.redo())
        self.window.bind("<Control-s>", lambda e: self.save_changes())
        self.window.bind("<Command-z>", lambda e: self.undo())
        self.window.bind("<Command-y>", lambda e: self.redo())
        self.window.bind("<Command-s>", lambda e: self.save_changes())

        self.boundary_image = boundary_image.copy()
        self.boundary_id = boundary_id
        self.callback = callback
        self.auto_save_manager = auto_save_manager

        self.drawing = False
        self.last_x = None
        self.last_y = None
        self.current_tool = "brush"
        self.draw_color = (0, 0, 0)  # Black for drawing
        self.line_width = tk.IntVar(value=2)
        self.zoom_level = 1.0

        self.history = [self.boundary_image.copy()]
        self.history_index = 0
        self.max_history = 20

        self.temp_shape_start = None

        self.setup_ui()
        self.display_canvas_image()

    def refocus_editor_window(self):
        """Force focus back to editor after dialogs"""
        self.window.lift()
        self.window.focus_force()
        self.canvas.focus_set()

    def setup_ui(self):
        # Professional toolbar
        toolbar = tk.Frame(self.window, bg=COLOR_SCHEME['panel_bg'], relief=tk.FLAT, bd=0)
        toolbar.pack(fill=tk.X, pady=(0, 10))

        # Add bottom border
        tk.Frame(toolbar, bg=COLOR_SCHEME['border'], height=1).pack(side=tk.BOTTOM, fill=tk.X)

        # Toolbar content container
        toolbar_content = tk.Frame(toolbar, bg=COLOR_SCHEME['panel_bg'])
        toolbar_content.pack(fill=tk.BOTH, padx=10, pady=8)

        tk.Label(toolbar_content, text="Tools:", bg=COLOR_SCHEME['panel_bg'], 
                fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 10, "bold")).pack(side=tk.LEFT, padx=10)

        # Tools
        tools = [
            ("🖌️  Brush", "brush"),
            ("📏  Line", "line"),
            ("⭕  Circle", "circle"),
            ("▭  Rectangle", "rectangle"),
            ("🧹  Eraser", "eraser")
        ]

        for text, tool in tools:
            btn = tk.Button(toolbar_content, text=text, 
                        command=lambda t=tool: self.select_tool(t),
                        bg=COLOR_SCHEME['panel_bg'], 
                        fg=COLOR_SCHEME['text_dark'], 
                        font=("Segoe UI", 9), 
                        relief=tk.FLAT, bd=1,
                        padx=12, pady=6, cursor="hand2",
                        highlightthickness=1, 
                        highlightbackground=COLOR_SCHEME['border'],
                        activebackground=COLOR_SCHEME['toolbar_bg'])
            btn.pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # Line width control
        ttk.Separator(toolbar_content, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        width_frame = tk.Frame(toolbar_content, bg=COLOR_SCHEME['panel_bg'])
        width_frame.pack(side=tk.LEFT, padx=10)

        tk.Label(width_frame, text="Width:", bg=COLOR_SCHEME['panel_bg'], 
                fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=5)

        tk.Scale(width_frame, from_=1, to=20, orient=tk.HORIZONTAL,
                variable=self.line_width, bg=COLOR_SCHEME['panel_bg'], 
                fg=COLOR_SCHEME['text_dark'],
                length=120, highlightthickness=0, 
                troughcolor=COLOR_SCHEME['toolbar_bg']).pack(side=tk.LEFT)

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # Color picker
        ttk.Separator(toolbar_content, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        color_frame = tk.Frame(toolbar_content, bg=COLOR_SCHEME['panel_bg'])
        color_frame.pack(side=tk.LEFT, padx=5)

        tk.Label(color_frame, text="Color:", bg=COLOR_SCHEME['panel_bg'], 
                fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=5)

        self.color_display = tk.Canvas(color_frame, width=30, height=25, bg="#000000", relief=tk.FLAT, bd=1, cursor="hand2", highlightthickness=1, highlightbackground=COLOR_SCHEME['border'])
        self.color_display.pack(side=tk.LEFT)
        self.color_display.bind("<Button-1>", self.choose_color)

        # Preset colors
        preset_colors = [("#000000", "Black")]

        for color_hex, name in preset_colors:
            preset_btn = tk.Button(color_frame, bg=color_hex, width=2, height=1,
                                relief=tk.FLAT, bd=1, cursor="hand2",
                                highlightthickness=1,
                                highlightbackground=COLOR_SCHEME['border'],
                                command=lambda c=color_hex: self.set_preset_color(c))
            preset_btn.pack(side=tk.LEFT, padx=2)

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # DROPDOWN: Edit Options
        ttk.Separator(toolbar_content, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        edit_menu_btn = tk.Menubutton(toolbar_content, text="⚙️  Edit Options  ▼", bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], font=("Segoe UI", 9),relief=tk.FLAT, bd=1, padx=12, pady=6, cursor="hand2", highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],activebackground=COLOR_SCHEME['toolbar_bg'])
        edit_menu_btn.pack(side=tk.LEFT, padx=5)

        edit_menu = tk.Menu(edit_menu_btn, tearoff=0, bg="#f0f0f0", font=("Arial", 9))
        edit_menu_btn.config(menu=edit_menu)

        # Add thickness adjustment option
        edit_menu.add_command(label="📏 Adjust Boundary Thickness", 
                            command=self.adjust_boundary_thickness)
        edit_menu.add_separator()
        edit_menu.add_command(label="🔄 Rotate 90° CW", command=self.rotate_cw)
        edit_menu.add_command(label="🔃 Rotate 90° CCW", command=self.rotate_ccw)
        edit_menu.add_command(label="↔️ Flip Horizontal", command=self.flip_horizontal)
        edit_menu.add_command(label="↕️ Flip Vertical", command=self.flip_vertical)

        ttk.Separator(toolbar, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)

        # Cancel button (right side)
        tk.Button(toolbar_content, text="✕  Cancel", command=self.window.destroy,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9),
                relief=tk.FLAT, bd=1, padx=15, pady=6, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']).pack(side=tk.RIGHT, padx=5)

        # Canvas
        canvas_frame = tk.Frame(self.window, bg=COLOR_SCHEME['canvas_bg'], relief=tk.FLAT, bd=1, highlightthickness=1, highlightbackground=COLOR_SCHEME['border'])
        canvas_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.canvas = tk.Canvas(canvas_frame, bg=COLOR_SCHEME['canvas_bg'], cursor="crosshair")
        self.canvas.pack(fill=tk.BOTH, expand=True)

        self.canvas.bind("<Button-1>", self.on_mouse_down)
        self.canvas.bind("<B1-Motion>", self.on_mouse_drag)
        self.canvas.bind("<ButtonRelease-1>", self.on_mouse_up)

        # Bottom bar
        bottom_bar = tk.Frame(self.window, bg=COLOR_SCHEME['panel_bg'], relief=tk.FLAT, bd=0)
        bottom_bar.pack(fill=tk.X, pady=(10, 0))

# Add top border
        tk.Frame(bottom_bar, bg=COLOR_SCHEME['border'], height=1).pack(side=tk.TOP, fill=tk.X)

        # LEFT: Undo/Redo
        undo_frame = tk.Frame(bottom_bar, bg=COLOR_SCHEME['panel_bg'])
        undo_frame.pack(side=tk.LEFT, padx=10, pady=8)

        tk.Label(undo_frame, text="History:", bg=COLOR_SCHEME['panel_bg'], 
                fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=5)

        tk.Button(undo_frame, text="↶  Undo", command=self.undo,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9),
                relief=tk.FLAT, bd=1, padx=10, pady=4, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']).pack(side=tk.LEFT, padx=2)

        tk.Button(undo_frame, text="↷  Redo", command=self.redo,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9),
                relief=tk.FLAT, bd=1, padx=10, pady=4, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']).pack(side=tk.LEFT, padx=2)

        self.history_label = tk.Label(undo_frame, text="1/1", 
                                    bg=COLOR_SCHEME['panel_bg'],
                                    fg=COLOR_SCHEME['text_medium'], 
                                    font=("Segoe UI", 9))
        self.history_label.pack(side=tk.LEFT, padx=5)

        # RIGHT: Zoom + Save
        right_controls = tk.Frame(bottom_bar, bg="#363636")
        right_controls.pack(side=tk.RIGHT, padx=10, pady=5)

        # Zoom controls
        zoom_frame = tk.Frame(right_controls, bg=COLOR_SCHEME['panel_bg'])
        zoom_frame.pack(side=tk.LEFT, padx=10)

        tk.Label(zoom_frame, text="Zoom:", bg=COLOR_SCHEME['panel_bg'], 
                fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9)).pack(side=tk.LEFT, padx=5)

        tk.Button(zoom_frame, text="🔍+", command=self.zoom_in,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9),
                relief=tk.FLAT, bd=1, padx=8, pady=4, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']).pack(side=tk.LEFT, padx=2)

        tk.Button(zoom_frame, text="🔍-", command=self.zoom_out,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9),
                relief=tk.FLAT, bd=1, padx=8, pady=4, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']).pack(side=tk.LEFT, padx=2)

        tk.Button(zoom_frame, text="1:1", command=self.zoom_reset, 
                  bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], 
                  font=("Segoe UI", 9),
                  relief=tk.FLAT, bd=1, padx=8, pady=4, cursor="hand2",
                  highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                  activebackground=COLOR_SCHEME['toolbar_bg']).pack(side=tk.LEFT, padx=2)

        self.zoom_label = tk.Label(zoom_frame, text="100%", 
                                   bg=COLOR_SCHEME['panel_bg'],
                                   fg=COLOR_SCHEME['text_medium'], 
                                   font=("Segoe UI", 9))
        self.zoom_label.pack(side=tk.LEFT, padx=5)

        # Save buttons
        save_frame = tk.Frame(right_controls, bg="#363636")
        save_frame.pack(side=tk.LEFT, padx=10)

        tk.Button(save_frame, text="✓  Save Changes", command=self.save_changes,
                bg=COLOR_SCHEME['primary'], fg=COLOR_SCHEME['text_white'], 
                font=("Segoe UI", 9),
                relief=tk.FLAT, padx=20, pady=6, cursor="hand2",
                activebackground='#005A9E').pack(side=tk.LEFT, padx=2)

        # Status
        self.status_bar = tk.Label(self.window, text="Tool: Brush", 
                                   bg=COLOR_SCHEME['toolbar_bg'], 
                                   fg=COLOR_SCHEME['text_medium'],
                                   font=("Segoe UI", 9),
                                   anchor=tk.W, padx=10, pady=4)
        self.status_bar.pack(fill=tk.X, side=tk.BOTTOM)
    
    def on_window_resize(self, event):
        if event.widget == self.window:
            BoundaryEditor.saved_geometry = self.window.geometry()

    def select_tool(self, tool):
        self.current_tool = tool
        self.status_bar.config(text=f"Tool: {tool.capitalize()}")

    def choose_color(self, event=None):
        self.window.lift()
        color = colorchooser.askcolor(
            initialcolor=self.draw_color,
            parent=self.window
        )
        if color[0]:
            self.draw_color = tuple(int(c) for c in color[0])
            self.color_display.config(bg=color[1])
        self.window.after(100, self.refocus_editor_window)

    def set_preset_color(self, color_hex):
        color_hex = color_hex.lstrip('#')
        self.draw_color = tuple(int(color_hex[i:i+2], 16) for i in (0, 2, 4))
        self.color_display.config(bg=f"#{color_hex}")

    def display_canvas_image(self):
        display_img = self.boundary_image.copy()
        new_size = (int(display_img.width * self.zoom_level),
                   int(display_img.height * self.zoom_level))
        display_img = display_img.resize(new_size, Image.Resampling.LANCZOS)

        self.display_image = display_img
        self.photo_image = ImageTk.PhotoImage(display_img)

        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.photo_image)
        self.canvas.config(scrollregion=self.canvas.bbox(tk.ALL))

    def get_canvas_coords(self, x, y):
        img_x = int(x / self.zoom_level)
        img_y = int(y / self.zoom_level)
        img_x = max(0, min(self.boundary_image.width - 1, img_x))
        img_y = max(0, min(self.boundary_image.height - 1, img_y))
        return img_x, img_y

    def on_mouse_down(self, event):
        self.drawing = True
        img_x, img_y = self.get_canvas_coords(event.x, event.y)

        if self.current_tool in ["line", "circle", "rectangle"]:
            self.temp_shape_start = (img_x, img_y)
        else:
            self.last_x = img_x
            self.last_y = img_y

    def on_mouse_drag(self, event):
        if not self.drawing:
            return

        img_x, img_y = self.get_canvas_coords(event.x, event.y)

        if self.current_tool in ["brush", "eraser"]:
            if self.last_x is not None and self.last_y is not None:
                self.draw_line(self.last_x, self.last_y, img_x, img_y)
                self.last_x = img_x
                self.last_y = img_y

    def on_mouse_up(self, event):
        if not self.drawing:
            return

        self.drawing = False
        img_x, img_y = self.get_canvas_coords(event.x, event.y)

        if self.current_tool == "line" and self.temp_shape_start:
            self.draw_line(self.temp_shape_start[0], self.temp_shape_start[1], img_x, img_y)
            self.temp_shape_start = None

        elif self.current_tool == "circle" and self.temp_shape_start:
            self.draw_circle(self.temp_shape_start[0], self.temp_shape_start[1], img_x, img_y)
            self.temp_shape_start = None

        elif self.current_tool == "rectangle" and self.temp_shape_start:
            self.draw_rectangle(self.temp_shape_start[0], self.temp_shape_start[1], img_x, img_y)
            self.temp_shape_start = None

        self.save_to_history()

    def draw_line(self, x1, y1, x2, y2):
        draw = ImageDraw.Draw(self.boundary_image)
        color = (255, 255, 255) if self.current_tool == "eraser" else self.draw_color
        draw.line([(x1, y1), (x2, y2)], fill=color, width=self.line_width.get())
        self.display_canvas_image()

    def draw_circle(self, x1, y1, x2, y2):
        draw = ImageDraw.Draw(self.boundary_image)
        radius = int(((x2 - x1)**2 + (y2 - y1)**2)**0.5)
        bbox = [x1 - radius, y1 - radius, x1 + radius, y1 + radius]
        draw.ellipse(bbox, outline=self.draw_color, width=self.line_width.get())
        self.display_canvas_image()

    def draw_rectangle(self, x1, y1, x2, y2):
        draw = ImageDraw.Draw(self.boundary_image)
        draw.rectangle([x1, y1, x2, y2], outline=self.draw_color, width=self.line_width.get())
        self.display_canvas_image()

    def undo(self):
        if self.history_index > 0:
            self.history_index -= 1
            self.boundary_image = self.history[self.history_index].copy()
            self.display_canvas_image()
            self.update_history_label()

    def redo(self):
        if self.history_index < len(self.history) - 1:
            self.history_index += 1
            self.boundary_image = self.history[self.history_index].copy()
            self.display_canvas_image()
            self.update_history_label()

    def save_to_history(self):
        self.history = self.history[:self.history_index + 1]
        self.history.append(self.boundary_image.copy())
        if len(self.history) > self.max_history:
            self.history.pop(0)
        else:
            self.history_index += 1
        self.update_history_label()

    def update_history_label(self):
        self.history_label.config(text=f"{self.history_index + 1}/{len(self.history)}")

    def adjust_boundary_thickness(self):
        """Open dialog with live preview slider to adjust boundary thickness"""
        dialog = tk.Toplevel(self.window)
        dialog.title("Adjust Boundary Thickness")
        dialog.geometry("450x300")
        dialog.configure(bg="#2b2b2b")
        dialog.transient(self.window)
        dialog.grab_set()

        # Store original for preview
        self.original_for_preview = self.boundary_image.copy()

        tk.Label(dialog, text="🔍 Boundary Thickness Adjustment", 
                bg="#2b2b2b", fg="#FFD700",
                font=("Arial", 13, "bold")).pack(pady=15)

        info_label = tk.Label(dialog, 
                            text="Make extracted boundaries (black lines) thicker or thinner\nMove slider to see live preview",
                            bg="#2b2b2b", fg="white",
                            font=("Arial", 9), justify=tk.CENTER)
        info_label.pack(pady=5)

        # Slider frame
        slider_frame = tk.Frame(dialog, bg="#2b2b2b")
        slider_frame.pack(pady=20, padx=30, fill=tk.X)

        tk.Label(slider_frame, text="Boundary Thickness:", bg="#2b2b2b", fg="white",
                font=("Arial", 11, "bold")).pack(anchor=tk.W, pady=5)

        thickness_var = tk.IntVar(value=1)

        thickness_slider = tk.Scale(
            slider_frame,
            from_=1,
            to=15,
            orient=tk.HORIZONTAL,
            variable=thickness_var,
            bg="#2b2b2b",
            fg="white",
            font=("Arial", 10, "bold"),
            length=350,
            highlightthickness=0,
            command=lambda v: self.preview_boundary_thickness(int(v))
        )
        thickness_slider.pack(fill=tk.X, pady=5)

        value_label = tk.Label(slider_frame, text=f"📏 Current: {thickness_var.get()}px",
                            bg="#2b2b2b", fg="#00E676",
                            font=("Arial", 10, "bold"))
        value_label.pack(pady=8)

        def update_label(*args):
            value_label.config(text=f"📏 Current: {thickness_var.get()}px")

        thickness_var.trace_add("write", update_label)

        # Buttons
        btn_frame = tk.Frame(dialog, bg="#2b2b2b")
        btn_frame.pack(pady=20)

        def apply_and_close():
            thickness = thickness_var.get()
            self.apply_boundary_thickness(thickness)
            self.save_to_history()
            dialog.destroy()

        def cancel_and_close():
            # Restore original image
            self.boundary_image = self.original_for_preview.copy()
            self.display_canvas_image()
            dialog.destroy()

        tk.Button(btn_frame, text="✅ Apply Changes", command=apply_and_close,
                bg="#4CAF50", fg="white", font=("Arial", 11, "bold"),
                padx=25, pady=8).pack(side=tk.LEFT, padx=5)

        tk.Button(btn_frame, text="❌ Cancel", command=cancel_and_close,
                bg="#F44336", fg="white", font=("Arial", 11, "bold"),
                padx=25, pady=8).pack(side=tk.LEFT, padx=5)

    def preview_boundary_thickness(self, thickness):
        """Live preview of thickness adjustment"""
        img_array = np.array(self.original_for_preview)
        
        # Find black/dark pixels (boundaries)
        # Anything darker than 200 is considered a boundary
        boundary_mask = np.any(img_array < 200, axis=2)
        
        if not np.any(boundary_mask):
            return
        
        # Create white background
        result = np.ones_like(img_array) * 255
        
        # Thicken the boundaries
        if thickness > 1:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
            thick_mask = cv2.dilate(boundary_mask.astype(np.uint8), kernel, iterations=1)
        else:
            thick_mask = boundary_mask.astype(np.uint8)
        
        # Apply black to boundaries
        result[thick_mask > 0] = [0, 0, 0]
        
        # Update display
        self.boundary_image = Image.fromarray(result)
        self.display_canvas_image()

    def apply_boundary_thickness(self, thickness):
        """Apply thickness adjustment to boundaries"""
        img_array = np.array(self.boundary_image)
        
        boundary_mask = ~np.all(img_array > 250, axis=2)
        
        if not np.any(boundary_mask):
            # Show in status bar instead of popup
            self.status_bar.config(text="⚠️ No boundaries detected to adjust", fg="#FF9800")
            return
        
        result = np.ones_like(img_array) * 255
        
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness))
        thick_mask = cv2.dilate(boundary_mask.astype(np.uint8), kernel, iterations=1)
        
        result[thick_mask > 0] = [0, 0, 0]
        
        self.boundary_image = Image.fromarray(result)
        self.display_canvas_image()
        self.save_to_history()
        
        # Show success in status bar, NOT popup messagebox
        self.status_bar.config(text=f"✅ Boundary thickness adjusted to {thickness}px", fg="#4CAF50")
        
    def rotate_cw(self):
        self.boundary_image = self.boundary_image.rotate(-90, expand=True)
        self.display_canvas_image()
        self.save_to_history()

    def rotate_ccw(self):
        self.boundary_image = self.boundary_image.rotate(90, expand=True)
        self.display_canvas_image()
        self.save_to_history()

    def flip_horizontal(self):
        self.boundary_image = self.boundary_image.transpose(Image.FLIP_LEFT_RIGHT)
        self.display_canvas_image()
        self.save_to_history()

    def flip_vertical(self):
        self.boundary_image = self.boundary_image.transpose(Image.FLIP_TOP_BOTTOM)
        self.display_canvas_image()
        self.save_to_history()

    def zoom_in(self):
        self.zoom_level = min(5.0, self.zoom_level * 1.2)
        self.display_canvas_image()
        self.zoom_label.config(text=f"{int(self.zoom_level * 100)}%")

    def zoom_out(self):
        self.zoom_level = max(0.2, self.zoom_level / 1.2)
        self.display_canvas_image()
        self.zoom_label.config(text=f"{int(self.zoom_level * 100)}%")

    def zoom_reset(self):
        self.zoom_level = 1.0
        self.display_canvas_image()
        self.zoom_label.config(text="100%")

    def save_to_file(self):
        from datetime import datetime
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"{self.boundary_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )
        if save_path:
            self.boundary_image.save(save_path)
            messagebox.showinfo("Success", f"Saved to:\n{save_path}")

    def save_changes(self):
        self.callback(self.boundary_id, self.boundary_image)
        if self.auto_save_manager:
            self.auto_save_manager.save_palette(f"{self.boundary_id}_edited", 
                                            self.boundary_image, "boundaries")
        
        # Show in-window message
        msg_label = tk.Label(self.window, text="✅ Changes Saved!", 
                            bg="#4CAF50", fg="white",
                            font=("Arial", 12, "bold"), 
                            padx=20, pady=10)
        msg_label.place(relx=0.5, rely=0.5, anchor=tk.CENTER)
        self.window.after(1500, msg_label.destroy)
        self.window.focus_force()
        
    def zoom_in(self):
        self.zoom_level = min(5.0, self.zoom_level * 1.2)
        self.display_canvas_image()
        self.zoom_label.config(text=f"{int(self.zoom_level * 100)}%")

    def zoom_out(self):
        self.zoom_level = max(0.2, self.zoom_level / 1.2)
        self.display_canvas_image()
        self.zoom_label.config(text=f"{int(self.zoom_level * 100)}%")

    def zoom_reset(self):
        self.zoom_level = 1.0
        self.display_canvas_image()
        self.zoom_label.config(text="100%")

    def save_to_file(self):
        from datetime import datetime
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"{self.boundary_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )
        if save_path:
            self.boundary_image.save(save_path)
            messagebox.showinfo("Success", f"Saved to:\n{save_path}")

    

class LeafAnalysisTool:
    def __init__(self, root):
        self.root = root
        self.root.title("RED")
        self.root.geometry("1600x900")
        self.root.configure(bg=COLOR_SCHEME['window_bg'])

        self.auto_save_manager = AutoSaveManager()

        self.original_image = None
        self.cv_image = None
        self.zoom_level = 1.0
        self.selected_point = None
        self.selected_rgb = None

        self.pan_mode = False
        self.pan_start_x = 0
        self.pan_start_y = 0

        self.palettes_tab2 = {}
        self.palette_counter_tab2 = 0

        self.palettes_tab2 = {}
        self.palette_counter_tab2 = 0
        self.current_palette_id_tab2 = None
        self.threshold_tab2 = 30
        self.color_separation_expanded = False
        self.selected_palettes = set()

        self.boundary_tool = None
        self.boundary_canvas = None
        self.boundary_photo = None

        self.setup_ui()

    def setup_ui(self):
        # Professional top menu bar
        menu_bar = tk.Frame(self.root, bg=COLOR_SCHEME['panel_bg'], 
                        relief=tk.FLAT, bd=0, height=45)
        menu_bar.pack(fill=tk.X, side=tk.TOP)

        # Add subtle bottom border
        border = tk.Frame(menu_bar, bg=COLOR_SCHEME['border'], height=1)
        border.pack(side=tk.BOTTOM, fill=tk.X)

        # Button container
        btn_container = tk.Frame(menu_bar, bg=COLOR_SCHEME['panel_bg'])
        btn_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        # Professional buttons with icons (text-based)
        tk.Button(btn_container, text="📁  Setup Auto-Save",
                command=self.setup_auto_save,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9), relief=tk.FLAT, bd=1,
                padx=15, pady=6, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(btn_container, text="🔄  Change Folder",
                command=self.change_save_folder,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9), relief=tk.FLAT, bd=1,
                padx=15, pady=6, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']
        ).pack(side=tk.LEFT, padx=3)

        tk.Button(btn_container, text="📂  Open Folder",
                command=self.open_save_folder,
                bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'],
                font=("Segoe UI", 9), relief=tk.FLAT, bd=1,
                padx=15, pady=6, cursor="hand2",
                highlightthickness=1, highlightbackground=COLOR_SCHEME['border'],
                activebackground=COLOR_SCHEME['toolbar_bg']
        ).pack(side=tk.LEFT, padx=3)

        # Status label (right side)
        self.auto_save_status_label = tk.Label(btn_container, 
                                            text=self.auto_save_manager.get_status(),
                                            bg=COLOR_SCHEME['panel_bg'], 
                                            fg=COLOR_SCHEME['text_medium'],
                                            font=("Segoe UI", 9))
        self.auto_save_status_label.pack(side=tk.RIGHT, padx=10)
        menu_bar.pack(fill=tk.X, side=tk.TOP)

        main_container = tk.Frame(self.root, bg="#2b2b2b")
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.left_panel = tk.Frame(main_container, bg=COLOR_SCHEME['panel_bg'], 
                          relief=tk.FLAT, bd=1, width=500,
                          highlightthickness=1, highlightbackground=COLOR_SCHEME['border'])
        self.left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=False, padx=5)
        self.left_panel.pack_propagate(False)

        self.setup_shared_left_panel()

        right_container = tk.Frame(main_container, bg="#2b2b2b")
        right_container.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=5)

        self.notebook = ttk.Notebook(right_container)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        style = ttk.Style()
        style.theme_use('clam')  # Use clean theme
        style.configure('TNotebook', background=COLOR_SCHEME['window_bg'], borderwidth=0)
        style.configure('TNotebook.Tab', 
                    background=COLOR_SCHEME['toolbar_bg'],
                    foreground=COLOR_SCHEME['text_dark'],
                    padding=[20, 10], 
                    font=('Segoe UI', 10),
                    borderwidth=0)
        style.map('TNotebook.Tab',
                background=[('selected', COLOR_SCHEME['panel_bg'])],
                foreground=[('selected', COLOR_SCHEME['primary'])],
                expand=[('selected', [1, 1, 1, 0])])

        self.tab1 = tk.Frame(self.notebook, bg="#363636")
        self.tab2 = tk.Frame(self.notebook, bg="#363636")

        self.notebook.add(self.tab2, text="🔍 Boundary Detection")
        self.notebook.add(self.tab1, text="🎨 Color Separation")


        self.setup_tab1_boundary_detection()
        self.setup_tab2_color_separation()

    def setup_auto_save(self):
        if self.auto_save_manager.setup_save_folder(self.root):
            self.auto_save_status_label.config(text=self.auto_save_manager.get_status())

    def change_save_folder(self):
        if self.auto_save_manager.change_save_folder(self.root):
            self.auto_save_status_label.config(text=self.auto_save_manager.get_status())

    def open_save_folder(self):
        if self.auto_save_manager.save_folder and os.path.exists(self.auto_save_manager.save_folder):
            if os.name == 'nt':
                os.startfile(self.auto_save_manager.save_folder)
            elif os.name == 'posix':
                os.system(f'open "{self.auto_save_manager.save_folder}"' if os.uname().sysname == 'Darwin' 
                         else f'xdg-open "{self.auto_save_manager.save_folder}"')
        else:
            messagebox.showwarning("No Folder", "Please setup auto-save folder first!")

    def setup_shared_left_panel(self):
        tk.Label(self.left_panel, text="Original Image", 
        bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'],
        font=("Segoe UI", 11, "bold")).pack(pady=10)

        # BIGGER canvas frame - fill available space
        canvas_frame = tk.Frame(self.left_panel, bg="#363636")
        canvas_frame.pack(padx=10, pady=5, fill=tk.BOTH, expand=True)

        # ADD SCROLLBARS for panning
        v_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL)
        h_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL)

        # BIGGER canvas - no fixed size, fill container
        self.canvas = tk.Canvas(canvas_frame, bg="#1e1e1e",
                            yscrollcommand=v_scrollbar.set,
                            xscrollcommand=h_scrollbar.set)
        
        v_scrollbar.config(command=self.canvas.yview)
        h_scrollbar.config(command=self.canvas.xview)

        # Grid layout
        self.canvas.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")

        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        self.canvas.bind("<Button-1>", self.on_canvas_press)
        self.canvas.bind("<B1-Motion>", self.on_canvas_motion)
        self.canvas.bind("<ButtonRelease-1>", self.on_canvas_release)

        # Mouse wheel zoom
        self.canvas.bind("<MouseWheel>", self.on_canvas_mousewheel)
        self.canvas.bind("<Button-4>", self.on_canvas_mousewheel)
        self.canvas.bind("<Button-5>", self.on_canvas_mousewheel)

        # Zoom controls
        zoom_frame = tk.Frame(self.left_panel, bg="#363636")
        zoom_frame.pack(pady=5)

        # Hand tool button
        self.hand_btn = tk.Button(zoom_frame, text="✋ Hand Tool", 
                                command=self.toggle_hand_tool,
                                bg="#607D8B", fg="Black", font=("Arial", 9, "bold"),
                                padx=8, pady=4, relief=tk.RAISED)
        self.hand_btn.pack(side=tk.LEFT, padx=2)

        tk.Button(zoom_frame, text="🔍+", command=self.zoom_in_btn,
                bg="#009688", fg="Black", font=("Arial", 9, "bold"),
                padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(zoom_frame, text="🔍-", command=self.zoom_out_btn,
                bg="#009688", fg="Black", font=("Arial", 9, "bold"),
                padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(zoom_frame, text="1:1", command=self.zoom_reset_btn,
                bg="#009688", fg="Black", font=("Arial", 9, "bold"),
                padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        self.zoom_label = tk.Label(self.left_panel, text="Zoom: 100%", bg=COLOR_SCHEME['panel_bg'],fg=COLOR_SCHEME['text_medium'], font=("Segoe UI", 9))
                        
        self.zoom_label.pack(pady=2)

        button_frame = tk.Frame(self.left_panel, bg="#363636")
        button_frame.pack(pady=10)

        tk.Button(button_frame, text="📷  Scan", command=self.scan_leaf,
                bg=COLOR_SCHEME['primary'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9), relief=tk.FLAT,
                padx=20, pady=8, cursor="hand2",
                activebackground='#005A9E').pack(side=tk.LEFT, padx=5)

        tk.Button(button_frame, text="📁  Upload", command=self.upload_image,
                bg=COLOR_SCHEME['primary'], fg=COLOR_SCHEME['text_dark'], 
                font=("Segoe UI", 9), relief=tk.FLAT,
                padx=20, pady=8, cursor="hand2",
                activebackground='#005A9E').pack(side=tk.LEFT, padx=5)

        self.rgb_label = tk.Label(self.left_panel, text="RGB: Not Selected", bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_dark'], font=("Segoe UI", 10))
                                        
        self.rgb_label.pack(pady=3)

        self.point_label = tk.Label(self.left_panel, text="Point: Not Selected", bg=COLOR_SCHEME['panel_bg'], fg=COLOR_SCHEME['text_medium'], font=("Segoe UI", 9))
                                             
        self.point_label.pack(pady=2)

    def on_canvas_mousewheel(self, event):
        if self.original_image is None:
            return

        # Get mouse position BEFORE zoom
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)

        # Calculate position in original image coordinates
        old_img_x = canvas_x / self.zoom_level
        old_img_y = canvas_y / self.zoom_level

        # Zoom direction
        old_zoom = self.zoom_level
        if event.delta > 0 or event.num == 4:
            self.zoom_level *= 1.2
        else:
            self.zoom_level /= 1.2

        # Clamp
        self.zoom_level = max(0.2, min(self.zoom_level, 5.0))

        # Redraw
        self.display_image_on_canvas()

        # Calculate new position after zoom
        new_canvas_x = old_img_x * self.zoom_level
        new_canvas_y = old_img_y * self.zoom_level

        # Adjust scroll to keep mouse position centered
        canvas_width = self.canvas.winfo_width()
        canvas_height = self.canvas.winfo_height()

        scroll_x = (new_canvas_x - event.x) / (self.original_image.width * self.zoom_level)
        scroll_y = (new_canvas_y - event.y) / (self.original_image.height * self.zoom_level)

        self.canvas.xview_moveto(max(0, min(1, scroll_x)))
        self.canvas.yview_moveto(max(0, min(1, scroll_y)))

    def zoom_in_btn(self):
        if self.original_image is None:
            return
        self.zoom_level *= 1.3
        self.zoom_level = min(5.0, self.zoom_level)
        self.display_image_on_canvas()

    def zoom_out_btn(self):
        if self.original_image is None:
            return
        self.zoom_level /= 1.3
        self.zoom_level = max(0.2, self.zoom_level)
        self.display_image_on_canvas()

    def zoom_reset_btn(self):
        if self.original_image is None:
            return
        self.zoom_level = 1.0
        self.display_image_on_canvas()
        self.canvas.xview_moveto(0)
        self.canvas.yview_moveto(0)

    def start_pan(self, event):
        self.canvas.scan_mark(event.x, event.y)

    def pan_image(self, event):
        self.canvas.scan_dragto(event.x, event.y, gain=1)

    def setup_tab2_color_separation(self):
        dropdown_btn_frame = tk.Frame(self.tab1, bg="#f0f0f0")
        dropdown_btn_frame.pack(fill=tk.X, padx=10, pady=5)

        self.color_sep_toggle_btn = tk.Button(dropdown_btn_frame, 
                                              text="▶ Color Separation Controls",
                                              command=self.toggle_color_separation_controls,
                                              bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                                              anchor="w", padx=10, pady=8)
        self.color_sep_toggle_btn.pack(fill=tk.X)

        self.controls_frame = tk.Frame(self.tab1, bg="#f0f0f0")

        threshold_frame = tk.Frame(self.controls_frame, bg="#f0f0f0")
        threshold_frame.pack(pady=8, padx=10, fill=tk.X)

        tk.Label(threshold_frame, text="RGB Threshold:", bg="#f0f0f0", fg="#000000",
                font=("Arial", 10, "bold")).pack(anchor=tk.W, pady=3)

        self.threshold_var_tab2 = tk.IntVar(value=30)
        threshold_slider = ttk.Scale(threshold_frame, from_=0, to=100,
                                    variable=self.threshold_var_tab2, orient=tk.HORIZONTAL,
                                    command=self.update_threshold_tab2)
        threshold_slider.pack(fill=tk.X, pady=3)

        self.threshold_label_tab2 = tk.Label(threshold_frame, text="Value: 30", bg="#f0f0f0",
                                       fg="#000000", font=("Arial", 9, "bold"))
        self.threshold_label_tab2.pack(anchor=tk.W)

        sep_frame = tk.Frame(self.controls_frame, bg="#f0f0f0")
        sep_frame.pack(pady=8, padx=10, fill=tk.X)

        tk.Button(sep_frame, text=" Global Separation",
                 command=self.global_separation_tab2,
                 bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                 padx=10, pady=8).pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)

        tk.Button(sep_frame, text="📍 Local Separation",
                 command=self.local_separation_tab2,
                 bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                 padx=10, pady=8).pack(side=tk.LEFT, padx=3, expand=True, fill=tk.X)

        ttk.Separator(self.tab1, orient='horizontal').pack(fill=tk.X, padx=5, pady=10)

        palette_ops_header = tk.Frame(self.tab1, bg="#363636")
        palette_ops_header.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(palette_ops_header, text="Color Palettes", bg="#363636",
                fg="#00E676", font=("Arial", 13, "bold")).pack(side=tk.LEFT)

        ops_btn_frame = tk.Frame(palette_ops_header, bg="#363636")
        ops_btn_frame.pack(side=tk.RIGHT)

        tk.Button(ops_btn_frame, text=" Merge Selected",
                 command=self.merge_selected_palettes,
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(ops_btn_frame, text="Merge All",
                 command=self.merge_all_palettes,
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(ops_btn_frame, text="XOR Selected",
                 command=self.xor_selected_palettes,
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(ops_btn_frame, text="Clear All",
                 command=self.clear_all_palettes_tab2,
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=8, pady=4).pack(side=tk.LEFT, padx=2)

        palette_container = tk.Frame(self.tab1, bg="#2b2b2b")
        palette_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        palette_canvas = tk.Canvas(palette_container, bg="#2b2b2b")
        palette_scrollbar = ttk.Scrollbar(palette_container, orient="vertical",
                                         command=palette_canvas.yview)

        self.palette_frame_tab2 = tk.Frame(palette_canvas, bg="#2b2b2b")
        self.palette_frame_tab2.bind("<Configure>",
                               lambda e: palette_canvas.configure(scrollregion=palette_canvas.bbox("all")))

        palette_canvas.create_window((0, 0), window=self.palette_frame_tab2, anchor="nw")
        palette_canvas.configure(yscrollcommand=palette_scrollbar.set)

        palette_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        palette_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.palette_grid_row = 0
        self.palette_grid_col = 0

    def toggle_color_separation_controls(self):
        if self.color_separation_expanded:
            self.controls_frame.pack_forget()
            self.color_sep_toggle_btn.config(text="▶ Color Separation Controls (Click to Expand)")
            self.color_separation_expanded = False
        else:
            self.controls_frame.pack(fill=tk.X, padx=10, pady=5, after=self.color_sep_toggle_btn.master)
            self.color_sep_toggle_btn.config(text="▼ Color Separation Controls (Click to Collapse)")
            self.color_separation_expanded = True

    def setup_tab1_boundary_detection(self):
        info_frame = tk.Frame(self.tab2, bg="#E3F2FD", relief=tk.RAISED, bd=2)
        info_frame.pack(fill=tk.X, padx=10, pady=5)


        controls_frame = tk.Frame(self.tab2, bg="#f0f0f0")
        controls_frame.pack(fill=tk.X, padx=10, pady=10)

        btn_frame = tk.Frame(controls_frame, bg="#f0f0f0")
        btn_frame.pack(pady=5)

        tk.Button(btn_frame, text=" Extract Boundaries",
                command=self.extract_boundaries_tab1,
                bg="#F0EBEB", fg="Black", font=("Arial", 10, "bold"),
                padx=15, pady=8).pack(side=tk.LEFT, padx=3)

        tk.Button(btn_frame, text=" Local Extraction",
                command=self.local_extraction_tab1,
                bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                padx=15, pady=8).pack(side=tk.LEFT, padx=3)

        # ADD THIS BUTTON
        tk.Button(btn_frame, text="✏️ Edit Boundary",
                command=self.edit_boundary_result_tab1,
                bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                padx=15, pady=8).pack(side=tk.LEFT, padx=3)

        tk.Button(btn_frame, text="🔄 Reset ",
                command=self.reset_boundaries_tab1,
                bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                padx=15, pady=8).pack(side=tk.LEFT, padx=3)

        tk.Button(btn_frame, text="💾 Save ",
                command=self.save_boundary_result_tab1,
                bg="#E3F2FD", fg="Black", font=("Arial", 10, "bold"),
                padx=15, pady=8).pack(side=tk.LEFT, padx=3)

        ttk.Separator(self.tab2, orient='horizontal').pack(fill=tk.X, padx=5, pady=10)

        display_container = tk.Frame(self.tab2, bg="#2b2b2b")
        display_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)

        display_canvas = tk.Canvas(display_container, bg="#2b2b2b")
        v_scrollbar = ttk.Scrollbar(display_container, orient="vertical", command=display_canvas.yview)
        h_scrollbar = ttk.Scrollbar(display_container, orient="horizontal", command=display_canvas.xview)

        self.display_frame_tab1 = tk.Frame(display_canvas, bg="#2b2b2b")
        self.display_frame_tab1.bind("<Configure>",
                               lambda e: display_canvas.configure(scrollregion=display_canvas.bbox("all")))

        display_canvas.create_window((0, 0), window=self.display_frame_tab1, anchor="nw")
        display_canvas.configure(yscrollcommand=v_scrollbar.set, xscrollcommand=h_scrollbar.set)

        display_canvas.grid(row=0, column=0, sticky="nsew")
        v_scrollbar.grid(row=0, column=1, sticky="ns")
        h_scrollbar.grid(row=1, column=0, sticky="ew")

        display_container.grid_rowconfigure(0, weight=1)
        display_container.grid_columnconfigure(0, weight=1)

        result_frame = tk.LabelFrame(self.display_frame_tab1, text="Extracted Boundaries + Veins", 
                                    bg="#f0f0f0", fg="#000000",
                                    font=("Arial", 12, "bold"))
        result_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)

        self.boundary_canvas = tk.Canvas(result_frame, bg="#1e1e1e", width=900, height=700)
        self.boundary_canvas.pack(padx=20, pady=20)

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Leaf Image",
            filetypes=[("Image Files", "*.jpg *.jpeg *.png *.bmp"), ("All Files", "*.*")]
        )

        if file_path:
            self.original_image = Image.open(file_path)
            self.cv_image = cv2.cvtColor(np.array(self.original_image), cv2.COLOR_RGB2BGR)
            self.zoom_level = 1.0
            self.selected_point = None
            self.display_image_on_canvas()

    def scan_leaf(self):
        messagebox.showinfo("Scanner", "Scanner functionality - use Upload for now")
        self.upload_image()

    def display_image_on_canvas(self):
        if self.original_image:
            img_copy = self.original_image.copy()

            # Apply zoom to ORIGINAL size (no thumbnail)
            new_width = int(img_copy.width * self.zoom_level)
            new_height = int(img_copy.height * self.zoom_level)
            img_copy = img_copy.resize((new_width, new_height), Image.Resampling.LANCZOS)

            # Draw crosshair at correct zoomed position
            if self.selected_point:
                draw = ImageDraw.Draw(img_copy)
                orig_x, orig_y = self.selected_point

                x_scaled = int(orig_x * self.zoom_level)
                y_scaled = int(orig_y * self.zoom_level)

                pointer_size = 12
                line_width = 2

                draw.line(
                    [(x_scaled - pointer_size, y_scaled),
                    (x_scaled + pointer_size, y_scaled)],
                    fill='red', width=line_width
                )
                draw.line(
                    [(x_scaled, y_scaled - pointer_size),
                    (x_scaled, y_scaled + pointer_size)],
                    fill='red', width=line_width
                )

            # Display at ORIGINAL size
            self.display_image = img_copy
            self.photo_image = ImageTk.PhotoImage(img_copy)

            self.canvas.delete("all")
            # CENTER the image on canvas
            self.canvas.create_image(new_width//2, new_height//2, image=self.photo_image)
            self.canvas.config(scrollregion=(0, 0, new_width, new_height))

            self.zoom_label.config(text=f"Zoom: {int(self.zoom_level * 100)}%")

    def toggle_hand_tool(self):
        """Toggle hand tool on/off"""
        self.pan_mode = not self.pan_mode
        
        if self.pan_mode:
            self.hand_btn.config(bg="#4CAF50", relief=tk.SUNKEN, text="✋ Hand ON")
            self.canvas.config(cursor="fleur")  # Hand cursor
        else:
            self.hand_btn.config(bg="#607D8B", relief=tk.RAISED, text="✋ Hand Tool")
            self.canvas.config(cursor="crosshair")

    def on_canvas_press(self, event):
        """Handle mouse press - either pan or select point"""
        if self.pan_mode:
            # Start panning
            self.canvas.scan_mark(event.x, event.y)
            self.pan_start_x = event.x
            self.pan_start_y = event.y
        else:
            # Select point (existing functionality)
            self.on_image_click(event)

    def on_canvas_motion(self, event):
        """Handle mouse drag - pan if hand tool active"""
        if self.pan_mode and self.original_image:
            self.canvas.scan_dragto(event.x, event.y, gain=1)

    def on_canvas_release(self, event):
        """Handle mouse release"""
        pass  # Nothing needed here for now

    def on_image_click(self, event):
        """Select point and get RGB (only when hand tool is OFF)"""
        if self.original_image is None or self.pan_mode:
            return

        if self.display_image is None:
            return

        # Get click position on canvas (accounting for scroll)
        canvas_x = self.canvas.canvasx(event.x)
        canvas_y = self.canvas.canvasy(event.y)

        # Calculate image boundaries (centered)
        display_width = int(self.original_image.width * self.zoom_level)
        display_height = int(self.original_image.height * self.zoom_level)
        
        # Image is centered, so calculate offset
        img_left = 0
        img_top = 0
        img_right = display_width
        img_bottom = display_height

        # Check if click is within image bounds
        if canvas_x < img_left or canvas_x >= img_right or canvas_y < img_top or canvas_y >= img_bottom:
            return

        # Convert to original image coordinates
        orig_x = int(canvas_x / self.zoom_level)
        orig_y = int(canvas_y / self.zoom_level)

        # Clamp to image bounds
        orig_x = max(0, min(self.original_image.width - 1, orig_x))
        orig_y = max(0, min(self.original_image.height - 1, orig_y))

        self.selected_point = (orig_x, orig_y)

        # Get pixel color
        pixel = self.original_image.getpixel((orig_x, orig_y))
        if isinstance(pixel, int):
            self.selected_rgb = (pixel, pixel, pixel)
        else:
            self.selected_rgb = pixel[:3]

        self.rgb_label.config(text=f"RGB: {self.selected_rgb}")
        self.point_label.config(text=f"Point: ({orig_x}, {orig_y})")

        # Redraw image with crosshair
        self.display_image_on_canvas()

    def draw_crosshair(self, canvas_x, canvas_y):
        """
        Draws a red crosshair on the canvas at the clicked position.
        UI-only: does not affect any image processing.
        """
        self.canvas.delete("selected_point")

        size = 8

        # Horizontal line
        self.canvas.create_line(
            canvas_x - size, canvas_y,
            canvas_x + size, canvas_y,
            fill="red",
            width=2,
            tags="selected_point"
        )

        # Vertical line
        self.canvas.create_line(
            canvas_x, canvas_y - size,
            canvas_x, canvas_y + size,
            fill="red",
            width=2,
            tags="selected_point"
        )
    
    def update_threshold_tab2(self, value):
        self.threshold_tab2 = int(float(value))
        self.threshold_label_tab2.config(text=f"Value: {self.threshold_tab2}")

    def global_separation_tab2(self):
        if self.original_image is None or self.selected_rgb is None:
            messagebox.showwarning("Error", "Please upload image and select a color first.")
            return

        img_array = np.array(self.original_image)
        lower_bound = np.array([max(0, c - self.threshold_tab2) for c in self.selected_rgb])
        upper_bound = np.array([min(255, c + self.threshold_tab2) for c in self.selected_rgb])

        mask = cv2.inRange(img_array, lower_bound, upper_bound)
        separated = cv2.bitwise_and(img_array, img_array, mask=mask)

        white_bg = np.ones_like(img_array) * 255
        white_bg[mask > 0] = separated[mask > 0]

        self.palette_counter_tab2 += 1
        palette_id = f"RGB{self.selected_rgb}_Palette_{self.palette_counter_tab2}"
        self.palettes_tab2[palette_id] = Image.fromarray(white_bg.astype(np.uint8))
        self.current_palette_id_tab2 = palette_id

        if self.auto_save_manager:
            self.auto_save_manager.save_palette(palette_id, self.palettes_tab2[palette_id])

        self.add_palette_to_display_tab2(palette_id)
        messagebox.showinfo("Success", f"{palette_id} created!")

    def local_separation_tab2(self):
        if not self.palettes_tab2 or self.selected_rgb is None:
            messagebox.showwarning("Error", "Create a palette first and select a color.")
            return

        if self.current_palette_id_tab2 is None:
            self.current_palette_id_tab2 = list(self.palettes_tab2.keys())[-1]

        current_palette_array = np.array(self.palettes_tab2[self.current_palette_id_tab2])
        img_array = np.array(self.original_image)

        lower_bound = np.array([max(0, c - self.threshold_tab2) for c in self.selected_rgb])
        upper_bound = np.array([min(255, c + self.threshold_tab2) for c in self.selected_rgb])

        mask = cv2.inRange(img_array, lower_bound, upper_bound)
        new_separated = cv2.bitwise_and(img_array, img_array, mask=mask)
        current_palette_array[mask > 0] = new_separated[mask > 0]

        self.palettes_tab2[self.current_palette_id_tab2] = Image.fromarray(current_palette_array.astype(np.uint8))

        if self.auto_save_manager:
            self.auto_save_manager.save_palette(self.current_palette_id_tab2, 
                                               self.palettes_tab2[self.current_palette_id_tab2])

        self.refresh_palette_display_tab2()

    def add_palette_to_display_tab2(self, palette_id):
        palette_item = tk.Frame(self.palette_frame_tab2, bg="#363636", relief=tk.RAISED, bd=3)
        palette_item.grid(row=self.palette_grid_row, column=self.palette_grid_col, 
                         padx=5, pady=5, sticky="nsew")

        self.palette_frame_tab2.grid_columnconfigure(0, weight=1)
        self.palette_frame_tab2.grid_columnconfigure(1, weight=1)

        header = tk.Frame(palette_item, bg="#4CAF50")
        header.pack(fill=tk.X)

        var = tk.BooleanVar()
        checkbox = tk.Checkbutton(header, variable=var, bg="#4CAF50",
                                  command=lambda: self.toggle_palette_selection(palette_id, var))
        checkbox.pack(side=tk.LEFT, padx=5)

        tk.Label(header, text=palette_id, bg="#4CAF50", fg="white",
                font=("Arial", 10, "bold")).pack(side=tk.LEFT, padx=5, pady=8)

        thumb = self.palettes_tab2[palette_id].copy()
        thumb.thumbnail((350, 250), Image.Resampling.LANCZOS)
        thumb_photo = ImageTk.PhotoImage(thumb)

        thumb_label = tk.Label(palette_item, image=thumb_photo, bg="#1e1e1e", bd=2, relief=tk.SUNKEN)
        thumb_label.image = thumb_photo
        thumb_label.pack(padx=10, pady=10)

        btn_frame = tk.Frame(palette_item, bg="#363636")
        btn_frame.pack(pady=8)

        tk.Button(btn_frame, text="✏️ Rename",
                 command=lambda: self.rename_palette_tab2(palette_id),
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=6, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(btn_frame, text="🎨 Edit",
                 command=lambda: self.edit_palette_tab2(palette_id),
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=6, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(btn_frame, text="⬇ Download",
                 command=lambda: self.download_palette_tab2(palette_id),
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=6, pady=4).pack(side=tk.LEFT, padx=2)

        tk.Button(btn_frame, text="🗑️ Delete",
                 command=lambda: self.delete_palette_tab2(palette_id),
                 bg="#E3F2FD", fg="Black", font=("Arial", 8, "bold"),
                 padx=6, pady=4).pack(side=tk.LEFT, padx=2)

        self.palette_grid_col += 1
        if self.palette_grid_col >= 2:
            self.palette_grid_col = 0
            self.palette_grid_row += 1

    def toggle_palette_selection(self, palette_id, var):
        if var.get():
            self.selected_palettes.add(palette_id)
        else:
            self.selected_palettes.discard(palette_id)

    def rename_palette_tab2(self, old_id):
        new_name = simpledialog.askstring("Rename Palette", 
                                          f"Enter new name for {old_id}:",
                                          initialvalue=old_id)
        if new_name and new_name != old_id:
            if new_name in self.palettes_tab2:
                messagebox.showerror("Error", f"Name '{new_name}' already exists!")
                return

            self.palettes_tab2[new_name] = self.palettes_tab2.pop(old_id)
            if self.current_palette_id_tab2 == old_id:
                self.current_palette_id_tab2 = new_name
            if old_id in self.selected_palettes:
                self.selected_palettes.remove(old_id)
                self.selected_palettes.add(new_name)

            self.refresh_palette_display_tab2()
            messagebox.showinfo("Success", f"Renamed to {new_name}")

    def delete_palette_tab2(self, palette_id):
        if messagebox.askyesno("Confirm Delete", f"Delete {palette_id}?"):
            del self.palettes_tab2[palette_id]
            self.selected_palettes.discard(palette_id)
            if self.current_palette_id_tab2 == palette_id:
                self.current_palette_id_tab2 = None
            self.refresh_palette_display_tab2()

    def download_palette_tab2(self, palette_id):
        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"{palette_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )
        if save_path:
            self.palettes_tab2[palette_id].save(save_path)
            messagebox.showinfo("Success", "Saved!")

    def merge_selected_palettes(self):
        if len(self.selected_palettes) < 2:
            messagebox.showwarning("Error", "Select at least 2 palettes to merge!")
            return

        selected_list = list(self.selected_palettes)
        base_image = self.palettes_tab2[selected_list[0]]
        merged_array = np.array(base_image)

        for palette_id in selected_list[1:]:
            palette_array = np.array(self.palettes_tab2[palette_id])
            mask = ~np.all(palette_array == 255, axis=2)
            merged_array[mask] = palette_array[mask]

        self.palette_counter_tab2 += 1
        merged_id = f"Merged_Selected_{self.palette_counter_tab2}"
        self.palettes_tab2[merged_id] = Image.fromarray(merged_array.astype(np.uint8))

        if self.auto_save_manager:
            self.auto_save_manager.save_palette(merged_id, self.palettes_tab2[merged_id], "merged")

        self.selected_palettes.clear()
        self.refresh_palette_display_tab2()
        messagebox.showinfo("Success", f"✅ {merged_id} created from {len(selected_list)} selected palettes!")

    def merge_all_palettes(self):
        if len(self.palettes_tab2) < 2:
            messagebox.showwarning("Error", "Need at least 2 palettes to merge!")
            return

        first_id = list(self.palettes_tab2.keys())[0]
        base_image = self.palettes_tab2[first_id]
        merged_array = np.array(base_image)

        for palette_id in list(self.palettes_tab2.keys())[1:]:
            palette_array = np.array(self.palettes_tab2[palette_id])
            mask = ~np.all(palette_array == 255, axis=2)
            merged_array[mask] = palette_array[mask]

        self.palette_counter_tab2 += 1
        merged_id = f"Merged_All_{self.palette_counter_tab2}"
        self.palettes_tab2[merged_id] = Image.fromarray(merged_array.astype(np.uint8))

        if self.auto_save_manager:
            self.auto_save_manager.save_palette(merged_id, self.palettes_tab2[merged_id], "merged")

        self.refresh_palette_display_tab2()
        messagebox.showinfo("Success", f"✅ {merged_id} created from all palettes!")

    def xor_selected_palettes(self):
        if len(self.selected_palettes) < 1:
            messagebox.showwarning("Error", "Select at least 1 palette for XOR!")
            return

        if self.original_image is None:
            messagebox.showwarning("Error", "Need original image for XOR!")
            return

        selected_list = list(self.selected_palettes)
        merged_array = np.array(self.palettes_tab2[selected_list[0]])

        for palette_id in selected_list[1:]:
            palette_array = np.array(self.palettes_tab2[palette_id])
            mask = ~np.all(palette_array == 255, axis=2)
            merged_array[mask] = palette_array[mask]

        orig_array = np.array(self.original_image)
        merged_mask = ~np.all(merged_array == 255, axis=2)
        xor_array = orig_array.copy()
        xor_array[merged_mask] = [255, 255, 255]
        total_pixels = merged_mask.size
        xor_pixels = np.count_nonzero(merged_mask)
        xor_percent = (xor_pixels / total_pixels) * 100


        self.palette_counter_tab2 += 1
        xor_id = f"XOR – {xor_percent:.2f}%"
        self.palettes_tab2[xor_id] = Image.fromarray(xor_array.astype(np.uint8))

        if self.auto_save_manager:
            self.auto_save_manager.save_palette(xor_id, self.palettes_tab2[xor_id], "merged")

        self.selected_palettes.clear()
        self.refresh_palette_display_tab2()
        messagebox.showinfo("Success", f"✅ {xor_id} created (original - selected palettes)")

    def edit_palette_tab2(self, palette_id):
        editor = PaletteEditor(self.root, self.palettes_tab2[palette_id], palette_id, 
                              lambda pid, img: self.update_palette_tab2(pid, img),
                              self.auto_save_manager)

    def update_palette_tab2(self, palette_id, updated_image):
        self.palettes_tab2[palette_id] = updated_image
        self.refresh_palette_display_tab2()

    def clear_all_palettes_tab2(self):
        if self.palettes_tab2 and messagebox.askyesno("Confirm", "Delete all palettes?"):
            self.palettes_tab2.clear()
            self.palette_counter_tab2 = 0
            self.current_palette_id_tab2 = None
            self.selected_palettes.clear()
            self.refresh_palette_display_tab2()

    def refresh_palette_display_tab2(self):
        for widget in self.palette_frame_tab2.winfo_children():
            widget.destroy()

        self.selected_palettes.clear()
        self.palette_grid_row = 0
        self.palette_grid_col = 0

        for palette_id in self.palettes_tab2.keys():
            self.add_palette_to_display_tab2(palette_id)

    def extract_boundaries_tab1(self):
        if self.cv_image is None:
            messagebox.showwarning("Error", "Please upload/scan a leaf image first.")
            return

        self.boundary_tool = LeafBoundaryTool(self.cv_image)
        self.update_boundary_display_tab1()

        if self.auto_save_manager:
            self.auto_save_manager.save_cv_image("boundary_initial", 
                                                 cv2.cvtColor(self.boundary_tool.boundary_img, cv2.COLOR_RGB2BGR))

    def local_extraction_tab1(self):
        if self.boundary_tool is None:
            return
        if self.selected_point is None:
            return

        x, y = self.selected_point
        ok = self.boundary_tool.extract_local_region(x, y)
        self.update_boundary_display_tab1()

        if self.auto_save_manager and ok:
            self.auto_save_manager.save_cv_image("boundary_local", 
                                                 cv2.cvtColor(self.boundary_tool.boundary_img, cv2.COLOR_RGB2BGR))

    def update_boundary_display_tab1(self):
        if self.boundary_tool is None:
            return

        boundary_img = Image.fromarray(self.boundary_tool.boundary_img)
        boundary_img.thumbnail((880, 680), Image.Resampling.LANCZOS)

        self.boundary_photo = ImageTk.PhotoImage(boundary_img)
        self.boundary_canvas.delete("all")
        self.boundary_canvas.create_image(450, 350, image=self.boundary_photo)

    def reset_boundaries_tab1(self):
        if self.boundary_tool is None:
            return
        self.boundary_tool.reset_boundaries()
        self.update_boundary_display_tab1()

    def save_boundary_result_tab1(self):
        if self.boundary_tool is None:
            messagebox.showwarning("Error", "Extract boundaries first.")
            return

        save_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile=f"leaf_boundaries_veins_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
            filetypes=[("PNG Image", "*.png"), ("JPEG Image", "*.jpg")]
        )

        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(self.boundary_tool.boundary_img, cv2.COLOR_RGB2BGR))

            if self.auto_save_manager:
                self.auto_save_manager.save_cv_image("boundary_final", 
                                                     cv2.cvtColor(self.boundary_tool.boundary_img, cv2.COLOR_RGB2BGR))

            messagebox.showinfo("Success", f"✅ Saved to:\n{save_path}")
    def edit_boundary_result_tab1(self):
        """Open boundary image in editor"""
        if self.boundary_tool is None:
            messagebox.showwarning("Error", "Extract boundaries first.")
            return
        
        boundary_img_pil = Image.fromarray(self.boundary_tool.boundary_img)
        
        editor = BoundaryEditor(
            self.root, 
            boundary_img_pil, 
            "Boundary_Edit",
            lambda pid, img: self.update_boundary_from_editor(pid, img),
            self.auto_save_manager
        )

    def update_boundary_from_editor(self, boundary_id, updated_image):
        """Update boundary display after editing"""
        self.boundary_tool.boundary_img = np.array(updated_image)
        self.update_boundary_display_tab1()
        messagebox.showinfo("Success", "Boundary updated!")
    def on_mouse_zoom(self, event):
        if self.original_image is None:
            return

        # Zoom direction
        if event.delta > 0 or event.num == 4:
            self.zoom_level *= 1.1
        else:
            self.zoom_level /= 1.1

        # Clamp zoom
        self.zoom_level = max(0.2, min(self.zoom_level, 5.0))

        self.display_image_on_canvas()


def main():
    root = tk.Tk()
    app = LeafAnalysisTool(root)
    root.mainloop()


if __name__ == "__main__":
    main()
