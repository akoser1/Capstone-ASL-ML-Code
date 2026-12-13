
# Graphical interface for the ASL Smart Glove
# Displays live letter recognition and accumulated text
# Supports automatic and timed recognition modes

import asyncio
import queue
import threading

import tkinter as tk

from tkinter import ttk

from Bluetooth.predict_live_auto import LiveRecognizer


class ASLGloveGUI:

    def __init__(self, root):

        self.root = root

        self.root.title("ASL Smart Glove")
        self.root.geometry("900x700")
        self.root.minsize(700, 620)

        # ---------- Interface colors ----------

        self.background = "#111827"
        self.panel = "#1F2937"
        self.foreground = "#F9FAFB"
        self.secondary = "#9CA3AF"
        self.green = "#4ADE80"
        self.blue = "#60A5FA"
        self.red = "#F87171"

        self.root.configure(
            bg=self.background
        )

        # ---------- Recognition variables ----------

        self.recognizer = None
        self.worker = None
        self.recognized_text = ""
        self.closing = False

        # Bluetooth runs in a separate thread
        # Queue safely transfers results to Tkinter

        self.events = queue.Queue()

        self.mode = tk.StringVar(
            value="Automatic"
        )

        self.connection_text = tk.StringVar(
            value="Disconnected"
        )

        self.status_text = tk.StringVar(
            value="Press Start to connect the glove."
        )

        self.letter_text = tk.StringVar(
            value="--"
        )

        self.confidence_text = tk.StringVar(
            value="RF probability: --"
        )

        self.prediction_text = tk.StringVar(
            value="Current prediction: --"
        )

        self.output_text = tk.StringVar(
            value=""
        )

        self.labels_text = tk.StringVar(
            value="Model not loaded"
        )

        self.build_interface()

        # Check for new Bluetooth events
        self.root.after(
            50,
            self.process_events
        )

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.close_window
        )

    def build_interface(self):

        # ---------- Button styles ----------

        # Use ttk buttons and the clam theme
        # to keep button text visible on Mac and Windows

        self.button_style = ttk.Style(self.root)
        self.button_style.theme_use("clam")

        # Green Start button

        self.button_style.configure(
            "Start.TButton",
            font=("Arial", 12, "bold"),
            foreground="#FFFFFF",
            background="#166534",
            padding=(18, 10)
        )

        self.button_style.map(
            "Start.TButton",
            foreground=[
                ("disabled", "#D1D5DB"),
                ("!disabled", "#FFFFFF")
            ],
            background=[
                ("disabled", "#4B5563"),
                ("pressed", "#14532D"),
                ("active", "#15803D")
            ]
        )

        # Red Stop button

        self.button_style.configure(
            "Stop.TButton",
            font=("Arial", 12, "bold"),
            foreground="#FFFFFF",
            background="#991B1B",
            padding=(18, 10)
        )

        self.button_style.map(
            "Stop.TButton",
            foreground=[
                ("disabled", "#D1D5DB"),
                ("!disabled", "#FFFFFF")
            ],
            background=[
                ("disabled", "#4B5563"),
                ("pressed", "#7F1D1D"),
                ("active", "#B91C1C")
            ]
        )

        # Text editing buttons

        self.button_style.configure(
            "Edit.TButton",
            font=("Arial", 11, "bold"),
            foreground="#FFFFFF",
            background="#374151",
            padding=(12, 8)
        )

        self.button_style.map(
            "Edit.TButton",
            foreground=[
                ("disabled", "#D1D5DB"),
                ("!disabled", "#FFFFFF")
            ],
            background=[
                ("disabled", "#4B5563"),
                ("pressed", "#1F2937"),
                ("active", "#4B5563")
            ]
        )

        # ---------- Main title ----------

        tk.Label(
            self.root,
            text="ASL Smart Glove",
            font=("Arial", 30, "bold"),
            bg=self.background,
            fg=self.foreground
        ).pack(pady=(20, 5))

        tk.Label(
            self.root,
            text="American Sign Language Letter Recognition",
            font=("Arial", 13),
            bg=self.background,
            fg=self.secondary
        ).pack()

        # ---------- Bluetooth connection status ----------

        self.connection_label = tk.Label(
            self.root,
            textvariable=self.connection_text,
            font=("Arial", 12, "bold"),
            bg=self.background,
            fg=self.red
        )

        self.connection_label.pack(
            pady=10
        )

        # ---------- Recognition mode ----------

        mode_frame = tk.Frame(
            self.root,
            bg=self.background
        )

        mode_frame.pack(pady=5)

        tk.Label(
            mode_frame,
            text="Recognition Mode:",
            font=("Arial", 12),
            bg=self.background,
            fg=self.foreground
        ).pack(
            side="left",
            padx=10
        )

        self.mode_selector = ttk.Combobox(
            mode_frame,
            textvariable=self.mode,
            values=["Automatic", "Timed"],
            state="readonly",
            width=15
        )

        self.mode_selector.pack(
            side="left"
        )

        # ---------- Start and Stop buttons ----------

        controls = tk.Frame(
            self.root,
            bg=self.background
        )

        controls.pack(pady=10)

        self.start_button = ttk.Button(
            controls,
            text="Start",
            command=self.start_recognition,
            style="Start.TButton",
            width=12
        )

        self.start_button.pack(
            side="left",
            padx=8
        )

        self.stop_button = ttk.Button(
            controls,
            text="Stop",
            command=self.stop_recognition,
            style="Stop.TButton",
            width=12,
            state="disabled"
        )

        self.stop_button.pack(
            side="left",
            padx=8
        )

        # ---------- Recognition display ----------

        recognition_frame = tk.Frame(
            self.root,
            bg=self.panel,
            padx=20,
            pady=15
        )

        recognition_frame.pack(
            fill="x",
            padx=30,
            pady=10
        )

        tk.Label(
            recognition_frame,
            textvariable=self.status_text,
            font=("Arial", 15, "bold"),
            bg=self.panel,
            fg=self.blue,
            wraplength=600
        ).pack(pady=5)

        tk.Label(
            recognition_frame,
            text="Last Accepted Letter",
            font=("Arial", 12),
            bg=self.panel,
            fg=self.secondary
        ).pack()

        tk.Label(
            recognition_frame,
            textvariable=self.letter_text,
            font=("Arial", 65, "bold"),
            bg=self.panel,
            fg=self.green
        ).pack()

        tk.Label(
            recognition_frame,
            textvariable=self.prediction_text,
            font=("Arial", 12),
            bg=self.panel,
            fg=self.foreground
        ).pack()

        tk.Label(
            recognition_frame,
            textvariable=self.confidence_text,
            font=("Arial", 12),
            bg=self.panel,
            fg=self.secondary
        ).pack(pady=5)

        # ---------- Accumulated recognized text ----------

        output_frame = tk.Frame(
            self.root,
            bg=self.panel,
            padx=20,
            pady=15
        )

        output_frame.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=10
        )

        tk.Label(
            output_frame,
            text="Recognized Text",
            font=("Arial", 13, "bold"),
            bg=self.panel,
            fg=self.secondary
        ).pack(anchor="w")

        tk.Label(
            output_frame,
            textvariable=self.output_text,
            font=("Arial", 28, "bold"),
            bg=self.panel,
            fg=self.foreground,
            wraplength=600,
            justify="left"
        ).pack(
            fill="both",
            expand=True,
            anchor="w",
            pady=10
        )

        # ---------- Text editing buttons ----------

        edit_frame = tk.Frame(
            output_frame,
            bg=self.panel
        )

        edit_frame.pack(pady=5)

        for text, command in [
            ("Space", self.add_space),
            ("Backspace", self.backspace),
            ("Clear", self.clear_text)
        ]:

            ttk.Button(
                edit_frame,
                text=text,
                command=command,
                style="Edit.TButton",
                width=12
            ).pack(
                side="left",
                padx=5
            )

        # ---------- Model and sensor information ----------

        tk.Label(
            self.root,
            textvariable=self.labels_text,
            font=("Arial", 10),
            bg=self.background,
            fg=self.secondary,
            wraplength=650
        ).pack()

        tk.Label(
            self.root,
            text=(
                "10 Flex Sensors  |  "
                "6 Contact Pairs  |  "
                "10 IMU Values"
            ),
            font=("Arial", 10),
            bg=self.background,
            fg=self.secondary
        ).pack(pady=(5, 15))

    def receive_event(self, event, value):

        # Called by the Bluetooth recognition thread
        # Do not update Tkinter directly from this thread

        self.events.put(
            (event, value)
        )

    def start_recognition(self):

        if self.worker is not None:

            if self.worker.is_alive():
                return

        self.start_button.configure(
            state="disabled"
        )

        self.stop_button.configure(
            state="normal"
        )

        self.mode_selector.configure(
            state="disabled"
        )

        self.status_text.set(
            "Starting recognition..."
        )

        # Create a new recognition engine
        self.recognizer = LiveRecognizer(
            mode=self.mode.get(),
            event_callback=self.receive_event
        )

        # Run Bluetooth communication separately
        # so the graphical interface remains responsive

        self.worker = threading.Thread(
            target=self.run_recognizer,
            daemon=True
        )

        self.worker.start()

    def run_recognizer(self):

        asyncio.run(
            self.recognizer.run()
        )

    def stop_recognition(self):

        if self.recognizer is not None:

            self.recognizer.stop()

        self.stop_button.configure(
            state="disabled"
        )

        self.status_text.set(
            "Stopping recognition..."
        )

    def process_events(self):

        # Process recognition events on the Tkinter thread

        try:

            while True:

                event, value = self.events.get_nowait()

                if event == "status":

                    self.status_text.set(value)

                elif event == "connection":

                    if value:

                        self.connection_text.set(
                            "Bluetooth Connected"
                        )

                        self.connection_label.configure(
                            fg=self.green
                        )

                    else:

                        self.connection_text.set(
                            "Disconnected"
                        )

                        self.connection_label.configure(
                            fg=self.red
                        )

                elif event == "prediction":

                    prediction, confidence = value

                    self.prediction_text.set(
                        f"Current prediction: {prediction}"
                    )

                    self.confidence_text.set(
                        f"RF probability: {confidence:.1%}"
                    )

                elif event == "accepted":

                    # Append the accepted letter
                    # NONE is never sent as an accepted letter

                    self.recognized_text += value

                    self.letter_text.set(value)

                    self.output_text.set(
                        self.recognized_text
                    )

                elif event == "labels":

                    self.labels_text.set(
                        "Supported labels: "
                        + ", ".join(value)
                    )

                elif event == "warning":

                    self.labels_text.set(value)

                elif event == "error":

                    self.status_text.set(
                        f"Error: {value}"
                    )

                elif event == "finished":

                    self.start_button.configure(
                        state="normal"
                    )

                    self.stop_button.configure(
                        state="disabled"
                    )

                    self.mode_selector.configure(
                        state="readonly"
                    )

        except queue.Empty:

            pass

        # Wait for Bluetooth to disconnect before closing

        if self.closing:

            if (
                self.worker is None
                or not self.worker.is_alive()
            ):

                self.root.destroy()
                return

        self.root.after(
            50,
            self.process_events
        )

    def add_space(self):

        self.recognized_text += " "

        self.output_text.set(
            self.recognized_text
        )

    def backspace(self):

        self.recognized_text = (
            self.recognized_text[:-1]
        )

        self.output_text.set(
            self.recognized_text
        )

    def clear_text(self):

        self.recognized_text = ""

        self.output_text.set("")

        self.letter_text.set("--")

    def close_window(self):

        self.closing = True

        self.start_button.configure(
            state="disabled"
        )

        self.stop_recognition()


def main():

    root = tk.Tk()

    app = ASLGloveGUI(root)

    root.mainloop()


if __name__ == "__main__":

    main()
