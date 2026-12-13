# Graphical interface for the ASL Smart Glove
# Displays live letter recognition and accumulated text
# Supports automatic and timed recognition modes
import asyncio
import queue
import threading
import tkinter as tk
from tkinter import ttk

from Bluetooth.predict_live_auto import LiveRecognizer
from src.config import NUM_FLEX, NUM_CONTACTS, NUM_IMU, CONFIDENCE_THRESHOLD


class ASLGloveGUI:
    def __init__(self, root):
        self.root = root
        root.title('ASL Smart Glove')
        root.geometry('960x740')
        root.minsize(700, 650)

        # ---------- Interface colors ----------
        self.background = '#0B1120'
        self.panel = '#162033'
        self.foreground = '#F8FAFC'
        self.secondary = '#94A3B8'
        self.green = '#4ADE80'
        self.blue = '#60A5FA'
        self.red = '#F87171'
        self.border = '#263449'
        root.configure(bg=self.background)

        # ---------- Recognition variables ----------
        self.recognizer = None
        self.worker = None
        self.recognized_text = ''
        self.closing = False
        # Bluetooth runs in a separate thread.
        # Queue safely transfers results to Tkinter.
        self.events = queue.Queue()
        self.mode = tk.StringVar(value='Timed')
        self.connection_text = tk.StringVar(value='Disconnected')
        self.status_text = tk.StringVar(value='Press Start to connect the glove.')
        self.letter_text = tk.StringVar(value='--')
        self.confidence_text = tk.StringVar(value='--')
        self.prediction_text = tk.StringVar(value='--')
        self.output_text = tk.StringVar(value='')
        self.labels_text = tk.StringVar(value='Model not loaded')
        self.confidence = tk.DoubleVar(value=0)
        self.build_interface()
        # Check for new Bluetooth events.
        root.after(50, self.process_events)
        root.protocol('WM_DELETE_WINDOW', self.close_window)

    def configure_styles(self):
        # ---------- Cross-platform flat button styles ----------
        style = ttk.Style(self.root)
        style.theme_use('clam')
        for name, normal, hover, pressed in [
            ('Start', '#166534', '#15803D', '#14532D'),
            ('Stop', '#B91C1C', '#DC2626', '#991B1B'),
            ('Edit', '#334155', '#475569', '#1E293B'),
        ]:
            key = name + '.TButton'
            style.configure(key, font=('Arial', 12, 'bold'),
                            foreground=self.foreground, background=normal,
                            borderwidth=0, relief='flat', padding=(16, 10),
                            focuscolor=normal, lightcolor=normal,
                            darkcolor=normal, bordercolor=normal)
            colors = [('disabled', '#263449'), ('pressed', pressed),
                      ('active', hover), ('!disabled', normal)]
            style.map(key, background=colors, bordercolor=colors,
                      lightcolor=colors, darkcolor=colors,
                      foreground=[('disabled', '#94A3B8'),
                                  ('!disabled', self.foreground)])
        style.configure('Dark.TCombobox', foreground=self.foreground,
                        fieldbackground='#1E293B', background='#334155',
                        arrowcolor=self.foreground, bordercolor=self.border,
                        lightcolor=self.border, darkcolor=self.border,
                        padding=6)
        style.map('Dark.TCombobox',
                  fieldbackground=[('readonly', '#1E293B'), ('disabled', '#263449')],
                  foreground=[('disabled', self.secondary), ('readonly', self.foreground)],
                  selectbackground=[('readonly', '#1E293B')],
                  selectforeground=[('readonly', self.foreground)])
        self.root.option_add('*TCombobox*Listbox.background', '#1E293B')
        self.root.option_add('*TCombobox*Listbox.foreground', self.foreground)
        self.root.option_add('*TCombobox*Listbox.selectBackground', '#334155')
        self.root.option_add('*TCombobox*Listbox.selectForeground', self.foreground)
        for name, color in [('Neutral', self.blue), ('High', self.green),
                            ('Low', '#FBBF24')]:
            style.configure(name + '.Horizontal.TProgressbar',
                            background=color, troughcolor='#334155',
                            bordercolor='#334155', lightcolor=color,
                            darkcolor=color, thickness=10, borderwidth=0)

    def label(self, parent, text='', variable=None, size=12, color=None,
              bold=False, bg=None, **kwargs):
        return tk.Label(parent, text=text, textvariable=variable,
                        font=('Arial', size, 'bold' if bold else 'normal'),
                        fg=color or self.foreground,
                        bg=bg or parent.cget('bg'), **kwargs)

    def panel_frame(self, parent):
        return tk.Frame(parent, bg=self.panel, padx=22, pady=16,
                        highlightthickness=1, highlightbackground=self.border)

    def build_interface(self):
        self.configure_styles()
        body = tk.Frame(self.root, bg=self.background)
        body.pack(fill='both', expand=True, padx=26, pady=20)

        # ---------- Main title and Bluetooth connection status ----------
        header = tk.Frame(body, bg=self.background)
        header.pack(fill='x', pady=(0, 18))
        titles = tk.Frame(header, bg=self.background)
        titles.pack(side='left')
        self.label(titles, 'ASL Smart Glove', size=28, bold=True).pack(anchor='w')
        self.label(titles, 'Real-time fingerspelling recognition',
                   size=12, color=self.secondary).pack(anchor='w', pady=(3, 0))
        connection = tk.Frame(header, bg=self.background)
        connection.pack(side='right')
        self.connection_dot = tk.Canvas(connection, width=14, height=14,
                                        bg=self.background, highlightthickness=0)
        self.connection_dot.pack(side='left', padx=(0, 5))
        self.dot = self.connection_dot.create_oval(3, 3, 11, 11, fill=self.red, outline='')
        self.connection_label = self.label(connection, variable=self.connection_text,
                                           color=self.red, bold=True, size=11)
        self.connection_label.pack(side='left')

        # ---------- Recognition mode and Start / Stop buttons ----------
        controls = self.panel_frame(body)
        controls.pack(fill='x', pady=(0, 14))
        mode_frame = tk.Frame(controls, bg=self.panel)
        mode_frame.pack(side='left', fill='x', expand=True)
        self.label(mode_frame, 'Recognition mode', color=self.secondary,
                   size=11).pack(anchor='w', pady=(0, 4))
        self.mode_selector = ttk.Combobox(mode_frame, textvariable=self.mode,
                                          values=['Automatic', 'Timed'],
                                          state='readonly', width=17,
                                          font=('Arial', 12), style='Dark.TCombobox')
        self.mode_selector.pack(anchor='w')
        self.stop_button = ttk.Button(controls, text='Stop', command=self.stop_recognition,
                                      style='Stop.TButton', width=10, state='disabled')
        self.stop_button.pack(side='right', padx=(8, 0))
        self.start_button = ttk.Button(controls, text='Start', command=self.start_recognition,
                                       style='Start.TButton', width=10)
        self.start_button.pack(side='right')

        # ---------- Recognition display ----------
        recognition = self.panel_frame(body)
        recognition.pack(fill='x', pady=(0, 14))
        self.label(recognition, variable=self.status_text, size=15, bold=True,
                   color=self.blue, wraplength=600).pack(fill='x', pady=(0, 12))
        stats = tk.Frame(recognition, bg=self.panel)
        stats.pack(fill='x')
        stats.columnconfigure(0, weight=1, uniform='stats')
        stats.columnconfigure(1, weight=1, uniform='stats')
        left = tk.Frame(stats, bg=self.panel)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        self.label(left, 'LAST ACCEPTED LETTER', size=11, color=self.secondary,
                   bold=True).pack()
        self.label(left, variable=self.letter_text, size=60, color=self.green,
                   bold=True).pack()
        right = tk.Frame(stats, bg=self.panel)
        right.grid(row=0, column=1, sticky='nsew', padx=(12, 0))
        self.label(right, 'CURRENT PREDICTION', size=11, color=self.secondary,
                   bold=True).pack(anchor='w')
        self.label(right, variable=self.prediction_text, size=30, bold=True).pack(anchor='w')
        confidence_row = tk.Frame(right, bg=self.panel)
        confidence_row.pack(fill='x', pady=(4, 5))
        self.label(confidence_row, 'RF confidence', size=11,
                   color=self.secondary).pack(side='left')
        self.confidence_label = self.label(confidence_row, variable=self.confidence_text,
                                           size=12, bold=True, color=self.blue)
        self.confidence_label.pack(side='right')
        self.confidence_bar = ttk.Progressbar(right, maximum=100,
                                              variable=self.confidence,
                                              style='Neutral.Horizontal.TProgressbar')
        self.confidence_bar.pack(fill='x')
        self.label(right, f'Acceptance threshold: {CONFIDENCE_THRESHOLD:.0%}',
                   size=10, color=self.secondary).pack(anchor='w', pady=(5, 0))

        # ---------- Accumulated recognized text ----------
        output = self.panel_frame(body)
        output.pack(fill='both', expand=True, pady=(0, 12))
        self.label(output, 'RECOGNIZED TEXT', size=11, color=self.secondary,
                   bold=True).pack(anchor='w')
        self.output_display = self.label(output, variable=self.output_text,
                                         size=30, bold=True, wraplength=600,
                                         justify='left', anchor='nw')
        self.output_display.pack(fill='both', expand=True, pady=10)
        output.bind('<Configure>', lambda event: self.output_display.configure(
            wraplength=max(100, event.width - 50)))

        # ---------- Text editing buttons ----------
        edit_frame = tk.Frame(output, bg=self.panel)
        edit_frame.pack(fill='x')
        for index, (text, command) in enumerate([
            ('Space', self.add_space), ('Backspace', self.backspace),
            ('Clear', self.clear_text)
        ]):
            edit_frame.columnconfigure(index, weight=1, uniform='edit')
            ttk.Button(edit_frame, text=text, command=command,
                       style='Edit.TButton').grid(row=0, column=index,
                                                  sticky='ew', padx=4)

        # ---------- Model and sensor information ----------
        self.label(body, variable=self.labels_text, size=10,
                   color=self.secondary, wraplength=650).pack()
        self.label(body, f'{NUM_FLEX} Flex Sensors  |  {NUM_CONTACTS} Contact Pairs  |  '
                   f'{NUM_IMU} IMU Values', size=10, color=self.secondary).pack(pady=(5, 0))

    def receive_event(self, event, value):
        # Called by Bluetooth thread; never update Tkinter directly here.
        self.events.put((event, value))

    def start_recognition(self):
        if self.worker is not None and self.worker.is_alive():
            return
        self.start_button.configure(state='disabled')
        self.stop_button.configure(state='normal')
        self.mode_selector.configure(state='disabled')
        self.status_text.set('Starting recognition...')
        self.prediction_text.set('--')
        self.confidence_text.set('--')
        self.confidence.set(0)
        self.confidence_bar.configure(style='Neutral.Horizontal.TProgressbar')
        self.confidence_label.configure(fg=self.blue)
        # Create a new recognition engine.
        self.recognizer = LiveRecognizer(mode=self.mode.get(), event_callback=self.receive_event)
        # Run Bluetooth separately so the interface remains responsive.
        self.worker = threading.Thread(target=self.run_recognizer, daemon=True)
        self.worker.start()

    def run_recognizer(self):
        asyncio.run(self.recognizer.run())

    def stop_recognition(self):
        if self.recognizer is not None:
            self.recognizer.stop()
        self.stop_button.configure(state='disabled')
        self.status_text.set('Stopping recognition...')

    def process_events(self):
        # Process recognition events on the Tkinter thread.
        try:
            while True:
                event, value = self.events.get_nowait()
                if event == 'status':
                    self.status_text.set(value)
                elif event == 'connection':
                    color = self.green if value else self.red
                    self.connection_text.set('Bluetooth Connected' if value else 'Disconnected')
                    self.connection_label.configure(fg=color)
                    self.connection_dot.itemconfigure(self.dot, fill=color)
                elif event == 'prediction':
                    prediction, confidence = value
                    self.prediction_text.set(prediction)
                    self.confidence_text.set(f'{confidence:.1%}')
                    self.confidence.set(confidence * 100)
                    # Green means the threshold is met, not that the prediction is correct.
                    high = prediction != 'NONE' and confidence >= CONFIDENCE_THRESHOLD
                    self.confidence_bar.configure(style=('High' if high else 'Low') + '.Horizontal.TProgressbar')
                    self.confidence_label.configure(fg=self.green if high else '#FBBF24')
                elif event == 'accepted':
                    # Append accepted letters only; NONE is never accepted.
                    self.recognized_text += value
                    self.letter_text.set(value)
                    self.output_text.set(self.recognized_text)
                elif event == 'labels':
                    self.labels_text.set('Supported labels: ' + ', '.join(value))
                elif event == 'warning':
                    self.labels_text.set(value)
                elif event == 'error':
                    self.status_text.set(f'Error: {value}')
                elif event == 'finished':
                    self.start_button.configure(state='normal' if not self.closing else 'disabled')
                    self.stop_button.configure(state='disabled')
                    self.mode_selector.configure(state='readonly' if not self.closing else 'disabled')
        except queue.Empty:
            pass
        # Wait for Bluetooth to disconnect before closing.
        if self.closing and (self.worker is None or not self.worker.is_alive()):
            self.root.destroy()
            return
        self.root.after(50, self.process_events)

    def add_space(self):
        self.recognized_text += ' '
        self.output_text.set(self.recognized_text)

    def backspace(self):
        self.recognized_text = self.recognized_text[:-1]
        self.output_text.set(self.recognized_text)

    def clear_text(self):
        self.recognized_text = ''
        self.output_text.set('')
        self.letter_text.set('--')

    def close_window(self):
        self.closing = True
        self.start_button.configure(state='disabled')
        self.stop_recognition()


def main():
    root = tk.Tk()
    app = ASLGloveGUI(root)
    root.mainloop()


if __name__ == '__main__':
    main()
