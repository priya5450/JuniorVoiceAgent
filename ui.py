import queue
import threading

try:
    import tkinter as tk
except ModuleNotFoundError as e:
    if e.name not in ("_tkinter", "tkinter"):
        raise
    tk = None


status_queue = queue.Queue()
log_queue = queue.Queue()
shutdown_requested = threading.Event()


def is_available():
    return tk is not None


def set_status(status):
    status_queue.put(status)


def add_log(text):
    log_queue.put(text)


def start(agent_callback):
    root = tk.Tk()
    root.title("Junior")
    root.geometry("300x260")
    root.resizable(False, False)
    root.configure(bg="#f5efff")
    root.update_idletasks()
    x = root.winfo_screenwidth() - 320
    y = root.winfo_screenheight() - 320
    root.geometry(f"300x260+{x}+{y}")

    card = tk.Frame(root, bg="#f5efff", padx=20, pady=14)
    card.pack(fill="both", expand=True)

    header = tk.Frame(card, bg="#f5efff")
    header.pack(fill="x")
    tk.Label(
        header, text="✦  Junior", bg="#f5efff", fg="#654c87",
        font=("Helvetica", 14, "bold"),
    ).pack(side="left")

    status_row = tk.Frame(card, bg="#f5efff")
    status_row.pack(fill="x", pady=(17, 12))
    tk.Label(
        status_row, text="●", bg="#f5efff", fg="#a778e8",
        font=("Helvetica", 15),
    ).pack(side="left", padx=(0, 8))
    status_label = tk.Label(
        status_row, text="Starting...", bg="#f5efff", fg="#514665",
        font=("Helvetica", 11),
    )
    status_label.pack(side="left")

    log = tk.Text(
        card, height=7, width=34, wrap="word", bg="#ffffff", fg="#514665",
        relief="flat", font=("Helvetica", 10), padx=8, pady=8,
    )
    log.pack(fill="both", expand=True, pady=(0, 10))
    log.config(state="disabled")

    def close_app():
        shutdown_requested.set()
        root.destroy()

    tk.Button(
        card, text="Quit", command=close_app, bg="#e8dcf8", fg="#514665",
        relief="flat", padx=12, pady=4,
    ).pack(anchor="e")
    root.protocol("WM_DELETE_WINDOW", close_app)

    def refresh():
        while not status_queue.empty():
            status_label.config(text=status_queue.get())
        while not log_queue.empty():
            log.config(state="normal")
            log.insert("end", log_queue.get() + "\n")
            log.see("end")
            log.config(state="disabled")
        if shutdown_requested.is_set():
            root.destroy()
        else:
            root.after(100, refresh)

    threading.Thread(target=agent_callback, daemon=True).start()
    refresh()
    root.mainloop()