import tkinter as tk
from ui import App

if __name__ == "__main__":
    try:
        root = tk.Tk()
        
        app = App(root)
        root.mainloop()
    except KeyboardInterrupt:
        pass