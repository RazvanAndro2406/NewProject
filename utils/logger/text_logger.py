from datetime import datetime

class TextLogger:
    """Simple logger that prints to console and appends to a .txt file."""

    def __init__(self, log_path: str):
        self.log_path = log_path
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"Run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"{'='*60}\n")

    def log(self, message: str) -> None:
        print(message)
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(message + "\n")