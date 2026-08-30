
def line(sep: str = "=", count: int = 50):
    print(sep * count)

def log_title(title: str, sep: str = "="):
    line(sep)
    print(f"  {title}  ")
    line(sep)

def pretty_log(title: str, content):
    log_title(title)
    print(content)
    line('-')