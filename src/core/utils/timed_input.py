import select
import sys


def timed_input(prompt, timeout=5, default="N"):
    print(prompt, flush=True)
    print(f"Digita Y/N entro {timeout} secondi...", flush=True)

    for _ in range(timeout, 0, -1):
        rlist, _, _ = select.select([sys.stdin], [], [], 1)
        if rlist:
            user_input = sys.stdin.readline().rstrip("\n")
            return user_input if user_input else default

    return default
