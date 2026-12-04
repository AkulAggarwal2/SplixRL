import argparse
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .env import SplixEnv
from .experiment import round0_env_kwargs
from .play import relative_action

PAGE = Path(__file__).with_name("web_play.html")
ROOT = Path(__file__).resolve().parent.parent

CHOICES = [
    ("dyna", "Dyna", "frozen:runs/round0_reward2/dyna/seed1/best.pt", "learns a model of the game and practises in its head"),
    ("ddqn", "Double DQN", "frozen:runs/round0/ddqn/seed1/best.pt", "learns how good each move is from replayed games"),
    ("ppo", "PPO", "frozen:runs/round0/ppo/seed0/best.pt", "learns a policy directly, small careful updates"),
    ("chaser", "Chaser bot", "chaser", "hunts your trail when it gets close"),
    ("loop", "Loop bot", "loop", "draws small boxes and runs home when you come near"),
    ("random_safe", "Random bot", "random_safe", "moves at random but never kills itself"),
]

games = {}
lock = threading.Lock()


def available():
    out = []
    for key, name, spec, about in CHOICES:
        if spec.startswith("frozen:") and not (ROOT / spec[len("frozen:"):]).exists():
            continue
        out.append({"id": key, "name": name, "about": about})
    return out


def new_game(key):
    spec = {k: s for k, _, s, _ in CHOICES}[key]
    if spec.startswith("frozen:"):
        spec = "frozen:" + str(ROOT / spec[len("frozen:"):])
    kwargs = round0_env_kwargs()
    kwargs["opponents"] = [spec]
    env = SplixEnv(**kwargs)
    env.reset()
    gid = uuid.uuid4().hex
    with lock:
        games[gid] = {"env": env, "key": key, "done": False, "outcome": None}
        while len(games) > 20:
            games.pop(next(iter(games)))
    return gid


def state(gid):
    g = games[gid]
    game = g["env"].game
    players = []
    for p in game.players:
        players.append({
            "pid": p.pid,
            "pos": [int(p.pos[0]), int(p.pos[1])],
            "heading": int(p.heading),
            "trail": [[int(r), int(c)] for r, c in p.trail],
            "alive": bool(p.alive),
            "land": int((game.owner == p.pid).sum()),
        })
    return {
        "id": gid,
        "opponent": g["key"],
        "size": game.size,
        "owner": game.owner.astype(int).ravel().tolist(),
        "players": players,
        "t": int(game.t),
        "max_steps": g["env"].max_steps,
        "done": g["done"],
        "outcome": g["outcome"],
    }


def step(gid, desired):
    g = games[gid]
    if not g["done"]:
        env = g["env"]
        action = relative_action(env.game.players[0].heading, desired)
        _, _, term, trunc, info = env.step(action)
        if term or trunc:
            g["done"] = True
            g["outcome"] = info["outcome"]
    return state(gid)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, kind="application/json", code=200):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self.send(PAGE.read_bytes(), "text/html; charset=utf-8")
        elif self.path == "/opponents":
            self.send(available())
        else:
            self.send({"error": "not found"}, code=404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            if self.path == "/new":
                old = body.get("old")
                if old:
                    with lock:
                        games.pop(old, None)
                self.send(state(new_game(body["opponent"])))
            elif self.path == "/step":
                self.send(step(body["id"], body.get("dir")))
            else:
                self.send({"error": "not found"}, code=404)
        except KeyError:
            self.send({"error": "unknown game or opponent"}, code=400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets phones on the same wifi join")
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"open http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
