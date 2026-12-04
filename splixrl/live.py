import argparse
import asyncio
import csv
import struct
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .evaluation import make_actor
from .game import DOWN, EMPTY, LEFT, PAUSE, RIGHT, STRAIGHT, UP, Player, SplixGame, turn
from .obs import SERVER_VIEW, build_obs

TILE_SEC = 1 / 0.006 / 1000
STALE_SEC = 10.0

SERVER_TO_HEADING = {0: RIGHT, 1: DOWN, 2: LEFT, 3: UP}
HEADING_TO_SERVER = {v: k for k, v in SERVER_TO_HEADING.items()}
SERVER_DELTA = {0: (1, 0), 1: (0, 1), 2: (-1, 0), 3: (0, -1), 4: (0, 0)}

C_UPDATE_MY_POS, C_SET_USERNAME, C_SKIN, C_READY, C_PING = 1, 2, 3, 4, 7
S_PLAYER_STATE, S_FILL_RECT, S_SET_PLAYER_TRAIL, S_PLAYER_DIE = 2, 3, 4, 5
S_REMOVE_PLAYER, S_MY_SCORE, S_MY_RANK, S_LEADERBOARD = 7, 9, 10, 11
S_MAP_SIZE, S_GAME_OVER, S_PLAYER_SKIN = 12, 13, 15
S_EMPTY_TRAIL, S_READY, S_UNDO_PLAYER_DIE = 16, 17, 22
S_PONG = 21
SPLIX_TURN_HOOK = 255
_TURN_NEEDLE = b"f=new Uint8Array(e.data);f[0]==ki"
_TURN_PATCH = (
    f"f=new Uint8Array(e.data);if(f[0]=={SPLIX_TURN_HOOK})return void Bn(f[1]);f[0]==ki"
).encode()
S_MINIMAP = 14
MINIMAP_SIZE, MINIMAP_PART_W = 80, 20
MINIMAP_SCALE = 3

TILE_WALL, TILE_EMPTY = 0, 1
MAX_PAUSE = 20
UNSEEN_OWNER = 120
DEATH_TYPES = {0: "unknown", 1: "player", 2: "arena-bounds", 3: "self"}


@dataclass
class LivePlayer:
    pid: int
    x: int
    y: int
    dir: int
    t: float
    alive: bool = True
    trail: list[tuple[int, int]] = field(default_factory=list)
    color: int | None = None

    def pos_at(self, now):
        if not self.alive or self.dir == 4:
            return self.x, self.y
        k = max(0, int((now - self.t) / TILE_SEC))
        dx, dy = SERVER_DELTA[self.dir]
        return self.x + k * dx, self.y + k * dy


def raster(vertices):
    cells = []
    for (x0, y0), (x1, y1) in zip(vertices, vertices[1:]):
        sx = (x1 > x0) - (x1 < x0)
        sy = (y1 > y0) - (y1 < y0)
        x, y = x0, y0
        while (x, y) != (x1, y1):
            cells.append((x, y))
            x += sx
            y += sy
            if sx and sy:
                break
    if vertices:
        cells.append(vertices[-1])
    return cells


class LiveState:
    def __init__(self):
        self.map_size = None
        self.tiles = None
        self.players = {}
        self.my_color = None
        self.score_tiles = 0
        self.kills = 0
        self.rank = None
        self.total_players = 0
        self.leaderboard = []
        self.ready = False
        self.game_over = None
        self.my_states = []
        self.minimap = np.zeros((MINIMAP_SIZE, MINIMAP_SIZE), bool)
        self.obs_memory = {}
        self.lag_estimate = 0.03

    def handle(self, m, now):
        t = m[0]
        if t == S_MAP_SIZE:
            self.map_size = struct.unpack(">H", m[1:3])[0]
            self._ensure_tiles(self.map_size)
        elif t == S_FILL_RECT:
            x, y, w, h, color = struct.unpack(">HHHHB", m[1:10])
            self._ensure_tiles(max(x + w, y + h, self.map_size or 0))
            self.tiles[y : y + h, x : x + w] = color
        elif t == S_PLAYER_STATE:
            x, y, pid, d = struct.unpack(">HHHB", m[1:8])
            p = self.players.get(pid)
            if p is None:
                p = self.players[pid] = LivePlayer(pid, x, y, d, now)
            if p.trail and p.trail[-1] != (x, y):
                p.trail.append((x, y))
            p.x = x
            p.y = y
            p.dir = d
            p.t = now
            if pid == 0:
                self.my_states.append((now, x, y, d))
        elif t == S_PLAYER_SKIN:
            pid, color = struct.unpack(">HB", m[1:4])
            if pid == 0:
                self.my_color = color + 2
            if pid in self.players:
                self.players[pid].color = color + 2
        elif t == S_SET_PLAYER_TRAIL:
            pid = struct.unpack(">H", m[1:3])[0]
            verts = [struct.unpack(">HH", m[3 + 4 * i : 7 + 4 * i]) for i in range((len(m) - 3) // 4)]
            if pid in self.players:
                self.players[pid].trail = verts
        elif t == S_EMPTY_TRAIL:
            pid = struct.unpack(">H", m[1:3])[0]
            if pid in self.players:
                self.players[pid].trail = []
        elif t == S_PLAYER_DIE:
            pid = struct.unpack(">H", m[1:3])[0]
            if pid in self.players:
                self.players[pid].alive = False
        elif t == S_UNDO_PLAYER_DIE:
            pid = struct.unpack(">H", m[1:3])[0]
            if pid in self.players:
                self.players[pid].alive = True
        elif t == S_REMOVE_PLAYER:
            pid = struct.unpack(">H", m[1:3])[0]
            if pid != 0:
                self.players.pop(pid, None)
        elif t == S_MY_SCORE:
            self.score_tiles, self.kills = struct.unpack(">IH", m[1:7])
        elif t == S_MY_RANK:
            self.rank = struct.unpack(">H", m[1:3])[0]
        elif t == S_LEADERBOARD:
            self.total_players = struct.unpack(">H", m[1:3])[0]
            board, i = [], 3
            while i + 5 <= len(m):
                score, nlen = struct.unpack(">IB", m[i : i + 5])
                i += 5
                if i + nlen > len(m):
                    break
                board.append((m[i : i + nlen].decode("utf-8", errors="replace"), score))
                i += nlen
            self.leaderboard = board
        elif t == S_READY:
            self.ready = True
        elif t == S_MINIMAP:
            self.handle_minimap(m[1], m[2:])
        elif t == S_GAME_OVER:
            tiles, kills, rank, alive_s, first_s, death = struct.unpack(">IHHIIB", m[1:18])
            self.game_over = {
                "tiles": tiles, "kills": kills, "best_rank": rank, "seconds_alive": alive_s,
                "death": DEATH_TYPES.get(death, str(death)), "killed_by": m[18:].decode(errors="replace"),
            }

    def handle_minimap(self, part, data):
        bits = np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")[: MINIMAP_PART_W * MINIMAP_SIZE]
        cols = bits.reshape(MINIMAP_PART_W, MINIMAP_SIZE)
        x0 = part * MINIMAP_PART_W
        self.minimap[:, x0 : x0 + MINIMAP_PART_W] = cols.T.astype(bool)

    def land_hint(self):
        W = self.map_size
        n = W - 2
        idx = np.minimum((np.arange(1, n + 1) * MINIMAP_SIZE) // W, MINIMAP_SIZE - 1)
        return self.minimap[np.ix_(idx, idx)]

    def minimap_px(self, x, y):
        w = self.map_size or MINIMAP_SIZE
        return (min(MINIMAP_SIZE - 1, x * MINIMAP_SIZE // w), min(MINIMAP_SIZE - 1, y * MINIMAP_SIZE // w))

    def _ensure_tiles(self, size):
        if self.tiles is None or self.tiles.shape[0] < size:
            new = np.full((size, size), TILE_EMPTY, np.int16)
            if self.tiles is not None:
                n = self.tiles.shape[0]
                new[:n, :n] = self.tiles
            self.tiles = new

    def snapshot(self, head, heading, now, steps, max_steps):
        W = self.map_size
        n = W - 2
        g = SplixGame(size=n, n_players=1, spawn_radius=0, max_steps=max_steps)
        tiles = self.tiles[1 : W - 1, 1 : W - 1]
        mine = tiles == self.my_color
        g.owner[mine] = 0
        g.owner[(tiles >= 2) & ~mine] = UNSEEN_OWNER
        g.trail.fill(EMPTY)
        g.t = min(steps, max_steps)
        g.land_hint = self.land_hint()
        g.obs_memory = self.obs_memory
        g.clock = steps
        g.lag_estimate = self.lag_estimate
        g.land_count = self.score_tiles
        def to_rc(x, y):
            return y - 1, x - 1
        def inside(r, c):
            return 0 <= r < n and 0 <= c < n
        me = self.players[0]
        my_trail_xy = raster(me.trail + [me.pos_at(now)]) if me.trail else []
        for x, y in {me.pos_at(now), head}:
            r, c = to_rc(x, y)
            if inside(r, c) and g.owner[r, c] != 0:
                my_trail_xy.append((x, y))
        my_trail = []
        for x, y in dict.fromkeys(my_trail_xy):
            r, c = to_rc(x, y)
            if inside(r, c):
                g.trail[r, c] = 0
                my_trail.append((r, c))
        r, c = to_rc(*head)
        g.players = [Player(pid=0, pos=(r, c), heading=heading, trail=my_trail)]
        for p in self.players.values():
            if p.pid == 0 or not p.alive:
                continue
            x, y = p.pos_at(now)
            pr, pc = to_rc(x, y)
            if not inside(pr, pc):
                continue
            if max(abs(pr - r), abs(pc - c)) > SERVER_VIEW or (p.dir == 4 and now - p.t > STALE_SEC):
                continue
            q = Player(pid=len(g.players), pos=(pr, pc), heading=SERVER_TO_HEADING.get(p.dir, UP))
            q.key = ("server", p.pid)
            if p.color is not None and p.color != self.my_color:
                g.owner[(tiles == p.color) & (g.owner == UNSEEN_OWNER)] = q.pid
            if p.trail:
                for tx, ty in raster(p.trail + [(x, y)]):
                    tr, tc = to_rc(tx, ty)
                    if inside(tr, tc) and g.trail[tr, tc] == EMPTY:
                        g.trail[tr, tc] = q.pid
                        q.trail.append((tr, tc))
            g.players.append(q)
        g.n_players = len(g.players)
        return g


HEADING_NAME = ["up", "right", "down", "left"]
FOLLOW_RADIUS = 22
PANEL_W = 14 + MINIMAP_SIZE * MINIMAP_SCALE + 14


def minimap_image(
    state,
    me,
    view,
):
    mm = np.zeros((MINIMAP_SIZE, MINIMAP_SIZE, 3), np.uint8)
    mm[:] = (42, 38, 35)
    mm[state.minimap] = (214, 176, 92)
    if view is not None:
        x0, y0, x1, y1 = view
        px0, py0 = state.minimap_px(max(0, x0), max(0, y0))
        px1, py1 = state.minimap_px(x1, y1)
        tone = (110, 168, 214)
        mm[py0 : py1 + 1, px0] = tone
        mm[py0 : py1 + 1, px1] = tone
        mm[py0, px0 : px1 + 1] = tone
        mm[py1, px0 : px1 + 1] = tone
    mx, my = state.minimap_px(*me)
    mm[max(0, my - 1) : my + 2, max(0, mx - 1) : mx + 2] = (168, 86, 255)
    mm[my, mx] = (255, 255, 255)
    return np.repeat(np.repeat(mm, MINIMAP_SCALE, 0), MINIMAP_SCALE, 1)


class LiveWindow:
    def __init__(self, title):
        import pygame
        self.pg = pygame
        pygame.init()
        self.title = title
        self.screen = None
        self.font = pygame.font.SysFont("Helvetica", 16)
        self.font_sm = pygame.font.SysFont("menlo,consolas,couriernew,courier", 14)

    def draw(self, game, state, name, life):
        from .render import render_rgb
        pg = self.pg
        me = game.players[0]
        cell = max(6, min(24, 760 // max(game.size, 1)))
        view = None
        if game.size * cell <= 900:
            img = render_rgb(game, cell)
        else:
            cell = 16
            img = render_rgb(game, cell, focus=me.pos, radius=FOLLOW_RADIUS)
            r, c = me.pos
            view = (c + 1 - FOLLOW_RADIUS, r + 1 - FOLLOW_RADIUS, c + 1 + FOLLOW_RADIUS, r + 1 + FOLLOW_RADIUS)
        x, y = me.pos[1] + 1, me.pos[0] + 1
        w = state.map_size or 1
        lines = [
            name,
            f"life {life + 1}",
            "",
            f"you   x {x}   y {y}",
            f"      {100 * x / w:.0f}% across, {100 * y / w:.0f}% down",
            f"facing {HEADING_NAME[me.heading]}",
            "on your land" if game.owner[me.pos] == 0 else f"trailing  {len(me.trail)} tiles",
            "",
            f"tiles {state.score_tiles}    kills {state.kills}",
            f"rank {state.rank if state.rank is not None else '-'} of {state.total_players or '?'}",
            f"in view {len(game.players)}    map {w}",
            "",
            "leaderboard",
        ]
        for i, (who, score) in enumerate(state.leaderboard[:8], start=1):
            mark = ">" if who == name else " "
            lines.append(f"{mark}{i} {who[:14]:<14} {score}")
        lines += ["", "blue box: this view", "white dot: you", "esc: close"]
        mini = minimap_image(state, (x, y), view)
        panel_h = 12 + mini.shape[0] + 10 + len(lines) * 18 + 8
        size = (img.shape[1] + PANEL_W, max(img.shape[0], panel_h, 320))
        if self.screen is None or self.screen.get_size() != size:
            self.screen = pg.display.set_mode(size)
            pg.display.set_caption(self.title)
        for e in pg.event.get():
            if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                return False
        self.screen.fill((32, 29, 27))
        self.screen.blit(pg.surfarray.make_surface(np.ascontiguousarray(img.transpose(1, 0, 2))), (0, 0))
        ox = img.shape[1] + 14
        self.screen.blit(pg.surfarray.make_surface(np.ascontiguousarray(mini.transpose(1, 0, 2))), (ox, 12))
        yy = 12 + mini.shape[0] + 10
        for line in lines:
            font = self.font if line == name else self.font_sm
            self.screen.blit(font.render(line, True, (235, 235, 235)), (ox, yy))
            yy += 18
        pg.display.flip()
        return True


class _FakeEnv:
    def __init__(self, game, obs_config):
        self.game = game
        self.obs_config = obs_config


class WebLink:
    def __init__(self, upstream, browser):
        self.upstream = upstream
        self.browser = browser
        self.queue = asyncio.Queue()
        self.closed = asyncio.Event()
        self._send_lock = asyncio.Lock()
        self._browser_lock = asyncio.Lock()
        self._done = False
        self.rtt = 0.08
        self._ping_at = None
        self._previews = set()

    async def send(self, data):
        async with self._send_lock:
            await self.upstream.send(data)

    def request_turn(self, when, direction):
        async def send():
            try:
                delay = when - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
                if self._done:
                    return
                async with self._browser_lock:
                    await self.browser.send(bytes([SPLIX_TURN_HOOK, direction & 0xFF]))
            except (asyncio.CancelledError, Exception):
                return
        task = asyncio.create_task(send())
        self._previews.add(task)
        task.add_done_callback(self._previews.discard)

    def __aiter__(self):
        return self._messages()

    async def _messages(self):
        while True:
            message = await self.queue.get()
            if message is None:
                break
            yield message

    async def run(self):
        import websockets
        async def downstream():
            try:
                async for message in self.upstream:
                    if isinstance(message, bytes):
                        if message[:1] == bytes([S_PONG]) and self._ping_at is not None:
                            sample = time.monotonic() - self._ping_at
                            self._ping_at = None
                            if 0 < sample < 2:
                                self.rtt = 0.7 * self.rtt + 0.3 * sample
                        self.queue.put_nowait(message)
                    async with self._browser_lock:
                        await self.browser.send(message)
            except websockets.ConnectionClosed:
                pass
        async def upstream():
            try:
                async for message in self.browser:
                    if isinstance(message, bytes) and message[:1] == bytes([C_UPDATE_MY_POS]):
                        continue
                    if isinstance(message, bytes) and message[:1] == bytes([C_PING]):
                        self._ping_at = time.monotonic()
                    async with self._send_lock:
                        await self.upstream.send(message)
            except websockets.ConnectionClosed:
                pass
        tasks = [asyncio.create_task(downstream()), asyncio.create_task(upstream())]
        try:
            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
        finally:
            for task in list(self._previews):
                task.cancel()
            for sock in (self.upstream, self.browser):
                try:
                    await sock.close()
                except Exception:
                    pass
            if not self._done:
                self._done = True
                self.closed.set()
                self.queue.put_nowait(None)


class WebRelay:
    def __init__(self, upstream):
        self.upstream = upstream
        self._links = asyncio.Queue()
        self._server = None
        self._httpd = None
        self.port = None
        self.http_port = None

    async def start(self, viewer=False):
        import websockets
        self._server = await websockets.serve(self._handler, "127.0.0.1", 0, max_size=None)
        self.port = self._server.sockets[0].getsockname()[1]
        if viewer:
            await asyncio.to_thread(self._start_viewer)

    def _start_viewer(self):
        import http.server
        import urllib.request
        files = fetch_splix_page()
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                path = self.path.split("?", 1)[0]
                body = files.get(path if path != "/index.html" else "/")
                if body is None and path == "/":
                    body = files.get("/")
                if body is not None:
                    kind = "text/html" if path in ("/", "/index.html") else "text/javascript"
                    self.send_response(200)
                    self.send_header("Content-Type", kind)
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if ".." in path or not path.startswith("/"):
                    self.send_error(404)
                    return
                try:
                    req = urllib.request.Request(
                        "https://splix.io" + self.path, headers={"User-Agent": "SplixRL"}
                    )
                    with urllib.request.urlopen(req, timeout=20) as resp:
                        payload = resp.read()
                        ctype = resp.headers.get("Content-Type", "application/octet-stream")
                    self.send_response(200)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                except Exception:
                    self.send_error(502)
            def log_message(self, fmt, *args):
                return
        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.http_port = self._httpd.server_address[1]
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    async def close(self):
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
        if self._httpd is not None:
            self._httpd.shutdown()

    async def next_link(self):
        return await self._links.get()

    async def _handler(self, browser):
        import websockets
        async with websockets.connect(
            self.upstream, max_size=None, additional_headers={"Origin": "https://splix.io"}
        ) as upstream:
            link = WebLink(upstream, browser)
            await self._links.put(link)
            await link.run()

    @property
    def page(self):
        ip = f"ws://localhost:{self.port}"
        if self.http_port:
            return f"http://127.0.0.1:{self.http_port}/#ip={ip}"
        return f"https://splix.io/#ip={ip}"


def patch_splix_client(bundle):
    if bundle.count(_TURN_NEEDLE) != 1:
        raise RuntimeError("this splix.io client does not have the expected turn handler")
    return bundle.replace(_TURN_NEEDLE, _TURN_PATCH, 1)


def fetch_splix_page():
    import re
    import urllib.request
    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": "SplixRL"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            return resp.read()
    html = get("https://splix.io/")
    match = re.search(rb'src="(\./bundle/[^"]+\.js)"', html)
    if match is None:
        raise RuntimeError("splix.io page has no client bundle")
    rel = match.group(1).decode()[2:]
    bundle = patch_splix_client(get("https://splix.io/" + rel))
    files = {"/": html, "/" + rel: bundle}
    imported = re.search(rb'import"(\./[^"]+)"', bundle)
    if imported is not None:
        name = imported.group(1).decode()[2:]
        files["/bundle/" + name] = get("https://splix.io/bundle/" + name)
    return files


async def play_life(server, actor, name, color, max_steps, verbose, seat=0,
                    window=None, life=0, relay=None):
    import websockets
    from .obs import ObsConfig
    obs_config = getattr(getattr(actor, "agent", None), "obs_config", None) or ObsConfig()
    state = LiveState()
    from urllib.parse import urlparse
    local = urlparse(server).hostname in ("localhost", "127.0.0.1", "::1")
    headers = {"X-Real-IP": f"10.77.0.{seat + 1}"} if local else {}
    from contextlib import asynccontextmanager
    @asynccontextmanager
    async def opened():
        if relay is None:
            async with websockets.connect(server, max_size=None, additional_headers=headers) as ws:
                await ws.send(bytes([C_SET_USERNAME]) + name.encode()[:20])
                await ws.send(bytes([C_SKIN, color, 0]))
                await ws.send(bytes([C_READY]))
                yield ws
        else:
            print("waiting for you to click Play on splix.io...", flush=True)
            yield await relay.next_link()
    async with opened() as ws:
        closed = asyncio.Event()
        async def reader():
            try:
                async for m in ws:
                    if isinstance(m, bytes):
                        state.handle(m, time.monotonic())
            except websockets.ConnectionClosed:
                pass
            finally:
                closed.set()
        reader_task = asyncio.create_task(reader())
        try:
            while not (state.ready and 0 in state.players and state.map_size and state.my_color):
                if closed.is_set():
                    raise ConnectionError("server closed the connection before the game started")
                await asyncio.sleep(0.01)
            decided = set()
            steps = 0
            last_ping = time.monotonic()
            reset_done = False
            pending = None
            last_heading = SERVER_TO_HEADING.get(state.players[0].dir, UP)
            paused_for, last_pause_decision = 0, 0.0
            seen_states = len(state.my_states)
            lag = {"turns": 0, "confirmed": 0, "resent": 0, "lost": 0, "corrections": 0}
            def show_turn(when, direction):
                request = getattr(ws, "request_turn", None)
                if request is not None:
                    request(when, direction)
            def page_turn_at(t_arrive):
                lead = min(getattr(ws, "rtt", 0.0) / 2, 0.45 * TILE_SEC)
                return t_arrive - 0.4 * TILE_SEC - lead
            while state.game_over is None and not closed.is_set():
                now = time.monotonic()
                if now - last_ping > 20:
                    await ws.send(bytes([C_PING]))
                    last_ping = now
                for _, sx, sy, sdir in state.my_states[seen_states:]:
                    if pending and (sx, sy, sdir) == (*pending["pos"], pending["dir"]):
                        lag["confirmed"] += 1
                        pending = None
                    elif pending is None or (sx, sy) != pending["pos"]:
                        lag["corrections"] += 1
                seen_states = len(state.my_states)
                if lag["turns"] >= 10:
                    state.lag_estimate = min(0.2, (lag["resent"] + 2 * lag["lost"] + 1) / (lag["turns"] + 20))
                if pending and now > pending["eta"] + 0.6 * TILE_SEC * pending["tries"]:
                    if pending["tries"] < 3:
                        await ws.send(pending["msg"])
                        pending["tries"] += 1
                        lag["resent"] += 1
                    else:
                        lag["lost"] += 1
                        me = state.players[0]
                        me.x, me.y, me.dir, me.t = pending["before"]
                        if pending["added_corner"] and me.trail and me.trail[-1] == pending["pos"]:
                            me.trail.pop()
                        pending = None
                me = state.players[0]
                if not me.alive:
                    await asyncio.sleep(TILE_SEC / 4)
                    continue
                def choose(game):
                    nonlocal reset_done, steps
                    env = _FakeEnv(game, obs_config)
                    if not reset_done:
                        actor.reset(env, seed=int(time.time()))
                        reset_done = True
                    steps += 1
                    if hasattr(actor, "bot"):
                        return int(actor.bot.act(game, 0))
                    return int(actor.act(env, build_obs(game, 0, obs_config)))
                if me.dir == 4:
                    if now - last_pause_decision >= TILE_SEC:
                        last_pause_decision = now
                        game = state.snapshot((me.x, me.y), last_heading, now, steps, max_steps)
                        game.players[0].paused = True
                        action = choose(game)
                        paused_for += 1
                        if action != PAUSE or paused_for > MAX_PAUSE:
                            a = STRAIGHT if action == PAUSE else action
                            sd = HEADING_TO_SERVER[turn(last_heading, a)]
                            msg = struct.pack(">BbHH", C_UPDATE_MY_POS, sd, me.x, me.y)
                            await ws.send(msg)
                            show_turn(now, sd)
                            lag["turns"] += 1
                            before = (me.x, me.y, me.dir, me.t)
                            me.dir, me.t = sd, now
                            paused_for = 0
                            pending = {"pos": (me.x, me.y), "dir": sd, "eta": now, "tries": 1, "msg": msg,
                                       "before": before, "added_corner": False}
                        if window is not None and not window.draw(game, state, name, life):
                            window = None
                    await asyncio.sleep(TILE_SEC / 10)
                    continue
                k = int((now - me.t) / TILE_SEC)
                phase = (now - me.t) / TILE_SEC - k
                dx, dy = SERVER_DELTA[me.dir]
                nxt = (me.x + (k + 1) * dx, me.y + (k + 1) * dy)
                t_next = me.t + (k + 1) * TILE_SEC
                key = (nxt[0], nxt[1], me.dir)
                if phase >= 0.35 and key not in decided:
                    decided.add(key)
                    if not (1 <= nxt[0] <= state.map_size - 2 and 1 <= nxt[1] <= state.map_size - 2):
                        await asyncio.sleep(TILE_SEC / 10)
                        continue
                    heading = SERVER_TO_HEADING[me.dir]
                    last_heading = heading
                    game = state.snapshot(nxt, heading, now, steps, max_steps)
                    action = choose(game)
                    if action == PAUSE:
                        msg = struct.pack(">BbHH", C_UPDATE_MY_POS, 4, nxt[0], nxt[1])
                        await ws.send(msg)
                        show_turn(page_turn_at(t_next), 4)
                        lag["turns"] += 1
                        before = (me.x, me.y, me.dir, me.t)
                        me.x = nxt[0]
                        me.y = nxt[1]
                        me.dir = 4
                        me.t = t_next
                        pending = {"pos": nxt, "dir": 4, "eta": t_next, "tries": 1, "msg": msg,
                                   "before": before, "added_corner": False}
                        paused_for, last_pause_decision = 1, t_next
                    new_heading = heading if action == PAUSE else turn(heading, int(action))
                    if new_heading != heading:
                        sd = HEADING_TO_SERVER[new_heading]
                        msg = struct.pack(">BbHH", C_UPDATE_MY_POS, sd, nxt[0], nxt[1])
                        await ws.send(msg)
                        show_turn(page_turn_at(t_next), sd)
                        lag["turns"] += 1
                        before = (me.x, me.y, me.dir, me.t)
                        added = bool(me.trail) and me.trail[-1] != nxt
                        if added:
                            me.trail.append(nxt)
                        me.x = nxt[0]
                        me.y = nxt[1]
                        me.dir = sd
                        me.t = t_next
                        pending = {"pos": nxt, "dir": sd, "eta": t_next, "tries": 1, "msg": msg,
                                   "before": before, "added_corner": added}
                        decided.add((nxt[0], nxt[1], sd))
                    if window is not None and not window.draw(game, state, name, life):
                        window = None
                await asyncio.sleep(TILE_SEC / 10)
        except websockets.ConnectionClosed:
            pass
        finally:
            reader_task.cancel()
    result = dict(state.game_over or {"tiles": state.score_tiles, "kills": state.kills, "death": "disconnected"})
    result.update({f"lag_{k}": v for k, v in lag.items()} if "lag" in locals() else {})
    result["name"] = name
    if verbose:
        print(f"[{name}] died ({result.get('death')}, killed by {result.get('killed_by') or '-'}) "
              f"after {result.get('seconds_alive')} s: {result.get('tiles')} tiles, {result.get('kills')} kills | "
              f"turns {result.get('lag_turns')}, confirmed {result.get('lag_confirmed')}, resent {result.get('lag_resent')}, "
              f"lost {result.get('lag_lost')}, corrections {result.get('lag_corrections')}", flush=True)
    return result


async def run_forever(server, spec, name, color, max_steps, stop, seat):
    while not stop.is_set():
        try:
            await play_life(server, make_actor(spec), name, color, max_steps, verbose=False, seat=seat)
        except Exception as e:
            print(f"[{name}] {type(e).__name__}: {e}; reconnecting", flush=True)
            await asyncio.sleep(1)


def serve_client(port):
    import functools
    import http.server
    root = Path(__file__).resolve().parent.parent / ".splix-server" / "client"
    if not root.exists():
        raise SystemExit(f"no client files at {root}; see README 'Real game'")
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(root))
    handler.log_message = lambda *a, **k: None
    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()


async def amain(args):
    import webbrowser
    stop = asyncio.Event()
    colors = [5, 1, 9, 3, 7, 11, 2, 4, 6, 8, 10, 12]
    relay = None
    if args.web:
        relay = WebRelay(args.server)
        await relay.start(viewer=True)
        print(f"real client: {relay.page}", flush=True)
        print("The server list says \"From url\". Click Play. That page is the game; the agent steers it.", flush=True)
        webbrowser.open(relay.page)
    bot_tasks = []
    for i, spec in enumerate(args.bots):
        color = colors[(i + 1) % len(colors)]
        bot_tasks.append(asyncio.create_task(run_forever(args.server, spec, f"{spec}-{i}", color, args.max_steps, stop,
                                                         seat=i + 1)))
    rows = []
    try:
        if args.actor:
            await asyncio.sleep(1.0)
            window = LiveWindow(f"SplixRL live - {args.name}") if args.show and relay is None else None
            for life in range(args.lives):
                actor = make_actor(args.actor)
                if hasattr(actor, "client_view"):
                    actor.client_view = False
                if args.explain and hasattr(actor, "explain"):
                    actor.explain = True
                rows.append(await play_life(args.server, actor, args.name, colors[0], args.max_steps,
                                            verbose=True, window=window, life=life, relay=relay))
        else:
            await asyncio.Event().wait()
    finally:
        stop.set()
        for t in bot_tasks:
            t.cancel()
        if relay is not None:
            await relay.close()
    if rows:
        tiles = [r.get("tiles", 0) for r in rows]
        secs = [r.get("seconds_alive", 0) for r in rows]
        print(f"\n{args.name}: {len(rows)} lives, mean {np.mean(tiles):.1f} tiles, mean {np.mean(secs):.1f} s alive, "
              f"{sum(r.get('kills', 0) for r in rows)} kills")
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            with open(args.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
                w.writeheader()
                w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", default="ws://127.0.0.1:8080")
    ap.add_argument("--actor", help="checkpoint path or bot name; omit to run only --bots")
    ap.add_argument("--name", default="SplixRL")
    ap.add_argument("--lives", type=int, default=5, help="games the actor plays before stopping")
    ap.add_argument("--bots", nargs="*", default=[], help="extra players (bot names or checkpoints) that respawn forever")
    ap.add_argument("--max-steps", type=int, default=500, help="only scales the agent's time feature")
    ap.add_argument("--out", help="CSV with one row per life")
    ap.add_argument("--serve-client", action="store_true", help="serve the web client at http://127.0.0.1:8000")
    ap.add_argument("--show", action="store_true", help="open a window showing the game as the actor sees it")
    ap.add_argument("--web", action="store_true", help="open splix.io and let it draw the game while the actor steers")
    ap.add_argument("--explain", action="store_true", help="options agents: print one line per plan (what, how big, why)")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=value",
                    help="options agents: change a setting in splixrl.options, e.g. --set SAFE_STRIPS=1 (more cautious strips)")
    args = ap.parse_args(argv)
    if args.set:
        from .benchmark import _apply
        _apply(args.set)
        print("settings:", " ".join(args.set), flush=True)
    if args.serve_client:
        serve_client(8000)
        print(f"watch: http://127.0.0.1:8000/#ip={args.server}", flush=True)
    try:
        asyncio.run(amain(args))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
