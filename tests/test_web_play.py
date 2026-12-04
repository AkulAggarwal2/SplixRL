from splixrl import web_play


def test_play_a_game_against_a_bot():
    gid = web_play.new_game("loop")
    s = web_play.state(gid)
    assert s["size"] == 20 and len(s["owner"]) == 400 and len(s["players"]) == 2
    for _ in range(600):
        s = web_play.step(gid, None)
        if s["done"]:
            break
    assert s["done"] and s["outcome"] in ("win", "loss", "draw")


def test_only_agents_with_checkpoints_are_offered(tmp_path, monkeypatch):
    monkeypatch.setattr(web_play, "ROOT", tmp_path)
    ids = [o["id"] for o in web_play.available()]
    assert ids == ["chaser", "loop", "random_safe"]
